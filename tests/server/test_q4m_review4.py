"""Review 4 (docs/qwen4_review4.md): the server, build and container items. CPU only."""
import asyncio
import socket
import threading
import time
import types

import pytest

from server.engine_q4m import Admission, Q4mEngineHost
from server.fetch_q4m import Fetcher
from server.toolparse import _convert
from server.vision_q4m import ImageError
from test_q4m_review_fixes import MODEL, _Host, _host
from test_q4m_vision_fetch import Stub, loop_ok

CHAT = "/v1/chat/completions"
MSG = [{"role": "user", "content": "Hi"}]


def _resolver(port_ip="127.0.0.1"):
    return lambda host, port, *a: [(socket.AF_INET, 0, 0, "", (port_ip, port))]


@pytest.fixture
def stub():
    s = Stub()
    yield s
    s.close()


# ---- H18
def test_huge_integer_argument_is_not_an_integer_not_a_crash():
    big = "9" * 5000
    assert _convert(big, "integer") == (False, None)
    _convert(big, "number")  # no ValueError
    assert _convert("123", "integer") == (True, 123)


# ---- H17
def test_shutdown_cancels_the_exit_timer_of_a_latched_engine(monkeypatch, tmp_path):
    exits = []
    monkeypatch.setenv("DGXI_FATAL_EXIT_S", "0.5")
    monkeypatch.setattr(Q4mEngineHost, "_exit_now", staticmethod(lambda: exits.append(1)))
    h, eng = _host(monkeypatch, tmp_path)
    h._latch("boom")
    assert h._exit_timer is not None
    h.shutdown()
    time.sleep(0.9)
    assert exits == []


def test_no_exit_timer_once_the_host_is_stopping(monkeypatch, tmp_path):
    monkeypatch.setenv("DGXI_FATAL_EXIT_S", "5")
    h, eng = _host(monkeypatch, tmp_path)
    h._stop.set()
    h._latch("boom")
    assert h._exit_timer is None and not h.ready
    h.shutdown()


def test_latched_host_is_never_ready_again(monkeypatch, tmp_path):
    monkeypatch.setenv("DGXI_FATAL_EXIT_S", "-1")
    h, eng = _host(monkeypatch, tmp_path)
    h._latch("boom")
    h.ready = True  # what a late _load() would do
    assert h.ready is False
    h.shutdown()


# ---- M5
def test_fetch_malformed_content_length_and_non_ascii_url(stub):
    def h(req):
        req.send_response(200)
        req.send_header("Content-Length", "²")
        req.end_headers()
        req.wfile.write(b"xx")
    stub.routes["/sup"] = h
    f = Fetcher(1 << 20, timeout=5.0, allow=loop_ok, resolver=_resolver())
    try:
        f.fetch(f"http://stub.example:{stub.port}/sup")
    except ImageError:
        pass  # fine: an image error, never a ValueError
    with pytest.raises(ImageError, match="ASCII"):
        f.fetch(f"http://stub.example:{stub.port}/café")


# ---- H19: a trickling server cannot outlast the deadline
def test_fetch_slowloris_hits_the_deadline():
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    stop = threading.Event()

    def serve():
        c, _ = srv.accept()
        c.recv(4096)
        c.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 100000\r\n\r\n")
        while not stop.is_set():
            try:
                c.sendall(b"x")
            except OSError:
                break
            time.sleep(0.2)
        c.close()

    threading.Thread(target=serve, daemon=True).start()
    f = Fetcher(1 << 20, timeout=1.0, allow=loop_ok, resolver=_resolver())
    t0 = time.monotonic()
    with pytest.raises(ImageError) as ei:
        f.fetch(f"http://stub.example:{port}/x")
    stop.set()
    srv.close()
    assert ei.value.code == "image_fetch_timeout" and time.monotonic() - t0 < 3.0


# ---- H19: count_tokens is counted apart
def test_count_tokens_cannot_fill_the_inference_queue():
    adm = Admission(_Host(max_queue=4), concurrency=1)
    gate = threading.Event()

    async def go():
        with adm.exempt():
            tasks = [asyncio.ensure_future(adm.run(gate.wait, 5)) for _ in range(6)]
            await asyncio.sleep(0.1)
            assert adm.xinflight == 6 and adm.inflight == 0
        adm.check()  # inference is not refused
        gate.set()
        await asyncio.gather(*tasks)
        assert adm.xinflight == 0

    asyncio.run(go())


def test_count_tokens_is_bounded_itself():
    from server.convert import ServerBusy
    adm = Admission(_Host(max_queue=4), concurrency=1)
    adm.xreading = adm.xmax
    with adm.exempt():
        with pytest.raises(ServerBusy):
            adm.check()


# ---- M1
def test_image_max_count_zero_skips_the_vision_tower():
    from server import vision_q4m
    from server.engine_q4m import _image_input_on
    old = vision_q4m.LIMITS.max_count
    try:
        vision_q4m.LIMITS.max_count = 0
        assert _image_input_on() is False
        vision_q4m.LIMITS.max_count = 16
        assert _image_input_on() is True
    finally:
        vision_q4m.LIMITS.max_count = old


# ---- M2
def test_reasoning_effort_replaces_the_server_default_thinking(srv):
    srv.cfg.default_thinking = "off"
    try:
        st, d = srv.post(CHAT, {"messages": MSG, "reasoning_effort": "high"})
        assert st == 200, d
        st, d = srv.post("/v1/responses", {"input": "Hi", "reasoning": {"effort": "high"}})
        assert st == 200, d
    finally:
        srv.cfg.default_thinking = "template"


# ---- M4 / L8
def test_validation_runs_before_the_prompt_build(srv, monkeypatch):
    import server.openai_api as oa
    calls = []
    real = oa.build_prompt
    monkeypatch.setattr(oa, "build_prompt", lambda *a, **k: calls.append(1) or real(*a, **k))
    for body in ({"messages": MSG, "max_tokens": -1}, {"messages": MSG, "temperature": "hot"}, {"messages": MSG, "stop": 5}):
        st, d = srv.post(CHAT, body)
        assert st == 400, d
    assert calls == []


def test_max_tokens_error_names_the_field(srv):
    st, d = srv.post(CHAT, {"messages": MSG, "max_completion_tokens": 0})
    assert st == 400 and d["error"]["param"] == "max_completion_tokens"
    st, d = srv.post("/v1/responses", {"input": "Hi", "max_output_tokens": 0})
    assert st == 400 and d["error"]["param"] == "max_output_tokens"


# ---- M3
def test_events_generators_are_closed_when_the_response_ends():
    from server.gen import GenStreamingResponse
    closed = []

    async def ev():
        try:
            yield 1
            yield 2
        finally:
            closed.append(1)

    async def go():
        gen = ev()
        assert await gen.__anext__() == 1  # abandoned at a yield
        g = types.SimpleNamespace(_open_events=[gen], abort=lambda: None)

        async def body():
            yield b"x"

        async def receive():
            return {"type": "http.disconnect"}

        async def send(m):
            pass
        await GenStreamingResponse(body(), g)({"type": "http", "asgi": {"spec_version": "2.3"}}, receive, send)
        assert closed == [1]

    asyncio.run(go())


# ---- L10
def test_stream_must_be_a_boolean_and_bool_n_is_refused(srv):
    for body in ({"messages": MSG, "stream": "false"}, {"messages": MSG, "n": True}, {"messages": MSG, "response_format": []}):
        st, d = srv.post(CHAT, body)
        assert st == 400, d
    st, d = srv.post("/v1/completions", {"prompt": "Hi", "best_of": True})
    assert st == 400, d
    st, d = srv.post("/v1/messages", {"max_tokens": 5, "messages": MSG, "stream": "yes"})
    assert st == 400, d


def test_anthropic_model_echo_is_a_string(srv):
    st, d = srv.post("/v1/messages", {"max_tokens": 5, "messages": MSG, "model": {"a": 1}})
    assert st == 200 and d["model"] == srv.cfg.served_name


# ---- M20: x-dgxi-debug
def test_debug_header_follows_the_api_key(srv, monkeypatch):
    monkeypatch.delenv("DGXI_DEBUG_HEADER", raising=False)
    st, d = srv.post(CHAT, {"messages": MSG}, {"x-dgxi-debug": "1"})
    assert "dgxi" in d  # no key: as before
    srv.cfg.api_key = "k"
    auth = {"x-dgxi-debug": "1", "Authorization": "Bearer k"}
    st, d = srv.post(CHAT, {"messages": MSG}, auth)
    assert st == 200 and "dgxi" not in d
    monkeypatch.setenv("DGXI_DEBUG_HEADER", "1")
    st, d = srv.post(CHAT, {"messages": MSG}, auth)
    assert "dgxi" in d
    srv.cfg.api_key = ""
    monkeypatch.setenv("DGXI_DEBUG_HEADER", "0")
    st, d = srv.post(CHAT, {"messages": MSG}, {"x-dgxi-debug": "1"})
    assert "dgxi" not in d


# ---- H19: slow POST
def test_stalled_body_is_timed_out_and_frees_its_slot(monkeypatch, tmp_path, tok, template):
    import uvicorn
    from server.app import build_app
    from server.config import ServerConfig, load_model_defaults
    monkeypatch.setenv("DGXI_FATAL_EXIT_S", "-1")
    monkeypatch.setenv("DGXI_BODY_IDLE_S", "0.5")
    h, eng = _host(monkeypatch, tmp_path)
    cfg = load_model_defaults(ServerConfig(model=MODEL, max_seq=4096, served_name="t"))
    app = build_app(cfg, host=h, tok=tok, template=template)
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    uv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=uv.run, daemon=True)
    th.start()
    for _ in range(200):
        if uv.started:
            break
        time.sleep(0.05)
    try:
        c = socket.create_connection(("127.0.0.1", port), timeout=10)
        c.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: 1000\r\n\r\n{")
        data = b""
        while b"\r\n\r\n" not in data:
            chunk = c.recv(4096)
            if not chunk:
                break
            data += chunk
        assert data.startswith(b"HTTP/1.1 408"), data[:100]
        c.close()
        assert h.admission.reading == 0
    finally:
        uv.should_exit = True
        th.join(5)
        h.shutdown()
