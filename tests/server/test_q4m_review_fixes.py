"""Fixes of docs/qwen4_review.md (docs/qwen4_review_fixes.md): M1 fatal latch, M2 admission control, M3 Anthropic usage, M4 sampling validation,
M5 error mapping, M6 leaves_update helper, L4 / L6 / L8 and the doc-vs-code gaps. CPU only; the q4m behaviour is switched on per test (the
q4m hooks are attached to the fake host), so the tests run against either model directory. The GPU gates are tools/q4m_ref/q4m_review_gates.py.
Run: MODEL=... tools/server/run_cpu.sh -m pytest -q tests/server/test_q4m_review_fixes.py"""
import asyncio
import json
import os
import socket
import sys
import threading
import time
import types

import pytest
import uvicorn

import test_ngram_flags as ng
from server import engine_q4m, model_select
from server.app import build_app
from server.config import ServerConfig, load_model_defaults, parse_args
from server.convert import BadRequest, ServerBusy, resolve_sampling, run_cpu
from server.engine import SESS_DONE, FakeEngine, FakeHost, NotReady
from server.engine_q4m import Admission, Q4mEngineHost, q4m_front_end_hooks

MODEL = os.environ.get("DGXI_MODEL", "/model")
CHAT = "/v1/chat/completions"
CMPL = "/v1/completions"
MSGS = "/v1/messages"
HI = [{"role": "user", "content": "Hi"}]
ANT = {"model": "x", "max_tokens": 16, "messages": HI}


@pytest.fixture
def hooked(srv):
    """The fake server with the q4m front-end hooks (admission, usage at message_start) attached to its host."""
    q4m_front_end_hooks(srv.host)
    yield srv
    for a in ("admission", "usage_at_start"):
        if hasattr(srv.host, a):
            delattr(srv.host, a)
    srv.cfg.max_queue = 16
    srv.cfg.strict_sampling = False


# ------------------------------------------------------------------------------------------------ M4
def q4m_cfg(**kw):
    return ServerConfig(model=MODEL, strict_sampling=True, **kw)


@pytest.mark.parametrize("body", [
    {"presence_penalty": 1e300}, {"frequency_penalty": -1e300}, {"presence_penalty": 2.5}, {"frequency_penalty": -2.01},
    {"temperature": 1e-40}, {"temperature": 5e-324}, {"temperature": 1e-39}, {"temperature": 1e300}, {"temperature": 10 ** 400},
    {"top_p": 1e-40}, {"top_p": 0}, {"top_p": 1.5}, {"top_k": 1.5}, {"min_p": 1.1}, {"min_p": -0.1},
    {"repetition_penalty": 1e-5}, {"repetition_penalty": 1e30}, {"repetition_penalty": 0},
    {"presence_penalty": float("nan")}, {"temperature": float("inf")}, {"top_k": 2 ** 31}])
def test_strict_sampling_rejects(body):
    with pytest.raises(BadRequest):
        resolve_sampling(q4m_cfg(), body)


def test_strict_sampling_accepts_and_clamps():
    sp, pen = resolve_sampling(q4m_cfg(), {"temperature": 0.7, "top_k": 20.0, "top_p": 0.9, "min_p": 0.05, "presence_penalty": 2,
                                          "frequency_penalty": -2, "repetition_penalty": 1.1, "seed": 5})
    assert sp["top_k"] == 20 and sp["presence_penalty"] == 2.0 and sp["frequency_penalty"] == -2.0 and pen
    sp, _ = resolve_sampling(q4m_cfg(), {"temperature": 1e-9, "top_k": 5, "seed": 3})  # normal but tiny: greedy to every digit
    assert sp["temperature"] == 0.0 and sp["top_k"] == 0 and sp["seed"] == 3
    sp, _ = resolve_sampling(q4m_cfg(), {"temperature": 1e-4})
    assert sp["temperature"] == 1e-4
    # the float32 range check holds for every value that reaches the engine
    sp, _ = resolve_sampling(q4m_cfg(), {"temperature": 3.0e38})
    assert sp["temperature"] == 3.0e38


def test_non_q4m_sampling_is_untouched():
    """The strict checks are behind cfg.strict_sampling (False in a bare ServerConfig, set by adapt_config)."""
    cfg = ServerConfig(model=MODEL)
    assert cfg.strict_sampling is False
    sp, _ = resolve_sampling(cfg, {"presence_penalty": 1e300, "temperature": 1e-40, "top_k": 1.5})
    assert sp["presence_penalty"] == 1e300 and sp["temperature"] == 1e-40 and sp["top_k"] == 1


@pytest.mark.parametrize("field,val", [("presence_penalty", 1e300), ("frequency_penalty", 3), ("temperature", 1e-40), ("top_k", 2.5),
                                       ("top_p", 1e-40)])
def test_http_400_for_bad_sampling(hooked, field, val):
    hooked.cfg.strict_sampling = True
    n0 = len(hooked.engine.sessions)
    for path, body in ((CHAT, {"messages": HI}), (CMPL, {"prompt": "Hi"}),
                       (MSGS, dict(ANT, **({field: val} if field in ("temperature", "top_k", "top_p") else {})))):
        if path == MSGS and field not in ("temperature", "top_k", "top_p"):
            continue  # the Anthropic API has no penalties
        st, d = hooked.post(path, dict(body, **{field: val}) if path != MSGS else body)
        assert st == 400, (path, field, val, st, d)
    assert len(hooked.engine.sessions) == n0


def test_logprobs_counts_are_400_not_500(srv):
    """The review lists logprobs counts: they were already bounded (0..20, integers) before the engine; pinned here."""
    for path, body in ((CHAT, {"messages": HI, "logprobs": True, "top_logprobs": 21}), (CHAT, {"messages": HI, "logprobs": True, "top_logprobs": -1}),
                       (CHAT, {"messages": HI, "logprobs": True, "top_logprobs": 2.5}), (CHAT, {"messages": HI, "top_logprobs": 3}),
                       (CMPL, {"prompt": "Hi", "logprobs": 21}), (CMPL, {"prompt": "Hi", "logprobs": -1}), (CMPL, {"prompt": "Hi", "logprobs": True})):
        st, d = srv.post(path, body)
        assert st == 400, (path, body, st, d)


# ------------------------------------------------------------------------------------------------ M2
class _Host:
    def __init__(self, depth=0, max_queue=4):
        self._d = depth
        self.cfg = types.SimpleNamespace(max_queue=max_queue)

    def depth(self):
        return self._d


def test_admission_limits_concurrent_tokenisations():
    host = _Host(max_queue=64)
    adm = Admission(host, concurrency=2)
    live, peak, lock = [0], [0], threading.Lock()

    def work(i):
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        time.sleep(0.05)
        with lock:
            live[0] -= 1
        return i

    async def go():
        return await asyncio.gather(*[adm.run(work, i) for i in range(10)])

    assert asyncio.run(go()) == list(range(10))
    assert peak[0] == 2 and adm.inflight == 0


def test_admission_checks_max_queue_before_the_work():
    host = _Host(depth=3, max_queue=4)
    adm = Admission(host, concurrency=1)
    calls = []

    async def go():
        gate = threading.Event()

        def slow():
            calls.append("slow")
            gate.wait(5)

        t = asyncio.ensure_future(adm.run(slow))  # inflight 1 + depth 3 = max_queue
        await asyncio.sleep(0.1)
        with pytest.raises(ServerBusy):
            await adm.run(lambda: calls.append("second"))
        with pytest.raises(ServerBusy):
            adm.check()
        gate.set()
        await t

    asyncio.run(go())
    assert calls == ["slow"] and adm.refused == 2 and adm.inflight == 0


def test_run_cpu_without_admission_is_plain_to_thread():
    assert asyncio.run(run_cpu(types.SimpleNamespace(), lambda a, b=1: a + b, 2, b=3)) == 5


def test_current_model_host_has_no_hooks():
    assert not hasattr(FakeHost, "admission") and not hasattr(engine_q4m.EngineHost, "usage_at_start")


@pytest.mark.parametrize("path,body,status,typ", [(CHAT, {"messages": HI}, 503, "overloaded_error"), (CMPL, {"prompt": "Hi"}, 503, "overloaded_error"),
                                                 (MSGS, ANT, 529, "overloaded_error")])  # review 3 (review-2 L7): count_tokens is no longer refused (test_q4m_review3.py)
def test_full_queue_refuses_before_tokenising(hooked, monkeypatch, path, body, status, typ):
    hooked.cfg.max_queue = 1
    hooked.engine.hold = threading.Event()  # the first request stays queued
    first = threading.Thread(target=lambda: hooked.post(CHAT, {"messages": HI}), daemon=True)
    first.start()
    for _ in range(100):
        if hooked.host.depth() >= 1:
            break
        time.sleep(0.02)
    assert hooked.host.depth() == 1
    called = []
    real = hooked.tok.encode
    monkeypatch.setattr(hooked.tok, "encode", lambda t: called.append(t) or real(t))
    n0 = len(hooked.engine.sessions)
    st, d = hooked.post(path, body)
    hooked.engine.hold.set()
    first.join(10)
    assert st == status, (st, d)
    err = d["error"]
    assert err["type"] == typ
    assert called == [] and len(hooked.engine.sessions) == n0  # nothing was tokenised, nothing reached the engine


def test_tokenisation_concurrency_over_http(hooked, monkeypatch):
    hooked.host.admission = Admission(hooked.host, concurrency=1)
    live, peak, lock = [0], [0], threading.Lock()
    real = hooked.tok.encode

    def slow(text):
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        time.sleep(0.15)
        with lock:
            live[0] -= 1
        return real(text)

    monkeypatch.setattr(hooked.tok, "encode", slow)
    res = []
    ths = [threading.Thread(target=lambda: res.append(hooked.post(CMPL, {"prompt": "hello", "max_tokens": 2})[0])) for _ in range(4)]
    for t in ths:
        t.start()
    for t in ths:
        t.join(20)
    assert res == [200] * 4 and peak[0] == 1


# ------------------------------------------------------------------------------------------------ M3
def _cached_engine(srv, frac=2):
    orig = srv.engine.start

    def start(tokens, max_new, stop=(), **kw):
        s = orig(tokens, max_new, stop, **kw)
        s._stats["cached_tokens"] = len(tokens) // frac
        return s

    srv.engine.start = start


def _uncache(srv):
    srv.engine.__dict__.pop("start", None)


def test_anthropic_stream_usage_is_consistent_for_a_cached_turn(hooked):
    _cached_engine(hooked)
    try:
        st, cnt = hooked.post("/v1/messages/count_tokens", {"model": "x", "messages": HI})
        P = cnt["input_tokens"]
        st, ev = hooked.sse(MSGS, dict(ANT, stream=True))
    finally:
        _uncache(hooked)
    assert st == 200
    start = next(d for n, d in ev if n == "message_start")["message"]["usage"]
    delta = next(d for n, d in ev if n == "message_delta")["usage"]
    cached = P // 2
    assert cached > 0
    assert start["cache_read_input_tokens"] == cached and start["input_tokens"] == P - cached
    assert start["input_tokens"] + start["cache_read_input_tokens"] == P
    assert delta["input_tokens"] == start["input_tokens"] and delta["cache_read_input_tokens"] == cached
    assert delta["cache_creation_input_tokens"] == start["cache_creation_input_tokens"] == 0
    names = [n for n, _ in ev]
    assert names[0] == "message_start" and names[-1] == "message_stop"
    # the non-stream response agrees
    _cached_engine(hooked)
    try:
        st, d = hooked.post(MSGS, ANT)
    finally:
        _uncache(hooked)
    assert d["usage"]["input_tokens"] + d["usage"]["cache_read_input_tokens"] == P


def test_anthropic_stream_waits_for_the_prefill_before_message_start(hooked):
    hooked.engine.prefill_s = 0.4
    _cached_engine(hooked)
    try:
        c = hooked.conn()
        c.request("POST", MSGS, json.dumps(dict(ANT, stream=True)), {"content-type": "application/json"})
        r = c.getresponse()
        t0 = time.perf_counter()
        first = r.readline()
        dt = time.perf_counter() - t0
        raw = first + r.read()
        c.close()
    finally:
        _uncache(hooked)
        hooked.engine.prefill_s = 0.0
    assert first.startswith(b"event: message_start") and dt >= 0.3, (first, dt)
    assert b"event: message_stop" in raw


def test_anthropic_stream_default_is_unchanged(srv):
    """Without the hook message_start still goes out at once with the whole prompt as input_tokens."""
    _cached_engine(srv)
    try:
        P = srv.post("/v1/messages/count_tokens", {"model": "x", "messages": HI})[1]["input_tokens"]
        st, ev = srv.sse(MSGS, dict(ANT, stream=True))
    finally:
        _uncache(srv)
    start = next(d for n, d in ev if n == "message_start")["message"]["usage"]
    delta = next(d for n, d in ev if n == "message_delta")["usage"]
    assert start["input_tokens"] == P and start["cache_read_input_tokens"] == 0
    assert delta["input_tokens"] == P - P // 2 and "cache_creation_input_tokens" not in delta


def test_anthropic_stream_error_before_the_first_token(hooked):
    hooked.engine.finish_error = (0, "boom")
    st, ev = hooked.sse(MSGS, dict(ANT, stream=True))
    assert [n for n, _ in ev][0] == "message_start" and ev[-1][0] == "error" and "boom" in ev[-1][1]["error"]["message"]


# ------------------------------------------------------------------------------------------------ M1 / M5 / L8: the host
def mkdir(tmp_path, mtype="qwen4_moe", name="m", gen=None):
    d = tmp_path / name
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"model_type": mtype}))
    (d / "generation_config.json").write_text(json.dumps(gen if gen is not None else {"eos_token_id": [248046, 248044], "temperature": 1.0, "top_k": 20}))
    return str(d)


class EngineUnavailable(RuntimeError):  # same class name as _dgxi_q4m.EngineUnavailable
    pass


class _Stub(ng._StubEngine):
    def __init__(self, opts, nginfo):
        super().__init__(opts, nginfo)
        self.fatal_msg = ""
        self.start_error = None
        self.ks = []

    def fatal(self):
        return self.fatal_msg

    def start(self, tokens, max_new, stop=(), **kw):
        if self.start_error is not None:
            raise self.start_error
        self.ks.append((kw.get("spec_k"), "temperature" in kw))
        return ng._Sess()

    def auto_cache_budget(self):
        return 1.0


def _host(monkeypatch, tmp_path, extra=()):
    holder = {}
    mod = types.ModuleType("_dgxi_q4m")
    mod.RECOMMENDED_OPTS = {}

    class SE:
        @staticmethod
        def load(model, opts):
            holder["eng"] = _Stub(dict(opts), {"mode": 0})
            return holder["eng"]

    mod.ServeEngine = SE
    monkeypatch.setitem(sys.modules, "_dgxi_q4m", mod)
    cfg = parse_args(["--model", mkdir(tmp_path), "--max-seq", "4096", *extra])
    h = Q4mEngineHost(cfg, None)
    ng._wait_ready(h)
    return h, holder["eng"]


def test_warmup_captures_every_k(monkeypatch, tmp_path):
    h, eng = _host(monkeypatch, tmp_path)
    try:
        for sampled in (False, True):
            assert {k for k, s in eng.ks if s == sampled} >= set(range(1, 8)) | {-1}, eng.ks
    finally:
        h.shutdown()


def test_fatal_latch_turns_health_unhealthy_and_exits(monkeypatch, tmp_path):
    exits = []
    monkeypatch.setenv("DGXI_FATAL_EXIT_S", "0.2")
    monkeypatch.setattr(Q4mEngineHost, "_exit_now", staticmethod(lambda: exits.append(time.time())))
    h, eng = _host(monkeypatch, tmp_path)
    try:
        assert h.ready and h.error is None
        eng.fatal_msg = "sticky CUDA error: an illegal memory access was encountered"
        for _ in range(100):  # the watcher thread polls once a second
            if not h.ready:
                break
            time.sleep(0.05)
        assert not h.ready and "illegal memory access" in h.error
        with pytest.raises(NotReady, match="the engine failed"):
            h.start([1, 2, 3], 4, [], {})
        for _ in range(60):
            if exits:
                break
            time.sleep(0.05)
        assert len(exits) == 1  # once, after the grace period
    finally:
        h.shutdown()


def test_fatal_exit_can_be_disabled_and_ready_checks_on_demand(monkeypatch, tmp_path):
    exits = []
    monkeypatch.setenv("DGXI_FATAL_EXIT_S", "-1")
    monkeypatch.setattr(Q4mEngineHost, "_exit_now", staticmethod(lambda: exits.append(1)))
    h, eng = _host(monkeypatch, tmp_path)
    try:
        eng.fatal_msg = "x"
        assert h.ready is False  # no wait for the watcher: every readiness check asks the engine
        time.sleep(0.3)
        assert exits == []
    finally:
        h.shutdown()


def test_health_and_requests_after_a_fatal_error(monkeypatch, tmp_path, tok, template):
    monkeypatch.setenv("DGXI_FATAL_EXIT_S", "-1")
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
    import http.client
    for _ in range(200):
        if uv.started:
            break
        time.sleep(0.05)

    def call(method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.request(method, path, json.dumps(body) if body else None, {"content-type": "application/json"})
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, json.loads(data)

    try:
        assert call("GET", "/health") == (200, {"status": "ok"})
        eng.fatal_msg = "sticky CUDA error: unspecified launch failure"
        st, d = call("GET", "/health")
        assert st == 500 and d["status"] == "error" and "launch failure" in d["error"]
        st, d = call("POST", CHAT, {"messages": HI})
        assert st == 500  # Auth: the engine is not ready (error set)
        st, d = call("POST", MSGS, ANT)
        assert st == 500
    finally:
        uv.should_exit = True
        th.join(5)
        h.shutdown()


@pytest.mark.parametrize("path,body,status", [(CHAT, {"messages": HI}, 503), (CMPL, {"prompt": "Hi"}, 503), (MSGS, ANT, 529)])
def test_engine_unavailable_is_retryable_validation_is_400(monkeypatch, tmp_path, tok, template, path, body, status):
    """M5: the engine's EngineUnavailable (shutting down / fatal) is 503 / 529; any other RuntimeError from start stays a 400."""
    monkeypatch.setenv("DGXI_FATAL_EXIT_S", "-1")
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
    import http.client
    for _ in range(200):
        if uv.started:
            break
        time.sleep(0.05)

    def post():
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.request("POST", path, json.dumps(body), {"content-type": "application/json"})
        r = c.getresponse()
        data = json.loads(r.read())
        c.close()
        return r.status, data

    try:
        eng.start_error = EngineUnavailable("the engine is shutting down")
        st, d = post()
        assert st == status and "shutting down" in d["error"]["message"], (st, d)
        eng.start_error = RuntimeError("the prompt needs at least 2 tokens")
        st, d = post()
        assert st == 400, (st, d)
    finally:
        uv.should_exit = True
        th.join(5)
        h.shutdown()


# ------------------------------------------------------------------------------------------------ config: gap 7, M2 docs, M4 switch
def test_adapt_config_q4m(tmp_path, caplog):
    import logging
    q = mkdir(tmp_path, "qwen4_moe", "q")
    with caplog.at_level(logging.WARNING, logger="dgxi"):
        c = parse_args(["--model", q])
    assert c.strict_sampling is True and c.host == "0.0.0.0" and c.api_key == ""  # the owner's LAN choice is unchanged
    assert any("without an API key" in r.message and "DGXI_BIND" in r.message for r in caplog.records)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="dgxi"):
        assert parse_args(["--model", q, "--api-key", "k"]).api_key == "k"
        parse_args(["--model", q, "--host", "127.0.0.1"])
    assert not any("without an API key" in r.message for r in caplog.records)
    # gap 7: stop ids come only from generation_config.json: refuse to start without <|im_end|>
    bad = mkdir(tmp_path, "qwen4_moe", "bad", gen={"temperature": 1.0})
    with pytest.raises(SystemExit, match="248046"):
        parse_args(["--model", bad])
    parse_args(["--model", bad, "--fake"])


def test_fake_host_of_q4m_gets_the_hooks(tmp_path):
    q = mkdir(tmp_path, "qwen4_moe", "q")
    cfg = parse_args(["--model", q, "--fake"])

    class T:
        def encode(self, s):
            return [1, 2, 3]

    h = model_select.make_fake_host(cfg, None, T())
    assert isinstance(h.admission, Admission) and h.usage_at_start is True


# ------------------------------------------------------------------------------------------------ L6
def test_tokenizer_segment_cache_is_bounded_in_characters(q4_tok):
    tk = q4_tok
    tk.SEG_CACHE_CHARS = 20000
    tk._seg.clear()
    tk._seg_tokens = tk._seg_chars = 0
    for i in range(30):
        tk.encode_segments([("a" * 4000 + chr(0x4e00 + i), False)])
    assert tk._seg_chars <= 20000 and tk._seg_chars == sum(len(k[1]) for k in tk._seg)
    assert tk._seg_tokens == sum(len(v) for v in tk._seg.values())
    assert 0 < len(tk._seg) < 30


# ------------------------------------------------------------------------------------------------ M1: the C++ classification (module present only in a build tree)
def test_sticky_error_classification():
    mod = pytest.importorskip("_dgxi_q4m")
    sticky = {700, 719, 702, 710, 714, 715, 716, 718, 214, 999}  # illegal address, launch failure, timeout, assert, ..., unknown
    for e in sticky:
        assert mod.cuda_error_is_sticky(e), e
    for e in (0, 2, 1, 600, 400, 209):  # success, out of memory, invalid value, not ready, invalid handle, no kernel image
        assert not mod.cuda_error_is_sticky(e), e
