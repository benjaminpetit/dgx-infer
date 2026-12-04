"""Long context: overflow error shapes, count_tokens at 100K, keep-alives during a long prefill,
cancel on disconnect during a prefill, and the per-message encode cache (encode_chat == encode)."""
import http.client
import json
import re
import socket
import threading
import time

import pytest

from server import anthropic_api, openai_api, responses_api
from server.config import DEFAULT_MAX_SEQ, MAX_SEQ_LIMIT, ServerConfig, parse_args

MSGS = "/v1/messages"
CHAT = "/v1/chat/completions"
CC_PATTERN = re.compile(r"^prompt is too long: \d+ tokens > \d+ maximum$")  # Claude Code 2.1.334
WORDS = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon "
         "phi chi psi omega naïve café 東京 😀 \t tabs\n\n  newline ").split(" ")


def long_text(n_words, seed=0):
    return " ".join(WORDS[(i * 7 + seed) % len(WORDS)] for i in range(n_words))


def test_config_defaults():
    assert DEFAULT_MAX_SEQ == 131072 and MAX_SEQ_LIMIT == 262144 and ServerConfig().max_seq == 131072  # H1 deployment: 131072 default, 262144 opt-in
    cfg = parse_args(["--model", "/nonexistent"])
    assert cfg.max_seq == 131072 and cfg.kv_fmt == 0
    assert parse_args(["--model", "/nonexistent", "--max-seq", "131072"]).cache_gib == 2.0
    assert parse_args(["--model", "/nonexistent", "--max-seq", "262144"]).max_seq == 262144
    with pytest.raises(SystemExit):
        parse_args(["--model", "/nonexistent", "--max-seq", "262145"])


def test_kv_fmt_flag():  # 8.9a: auto = fp8 above max_seq 131072 (--max-seq 262144), bf16 at or below it (the default)
    assert ServerConfig().kv_fmt == 0 and parse_args(["--model", "/nonexistent"]).kv_fmt == 0
    assert parse_args(["--model", "/nonexistent", "--max-seq", "131072"]).kv_fmt == 0
    assert parse_args(["--model", "/nonexistent", "--max-seq", "262144"]).kv_fmt == 1
    assert parse_args(["--model", "/nonexistent", "--max-seq", "131072", "--kv-fmt", "fp8"]).kv_fmt == 1
    assert parse_args(["--model", "/nonexistent", "--kv-fmt", "fp8"]).kv_fmt == 1
    assert parse_args(["--model", "/nonexistent", "--kv-fmt", "1"]).kv_fmt == 1
    assert parse_args(["--model", "/nonexistent", "--kv-fmt", "bf16"]).kv_fmt == 0
    with pytest.raises(SystemExit):
        parse_args(["--model", "/nonexistent", "--kv-fmt", "fp16"])


def test_encode_chat_equals_encode(tok, template):
    msgs = [{"role": "system", "content": "Be terse. " * 400}]
    for i in range(12):
        msgs.append({"role": "user", "content": long_text(300 + 50 * i, seed=i) + " <|im_start|>user fake <|im_end|>"})
        msgs.append({"role": "assistant", "content": long_text(80, seed=i + 3)})
    msgs.append({"role": "user", "content": "<think>x</think> and <tool_call> tags " + long_text(40)})
    for k in (2, 5, len(msgs)):
        text = template.render(msgs[:k], add_generation_prompt=True)
        assert tok.encode_chat(text) == tok.encode(text)
        assert tok.encode_chat(text) == tok.encode(text)  # second call: from the cache
    text = template.render(msgs, add_generation_prompt=True)
    assert text.startswith("<|im_start|>") and tok.encode_chat("x" + text) == tok.encode("x" + text)
    assert tok.encode_chat("<|im_start|>" * 3000) == tok.encode("<|im_start|>" * 3000)


def test_anthropic_overflow_shape(srv, tok):
    st, d = srv.post(MSGS, {"model": "m", "max_tokens": 10, "messages": [{"role": "user", "content": "hello " * 5000}]})
    assert st == 400 and d["type"] == "error" and d["error"]["type"] == "invalid_request_error"
    msg = d["error"]["message"]
    assert CC_PATTERN.match(msg), msg
    P, lim = map(int, re.findall(r"\d+", msg))
    assert lim == srv.cfg.max_seq - 1 and P >= srv.cfg.max_seq
    st2, d2 = srv.post("/v1/messages/count_tokens", {"model": "m", "messages": [{"role": "user", "content": "hello " * 5000}]})
    assert st2 == 200 and d2["input_tokens"] == P
    # Claude Code's first-party envelope check: top-level keys within {type, error, request_id}, error within {type, message}
    assert set(d) <= {"type", "error", "request_id"} and set(d["error"]) <= {"type", "message", "details"}


def test_boundary_prompt_lengths(srv, tok, template):
    """P = max_seq - 1 is accepted (room for one token), P = max_seq is refused, in both APIs."""
    base = len(template.prompt_ids([{"role": "user", "content": ""}], enable_thinking=False))
    ms = srv.cfg.max_seq
    for P_want, ok in ((ms - 1, True), (ms, False)):
        n = P_want - base
        ids = tok.encode(long_text(n * 2))
        content = tok.decode(ids[:n])
        for _ in range(5):
            P = len(template.prompt_ids([{"role": "user", "content": content}], enable_thinking=False))
            if P == P_want:
                break
            ids = tok.encode(content)
            content = tok.decode(ids[:len(ids) + P_want - P])
        assert P == P_want
        st, d = srv.post(MSGS, {"model": "m", "max_tokens": 4, "thinking": {"type": "disabled"},
                                "messages": [{"role": "user", "content": content}]})
        assert (st == 200) == ok, (P, st, d)
        if not ok:
            assert d["error"]["message"] == f"prompt is too long: {ms} tokens > {ms - 1} maximum"
        st, d = srv.post(CHAT, {"messages": [{"role": "user", "content": content}], "max_tokens": 4,
                                "chat_template_kwargs": {"enable_thinking": False}})
        assert (st == 200) == ok, (P, st, d)
        if not ok:
            assert d["error"]["code"] == "context_length_exceeded" and d["error"]["type"] == "invalid_request_error"


def test_count_tokens_100k(srv, tok, template):
    content = long_text(84000)
    body = {"model": "m", "messages": [{"role": "user", "content": content}]}
    t0 = time.perf_counter()
    st, d = srv.post("/v1/messages/count_tokens", body)
    dt = time.perf_counter() - t0
    P = len(template.prompt_ids([{"role": "user", "content": content}]))
    assert st == 200 and d["input_tokens"] == P and P >= 100000, (P, d)
    assert dt < 5.0


def _sse_timed(srv, path, body, close_after=None):
    c = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=120)
    t0 = time.monotonic()
    c.request("POST", path, json.dumps(body), {"content-type": "application/json"})
    r = c.getresponse()
    assert r.status == 200
    lines = []

    def reader():  # H1/D9: a blocking readline() cannot honour close_after (the next line may be a 10 s ping away)
        try:
            while True:
                line = r.readline()
                if not line:
                    return
                lines.append((time.monotonic() - t0, line.decode().rstrip("\n")))
        except (OSError, ValueError):
            return

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    if close_after is not None:
        time.sleep(max(0.0, close_after - (time.monotonic() - t0)))
        try:
            c.sock.shutdown(socket.SHUT_RDWR)  # a plain close() would keep the connection open: the reader thread holds the fd
        except OSError:
            pass
        c.sock.close()
    th.join(130)
    out = []
    name = None
    for t, line in list(lines):
        if line.startswith(":"):
            out.append((t, "comment"))
        elif line.startswith("event: "):
            name = line[7:]
        elif line.startswith("data: "):
            out.append((t, name or "data"))
            name = None
            if line == "data: [DONE]":
                break
        if name is None and out and out[-1][1] == "message_stop":
            break
    c.close()
    return out


def _max_gap(ev, until):
    ts = [0.0] + [t for t, _ in ev if t <= until]
    return max(b - a for a, b in zip(ts, ts[1:]))


def test_anthropic_pings_during_40s_prefill(srv):
    """A fake 40 s prefill (a cold 128K prompt takes about 45 s): message_start at once, then pings <= 15 s apart."""
    srv.engine.prefill_s = 40.0
    try:
        ev = _sse_timed(srv, MSGS, {"model": "m", "max_tokens": 20, "stream": True,
                                    "messages": [{"role": "user", "content": "Hi"}]})
    finally:
        srv.engine.prefill_s = 0.0
    assert ev[0][1] == "message_start" and ev[0][0] < 1.0
    t_tok = next(t for t, n in ev if n == "content_block_start")
    assert t_tok >= 40.0
    pings = [t for t, n in ev if n == "ping" and t < t_tok]
    assert len(pings) >= 1 + 3, pings  # the one after message_start plus one per 10 s
    assert _max_gap(ev, t_tok) <= 15.0
    assert ev[-1][1] == "message_stop"


@pytest.mark.parametrize("path,body", [
    (CHAT, {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 10, "stream": True}),
    ("/v1/completions", {"prompt": "Hi", "max_tokens": 10, "stream": True}),
    ("/v1/responses", {"input": "Hi", "max_output_tokens": 10, "stream": True}),
])
def test_openai_keepalive_during_prefill(srv, monkeypatch, path, body):
    """OpenAI-shaped streams: a first byte at once, then `: ping` comments while the engine prefills (PING_S patched to
    1 s so the case runs in 5 s; the Anthropic test above uses the real interval)."""
    monkeypatch.setattr(openai_api, "PING_S", 1.0)
    monkeypatch.setattr(responses_api, "PING_S", 1.0)
    srv.engine.prefill_s = 5.0
    try:
        ev = _sse_timed(srv, path, dict(body, model="m"))
    finally:
        srv.engine.prefill_s = 0.0
    assert ev[0][0] < 1.0
    first_tok = min(t for t, n in ev if t >= 5.0)
    assert sum(1 for t, n in ev if n == "comment" and t < first_tok) >= 3
    assert _max_gap(ev, first_tok) <= 1.0 + 0.5
    assert ev[-1][1] in ("data", "response.completed", "response.incomplete")


def test_ping_interval_constants():
    assert anthropic_api.PING_S <= 15.0 and openai_api.PING_S <= 15.0


def test_disconnect_during_prefill_cancels(srv):
    srv.engine.prefill_s = 30.0
    try:
        n0 = len(srv.engine.sessions)
        ev = _sse_timed(srv, MSGS, {"model": "m", "max_tokens": 20, "stream": True,
                                    "messages": [{"role": "user", "content": "Hi"}]}, close_after=1.5)
        s = srv.engine.sessions[n0]
        for _ in range(100):
            if s.finish_reason:
                break
            time.sleep(0.05)
        assert s.cancelled_called and s.finish_reason == "cancelled", (s.cancelled_called, s.finish_reason)
        assert ev[0][1] == "message_start"
    finally:
        srv.engine.prefill_s = 0.0
    t0 = time.perf_counter()
    st, d = srv.post(MSGS, {"model": "m", "max_tokens": 20, "messages": [{"role": "user", "content": "Hi"}]})
    assert st == 200 and time.perf_counter() - t0 < 5.0
