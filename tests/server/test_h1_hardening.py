"""H1 hardening: CPU FakeEngine tests.
Run: tools/server/run_cpu.sh -m pytest -q tests/server/test_h1_hardening.py"""
import asyncio
import http.client
import json
import os
import sys
import threading
import time
import types

import pytest

from server import app as app_mod
from server import openai_api
from server.config import ServerConfig, parse_args
from server.convert import BadRequest, resolve_sampling, template_kwargs
from server.engine import FakeEngine, FakeHost
from server.engine_q4m import Q4mEngineHost
from server.gen import Gen
from server.textstream import OutputPipeline
from server.model_select import make_tok
from server.toolparse import _convert, parameter_value, schema_types

CHAT = "/v1/chat/completions"
CMPL = "/v1/completions"
RESP = "/v1/responses"
MSGS = "/v1/messages"
MSG = [{"role": "user", "content": "Hi"}]
MODEL = os.environ.get("DGXI_MODEL", "/model")


# ------------------------------------------------------------------------------------------------ B1
@pytest.mark.parametrize("prompt", [[-1], [999999999], [2 ** 40], [1, 2, -5], [10 ** 30]])
def test_completions_rejects_out_of_range_token_ids(srv, prompt):
    n0 = len(srv.engine.sessions)
    st, d = srv.post(CMPL, {"prompt": prompt, "max_tokens": 2})
    assert st == 400 and d["error"]["param"] == "prompt", d
    assert len(srv.engine.sessions) == n0  # nothing reached the engine


def test_completions_accepts_valid_token_ids(srv):
    last = srv.tok.tk.get_vocab_size() - 1
    for prompt in ([0], [1, 2, 3], [last], [[5, 6]]):
        st, d = srv.post(CMPL, {"prompt": prompt, "max_tokens": 2})
        assert st == 200, (prompt, d)


# ------------------------------------------------------------------------------------------------ C7
def test_dgxi_cache_requires_key(srv):
    assert srv.get("/dgxi/cache")[0] == 200
    srv.cfg.api_key = "kk"
    c = srv.conn()
    c.request("GET", "/dgxi/cache")
    assert c.getresponse().status == 401
    c = srv.conn()
    c.request("GET", "/dgxi/cache", headers={"x-api-key": "kk"})
    assert c.getresponse().status == 200


def test_auth_is_checked_before_readiness_and_health_is_generic(srv):
    srv.cfg.api_key = "kk"
    srv.host.ready, srv.host.error = False, "RuntimeError: secret path /home/x/model"
    try:
        for path, body in ((CHAT, {"messages": MSG}), (MSGS, {"max_tokens": 4, "messages": MSG})):
            st, d = srv.post(path, body)
            assert st == 401 and "secret" not in json.dumps(d), (path, d)
            st, d = srv.post(path, body, {"x-api-key": "kk"})  # with the key: generic, no raw exception text
            assert st == 500 and "secret" not in json.dumps(d), (path, d)
        st, d = srv.get("/health")  # open (compose healthcheck has no key), but no details
        assert st == 500 and d == {"status": "error"}
        c = srv.conn()
        c.request("GET", "/health", headers={"authorization": "Bearer kk"})
        r = c.getresponse()
        assert r.status == 500 and "secret" in json.loads(r.read())["error"]
        srv.host.error = None  # loading
        st, d = srv.get("/health")
        assert st == 503 and d == {"status": "loading"}
        assert srv.post(CHAT, {"messages": MSG}, {"x-api-key": "kk"})[0] == 503
    finally:
        srv.host.ready, srv.host.error = True, None
    assert srv.get("/health") == (200, {"status": "ok"})


# ------------------------------------------------------------------------------------------------ C8
def test_body_size_cap_413(srv):
    srv.cfg.max_body_bytes = 3000
    big = {"messages": [{"role": "user", "content": "x" * 5000}]}
    st, d = srv.post(CHAT, big)
    assert st == 413 and d["error"]["code"] == "request_too_large", d
    st, d = srv.post(MSGS, {"max_tokens": 4, "messages": [{"role": "user", "content": "x" * 5000}]})
    assert st == 413 and d["error"]["type"] == "request_too_large", d
    assert srv.post(RESP, {"input": "x" * 5000})[0] == 413
    assert srv.post(CMPL, {"prompt": "x" * 5000})[0] == 413
    assert srv.post(CHAT, {"messages": MSG})[0] == 200  # under the cap


def test_body_size_cap_chunked(srv):
    srv.cfg.max_body_bytes = 3000
    c = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=30)
    payload = json.dumps({"messages": [{"role": "user", "content": "x" * 5000}]}).encode()
    parts = [payload[i:i + 700] for i in range(0, len(payload), 700)]
    c.request("POST", CHAT, iter(parts), {"content-type": "application/json", "transfer-encoding": "chunked"},
              encode_chunked=True)
    assert c.getresponse().status == 413


def test_prompt_building_runs_off_the_event_loop(srv, monkeypatch):
    real = openai_api.build_prompt

    def slow(*a, **kw):
        time.sleep(1.0)
        return real(*a, **kw)

    monkeypatch.setattr(openai_api, "build_prompt", slow)
    res = {}
    th = threading.Thread(target=lambda: res.update(r=srv.post(CHAT, {"messages": MSG})))
    th.start()
    time.sleep(0.2)
    t0 = time.perf_counter()
    assert srv.get("/health")[0] == 200
    dt = time.perf_counter() - t0
    th.join(10)
    assert dt < 0.5, dt  # the loop kept serving while the prompt was being built
    assert res["r"][0] == 200


def test_completion_tokenization_runs_off_the_event_loop(srv, monkeypatch):
    real = srv.tok.encode

    def slow(text):
        time.sleep(1.0)
        return real(text)

    monkeypatch.setattr(srv.tok, "encode", slow)
    res = {}
    th = threading.Thread(target=lambda: res.update(r=srv.post(CMPL, {"prompt": "hello", "max_tokens": 2})))
    th.start()
    time.sleep(0.2)
    t0 = time.perf_counter()
    assert srv.get("/health")[0] == 200
    assert time.perf_counter() - t0 < 0.5
    th.join(10)
    assert res["r"][0] == 200


def test_tok_caches_built_in_init_and_thread_safe(tok):
    t = make_tok(MODEL)
    for a in ("_seg", "_seg_lock", "_split_ok", "_u2b", "_added"):
        assert hasattr(t, a), a  # no lazy first-call initialisation left to race
    text = "".join(f"<|im_start|>user\nmessage number {i} " + "word " * 300 + "<|im_end|>\n" for i in range(12))
    want = t.encode(text)
    errs, outs = [], []

    def work():
        try:
            outs.append(t.encode_chat(text))
            outs.append([t.token_bytes(i)[0] for i in range(20)])
        except Exception as ex:  # noqa: BLE001
            errs.append(ex)

    ths = [threading.Thread(target=work) for _ in range(8)]
    [x.start() for x in ths]
    [x.join() for x in ths]
    assert not errs and all(o == want for o in outs[0::2]) and all(o == outs[1] for o in outs[1::2])


# ------------------------------------------------------------------------------------------------ C9
def _raw_stream_then_close(srv, path, body, wait=0.3):
    c = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=30)
    c.request("POST", path, json.dumps(body), {"content-type": "application/json"})
    r = c.getresponse()
    assert r.status == 200
    time.sleep(wait)
    c.sock.close()


@pytest.mark.parametrize("path,body", [(CHAT, {"messages": MSG, "stream": True}),
                                       (CMPL, {"prompt": "Hi", "stream": True}),
                                       (RESP, {"input": "Hi", "stream": True}),
                                       (MSGS, {"max_tokens": 50, "messages": MSG, "stream": True})])
def test_stream_disconnect_cancels_the_session(srv, path, body):
    srv.engine.prefill_s = 20.0
    try:
        n0 = len(srv.engine.sessions)
        _raw_stream_then_close(srv, path, body)
        s = srv.engine.sessions[n0]
        for _ in range(100):
            if s.finish_reason:
                break
            time.sleep(0.05)
        assert s.cancelled_called and s.finish_reason == "cancelled"
    finally:
        srv.engine.prefill_s = 0.0


@pytest.mark.parametrize("path,body", [(CHAT, {"messages": MSG, "stream": True, "stream_options": "yes"}),
                                       (CMPL, {"prompt": "Hi", "stream": True, "stream_options": [1]})])
def test_bad_stream_options_is_400_without_starting_a_session(srv, path, body):
    n0 = len(srv.engine.sessions)
    st, d = srv.post(path, body)
    assert st == 400 and d["error"]["param"] == "stream_options"
    assert len(srv.engine.sessions) == n0


def test_collect_outer_cancel_cancels_the_session(srv, tok):
    srv.engine.prefill_s = 20.0
    try:
        g = Gen(srv.host, tok, [1, 2, 3], 8, [], [], {}, None)
        g.start()

        async def main():
            t = asyncio.ensure_future(g.collect(None))
            await asyncio.sleep(0.3)
            t.cancel()
            with pytest.raises(asyncio.CancelledError):
                await t

        asyncio.run(main())
        s = srv.engine.sessions[-1]
        for _ in range(100):
            if s.finish_reason:
                break
            time.sleep(0.05)
        assert s.cancelled_called and s.finish_reason == "cancelled"
    finally:
        srv.engine.prefill_s = 0.0


def test_collect_disconnect_returns_and_cancels(srv, tok):
    srv.engine.prefill_s = 20.0
    try:
        g = Gen(srv.host, tok, [1, 2, 3], 8, [], [], {}, None)
        g.start()
        calls = [0]

        async def gone():
            calls[0] += 1
            return calls[0] > 2

        out = asyncio.run(g.collect(gone))
        assert out == ("", "", [])
        s = srv.engine.sessions[-1]
        for _ in range(100):
            if s.finish_reason:
                break
            time.sleep(0.05)
        assert s.cancelled_called
    finally:
        srv.engine.prefill_s = 0.0


# ------------------------------------------------------------------------------------------------ C10
@pytest.mark.parametrize("field,val", [("temperature", float("nan")), ("temperature", float("inf")),
                                       ("top_p", float("nan")), ("min_p", float("nan")),
                                       ("repetition_penalty", float("inf")), ("presence_penalty", float("-inf")),
                                       ("top_k", float("nan")), ("top_k", float("inf")), ("top_k", 10 ** 20),
                                       ("temperature", 10 ** 400)])
def test_non_finite_and_huge_sampling_values_are_400(srv, field, val):
    for path, body in ((CHAT, {"messages": MSG}), (CMPL, {"prompt": "Hi"})):
        st, d = srv.post(path, dict(body, **{field: val}))
        assert st == 400, (path, field, val, st, d)


def test_resolve_sampling_unit():
    cfg = ServerConfig(model=MODEL)
    for bad in ({"temperature": float("nan")}, {"top_k": 2 ** 31}, {"seed": 1.5}):
        with pytest.raises(BadRequest):
            resolve_sampling(cfg, bad)
    sp, _ = resolve_sampling(cfg, {"top_k": 2 ** 31 - 1, "temperature": 0.5})
    assert sp["top_k"] == 2 ** 31 - 1


@pytest.mark.parametrize("ctk", [{"prefill": "x"}, {"messages": []}, {"tools": []}, {"suffix": "x"}, {"eos_token": "y"},
                                 {"documents": []}, {"add_generation_prompt": False},
                                 {"enable_thinking": "no"}, {"reasoning_effort": 3}, [1], "x"])
def test_chat_template_kwargs_reserved_and_typed_are_400(srv, ctk):
    for path, body in ((CHAT, {"messages": MSG}), (RESP, {"input": "Hi"})):
        st, d = srv.post(path, dict(body, chat_template_kwargs=ctk))
        assert st == 400, (path, ctk, st, d)


def test_chat_template_kwargs_unknown_keys_are_dropped(srv, caplog):
    import logging
    caplog.set_level(logging.WARNING, logger="dgxi")
    srv.post(CHAT, {"messages": MSG})
    base = srv.engine.sessions[-1].prompt
    st, d = srv.post(CHAT, {"messages": MSG, "chat_template_kwargs": {"my_flag": True, "other": "x"}})
    assert st == 200, d
    assert srv.engine.sessions[-1].prompt == base  # not passed to the template
    assert any("my_flag" in r.getMessage() for r in caplog.records)
    for path, body in ((CHAT, {"messages": MSG}), (RESP, {"input": "Hi"})):
        st, d = srv.post(path, dict(body, chat_template_kwargs={"enable_thinking": False, "unknown_thing": 1}))
        assert st == 200, d
    assert template_kwargs({"x": 1, "enable_thinking": True}) == {"enable_thinking": True}


def test_chat_template_kwargs_allowed_keys(srv):
    for path, body in ((CHAT, {"messages": MSG}), (RESP, {"input": "Hi"})):
        st, d = srv.post(path, dict(body, chat_template_kwargs={"enable_thinking": False}))
        assert st == 200, d
    assert template_kwargs(None) == {} and template_kwargs({"preserve_thinking": True, "reasoning_effort": "low"})


# ------------------------------------------------------------------------------------------------ C11
def test_literal_eval_results_must_be_json():
    for raw in ("{'a': {1, 2}}", "{(1, 2): 3}", "{'a': b'x'}", "{'a': 1j}", "[1e999]", "{'a': ...}"):
        assert _convert(raw, "object")[0] is False or _convert(raw, "array")[0] is False
    assert _convert("{'a': {1, 2}}", "object") == (False, None)
    assert _convert("[{1}, 2]", "array") == (False, None)
    assert _convert("[1e999]", "array") == (False, None)
    assert _convert("{'a': (1, 2), 'b': None, 'c': True}", "object") == (True, {"a": [1, 2], "b": None, "c": True})
    schema = {"type": "object"}
    assert parameter_value("{'a': {1, 2}}", schema) == "{'a': {1, 2}}"  # falls back to the raw string: serialisable
    json.dumps(parameter_value("{'a': {1, 2}}", schema), allow_nan=False)


def test_tool_call_with_python_set_argument_is_a_200(srv):
    tools = [{"type": "function", "function": {"name": "f", "parameters": {
        "type": "object", "properties": {"o": {"type": "object"}}}}}]
    srv.script("x\n</think>\n\n<tool_call>\n<function=f>\n<parameter=o>\n{'a': {1, 2}}\n</parameter>\n</function>\n</tool_call>")
    st, d = srv.post(CHAT, {"messages": MSG, "tools": tools})
    assert st == 200, d
    args = json.loads(d["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
    assert args == {"o": "{'a': {1, 2}}"}
    st, ev = srv.sse(CHAT, {"messages": MSG, "tools": tools, "stream": True})
    assert st == 200 and ev[-1][1] == "[DONE]"


# ------------------------------------------------------------------------------------------------ C12
def _fake_dgxi(monkeypatch, gate):
    log = []

    class Sess:
        finish_reason = "length"
        error = ""

        def poll(self, ms):
            time.sleep(0.01)
            return [], 2

        def cancel(self):
            log.append("cancel")

    class Eng:
        def set_cache_budget(self, g):
            pass

        def start(self, *a, **k):
            return Sess()

        def cache_clear(self):
            pass

        def depth(self):
            return 0

        def shutdown(self):
            log.append("shutdown")

    class ServeEngine:
        @staticmethod
        def load(model, opts):
            log.append(("load", opts["max_seq"]))
            gate.wait(10)
            log.append("loaded")
            return Eng()

    mod = types.SimpleNamespace(RECOMMENDED_OPTS={}, ServeEngine=ServeEngine, starts=log)
    monkeypatch.setitem(sys.modules, "_dgxi_q4m", mod)
    return log


def test_shutdown_during_load_frees_the_engine_and_never_goes_ready(monkeypatch):
    gate = threading.Event()
    log = _fake_dgxi(monkeypatch, gate)
    host = Q4mEngineHost(ServerConfig(model=MODEL, max_seq=4096, kv_fmt=0), None)
    for _ in range(100):
        if log:
            break
        time.sleep(0.02)
    host.shutdown()  # while Engine.load is still running
    assert not host.ready and host.eng is None
    gate.set()
    host._th.join(10)
    assert not host.ready and host.error is None
    assert log[-1] == "shutdown" and "loaded" in log  # the loader thread released the engine itself


def test_shutdown_during_warmup_joins_before_shutdown(monkeypatch):
    gate = threading.Event()
    gate.set()
    log = _fake_dgxi(monkeypatch, gate)
    # a session that never finishes: warm-up spins until shutdown() stops it
    mod = sys.modules["_dgxi_q4m"]

    class Sess:
        finish_reason = ""
        error = ""

        def poll(self, ms):
            time.sleep(0.02)
            return [], 1

        def cancel(self):
            log.append("cancel")

    orig_load = mod.ServeEngine.load

    def load(model, opts):
        e = orig_load(model, opts)
        e.start = lambda *a, **k: Sess()
        return e

    mod.ServeEngine.load = staticmethod(load)
    host = Q4mEngineHost(ServerConfig(model=MODEL, max_seq=4096, kv_fmt=0), None)
    for _ in range(200):
        if host.eng is not None:
            break
        time.sleep(0.02)
    time.sleep(0.1)
    host.shutdown()
    assert not host._th.is_alive() and not host.ready and host.error is None
    assert log.index("cancel") < log.index("shutdown")


def test_graceful_shutdown_timeout_is_set(monkeypatch):
    import server.__main__ as m
    got = {}
    monkeypatch.setattr(m.uvicorn, "run", lambda app, **kw: got.update(kw))
    monkeypatch.setattr(m, "build_app", lambda cfg: object())
    monkeypatch.setattr(m, "parse_args", lambda: ServerConfig(model=MODEL))
    m.main()
    assert 0 < got["timeout_graceful_shutdown"] <= 30


# ------------------------------------------------------------------------------------------------ C13
MALFORMED_CHAT = [
    {"messages": ["hi"]}, {"messages": [None]}, {"messages": [{"role": "user", "content": [1]}]},
    {"messages": [{"role": "user", "content": [{"type": "text", "text": 5}]}]},
    {"messages": MSG, "tools": ["x"]}, {"messages": MSG, "tools": [{"type": "function", "function": "f"}]},
    {"messages": MSG, "tools": [{"type": "function", "function": {"name": "f"}}], "tool_choice": {"function": "f"}},
    {"messages": MSG, "response_format": "json"}, {"messages": MSG, "response_format": 3},
    {"messages": MSG, "stream_options": "x", "stream": True}, {"messages": MSG, "stop_token_ids": 5},
    {"messages": MSG, "stop_token_ids": "ab"}, {"messages": MSG, "reasoning_effort": {"a": 1}},
    {"messages": [{"role": "assistant", "content": "x", "tool_calls": [5]}, {"role": "user", "content": "y"}]},
]


@pytest.mark.parametrize("body", MALFORMED_CHAT)
def test_malformed_openai_shapes_are_400(srv, body):
    st, d = srv.post(CHAT, body)
    assert st == 400 and d["error"]["type"] == "invalid_request_error", (body, st, d)


MALFORMED_ANT = [
    {"messages": ["hi"]}, {"messages": [None]}, {"messages": [{"role": "user", "content": [None]}]},
    {"messages": [{"role": "user", "content": ["x"]}]},
    {"messages": [{"role": "user", "content": [{"type": "text", "text": 1}]}]},
    {"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": [{"type": "thinking", "thinking": 4}]}]},
    {"messages": MSG, "system": [None]}, {"messages": MSG, "system": [{"type": "text", "text": 3}]},
    {"messages": MSG, "tools": ["x"]}, {"messages": MSG, "tools": [None]}, {"messages": MSG, "tool_choice": "auto"},
    {"messages": [{"role": "assistant", "content": "only an assistant message"}]},
    {"messages": MSG, "max_tokens": None},
]


@pytest.mark.parametrize("body", MALFORMED_ANT)
def test_malformed_anthropic_shapes_are_400(srv, body):
    body = dict({"max_tokens": 8}, **body)
    for path in (MSGS, MSGS + "/count_tokens"):
        if path.endswith("count_tokens") and body.get("max_tokens", 1) is None:
            continue
        st, d = srv.post(path, body)
        assert st == 400 and d["error"]["type"] == "invalid_request_error", (path, body, st, d)


MALFORMED_RESP = [
    {"input": "x", "text": "plain"}, {"input": "x", "text": {"format": "json"}}, {"input": "x", "reasoning": "high"},
    {"input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": 7}]}]},
    {"input": [{"type": "message", "role": "user", "content": [{"type": "refusal", "refusal": 7}]}]},
    {"input": [{"type": "message", "role": "user", "content": [5]}]}, {"input": "x", "reasoning": {"effort": 5}},
]


@pytest.mark.parametrize("body", MALFORMED_RESP)
def test_malformed_responses_shapes_are_400(srv, body):
    st, d = srv.post(RESP, body)
    assert st == 400, (body, st, d)


def test_schema_types_depth_and_shape_are_bounded():
    nest = {"type": "string"}
    for _ in range(5000):
        nest = {"anyOf": [nest]}
    assert schema_types(nest) is None or isinstance(schema_types(nest), set)  # no RecursionError
    assert schema_types({"anyOf": 5, "oneOf": "x", "allOf": {"a": 1}, "enum": 3, "type": "integer"}) == {"integer"}


# ------------------------------------------------------------------------------------------------ D6
def test_ping_while_reasoning_is_hidden(srv, monkeypatch):
    monkeypatch.setattr(openai_api, "PING_S", -1.0)  # every poll batch without visible output pings
    srv.script("thinking " * 60 + "\n</think>\n\nanswer")
    c = srv.conn()
    c.request("POST", CHAT, json.dumps({"messages": MSG, "stream": True, "include_reasoning": False}),
              {"content-type": "application/json"})
    raw = c.getresponse().read().decode()
    assert ": ping" in raw and "answer" in raw and "thinking" not in raw


def test_null_max_completion_tokens_does_not_shadow_max_tokens(srv):
    st, d = srv.post(CHAT, {"messages": MSG, "max_completion_tokens": None, "max_tokens": 3})
    assert st == 200 and d["usage"]["completion_tokens"] == 3
    st, d = srv.post(CHAT, {"messages": MSG, "max_completion_tokens": 2, "max_tokens": 5})
    assert d["usage"]["completion_tokens"] == 2


# ------------------------------------------------------------------------------------------------ D7
class CharTok:
    def encode(self, s):
        return [ord(c) for c in s]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


FN = {"f": {"name": "f", "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}}}


def _run_pipe(text, cut_every, start_reasoning=True, forced=None, eos=True, tools=FN):
    p = OutputPipeline(CharTok(), start_reasoning, [], [0], tools=tools, forced_prefix=forced)
    ids = CharTok().encode(text) + ([0] if eos else [])
    ev = []
    for i in range(0, len(ids), cut_every):
        ev += p.feed(ids[i:i + cut_every])
    ev += p.finish("stop" if eos else "length")
    return ev


@pytest.mark.parametrize("cut", [1, 2, 3, 5, 7, 1000])
def test_think_close_after_a_tool_call_in_reasoning_does_not_leak(cut):
    text = ("hmm <tool_call>\n<function=f>\n<parameter=a>\nx\n</parameter>\n</function>\n</tool_call>"
            "</think>\n\ndone")
    ev = _run_pipe(text, cut)
    content = "".join(v for k, v in ev if k == "content")
    assert "</think>" not in content and "</thi" not in content, ev
    assert [v.args for k, v in ev if k == "tool_call"] == [{"a": "x"}]


@pytest.mark.parametrize("prefix", ["<tool_call>\n<function=f>\n", "<tool_call>\n<function"])
def test_truncated_forced_call_does_not_emit_the_forced_prefix(prefix):
    ev = _run_pipe("=f>\n<parameter=a>\nabc" if prefix.endswith("function") else "<parameter=a>\nabc", 4,
                   start_reasoning=False, forced=prefix, eos=False)
    content = "".join(v for k, v in ev if k == "content")
    assert "<tool_call>" not in content and "<function" not in content.split("<parameter")[0], ev


def test_forced_call_recovered_at_eos_still_parses():
    ev = _run_pipe("<parameter=a>\nabc\n", 3, start_reasoning=False, forced="<tool_call>\n<function=f>\n", eos=True)
    assert [v.args for k, v in ev if k == "tool_call"] == [{"a": "abc"}]


def test_fake_engine_history_is_pruned_and_thread_safe():
    eng = FakeEngine([1, 2])
    eng.KEEP = 8
    errs = []

    def work():
        try:
            for _ in range(10):
                s = eng.start([1], 2)
                while s.poll(50)[1] != 2:
                    pass
        except Exception as ex:  # noqa: BLE001
            errs.append(ex)

    ths = [threading.Thread(target=work) for _ in range(6)]
    [x.start() for x in ths]
    [x.join(20) for x in ths]
    assert not errs and eng.depth() == 0
    assert len(eng.sessions) == 60 and sum(1 for x in eng.sessions if x.released) >= 60 - 8 - 6  # old payloads dropped


# ------------------------------------------------------------------------------------------------ D8 / config
def test_anthropic_empty_stream_has_one_empty_text_block_and_cache_usage(srv):
    srv.script("", eos=True)
    st, ev = srv.sse(MSGS, {"max_tokens": 8, "messages": MSG, "stream": True})
    kinds = [n for n, _ in ev]
    assert "content_block_start" in kinds and kinds.count("content_block_stop") == 1
    st2, d = srv.post(MSGS, {"max_tokens": 8, "messages": MSG})
    assert d["content"] == [{"type": "text", "text": ""}]
    md = [x for n, x in ev if n == "message_delta"][0]
    assert "cache_read_input_tokens" in md["usage"]


def test_anthropic_usage_excludes_cache_reads(srv):
    """Anthropic: input_tokens excludes cache reads; Claude Code sums input + cache_creation + cache_read == prompt."""
    body = {"max_tokens": 8, "messages": MSG}
    st, d = srv.post(MSGS, body)
    P = srv.engine.sessions[-1]._stats["prompt_tokens"]
    srv.engine.sessions[-1]._stats["cached_tokens"] = 0
    assert d["usage"]["input_tokens"] + d["usage"]["cache_read_input_tokens"] + d["usage"]["cache_creation_input_tokens"] == P
    orig = FakeSession_stats_patch(srv.engine, 5)
    try:
        st, d = srv.post(MSGS, body)
        u = d["usage"]
        assert u["cache_read_input_tokens"] == 5 and u["input_tokens"] + u["cache_read_input_tokens"] == P
        st, ev = srv.sse(MSGS, dict(body, stream=True))
        md = [x for n, x in ev if n == "message_delta"][0]["usage"]
        assert md["cache_read_input_tokens"] == 5 and md["input_tokens"] + md["cache_read_input_tokens"] == P
        st, d = srv.post(CHAT, {"messages": MSG, "max_tokens": 4})  # OpenAI: prompt_tokens stays P
        assert d["usage"]["prompt_tokens"] == P and d["usage"]["prompt_tokens_details"]["cached_tokens"] == 5
    finally:
        orig()


def FakeSession_stats_patch(eng, cached):
    """Make every FakeSession of `eng` report `cached` cached tokens until the returned restore() is called."""
    from server import engine as E
    real = E.FakeSession.stats

    def stats(self):
        d = real(self)
        d["cached_tokens"] = cached
        return d

    E.FakeSession.stats = stats
    return lambda: setattr(E.FakeSession, "stats", real)


def test_cli_validation_and_log_requests_gate(caplog):
    for argv in (["--spec-k", "9"], ["--spec-k", "0"], ["--max-queue", "0"], ["--cache-gib", "-1"], ["--port", "0"],
                 ["--port", "70000"], ["--max-body-mib", "0"], ["--cache-gib", "nan"]):
        with pytest.raises(SystemExit):
            parse_args(["--model", MODEL, *argv])
    cfg = parse_args(["--model", MODEL, "--spec-k", "3", "--max-body-mib", "2"])
    assert cfg.max_body_bytes == 2 << 20 and cfg.log_requests is False


def test_per_request_log_line_is_gated(srv, caplog):
    import logging
    caplog.set_level(logging.INFO, logger="dgxi")
    srv.cfg.log_requests = False
    srv.post(CHAT, {"messages": MSG})
    assert not [r for r in caplog.records if "finish=" in r.getMessage()]
    srv.cfg.log_requests = True
    try:
        srv.post(CHAT, {"messages": MSG})
        assert [r for r in caplog.records if "finish=" in r.getMessage()]
    finally:
        srv.cfg.log_requests = False


# ------------------------------------------------------------------------------------------------ E3 (coverage gaps)
def test_responses_nonstream_and_stream(srv):
    st, d = srv.post(RESP, {"input": "Hi", "max_output_tokens": 50})
    assert st == 200 and d["status"] == "completed" and d["output"][-1]["content"][0]["text"] == "Hello there!"
    st, ev = srv.sse(RESP, {"input": "Hi", "stream": True})
    assert st == 200 and ev[-1][0] == "response.completed"


def test_app_authorized_helper():
    cfg = ServerConfig(model=MODEL, api_key="k")
    scope = lambda h: {"headers": [(a.encode(), b.encode()) for a, b in h]}  # noqa: E731
    assert app_mod.authorized(scope([("x-api-key", "k")]), cfg)
    assert app_mod.authorized(scope([("authorization", "Bearer k")]), cfg)
    assert not app_mod.authorized(scope([("x-api-key", "z")]), cfg)
    assert not app_mod.authorized(scope([]), cfg)
    assert app_mod.authorized(scope([]), ServerConfig(model=MODEL))


def test_models_unauthenticated_is_401_and_fake_host_start(srv):
    srv.cfg.api_key = "kk"
    c = srv.conn()
    c.request("GET", "/v1/models")
    assert c.getresponse().status == 401
    assert isinstance(srv.host, FakeHost)
