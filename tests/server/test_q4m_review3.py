"""Review 3 (the rest of docs/qwen4_q10_review.md and docs/qwen4_review2.md, see docs/qwen4_review2_fixes.md "Round 3"): the Python side, q4m hooks only.
CPU only. The shared modules stay untouched for the other model: every change lives behind `host.admission` / the q4m tokenizer's parser classes."""
import asyncio
import json
import threading
import time
import types

import pytest

import test_ngram_flags as ng
from server.engine_q4m import Admission, Q4M_VOCAB, Q4mEngineHost, q4m_front_end_hooks
from server.toolparse import ToolCallParser, parse_call
from server.toolparse_q4m import Qwen4ReasoningSplitter, Qwen4ToolCallParser, parse_call_q4m
from test_q4m_review_fixes import _Host, _host, hooked  # noqa: F401  (fixture)


# ------------------------------------------------------------------------------------------------ M7: admission
def test_cancelled_request_keeps_its_slot_until_the_work_ends():
    """q10 M7: a client that disconnects while its tokenisation runs must not free the slot (the thread keeps running): at most `concurrency` run."""
    host = _Host(max_queue=64)
    adm = Admission(host, concurrency=1)
    live, peak, lock = [0], [0], threading.Lock()
    gate = threading.Event()

    def work():
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        gate.wait(5)
        time.sleep(0.05)
        with lock:
            live[0] -= 1

    async def go():
        t1 = asyncio.ensure_future(adm.run(work))
        await asyncio.sleep(0.1)
        t1.cancel()  # the client went away
        with pytest.raises(asyncio.CancelledError):
            await t1
        assert adm.inflight == 1  # the thread still runs: it is still counted (check() sees it)
        t2 = asyncio.ensure_future(adm.run(work))
        await asyncio.sleep(0.1)
        gate.set()
        await t2

    asyncio.run(go())
    assert peak[0] == 1 and adm.inflight == 0


def test_cancel_while_waiting_for_the_slot_does_not_leak_the_counter():
    host = _Host(max_queue=64)
    adm = Admission(host, concurrency=1)
    gate = threading.Event()

    async def go():
        t1 = asyncio.ensure_future(adm.run(gate.wait, 5))
        await asyncio.sleep(0.05)
        t2 = asyncio.ensure_future(adm.run(lambda: None))  # waits for the semaphore
        await asyncio.sleep(0.05)
        t2.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t2
        gate.set()
        await t1

    asyncio.run(go())
    assert adm.inflight == 0


def test_exempt_work_passes_a_full_queue_but_not_the_slot():
    """review-2 L7: count_tokens passes the queue check, tokenisation slots still apply."""
    host = _Host(depth=5, max_queue=4)
    adm = Admission(host, concurrency=1)
    from server.convert import ServerBusy

    async def go():
        with pytest.raises(ServerBusy):
            await adm.run(lambda: 1)
        with adm.exempt():
            assert await adm.run(lambda: 7) == 7
        with pytest.raises(ServerBusy):  # the exemption ended with the block
            adm.check()

    asyncio.run(go())


def test_count_tokens_is_served_while_the_queue_is_full(hooked):
    """review-2 L7 (this replaces the 529 expectation of count_tokens in test_full_queue_refuses_before_tokenising)."""
    hooked.cfg.max_queue = 1
    hooked.engine.hold = threading.Event()
    first = threading.Thread(target=lambda: hooked.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}]}), daemon=True)
    first.start()
    for _ in range(100):
        if hooked.host.depth() >= 1:
            break
        time.sleep(0.02)
    assert hooked.host.depth() == 1
    st, d = hooked.post("/v1/messages/count_tokens", {"model": "x", "messages": [{"role": "user", "content": "Hi"}]})
    st2, d2 = hooked.post("/v1/messages", {"model": "x", "max_tokens": 4, "messages": [{"role": "user", "content": "Hi"}]})
    hooked.engine.hold.set()
    first.join(10)
    assert st == 200 and d["input_tokens"] > 0, (st, d)
    assert st2 == 529, (st2, d2)  # generation is still refused


def test_body_being_received_counts_against_the_queue_and_big_bodies_parse_off_the_loop():
    """q10 M7: read_json_body counts the body in adm.reading while it is received; a body over 1 MiB is parsed in a thread."""
    from server.openai_api import read_json_body
    host = _Host(max_queue=4)
    adm = Admission(host, concurrency=1)
    host.admission = adm
    seen = []
    thread_names = []

    class Req:
        def __init__(self, payload):
            self.payload = payload
            self.headers = {}
            self.app = types.SimpleNamespace(state=types.SimpleNamespace(host=host, cfg=types.SimpleNamespace(max_body_bytes=64 << 20)))

        async def stream(self):
            seen.append(adm.reading)
            yield self.payload[: len(self.payload) // 2]
            await asyncio.sleep(0)
            yield self.payload[len(self.payload) // 2:]

    async def go():
        small = await read_json_body(Req(b'{"a": [1, 2, 3]}'))
        assert small == {"a": [1, 2, 3]}
        assert adm.reading == 0
        big = json.dumps({"x": "y" * (2 << 20)}).encode()
        import server.openai_api as oa
        real = oa.json.loads

        def spy(raw, *a, **k):
            thread_names.append(threading.current_thread().name)
            return real(raw, *a, **k)

        oa.json.loads = spy
        try:
            out = await read_json_body(Req(big))
        finally:
            oa.json.loads = real
        assert len(out["x"]) == 2 << 20
        with pytest.raises(Exception):
            await read_json_body(Req(b"{not json"))
        assert adm.reading == 0  # also after an error
        # four bodies in flight: the fifth is refused before it is read
        adm.reading = 4
        from server.convert import ServerBusy
        with pytest.raises(ServerBusy):
            await read_json_body(Req(b"{}"))
        adm.reading = 0

    asyncio.run(go())
    assert seen[0] == 1
    assert thread_names and thread_names[0] != threading.main_thread().name  # the 2 MiB body was parsed in a worker thread


# ------------------------------------------------------------------------------------------------ H7: HTTP 500s
@pytest.mark.parametrize("raw,schema", [("1e999", {"type": "number"}), ("[1e999]", {"type": "array"}), ("[1e999]", None), ("1e999", None),
                                        ("{\"a\": 1e999}", {"type": "object"})])
def test_non_finite_parameter_values_stay_strings(raw, schema):
    body = f"<function=f>\n<parameter=p>\n{raw}\n</parameter>\n</function>"
    tools = {"f": {"name": "f", "parameters": {"properties": {"p": schema or {}}}}}
    c = parse_call_q4m(body, tools)
    json.dumps(c.args, allow_nan=False)  # JSON can carry it
    assert c.args["p"] == raw


@pytest.mark.parametrize("body", [
    "<function=get>\n<parameter=city>\nParis\n</parameter>\n<parameter=n>\n3\n</parameter>\n</function>",
    "<function=get>\n<parameter=flags>\n[1, 2.5, \"x\"]\n</parameter>\n<parameter=o>\n{\"a\": {\"b\": [true, null]}}\n</parameter>\n</function>",
    "<tool_call>\n<function=get>\n<parameter=n>\n 42 \n</parameter>\n</tool_call>",
    "<function=get>\n<parameter=s>\nline1\nline2\n</parameter></function>",
    "<function=nope>\n<parameter=x>\n1\n</parameter>\n</function>", "<function=get>\n<parameter=n>\nnot a number\n</parameter>\n</function>",
    "<function=get>\n<parameter=b>\nTrue\n</parameter>\n<parameter=z>\n</parameter>\n</function>", "no function here"])
def test_q4m_parse_call_equals_the_shared_one_on_finite_input(body):
    tools = {"get": {"name": "get", "parameters": {"properties": {"city": {"type": "string"}, "n": {"type": "integer"}, "flags": {"type": "array"},
                                                                 "o": {"type": "object"}, "s": {"type": "string"}, "b": {"type": "boolean"}}}}}
    a, b = parse_call(body, tools), parse_call_q4m(body, tools)
    assert (a is None) == (b is None)
    if a is not None:
        assert a.name == b.name and a.args == b.args


def test_q4m_parser_emits_the_scrubbed_call():
    p = Qwen4ToolCallParser({"f": {"name": "f", "parameters": {"properties": {"p": {"type": "number"}}}}})
    ev = p.feed([("content", "<tool_call>\n<function=f>\n<parameter=p>\n1e999\n</parameter>\n</function>\n</tool_call>")])
    ev += p.flush(True)
    calls = [v for k, v in ev if k == "tool_call"]
    assert len(calls) == 1 and calls[0].args == {"p": "1e999"}
    # the shared parser keeps its behaviour (the other model): inf
    q = ToolCallParser({"f": {"name": "f", "parameters": {"properties": {"p": {"type": "number"}}}}})
    ev = q.feed([("content", "<tool_call>\n<function=f>\n<parameter=p>\n1e999\n</parameter>\n</function>\n</tool_call>")]) + q.flush(True)
    assert [v for k, v in ev if k == "tool_call"][0].args["p"] == float("inf")


@pytest.mark.parametrize("name", ["a b", "a<b", "a>b", "x\ty", "<", "a\nb"])
def test_forced_tool_name_with_odd_characters_does_not_assert(name):
    p = Qwen4ToolCallParser({})
    p.prime(f"<tool_call>\n<function={name}>\n")  # an AssertionError (HTTP 500) before
    p.feed([("content", "ok")])
    p.flush(True)


def test_force_content_after_the_reasoning_has_ended_keeps_a_later_literal_close():
    s = Qwen4ReasoningSplitter(True)
    ev = s.feed("thinking</think>answer")
    s.force_content()  # a tool call arrived in the same batch as the </think>
    ev += s.feed(" and a literal </think> in the text")
    ev += s.flush()
    text = "".join(v for k, v in ev if k == "content")
    assert text == "answer and a literal </think> in the text"
    # inside reasoning it still works as before
    s = Qwen4ReasoningSplitter(True)
    s.feed("thinking")
    s.force_content()
    assert s.pending_close


# ------------------------------------------------------------------------------------------------ H7 (3): stop ids; M6: latch order
@pytest.mark.parametrize("bad", [-1, 2 ** 31, 2 ** 40, Q4M_VOCAB, True])
def test_stop_token_ids_outside_the_vocabulary_are_a_400(monkeypatch, tmp_path, bad):
    h, eng = _host(monkeypatch, tmp_path)
    try:
        with pytest.raises(RuntimeError, match="stop token id out of range"):
            h.start([1, 2, 3], 4, [bad], {})
        assert h.start([1, 2, 3], 4, [Q4M_VOCAB - 1, 0], {}) is not None
    finally:
        h.shutdown()


def test_latch_sets_the_message_before_the_readiness_flag(monkeypatch, tmp_path):
    h, eng = _host(monkeypatch, tmp_path)
    seen = []
    try:
        orig = Q4mEngineHost.__setattr__

        def spy(self, k, v):
            if k == "_ready" and v is False:
                seen.append(self.error)
            orig(self, k, v)

        monkeypatch.setattr(Q4mEngineHost, "__setattr__", spy)
        monkeypatch.setenv("DGXI_FATAL_EXIT_S", "-1")
        h._latch("boom")
        assert seen and seen[-1] and "boom" in seen[-1]  # the error text was there when the host stopped being ready
    finally:
        monkeypatch.undo()
        h.shutdown()


# ------------------------------------------------------------------------------------------------ M8: tokenizer LRU
def test_one_huge_segment_does_not_wipe_the_segment_cache(q4_tok):
    q4_tok._seg.clear()
    q4_tok._seg_tokens = 0
    q4_tok._seg_chars = 0
    try:
        keep = [("<|im_start|>user\n", True)] + [(f"conversation {i} " + "word " * 100, False) for i in range(5)]
        q4_tok.encode_segments(keep)
        n0 = len(q4_tok._seg)
        assert n0 >= 5
        huge = "lorem ipsum dolor " * (q4_tok.MAX_CACHED_CHARS // 18 + 10)
        q4_tok.encode_segments([(huge, False)])
        assert len(q4_tok._seg) == n0  # the huge piece is not cached and evicted nothing
        assert q4_tok._seg_chars <= q4_tok.SEG_CACHE_CHARS
    finally:
        q4_tok._seg.clear()
        q4_tok._seg_tokens = 0
        q4_tok._seg_chars = 0
