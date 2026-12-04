"""G2.1: the Qwen3-Coder tool-call parser (server/toolparse.py) inside the OutputPipeline, conversion and protocol output.
Cases follow Helios output/chatml.rs (tests) and vLLM's qwen3coder parser (recovery of missing closers)."""
import json

import os

import pytest

from server.convert import BadRequest, anthropic_messages, anthropic_tool_spec, openai_messages, openai_tool_spec
from server.model_select import is_q4m
from server.textstream import OutputPipeline
from server.toolparse import parameter_value, starts_call



Q4M = is_q4m(os.environ.get("DGXI_MODEL", "/model"))  # qwen4_moe: its own prompt shape (docs/qwen4_plan.md 1.4)


class CharTok:
    """One token per character (ids = code points)."""

    def encode(self, s):
        return [ord(c) for c in s]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


T = CharTok()
EOS = 0
LOOKUP = {"name": "lookup", "parameters": {"type": "object", "properties": {
    "city": {"type": "string"}, "n": {"type": "integer"}, "data": {"type": "object"}}}}
TOOLS = {"lookup": LOOKUP}
SAMPLE = ("café 世界\n</think>\n\nSearching.\n\n<tool_call>\n<function=lookup>\n<parameter=city>\n Paris \n</parameter>\n"
          "<parameter=n>\n3\n</parameter>\n<parameter=data>\n{\"flag\":true,\"nothing\":null}\n</parameter>\n</function>\n"
          "</tool_call>")
CALL = "<tool_call>\n<function=lookup>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"


def run(text, cuts=(), start_reasoning=False, tools=TOOLS, eos=True, finish=None, forced=None, parallel=True):
    p = OutputPipeline(T, start_reasoning, [], [EOS], tools=tools, forced_prefix=forced, parallel=parallel)
    ids = T.encode(text) + ([EOS] if eos else [])
    ev, prev = [], 0
    for c in list(cuts) + [len(ids)]:
        ev += p.feed(ids[prev:c])
        prev = c
    ev += p.finish(finish or ("stop" if eos else "length"))
    r = "".join(v for k, v in ev if k == "reasoning")
    c = "".join(v for k, v in ev if k == "content")
    calls = [(v.name, v.args) for k, v in ev if k == "tool_call"]
    return r, c, calls, ev[-1][1], p


def every_split(text, **kw):
    """The result for the whole text, asserted equal at every split point and for one char per feed."""
    want = run(text, **kw)[:4]
    for i in range(len(text) + 1):
        assert run(text, [i], **kw)[:4] == want, (text, i)
    assert run(text, range(1, len(text)), **kw)[:4] == want
    return want


def test_helios_sample_every_split():
    r, c, calls, fin = every_split(SAMPLE, start_reasoning=True)
    assert r == "café 世界" and c == "Searching." and fin == "tool_calls"
    assert calls == [("lookup", {"city": " Paris ", "n": 3, "data": {"flag": True, "nothing": None}})]


@pytest.mark.parametrize("text", [
    "<function=lookup><parameter=city>Paris</parameter></function>",
    "<tool_call><function=lookup><parameter=city>Paris</function></tool_call>",
    "<tool_call><function=lookup><parameter=city>Paris<parameter=n>3</function></tool_call>",
    "<tool_call><function=lookup>< parameter = city>Paris< / parameter ></function></tool_call>",
    "<tool_call><function=lookup><parameter=city>Paris</parameter></function><tool_call><function=lookup>"
    "<parameter=city>Paris</parameter></function></tool_call>",
])
def test_vllm_recovery_cases_every_split(text):
    r, c, calls, fin = every_split(text)
    assert c == "" and fin == "tool_calls" and len(calls) == text.count("<function=")
    for name, args in calls:
        assert name == "lookup" and args["city"] == "Paris"
        if "<parameter=n>" in text:
            assert args["n"] == 3


@pytest.mark.parametrize("start,text,reasoning,content,ncalls", [
    (False, "The parser chokes on a literal `<tool_call>` tag in normal text. END", "",
     "The parser chokes on a literal `<tool_call>` tag in normal text. END", 0),
    (False, "Write `<function=lookup>` or <tool_call>\nliterally, or `<tool_call><function=shell>` inline.", "",
     "Write `<function=lookup>` or <tool_call>\nliterally, or `<tool_call><function=shell>` inline.", 0),
    (False, f"Quote `<tool_call>` first.\n\n{CALL}", "", "Quote `<tool_call>` first.", 1),
    (True, f"Mention `<tool_call>` here.\n</think>\n\nThen `<function=x>`.\n\n{CALL}", "Mention `<tool_call>` here.",
     "Then `<function=x>`.", 1),
    (False, "Use <function=weather> <parameterized> literally.", "", "Use <function=weather> <parameterized> literally.", 0),
    (False, "Checking.<tool_call><function=lookup><parameter=city>Paris</parameter></function></tool_call>", "",
     "Checking.", 1),
])
def test_prose_mentions_every_split(start, text, reasoning, content, ncalls):
    r, c, calls, fin = every_split(text, start_reasoning=start)
    assert (r, c, len(calls)) == (reasoning, content, ncalls)
    assert fin == ("tool_calls" if ncalls else "stop")


def test_no_tools_keeps_tags():
    r, c, calls, fin, _ = run("Use <tool_call> as an example.\n", tools=None)
    assert c == "Use <tool_call> as an example.\n" and not calls and fin == "stop"
    r, c, calls, fin, _ = run(CALL, tools=None)
    assert c == CALL and not calls


def test_starts_call_table():
    for text, want in [
        ("<function=>", False), ("<function=weather extra>", False), ("<function=weather> <parameter name=q>", False),
        ("<function=weather> <parameterized>", False), ("<function=weather> <3", False), ("<tool_call><3", False),
        ("<function=weather> <param", None), ("<function=weather> <parameter=q", None),
        ("<function=weather> <parameter=bad literally.", None), ("<function=weather> <parameter=q>", True),
        ("<function=weather> < parameter =q>", True), ("<function=weather> </function>", True),
        ("<tool_call>", None), ("<tool_call>\n<function=", None), ("<tool_call>\n<function=lookup>\n", None),
    ]:
        assert starts_call(text) is want, text
    for prose in ["<function=>", "<function=weather extra>", "<function=weather> <parameter name=q>",
                  "<function=weather> <parameterized>", "<function=weather> <3", "<tool_call><3"]:
        assert run(prose)[1:3] == (prose, [])


def test_partial_calls_at_the_end():
    # undecided candidates are text at any finish; a confirmed open call is recovered at EOS only
    for partial in ["<function=lookup>", "<tool_call>", "<function=lookup><param", "<function=lookup><parameter=q"]:
        for eos in (True, False):
            assert run(partial, eos=eos)[1:3] == (partial, []), (partial, eos)
    r, c, calls, fin, _ = run("<tool_call>\n<function=lookup>\n<parameter=city>\nParis", eos=True)
    assert calls == [("lookup", {"city": "Paris"})] and c == "" and fin == "tool_calls"
    r, c, calls, fin, _ = run("<tool_call>\n<function=lookup>\n<parameter=city>\nPar", eos=False)
    assert calls == [] and c == "<tool_call>\n<function=lookup>\n<parameter=city>\nPar" and fin == "length"


def test_eos_mid_call_every_split():
    text = "Ok.\n<tool_call>\n<function=lookup>\n<parameter=city>\nParis\n</parameter>\n<parameter=n>\n2"
    r, c, calls, fin = every_split(text)
    assert c == "Ok." and calls == [("lookup", {"city": "Paris", "n": 2})] and fin == "tool_calls"


def test_call_inside_reasoning_ends_it():
    for text in ["<think>Look up Paris.<tool_call><function=lookup><parameter=city>Paris</parameter></function></tool_call>",
                 "Look up Paris.</think></think><tool_call><function=lookup><parameter=city>Paris</parameter></function>"
                 "</tool_call>",
                 f"Look up Paris.\n\n{CALL}"]:
        r, c, calls, fin = every_split(text, start_reasoning=True)
        assert (r, c, calls, fin) == ("Look up Paris.", "", [("lookup", {"city": "Paris"})], "tool_calls"), text


def test_two_parallel_calls_and_text_after():
    text = (f"I'll check both.\n\n{CALL}\n{CALL.replace('Paris', 'Rome')}\n")
    r, c, calls, fin = every_split(text)
    assert c == "I'll check both." and calls == [("lookup", {"city": "Paris"}), ("lookup", {"city": "Rome"})]
    r, c, calls, fin, _ = run(CALL + "\n\nDone.")
    assert c == "Done." and len(calls) == 1


def test_parallel_false_stops_after_first_call():
    text = f"{CALL}\n{CALL.replace('Paris', 'Rome')}\nmore text"
    for i in range(len(text) + 1):
        r, c, calls, fin, p = run(text, [i], parallel=False, finish="cancelled")
        assert calls == [("lookup", {"city": "Paris"})] and c == "" and fin == "tool_calls", i
        assert p.done and p.completion_tokens == text.index("</function>") + len("</function>")


def test_forced_tool_choice():
    named = "<tool_call>\n<function=lookup>\n"
    r, c, calls, fin = every_split("<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>", forced=named)
    assert calls == [("lookup", {"city": "Oslo"})] and c == "" and fin == "tool_calls"
    req = "<tool_call>\n<function"
    r, c, calls, fin = every_split("=lookup>\n<parameter=n>\n7\n</parameter>\n</function>\n</tool_call>", forced=req)
    assert calls == [("lookup", {"n": 7})] and fin == "tool_calls"
    # unknown function names are still calls
    r, c, calls, fin, _ = run("=other>\n<parameter=x>\n1\n</parameter>\n</function>", forced=req)
    assert calls == [("other", {"x": 1})]


def test_parameter_types():
    for raw, schema, want in [
        ("3", {"anyOf": [{"type": "string"}, {"type": "integer"}]}, 3),
        ("null", {"type": ["string", "null"]}, None),
        ("TRUE", {"type": "boolean"}, True), ("1", {"type": "boolean"}, True), ("false", {"type": "boolean"}, False),
        ("0003", {"type": "integer"}, 3), ("-12", {"type": "integer"}, -12), ("wrong", {"type": "integer"}, "wrong"),
        ("inf", {"type": "number"}, "inf"), ("3", {"enum": [1, 2, 3]}, 3),
        ("  exact \\n", {"type": "string"}, "  exact \\n"), ("42", {"type": "string"}, "42"),
        ('{"count":"3"}', {"type": "object", "properties": {"count": {"type": "integer"}}}, {"count": 3}),
        ("25000", {"type": "number"}, 25000), ("1.5", {"type": "number"}, 1.5), ("2.0", {"type": "number"}, 2.0),
        ("1e3", {"type": "number"}, 1000.0), ("0003", {"type": "number"}, 3),
        ("[1,2.5]", {"type": "array", "items": {"type": "number"}}, [1, 2.5]),
        ("['a', 'b']", {"type": "array"}, ["a", "b"]), ("{'k': 1}", {"type": "object"}, {"k": 1}),
        ("not json", {"type": "object"}, "not json"),
        ("5", {"type": "str"}, "5"), ("5", {"type": "int"}, 5),
        ("7", None, 7), ("hello", None, "hello"), ('{"a": [1]}', None, {"a": [1]}), ("NaN", None, "NaN"),
    ]:
        got = parameter_value(raw, schema)
        assert got == want and type(got) is type(want), (raw, schema, got)


def test_typed_call_arguments():
    tools = {"t": {"name": "t", "parameters": {"type": "object", "properties": {
        "i": {"type": "integer"}, "x": {"type": "number"}, "b": {"type": "boolean"}, "o": {"type": "object"},
        "a": {"type": "array"}, "z": {"type": ["string", "null"]}, "s": {"type": "string"}}}}}
    code = "def f():\n    return 1\n\n"
    text = ("<tool_call>\n<function=t>\n<parameter=i>\n5\n</parameter>\n<parameter=x>\n25000\n</parameter>\n"
            "<parameter=b>\nTrue\n</parameter>\n<parameter=o>\n{\"k\": [1, 2]}\n</parameter>\n<parameter=a>\n[\"x\"]\n"
            "</parameter>\n<parameter=z>\nnull\n</parameter>\n<parameter=s>\n" + code + "\n</parameter>\n<parameter=u>\n"
            "[1]\n</parameter>\n</function>\n</tool_call>")
    r, c, calls, fin = every_split(text, tools=tools)
    assert calls == [("t", {"i": 5, "x": 25000, "b": True, "o": {"k": [1, 2]}, "a": ["x"], "z": None, "s": code,
                            "u": [1]})]
    assert '"x": 25000' in json.dumps(calls[0][1]) and "25000.0" not in json.dumps(calls[0][1])


# ---- request conversion ----

def test_openai_tool_spec_and_history():
    tools = [{"type": "function", "function": LOOKUP}]
    s = openai_tool_spec({"tools": tools})
    assert s.parse and s.tools == tools and s.forced_prefix == "" and s.parallel and s.by_name == TOOLS
    assert not openai_tool_spec({"tools": tools, "tool_choice": "none"}).parse
    assert openai_tool_spec({"tools": tools, "tool_choice": "none"}).tools is None
    assert openai_tool_spec({"tools": tools, "tool_choice": "required"}).forced_prefix == "<tool_call>\n<function"
    s = openai_tool_spec({"tools": tools, "tool_choice": {"type": "function", "function": {"name": "lookup"}},
                          "parallel_tool_calls": False})
    assert s.forced_prefix == "<tool_call>\n<function=lookup>\n" and not s.parallel
    for bad in [{"tools": tools, "tool_choice": {"type": "function", "function": {"name": "nope"}}},
                {"tool_choice": "required"}, {"tools": [{"type": "function"}]}, {"tools": tools, "tool_choice": 3}]:
        with pytest.raises(BadRequest):
            openai_tool_spec(bad)
    msgs = openai_messages([
        {"role": "user", "content": "w?"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": '{"city": "Paris"}'}},
            {"id": "c2", "type": "function", "function": {"name": "lookup", "arguments": "not json"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "sunny"}])
    assert msgs[1]["tool_calls"][0]["function"]["arguments"] == {"city": "Paris"}
    assert msgs[1]["tool_calls"][1]["function"]["arguments"] == {} and msgs[1]["content"] == ""
    assert msgs[2] == {"role": "tool", "tool_call_id": "c1", "content": "sunny"}


def test_anthropic_tool_spec_and_history():
    tools = [{"name": "lookup", "description": "d", "input_schema": LOOKUP["parameters"]}]
    s = anthropic_tool_spec({"tools": tools})
    assert s.tools == [{"type": "function", "function": {"name": "lookup", "description": "d",
                                                         "parameters": LOOKUP["parameters"]}}]
    assert anthropic_tool_spec({"tools": tools, "tool_choice": {"type": "any"}}).forced_prefix == "<tool_call>\n<function"
    s = anthropic_tool_spec({"tools": tools, "tool_choice": {"type": "tool", "name": "lookup",
                                                             "disable_parallel_tool_use": True}})
    assert s.forced_prefix.endswith("<function=lookup>\n") and not s.parallel
    assert not anthropic_tool_spec({"tools": tools, "tool_choice": {"type": "none"}}).parse
    msgs, prefill = anthropic_messages({"messages": [
        {"role": "user", "content": "w?"},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "hm"}, {"type": "text", "text": "Checking."},
                                          {"type": "tool_use", "id": "t1", "name": "lookup", "input": {"city": "P"}},
                                          {"type": "tool_use", "id": "t2", "name": "lookup", "input": {"city": "R"}}]},
        {"role": "user", "content": [{"type": "text", "text": "and?"},
                                     {"type": "tool_result", "tool_use_id": "t1", "content": "sunny"},
                                     {"type": "tool_result", "tool_use_id": "t2", "is_error": True,
                                      "content": [{"type": "text", "text": "boom"}, {"type": "image", "source": {}}]}]}]})
    assert prefill is None
    assert msgs[1] == {"role": "assistant", "content": "Checking.", "reasoning_content": "hm", "tool_calls": [
        {"id": "t1", "type": "function", "function": {"name": "lookup", "arguments": {"city": "P"}}},
        {"id": "t2", "type": "function", "function": {"name": "lookup", "arguments": {"city": "R"}}}]}
    assert msgs[2:] == [{"role": "tool", "tool_call_id": "t1", "content": "sunny"},
                        {"role": "tool", "tool_call_id": "t2", "content": "Error: boom\n[image omitted]"},
                        {"role": "user", "content": "and?"}]


# ---- protocol output (FakeEngine server) ----

OAI_TOOLS = [{"type": "function", "function": LOOKUP}]
ANT_TOOLS = [{"name": "lookup", "description": "Look up a city", "input_schema": LOOKUP["parameters"]}]
OUT = "Need data.\n</think>\n\nLet me look.\n\n" + CALL


def test_openai_tool_calls(srv):
    srv.script(OUT)
    st, d = srv.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "w?"}], "tools": OAI_TOOLS})
    ch = d["choices"][0]
    assert st == 200 and ch["finish_reason"] == "tool_calls"
    m = ch["message"]
    assert m["content"] == "Let me look." and m["reasoning_content"] == "Need data."
    (tc,) = m["tool_calls"]
    assert tc["id"].startswith("call_") and tc["type"] == "function" and tc["function"]["name"] == "lookup"
    assert json.loads(tc["function"]["arguments"]) == {"city": "Paris"}
    srv.script("x\n</think>\n\n" + CALL)
    st, d = srv.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "w?"}], "tools": OAI_TOOLS})
    assert d["choices"][0]["message"]["content"] is None
    # stream
    srv.script(OUT)
    st, ev = srv.sse("/v1/chat/completions", {"messages": [{"role": "user", "content": "w?"}], "tools": OAI_TOOLS,
                                              "stream": True})
    deltas = [x["choices"][0]["delta"] for _, x in ev if x != "[DONE]" and x.get("choices")]
    calls = [c for dl in deltas for c in dl.get("tool_calls", [])]
    assert len(calls) == 1 and calls[0]["index"] == 0 and json.loads(calls[0]["function"]["arguments"]) == {"city": "Paris"}
    assert "".join(dl.get("content") or "" for dl in deltas) == "Let me look."
    assert [x["choices"][0]["finish_reason"] for _, x in ev if x != "[DONE]" and x.get("choices")][-1] == "tool_calls"
    # tool_choice none: tools not rendered, output not parsed
    srv.script("x\n</think>\n\n" + CALL)
    st, d = srv.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "w?"}], "tools": OAI_TOOLS,
                                              "tool_choice": "none"})
    assert "# Tools" not in srv.tok.decode(srv.engine.sessions[-1].prompt)
    assert d["choices"][0]["message"]["content"] == CALL and d["choices"][0]["finish_reason"] == "stop"


def test_openai_forced_and_parallel_off(srv, tok):
    srv.script("<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>")
    st, d = srv.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "w?"}], "tools": OAI_TOOLS,
                                              "tool_choice": {"type": "function", "function": {"name": "lookup"}}})
    prompt = tok.decode(srv.engine.sessions[-1].prompt)
    assert prompt.endswith("<think></think><tool_call>\n<function=lookup>\n" if Q4M else
                           "<think>\n\n</think>\n\n<tool_call>\n<function=lookup>\n")
    assert d["choices"][0]["finish_reason"] == "tool_calls"
    assert json.loads(d["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]) == {"city": "Oslo"}
    srv.script(CALL + "\n" + CALL + "\n" + "tail " * 50)
    st, d = srv.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "w?"}], "tools": OAI_TOOLS,
                                              "parallel_tool_calls": False, "chat_template_kwargs": {"enable_thinking": False}})
    m = d["choices"][0]["message"]
    assert len(m["tool_calls"]) == 1 and m["content"] is None and d["choices"][0]["finish_reason"] == "tool_calls"
    assert srv.engine.sessions[-1].cancelled_called
    assert d["usage"]["completion_tokens"] < len(srv.engine.script)


def test_anthropic_tool_use(srv, tok):
    body = {"model": "m", "max_tokens": 200, "messages": [{"role": "user", "content": "w?"}], "tools": ANT_TOOLS}
    srv.script(OUT)
    st, d = srv.post("/v1/messages", body)
    assert st == 200 and d["stop_reason"] == "tool_use"
    assert [b["type"] for b in d["content"]] == ["thinking", "text", "tool_use"]
    tu = d["content"][2]
    assert tu["id"].startswith("toolu_") and tu["name"] == "lookup" and tu["input"] == {"city": "Paris"}
    st, ev = srv.sse("/v1/messages", dict(body, stream=True))
    starts = [x["content_block"] for n, x in ev if n == "content_block_start"]
    assert [b["type"] for b in starts] == ["thinking", "text", "tool_use"]
    assert starts[2]["input"] == {} and starts[2]["name"] == "lookup"
    pj = "".join(x["delta"]["partial_json"] for n, x in ev
                 if n == "content_block_delta" and x["delta"]["type"] == "input_json_delta")
    assert json.loads(pj) == {"city": "Paris"}
    idx = [x["index"] for n, x in ev if n in ("content_block_start", "content_block_stop")]
    assert idx == [0, 0, 1, 1, 2, 2]
    assert [x for n, x in ev if n == "message_delta"][0]["delta"]["stop_reason"] == "tool_use"
    # tool_result turn and forced tool
    srv.script("<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>")
    b2 = dict(body, tool_choice={"type": "tool", "name": "lookup"}, thinking={"type": "enabled", "budget_tokens": 1024},
              messages=[{"role": "user", "content": "w?"},
                        {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1", "name": "lookup",
                                                           "input": {"city": "Paris"}}]},
                        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "rain"},
                                                     {"type": "text", "text": "Now Oslo."}]}])
    st, d = srv.post("/v1/messages", b2)
    assert st == 200 and d["content"] == [{"type": "tool_use", "id": d["content"][0]["id"], "name": "lookup",
                                           "input": {"city": "Oslo"}}]
    prompt = tok.decode(srv.engine.sessions[-1].prompt)
    assert ("<|im_start|>tool\nrain\n<|im_end|>\n<|im_start|>user\nNow Oslo.<|im_end|>" if Q4M else
            "<tool_response>\nrain\n</tool_response><|im_end|>\n<|im_start|>user\nNow Oslo.<|im_end|>") in prompt
    assert "<function=lookup>\n<parameter=city>\nParis\n</parameter>\n</function>" in prompt
    assert prompt.endswith("</think><tool_call>\n<function=lookup>\n" if Q4M else "</think>\n\n<tool_call>\n<function=lookup>\n")
