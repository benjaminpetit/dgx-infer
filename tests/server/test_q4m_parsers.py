"""Q6: reasoning and tool-call parsing of qwen4_moe against vLLM's `qwen4` parser (docs/qwen4_plan.md 5.3).

tests/server/data/q4m_parser_vllm.json holds vLLM's own output for the cases of tools/eval/server/q4m_parser_cases.py (produced
in the qwen4 image on the CPU by tools/eval/server/q4m_vllm_parser_ref.py; the real Qwen4Tokenizer encodes the text, so control
strings are control token ids). The server's OutputPipeline with the q4m stages must agree with it, except for the documented
differences (KNOWN_DIFF). Needs no model directory: the pipeline is fed characters."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools", "eval", "server"))
from q4m_parser_cases import CASES, TOOLS, call  # noqa: E402

from server.convert import _tool_spec  # noqa: E402
from server.textstream import OutputPipeline  # noqa: E402
from server.toolparse import ToolCallParser  # noqa: E402
from server.toolparse_q4m import Qwen4ReasoningSplitter, Qwen4ToolCallParser  # noqa: E402

DATA = json.load(open(os.path.join(os.path.dirname(__file__), "data", "q4m_parser_vllm.json")))["cases"]
EOS = 0


class CharTok:
    def __init__(self, q4m):
        if q4m:
            self.tool_parser_cls, self.splitter_cls = Qwen4ToolCallParser, Qwen4ReasoningSplitter

    def encode(self, s):
        return [ord(c) for c in s]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


def run(text, thinking, tools, q4m=True, cuts=(), eos=True):
    tok = CharTok(q4m)
    by_name = _tool_spec(tools, "auto", True).by_name if tools else None
    p = OutputPipeline(tok, thinking, [], [EOS], tools=by_name)
    ids = tok.encode(text) + ([EOS] if eos else [])
    ev, prev = [], 0
    for c in list(cuts) + [len(ids)]:
        ev += p.feed(ids[prev:c])
        prev = c
    ev += p.finish("stop" if eos else "length")
    return {"reasoning": "".join(v for k, v in ev if k == "reasoning"), "content": "".join(v for k, v in ev if k == "content"),
            "tool_calls": [{"name": v.name, "arguments": v.args} for k, v in ev if k == "tool_call"], "finish": ev[-1][1]}


def norm(s):
    return (s or "").strip()


# case id -> (why the server differs from vLLM, the fields where it does; asserted against these instead of vLLM's)
KNOWN_DIFF = {
    "text_after_call": ("vLLM drops the text after a complete call; the server keeps it as content (a model that ends its turn "
                        "at </tool_call> does not produce any)", {"content": "Done."}),
    "call_text_not_a_call": ("vLLM swallows `<tool_call>` followed by prose; the server keeps the prose as content",
                             {"content": "<tool_call> is the opening tag."}),
    "off_literal_think": ("vLLM drops the closing </think> of a literal pair in content; the server keeps it (both keep "
                          "<think> as text, thinking off)", {"content": "<think>not reasoning</think>answer"}),
    "think_dup_close": ("a second </think> in the answer: vLLM drops it, the server keeps it as text",
                        {"content": "answer</think>more"}),
    "unknown_tool": ("an argument of a tool the request did not declare: vLLM keeps the string, the server (like the checkpoint's "
                     "detector and the base parser) reads JSON", {"tool_calls": [{"name": "other", "arguments": {"a": 1}}]}),
    "no_tools_declared": ("a request without tools: vLLM still parses calls, the server's parser is off then (shared front-end "
                          "behaviour) and the text stays content", {"tool_calls": [], "content": call("lookup", ("city", "Paris")),
                                                                    "finish": "stop"}),
}


def expected(c):
    w = DATA[c["id"]]
    assert "error" not in w, w
    e = {"reasoning": norm(w["reasoning"]), "content": norm(w["content"]), "tool_calls": w["tool_calls"],
         "finish": "tool_calls" if w["tool_calls"] else "stop"}
    for k, v in KNOWN_DIFF.get(c["id"], (None, {}))[1].items():
        e[k] = norm(v) if k in ("reasoning", "content") else v
    return e


@pytest.mark.parametrize("c", CASES, ids=[c["id"] for c in CASES])
def test_matches_vllm_qwen4(c):
    got = run(c["text"], c["thinking"], c["tools"])
    got = dict(got, reasoning=norm(got["reasoning"]), content=norm(got["content"]))
    assert got == expected(c), (got, DATA[c["id"]])


def test_known_diffs_are_real_and_counted():
    """Review gap 5: expected() takes the pinned KNOWN_DIFF values for six cases, so those assertions compare the server with ITSELF as of the
    last edit, not with vLLM. This keeps the exception honest: every entry must still differ from vLLM in exactly the declared fields (an
    entry that no longer differs is stale and must be deleted, so that case is compared with vLLM again), the case must exist, and the number
    of cases that truly agree with vLLM is pinned (docs/qwen4_results.md: 22 of 28)."""
    ids = {c["id"] for c in CASES}
    assert set(KNOWN_DIFF) <= ids
    for cid, (_why, fields) in KNOWN_DIFF.items():
        w = DATA[cid]
        vllm = {"reasoning": norm(w["reasoning"]), "content": norm(w["content"]), "tool_calls": w["tool_calls"],
                "finish": "tool_calls" if w["tool_calls"] else "stop"}
        differing = {k for k, v in fields.items() if (norm(v) if k in ("reasoning", "content") else v) != vllm[k]}
        assert differing, f"{cid}: the server now agrees with vLLM on {sorted(fields)}: drop it from KNOWN_DIFF"
    assert len(CASES) - len(KNOWN_DIFF) == 22 and len(CASES) == 28


@pytest.mark.parametrize("c", CASES, ids=[c["id"] for c in CASES])
def test_every_split_point_same_result(c):
    """Streaming: the result does not depend on where the token stream is cut."""
    want = run(c["text"], c["thinking"], c["tools"])
    for i in range(0, len(c["text"]) + 1, max(1, len(c["text"]) // 40)):
        assert run(c["text"], c["thinking"], c["tools"], cuts=[i]) == want, (c["id"], i)
    assert run(c["text"], c["thinking"], c["tools"], cuts=range(1, len(c["text"]))) == want


def test_bare_function_is_content_for_q4m_but_a_call_for_the_base_parser():
    text = "<function=lookup>\n<parameter=city>\nParis\n</parameter>\n</function>"
    q = run(text, False, TOOLS, q4m=True)
    assert q["tool_calls"] == [] and q["content"] == text
    old = run(text, False, TOOLS, q4m=False)  # the base stages are unchanged: a bare <function= opens a call
    assert old["tool_calls"] == [{"name": "lookup", "arguments": {"city": "Paris"}}]
    assert Qwen4ToolCallParser.__mro__[1] is ToolCallParser


def test_thinking_off_literal_think_is_content_for_q4m():
    q = run("<think>x</think>y", False, None, q4m=True)
    assert q["reasoning"] == "" and q["content"] == "<think>x</think>y"
    old = run("<think>x</think>y", False, None, q4m=False)
    assert old["reasoning"] == "x" and old["content"] == "y"  # unchanged for the base stages


def test_think_directly_followed_by_text_and_answer_without_newline():
    r = run("Reasoning here</think>Answer", True, None)
    assert r["reasoning"] == "Reasoning here" and r["content"] == "Answer"
    r = run("</think>Answer", True, None)
    assert r["reasoning"] == "" and r["content"] == "Answer"


def test_forced_tool_prefix():
    spec = _tool_spec(TOOLS, ("named", "lookup"), True)
    tok = CharTok(True)
    p = OutputPipeline(tok, False, [], [EOS], tools=spec.by_name, forced_prefix=spec.forced_prefix)
    out = "<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>"
    ev = p.feed(tok.encode(out) + [EOS]) + p.finish("stop")
    assert [(v.name, v.args) for k, v in ev if k == "tool_call"] == [("lookup", {"city": "Oslo"})]


def test_forced_named_tool_is_one_call_but_required_stays_parallel():
    """Q7: with a forced NAMED tool_choice the answer is that one call (the live model followed it with a second, unforced call to another tool);
    `required` keeps parallel calls."""
    tok = CharTok(True)
    one = "<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>"
    second = "\n" + call("noargs")
    spec = _tool_spec(TOOLS, ("named", "lookup"), True)
    p = OutputPipeline(tok, False, [], [EOS], tools=spec.by_name, forced_prefix=spec.forced_prefix, parallel=spec.parallel)
    ev = p.feed(tok.encode(one + second)) + p.finish("stop")
    assert [v.name for k, v in ev if k == "tool_call"] == ["lookup"] and p.done
    spec = _tool_spec(TOOLS, "required", True)
    p = OutputPipeline(tok, False, [], [EOS], tools=spec.by_name, forced_prefix=spec.forced_prefix, parallel=spec.parallel)
    ev = p.feed(tok.encode("=lookup>\n" + one + second + "\n" + call("noargs"))) + p.finish("stop")
    assert [v.name for k, v in ev if k == "tool_call"] == ["lookup", "noargs", "noargs"]
    # the base parser is unchanged by this
    spec = _tool_spec(TOOLS, ("named", "lookup"), True)
    p = OutputPipeline(CharTok(False), False, [], [EOS], tools=spec.by_name, forced_prefix=spec.forced_prefix, parallel=spec.parallel)
    ev = p.feed(CharTok(False).encode(one + second)) + p.finish("stop")
    assert [v.name for k, v in ev if k == "tool_call"] == ["lookup", "noargs"]


# ---- argument typing against the checkpoint's own detector (qwen4_detector.py: `_decode_value`, `_calls`)
def _load_detector():
    import importlib.util
    import types
    path = os.path.join(os.path.dirname(__file__), "..", "..", "third_party", "ref_qwen4", "hf_lil", "qwen4_detector.py")
    saved = {k: sys.modules.get(k) for k in ("sglang", "sglang.srt", "sglang.srt.function_call",
                                             "sglang.srt.function_call.base_format_detector",
                                             "sglang.srt.function_call.core_types")}
    try:
        for k in saved:
            sys.modules[k] = types.ModuleType(k)
        sys.modules["sglang.srt.function_call.base_format_detector"].BaseFormatDetector = type("BaseFormatDetector", (), {
            "__init__": lambda self: None})
        ct = sys.modules["sglang.srt.function_call.core_types"]
        ct.StreamingParseResult = ct.ToolCallItem = type("X", (), {"__init__": lambda self, *a, **k: None})
        spec = importlib.util.spec_from_file_location("qwen4_detector_ref", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


DETECTOR_CASES = [
    call("lookup", ("city", "Paris"), ("n", "3"), ("flag", "true"), ("xs", "[1, 2]"), ("obj", '{"a": {"b": 2}}'), ("x", "1.5")),
    call("lookup", ("city", "007"), ("code", "line1\nline2"), ("n", "-4")),
    call("lookup", ("city", "x"), ("xs", "[]"), ("obj", "{}")),
    call("noargs"),
    call("lookup", ("city", "Paris")) + call("lookup", ("city", "Oslo"), ("n", "1")),
]


@pytest.mark.parametrize("text", DETECTOR_CASES)
def test_arguments_equal_the_checkpoints_detector(text):
    det = _load_detector()
    want = [{"name": c["name"], "arguments": c["arguments"]} for c in det._calls(text, TOOLS)]
    got = run(text, False, TOOLS)["tool_calls"]
    assert got == want and got


def test_detector_typing_difference_is_only_lenient_literals():
    """Where the checkpoint's detector (strict: JSON only) and the server (lenient, also python-style literals for a declared
    boolean / array / object, as the base parser) differ: `True`, `'x'`. A declared string stays raw in both."""
    det = _load_detector()
    text = call("lookup", ("flag", "True"), ("code", "True"))
    want = det._calls(text, TOOLS)[0]["arguments"]
    got = run(text, False, TOOLS)["tool_calls"][0]["arguments"]
    assert want == {"flag": "True", "code": "True"} and got == {"flag": True, "code": "True"}
