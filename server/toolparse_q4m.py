"""Output stages of qwen4_moe (docs/qwen4_plan.md 5.3), specialised from the base stages (server/toolparse.py,
server/textstream.py:ReasoningSplitter). Checked against vLLM's `qwen4` parser (the Qwen3 grammar with Qwen4's
protocol rules; third_party/ref_qwen4/vllm_image/parser/qwen4.py) and the checkpoint's qwen4_detector.py:

* a tool call opens only at `<tool_call>`: vLLM's qwen4 config deletes Qwen3's bare `<function=` fallback ("ordinary text
  spelling a call, e.g. echoed user content, stays content"). The base parser also opens a call at a bare
  `<function=`; Qwen4ToolCallParser does not.
* thinking off: the prompt ends `<think></think>` and nothing is reasoning; vLLM starts in CONTENT and has no THINK_START
  transition there, so a literal `<think>` stays content text. Qwen4ReasoningSplitter does the same (the base splitter reads a
  leading `<think>` as reasoning even then).
Everything else is inherited unchanged: reasoning ended by `</think>` or implicitly by `<tool_call>`, `<think>` directly followed
by text (no newline), content after `</think>` without a newline, lenient parameter / closer recovery, schema typing of values."""
import json
import re

from server.textstream import ReasoningSplitter
from server.toolparse import (FN_CLOSE, TOOL_CLOSE, TOOL_OPEN, ToolCall, ToolCallParser, _PEND, _PSTART, _partial_suffix, parameter_value,
                              starts_call)


class Qwen4ReasoningSplitter(ReasoningSplitter):
    def __init__(self, start_reasoning):
        super().__init__(start_reasoning)
        if start_reasoning is False:
            self.decided = True  # thinking off / after a prefill: a `<think>` in the answer is text

    def force_content(self):
        # review 3 (q10 M8): a tool call that arrives when the reasoning has already ended (its `</think>` came in the same speculative batch) must not arm
        # pending_close: that would delete a later literal `</think>` of the answer
        if self.mode != "reasoning":
            return
        super().force_content()


def _finite(v):
    """False when the value (a parameter's converted JSON value) holds a float JSON cannot carry (inf / nan)."""
    try:
        json.dumps(v, allow_nan=False)
        return True
    except (ValueError, TypeError, RecursionError):
        return False


def q4m_parameter_value(raw, schema):
    """server.toolparse.parameter_value, except that a value that converts to inf / nan (`1e999` typed number, `[1e999]` untyped: json.loads accepts it, JSON
    cannot carry it: an HTTP 500 / illegal `Infinity` on the wire) stays the raw string, like any other value that does not convert. (The shared
    module keeps its behaviour.)"""
    v = parameter_value(raw, schema)
    return v if _finite(v) else raw


def parse_call_q4m(body, tools_by_name):
    """server.toolparse.parse_call with q4m_parameter_value (a copy of its parsing loop: tests/server/test_q4m_review3.py compares the two on a corpus)."""
    s = body.strip()
    if s.startswith(TOOL_OPEN):
        s = s[len(TOOL_OPEN):].lstrip()
    m = re.match(r"<function=([^\s<>]+)>", s)
    if not m:
        return None
    name = m.group(1)
    fn = tools_by_name.get(name) or {}
    params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {}
    props = params.get("properties") if isinstance(params.get("properties"), dict) else {}
    extra = params.get("additionalProperties") if isinstance(params.get("additionalProperties"), dict) else None
    rest = s[m.end():]
    args = {}
    pos = 0
    while True:
        pm = _PSTART.search(rest, pos)
        if not pm:
            break
        p = pm.group(1).strip()
        v0 = pm.end()
        ends = []
        e = _PEND.search(rest, v0)
        if e:
            ends.append((e.start(), e.end()))
        n = _PSTART.search(rest, v0)
        if n:
            ends.append((n.start(), n.start()))
        for tag in (FN_CLOSE, TOOL_CLOSE):
            j = rest.find(tag, v0)
            if j >= 0:
                ends.append((j, j))
        stop, pos = min(ends) if ends else (len(rest), len(rest))
        v = rest[v0:stop]
        if v.startswith("\n"):
            v = v[1:]
        if v.endswith("\n"):
            v = v[:-1]
        if p:
            args[p] = q4m_parameter_value(v, props.get(p, extra))
    return ToolCall(name, args)


class Qwen4ToolCallParser(ToolCallParser):
    def _emit_call(self, body, out):
        call = parse_call_q4m(body, self.tools)  # review 3 (q10 H7): non-finite numbers stay strings
        if call is None:
            out.append(("content", body))
            return
        out.append(("tool_call", call))
        self.calls += 1
        if not self.parallel:
            self.done = True
            self.buf = ""

    def prime(self, text):
        # a forced NAMED tool_choice ends the prompt at `<tool_call>\n<function=NAME>\n`: that call is the answer, the model must not go on to call
        # other tools (the base parser stops by itself; Qwen4 follows the forced call with a second, unforced one). `required` ends at `<function`.
        if "<function=" in text:
            self.parallel = False
        # review 3 (q10 H7): the shared prime() asserts that the primed suffix yields no event; a forced tool name with whitespace or `<` / `>` does (the
        # suffix is then not a call opener): that was an AssertionError (HTTP 500). The suffix is server-injected, never output: the events are dropped.
        self.prefix = text
        self._content(text)

    def _content(self, text):
        self.buf += text
        out = []
        while not self.done:
            if self.state == "text":
                i = self.buf.find(TOOL_OPEN)
                if i < 0:
                    hold = _partial_suffix(self.buf, TOOL_OPEN)
                    head = self.buf[:len(self.buf) - hold]
                    emit = head.rstrip()  # whitespace right before a call is dropped: hold it until decided
                    if emit:
                        out.append(("content", emit))
                    self.buf = self.buf[len(emit):]
                    return out
                pre = self.buf[:i].rstrip()
                if pre:
                    out.append(("content", pre))
                ws = self.buf[len(pre):i]
                self.buf = self.buf[len(pre):]
                d = starts_call(self.buf[len(ws):])
                if d is None:
                    return out
                if d is False:
                    out.append(("content", ws + "<"))
                    self.buf = self.buf[len(ws) + 1:]
                    continue
                self.buf = self.buf[len(ws):]
                self.state = "call"
            elif self.state == "call":
                # the call ends at </function>, at </tool_call> (missing </function>), or at the next <tool_call>
                ends = []
                j = self.buf.find(FN_CLOSE)
                if j >= 0:
                    ends.append((j, j + len(FN_CLOSE)))
                j = self.buf.find(TOOL_CLOSE)
                if j >= 0:
                    ends.append((j, j))
                j = self.buf.find(TOOL_OPEN, 1)
                if j >= 0:
                    ends.append((j, j))
                if not ends:
                    return out
                _, nxt = min(ends)
                body = self.buf[:nxt]
                self.buf = self.buf[nxt:]
                self.state = "after"
                self._emit_call(body, out)
            else:  # after a call: drop whitespace and a </tool_call>
                s = self.buf.lstrip()
                if not s:
                    self.buf = ""
                    return out
                if s.startswith(TOOL_CLOSE):
                    self.buf = s[len(TOOL_CLOSE):]
                    continue
                if TOOL_CLOSE.startswith(s):
                    self.buf = s
                    return out
                self.buf = s
                self.state = "text"
        return out
