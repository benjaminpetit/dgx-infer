"""Qwen3-Coder XML tool calls.

  <tool_call>
  <function=NAME>
  <parameter=P>
  VALUE
  </parameter>
  </function>
  </tool_call>

A streaming stage after the reasoning splitter. Semantics follow Helios `output/chatml.rs` (call detection, prose mentions,
parameter typing) and vLLM's qwen3coder parser (recovery of missing closers).
"""
import ast
import json
import math
import re
from collections import namedtuple

TOOL_OPEN = "<tool_call>"
TOOL_CLOSE = "</tool_call>"
FN_OPEN = "<function="
FN_CLOSE = "</function>"

ToolCall = namedtuple("ToolCall", "name args")

_PSTART = re.compile(r"<\s*parameter\s*=\s*([^>]*)>")
_PEND = re.compile(r"<\s*/\s*parameter\s*>")
_INT = re.compile(r"\s*[+-]?\d+\s*")


def _partial_suffix(buf, tag):
    for n in range(min(len(tag) - 1, len(buf)), 0, -1):
        if buf.endswith(tag[:n]):
            return n
    return 0


def _param_start(text):
    return _PSTART.match(text)


def _possible_param_start(text):
    """Whether incomplete `text` can still become a parameter opener."""
    if not text.startswith("<"):
        return False
    t = text[1:].lstrip()
    if "parameter".startswith(t):
        return True
    if not t.startswith("parameter"):
        return False
    t = t[len("parameter"):].lstrip()
    return not t or t.startswith("=")


def starts_call(text):
    """text starts at a `<tool_call>` or `<function=` candidate. True: a call; False: prose; None: undecided."""
    t = text[len(TOOL_OPEN):].lstrip() if text.startswith(TOOL_OPEN) else text
    if not t.startswith(FN_OPEN):
        return None if FN_OPEN.startswith(t) else False
    header = t[len(FN_OPEN):]
    end = next((i for i, c in enumerate(header) if c in "<>" or c.isspace()), None)
    if end is None:
        return None
    if end == 0 or header[end] != ">":
        return False
    body = header[end + 1:].lstrip()
    if not body:
        return None
    if _param_start(body) or body.startswith(FN_CLOSE):
        return True
    if _possible_param_start(body) or FN_CLOSE.startswith(body):
        return None
    return False


# ---- parameter typing ----

_ALIASES = {"str": "string", "text": "string", "enum": "string", "int": "integer", "float": "number", "bool": "boolean",
            "dict": "object", "list": "array"}
_PRIORITY = ("null", "integer", "number", "boolean", "object", "array", "string")


def _json_type(v):
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "boolean"
    if isinstance(v, int):
        return "integer"
    if isinstance(v, float):
        return "number"
    if isinstance(v, str):
        return "string"
    if isinstance(v, dict):
        return "object"
    if isinstance(v, list):
        return "array"
    return None


def schema_types(schema, depth=0):
    """The set of JSON types a schema allows, or None when unconstrained."""
    if not isinstance(schema, dict) or depth > 32:  # H1/C13: bounded recursion (a hostile nested anyOf)
        return None
    kinds = set()
    t = schema.get("type")
    for x in ([t] if isinstance(t, str) else t if isinstance(t, list) else []):
        if isinstance(x, str):
            kinds.add(_ALIASES.get(x.lower(), x.lower()))
    for key in ("anyOf", "oneOf", "allOf"):
        subs = schema.get(key)
        for sub in subs if isinstance(subs, list) else []:
            kinds |= schema_types(sub, depth + 1) or set()
    en = schema.get("enum")
    for v in en if isinstance(en, list) else []:
        kinds.add(_json_type(v))
    if "const" in schema:
        kinds.add(_json_type(schema["const"]))
    kinds.discard(None)
    return kinds or None


def _reject_const(x):
    raise ValueError(x)


def _loads(raw):
    try:
        return True, json.loads(raw, parse_constant=_reject_const)
    except (ValueError, RecursionError):
        return False, None


def _container(raw, typ):
    ok, v = _loads(raw)
    if ok and isinstance(v, typ):
        try:
            json.dumps(v, allow_nan=False)  # H1/C11: 1e999 parses as inf, which JSON cannot carry
            return v
        except (ValueError, TypeError, RecursionError):
            return None
    try:
        v = ast.literal_eval(raw.strip())
        if not isinstance(v, typ):
            return None
        # H1/C11: literal_eval also yields sets, bytes, complex numbers, tuple keys, inf / nan: only a JSON-representable
        # result is accepted (and normalised: tuples become lists), else the caller falls back to the raw string
        return json.loads(json.dumps(v, allow_nan=False))
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError, OverflowError):
        return None


def _int_of(raw):
    """-> (ok, int). review 4 (H18): int() refuses more than sys.get_int_max_str_digits() digits with a ValueError: not an integer then."""
    if not _INT.fullmatch(raw):
        return False, None
    try:
        return True, int(raw)
    except ValueError:
        return False, None


def _convert(raw, kind):
    """-> (ok, value)."""
    if kind == "null":
        return (True, None) if raw.strip().lower() == "null" else (False, None)
    if kind == "integer":
        return _int_of(raw)
    if kind == "number":
        ok, v = _loads(raw)
        if ok and isinstance(v, (int, float)) and not isinstance(v, bool):
            return True, v
        if _INT.fullmatch(raw):
            return _int_of(raw)
        s = raw.strip()
        if "_" not in s:
            try:
                f = float(s)
                if math.isfinite(f):
                    return True, f
            except ValueError:
                pass
        return False, None
    if kind == "boolean":
        s = raw.strip().lower()
        if s in ("true", "1"):
            return True, True
        if s in ("false", "0"):
            return True, False
        return False, None
    if kind == "object":
        v = _container(raw, dict)
        return (v is not None), v
    if kind == "array":
        v = _container(raw, list)
        return (v is not None), v
    if kind == "string":
        return True, raw
    return False, None


def scalar_value(raw, schema):
    kinds = schema_types(schema)
    if kinds is not None:
        for kind in _PRIORITY:
            if kind in kinds:
                ok, v = _convert(raw, kind)
                if ok:
                    return v
    ok, v = _loads(raw)  # unconstrained, or no declared type matched: JSON, else the raw string
    return v if ok else raw


def _coerce_nested(v, schema, depth=0):
    if depth > 32 or not isinstance(schema, dict):
        return v
    if isinstance(v, dict):
        props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        extra = schema.get("additionalProperties") if isinstance(schema.get("additionalProperties"), dict) else None
        for k in list(v):
            sub = props.get(k, extra)
            if sub is None:
                continue
            if isinstance(v[k], str):
                kinds = schema_types(sub)
                if kinds is not None and "string" not in kinds:
                    v[k] = scalar_value(v[k], sub)
            v[k] = _coerce_nested(v[k], sub, depth + 1)
    elif isinstance(v, list) and isinstance(schema.get("items"), dict):
        sub = schema["items"]
        kinds = schema_types(sub)
        for i, x in enumerate(v):
            if isinstance(x, str) and kinds is not None and "string" not in kinds:
                x = scalar_value(x, sub)
            v[i] = _coerce_nested(x, sub, depth + 1)
    return v


def parameter_value(raw, schema):
    return _coerce_nested(scalar_value(raw, schema), schema)


def parse_call(body, tools_by_name):
    """One call's text (from `<tool_call>` / `<function=` up to and including `</function>`, closers optional)
    -> ToolCall, or None when there is no function name."""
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
            args[p] = parameter_value(v, props.get(p, extra))
    return ToolCall(name, args)


class ToolCallParser:
    """Stage after the ReasoningSplitter. feed() takes and returns pipeline events; adds ("tool_call", ToolCall).

    tools_by_name: {name: OpenAI function dict}. on_reasoning_end: called when a call inside reasoning ends the reasoning
    (an implicit </think>). parallel=False: everything after the first complete call is dropped (`done`)."""

    def __init__(self, tools_by_name, on_reasoning_end=None, parallel=True):
        self.tools = tools_by_name
        self.on_reasoning_end = on_reasoning_end
        self.parallel = parallel
        self.rbuf = ""  # reasoning held back from a <tool_call> candidate
        self.reasoning_ended = False
        self.buf = ""
        self.state = "text"  # text | call | after
        self.calls = 0
        self.done = False
        self.prefix = ""  # the primed forced tool_choice suffix (server-injected, never output text)

    def prime(self, text):
        """Forced tool_choice suffix: already-seen text (the end of the prompt)."""
        self.prefix = text
        ev = self._content(text)
        assert not ev, ev

    def feed(self, events):
        out = []
        for k, v in events:
            if self.done:
                if k not in ("reasoning", "content"):
                    out.append((k, v))
                continue
            if k == "reasoning" and not self.reasoning_ended:
                out += self._reasoning(v)
            elif k in ("reasoning", "content"):
                if self.rbuf:  # an undecided candidate at the end of the reasoning was prose
                    out.append(("reasoning", self.rbuf))
                    self.rbuf = ""
                self.reasoning_ended = True
                out += self._content(v)
            else:
                out.append((k, v))
        return out

    def _reasoning(self, text):
        self.rbuf += text
        out = []
        while True:
            i = self.rbuf.find(TOOL_OPEN)
            if i < 0:  # trailing whitespace is held too: it is dropped when a call follows
                hold = _partial_suffix(self.rbuf, TOOL_OPEN)
                emit = self.rbuf[:len(self.rbuf) - hold].rstrip()
                if emit:
                    out.append(("reasoning", emit))
                self.rbuf = self.rbuf[len(emit):]
                return out
            pre = self.rbuf[:i].rstrip()
            if pre:
                out.append(("reasoning", pre))
            self.rbuf = self.rbuf[len(pre):]
            ws = i - len(pre)
            d = starts_call(self.rbuf[ws:])
            if d is None:
                return out
            if d is False:
                out.append(("reasoning", self.rbuf[:ws + 1]))
                self.rbuf = self.rbuf[ws + 1:]
                continue
            rest, self.rbuf = self.rbuf[ws:], ""
            self.reasoning_ended = True
            if self.on_reasoning_end is not None:
                self.on_reasoning_end()
            return out + self._content(rest)

    def _emit_call(self, body, out):
        call = parse_call(body, self.tools)
        if call is None:
            out.append(("content", body))
            return
        out.append(("tool_call", call))
        self.calls += 1
        if not self.parallel:
            self.done = True
            self.buf = ""

    def _content(self, text):
        self.buf += text
        out = []
        while not self.done:
            if self.state == "text":
                cands = [j for j in (self.buf.find(TOOL_OPEN), self.buf.find(FN_OPEN)) if j >= 0]
                if not cands:
                    hold = max(_partial_suffix(self.buf, TOOL_OPEN), _partial_suffix(self.buf, FN_OPEN))
                    head = self.buf[:len(self.buf) - hold]
                    emit = head.rstrip()  # whitespace right before a call is dropped: hold it until decided
                    if emit:
                        out.append(("content", emit))
                    self.buf = self.buf[len(emit):]
                    return out
                i = min(cands)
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

    def flush(self, eos):
        """End of output. eos: the model ended the turn (EOS or a stop string), so an open call is recovered."""
        out = []
        if self.rbuf:
            out.append(("reasoning", self.rbuf))
            self.rbuf = ""
        if self.done:
            return out
        if self.prefix and self.calls == 0 and not (self.state == "call" and eos) and self.buf.startswith(self.prefix):
            self.buf = self.buf[len(self.prefix):]  # H1/D7: a truncated forced call must not leak the injected prefix
            self.prefix = ""
            if not self.buf:
                return out
        if self.state == "call" and eos:
            self._emit_call(self.buf, out)
        elif self.state == "text" and self.buf and (self.buf.strip() or not self.calls):
            out.append(("content", self.buf))
        elif self.state == "call" and self.buf:
            out.append(("content", self.buf))
        self.buf = ""
        return out
