"""The streaming text pipeline shared by the OpenAI and Anthropic front ends.

ids -> detokenizer -> stop-string scanner (whole generated text, reasoning included) -> reasoning splitter -> events:
  ("reasoning", text) | ("content", text) | ("tool_call", ToolCall) | ("stop_string", s) | ("finish", reason)
With tools, a ToolCallParser (server/toolparse.py) runs after the reasoning splitter.
"""
from server.tokenizer import IncrementalDetokenizer
from server.toolparse import ToolCallParser

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"


def _partial_suffix(buf, tag):
    """Length of the longest suffix of buf that is a proper prefix of tag."""
    for n in range(min(len(tag) - 1, len(buf)), 0, -1):
        if buf.endswith(tag[:n]):
            return n
    return 0


class ReasoningSplitter:
    def __init__(self, start_reasoning):
        self.mode = "reasoning" if start_reasoning else "content"
        self.buf = ""
        # content mode: a leading <think> was ruled out (or we are past reasoning). start_reasoning None = raw text (no split)
        self.decided = start_reasoning is not False
        self.strip_nl = False  # strip the leading '\n' of the content right after </think>
        self.r_start = self.mode == "reasoning"  # a duplicate <think> at the start of the reasoning is dropped
        self.pending_close = False  # a tool call ended the reasoning (force_content): its late </think> is still to come

    def force_content(self):
        """A tool call inside the reasoning ended it (implicit </think>); held text continues as content."""
        self.mode = "content"
        self.decided = True
        self.strip_nl = False
        self.r_start = False
        self.pending_close = True  # H1/D7: the model's own </think> after the call (possibly split across chunks) is dropped

    def feed(self, text):
        self.buf += text
        ev = []
        while True:
            if self.mode == "reasoning":
                if self.r_start:
                    if self.buf.startswith(THINK_OPEN):
                        self.buf = self.buf[len(THINK_OPEN):]
                    elif THINK_OPEN.startswith(self.buf):
                        return ev
                    self.r_start = False
                i = self.buf.find(THINK_CLOSE)
                if i >= 0:
                    r = self.buf[:i].rstrip("\n")
                    if r:
                        ev.append(("reasoning", r))
                    self.buf = self.buf[i + len(THINK_CLOSE):]
                    self.mode = "content"
                    self.decided = True
                    self.strip_nl = True
                    continue
                hold = _partial_suffix(self.buf, THINK_CLOSE)
                head = self.buf[:len(self.buf) - hold]
                keep = len(head) - len(head.rstrip("\n"))  # trailing newline run may end the reasoning
                emit = head[:len(head) - keep]
                if emit:
                    ev.append(("reasoning", emit))
                self.buf = self.buf[len(emit):]
                return ev
            # content mode
            if self.pending_close:
                i = self.buf.find(THINK_CLOSE)
                if i >= 0:
                    head, self.buf = self.buf[:i], self.buf[i + len(THINK_CLOSE):]
                    self.pending_close = False
                    self.strip_nl = True
                    if head:
                        ev.append(("content", head))
                    continue
                hold = _partial_suffix(self.buf, THINK_CLOSE)
                emit = self.buf[:len(self.buf) - hold]
                if emit:
                    ev.append(("content", emit))
                self.buf = self.buf[len(emit):]
                return ev
            if self.strip_nl:
                self.buf = self.buf.lstrip("\n")
                if self.buf.startswith(THINK_CLOSE):  # duplicate </think> markers do not leak
                    self.buf = self.buf[len(THINK_CLOSE):]
                    continue
                if not self.buf or THINK_CLOSE.startswith(self.buf):
                    return ev
                self.strip_nl = False
            if not self.decided:
                s = self.buf.lstrip()
                if s.startswith(THINK_OPEN):
                    self.buf = s[len(THINK_OPEN):]
                    self.mode = "reasoning"
                    self.decided = True
                    self.r_start = False
                    continue
                if THINK_OPEN.startswith(s):  # empty / whitespace only / a partial tag: undecided
                    return ev
                self.decided = True
            if self.buf:
                ev.append(("content", self.buf))
                self.buf = ""
            return ev

    def flush(self):
        ev = []
        if self.buf:
            if self.mode == "reasoning":
                if not (self.r_start and THINK_OPEN.startswith(self.buf)):
                    ev.append(("reasoning", self.buf))
            elif self.pending_close:
                if not THINK_CLOSE.startswith(self.buf):  # a held partial </think> is dropped; other text cannot be here
                    ev.append(("content", self.buf))
            elif not self.strip_nl:
                ev.append(("content", self.buf))
            elif self.buf.lstrip("\n") and not THINK_CLOSE.startswith(self.buf.lstrip("\n")):
                ev.append(("content", self.buf.lstrip("\n")))
            self.buf = ""
        return ev


class OutputPipeline:
    def __init__(self, tok, start_reasoning, stop_strings=(), stop_ids=(), tools=None, forced_prefix=None, parallel=True):
        """tools: {name: OpenAI function dict} enables the tool-call parser. forced_prefix: the forced tool_choice prompt
        suffix (seen by the parser as already generated). parallel=False: `done` after the first complete call."""
        self.detok = IncrementalDetokenizer(tok)
        # a tokenizer object may name its own stages (qwen4_moe: server/toolparse_q4m.py); without the attributes
        # these are the classes below
        self.split = getattr(tok, "splitter_cls", ReasoningSplitter)(start_reasoning)
        self.tools = None
        if tools is not None:
            self.tools = getattr(tok, "tool_parser_cls", ToolCallParser)(tools, self.split.force_content, parallel)
            if forced_prefix:
                self.tools.prime(forced_prefix)
        self.stop_strings = [s for s in stop_strings if s]
        self.hold = max((len(s) for s in self.stop_strings), default=1) - 1
        self.stop_ids = set(int(x) for x in stop_ids)
        self.pend = ""  # stop-scanner holdback
        self.completion_tokens = 0
        self.reasoning_tokens = 0
        self.token_ids = []
        self.stopped = None  # matched stop string
        self.eos = False
        self.finished = False

    @property
    def done(self):
        return self.stopped is not None or self.eos or (self.tools is not None and self.tools.done)

    @property
    def tool_calls(self):
        return 0 if self.tools is None else self.tools.calls

    def _split(self, text):
        ev = self.split.feed(text)
        return self.tools.feed(ev) if self.tools is not None and ev else ev

    def _scan(self, text):
        """Stop-string stage; returns the events of the released text."""
        if not self.stop_strings:
            return self._split(text)
        self.pend += text
        best = None
        for s in self.stop_strings:
            i = self.pend.find(s)
            if i >= 0 and (best is None or i < best[0]):
                best = (i, s)
        if best is not None:
            i, s = best
            ev = self._split(self.pend[:i])
            self.pend = ""
            self.stopped = s
            return ev + [("stop_string", s)]
        cut = len(self.pend) - self.hold
        if cut <= 0:
            return []
        out, self.pend = self.pend[:cut], self.pend[cut:]
        return self._split(out)

    def feed(self, ids):
        ev = []
        for t in ids:
            if self.done:
                break
            t = int(t)
            self.completion_tokens += 1
            self.token_ids.append(t)
            if self.split.mode == "reasoning":
                self.reasoning_tokens += 1
            if t in self.stop_ids:
                self.eos = True
                break
            text = self.detok.push([t])
            if text:
                ev += self._scan(text)
                if self.tools is not None and self.tools.done:
                    break
        return ev

    def finish(self, engine_finish):
        """engine_finish: the Session finish_reason ("stop", "length", "cancelled", "error")."""
        if self.finished:
            return []
        self.finished = True
        ev = []
        if self.stopped is None:
            rest = self.detok.flush()
            if rest:
                ev += self._scan(rest)
            if self.stopped is None and self.pend:
                ev += self._split(self.pend)
                self.pend = ""
        tail = self.split.flush()
        if self.tools is not None:
            ev += self.tools.feed(tail) if tail else []
            ev += self.tools.flush(self.stopped is not None or self.eos or engine_finish == "stop")
        else:
            ev += tail
        if engine_finish == "error":
            reason = "error"
        elif self.tool_calls:
            reason = "tool_calls"
        elif self.stopped is not None or self.eos or engine_finish == "stop":
            reason = "stop"
        elif engine_finish == "length":
            reason = "length"
        else:
            reason = engine_finish or "stop"
        ev.append(("finish", reason))
        return ev
