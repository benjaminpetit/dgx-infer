"""The incremental detokenizer (vLLM prefix / read offset algorithm); the tokenizer itself is server/tokenizer_q4m.py."""


class IncrementalDetokenizer:
    """push(ids) returns the newly completed text; text that ends in an incomplete UTF-8 sequence (U+FFFD) is held back.
    Never feed it stop-id tokens. flush() returns the remainder (it may contain U+FFFD)."""

    def __init__(self, tok):
        self.tok = tok
        self.ids = []
        self.p = 0  # prefix offset
        self.r = 0  # read offset

    def push(self, ids):
        out = []
        for i in ids:
            self.ids.append(int(i))
            prefix = self.tok.decode(self.ids[self.p:self.r])
            full = self.tok.decode(self.ids[self.p:])
            if len(full) > len(prefix) and not full.endswith("�"):
                out.append(full[len(prefix):])
                self.p, self.r = self.r, len(self.ids)
        return "".join(out)

    def flush(self):
        if self.r >= len(self.ids):
            return ""
        prefix = self.tok.decode(self.ids[self.p:self.r])
        full = self.tok.decode(self.ids[self.p:])
        self.p = self.r = len(self.ids)
        return full[len(prefix):]
