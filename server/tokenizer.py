"""Tokenizer wrapper (HF `tokenizers`) and the incremental detokenizer (vLLM prefix / read offset algorithm)."""
import json
import os
import threading
from array import array
from collections import OrderedDict

from tokenizers import Tokenizer

SPLIT_TOKEN = "<|im_start|>"


class Tok:
    def __init__(self, model_dir):
        self.tk = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        cfg_path = os.path.join(model_dir, "tokenizer_config.json")
        self.config = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}

        def spec(name):
            v = self.config.get(name)
            if isinstance(v, dict):
                v = v.get("content")
            return v

        self.bos_token = spec("bos_token")
        self.eos_token = spec("eos_token")
        self.pad_token = spec("pad_token")
        self.unk_token = spec("unk_token")
        self.additional_special_tokens = self.config.get("additional_special_tokens", [])
        # H1/D7: every cache is built here, not lazily on first use, so encode_chat / token_bytes are safe to call from
        # worker threads (asyncio.to_thread) without a first-call race
        self._seg = OrderedDict()  # piece text -> array('i') ids, LRU
        self._seg_tokens = 0
        self._seg_lock = threading.Lock()
        added = list(self.tk.get_added_tokens_decoder().values())
        self._split_ok = self.token_to_id(SPLIT_TOKEN) is not None and any(
            t.content == SPLIT_TOKEN and t.special and not t.normalized and not t.lstrip and not t.rstrip
            and not t.single_word for t in added)
        self._added = {t.content for t in added}
        bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        self._u2b = {chr(c): b for b, c in zip(bs, cs)}

    def encode(self, text):
        return self.tk.encode(text, add_special_tokens=False).ids

    def encode_chat(self, text):
        """encode(text) for a rendered chat prompt, through a per-message cache (8.7.4: about 160 ms for a 128K prompt
        otherwise). The text is split before every <|im_start|>: a special added token (not normalized, no strip), which the
        tokenizer splits out before normalization and pre-tokenization, so the ids of the pieces concatenate to the ids of
        the whole. The pieces the cache does not hold (a new turn, mostly) are encoded in one parallel batch."""
        if not self._split_ok or len(text) < 4096:
            return self.encode(text)
        parts = text.split(SPLIT_TOKEN)
        pieces = [parts[0]] + [SPLIT_TOKEN + p for p in parts[1:]]
        pieces = [p for p in pieces if p]
        with self._seg_lock:
            got = [self._seg.get(p) for p in pieces]
            for p, g in zip(pieces, got):
                if g is not None:
                    self._seg.move_to_end(p)
        miss = [i for i, g in enumerate(got) if g is None]
        if miss:
            enc = self.tk.encode_batch([pieces[i] for i in miss], add_special_tokens=False)
            with self._seg_lock:
                for i, e in zip(miss, enc):
                    got[i] = array("i", e.ids)
                    if len(pieces[i]) >= 256 and pieces[i] not in self._seg:  # small pieces are cheaper than a lookup
                        self._seg[pieces[i]] = got[i]
                        self._seg_tokens += len(got[i])
                while self._seg_tokens > self.SEG_CACHE_TOKENS and self._seg:
                    _, v = self._seg.popitem(last=False)
                    self._seg_tokens -= len(v)
        out = []
        for g in got:
            out.extend(g)
        return out

    SEG_CACHE_TOKENS = 1 << 20  # about 4 MB of ids plus the piece texts (about 4 MB)

    def decode(self, ids):
        return self.tk.decode(list(ids), skip_special_tokens=False)

    def token_to_id(self, s):
        return self.tk.token_to_id(s)

    def id_to_token(self, i):
        return self.tk.id_to_token(i)

    def token_bytes(self, i):
        """7.4 logprobs: (text, utf-8 bytes) of one token. Byte-level BPE pieces map back to their raw bytes (a piece that is
        part of a multi-byte character decodes with U+FFFD in `text`); added / special tokens use their content."""
        piece = self.tk.id_to_token(int(i))
        if piece is None:
            return "", []
        if piece in self._added or any(ch not in self._u2b for ch in piece):
            raw = piece.encode("utf-8")
        else:
            raw = bytes(self._u2b[ch] for ch in piece)
        return raw.decode("utf-8", errors="replace"), list(raw)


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
