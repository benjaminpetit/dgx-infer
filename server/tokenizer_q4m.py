"""Tokenizer of qwen4_moe (docs/qwen4_plan.md 5.1).

The checkpoint ships no root tokenizer.json: the vocabulary is a tiktoken file read by a custom (trust_remote_code) tokenizer, and
an HF `tokenizers` file lives in tokenizer-compat/tokenizer.json (same vocabulary and pre-tokenizer regex, 248044 base tokens +
the 33 added tokens). Two Tokenizer objects are built from that one file:
  full : with the added tokens. Delimiter segments (protocol text) and raw text (/v1/completions) go through it.
  data : the same JSON with every added token removed, so `<think>` or `<|im_end|>` inside user text is ordinary BPE text. This
         is the reference encoder's allow_special=False (tiktoken `disallowed_special=()`), without tiktoken at runtime.
The chat route is encode_segments(): the reference encoder's segments, each tokenised on its own (the reference concatenates the
per-segment ids), so the result equals Qwen4Tokenizer.apply_chat_template(tokenize=True) and a user's control strings never
become control tokens. The per-segment cache is exact by construction (a segment's ids do not depend on its neighbours).
encode_chat(text) keeps the string route (rendered prompt, specials recognised) with the per-<|im_start|> split cache."""
import json
import os
import threading
from array import array
from collections import OrderedDict

from tokenizers import AddedToken, Tokenizer

SPLIT_TOKEN = "<|im_start|>"
VOCAB_SIZE = 248320  # the reference's hard-coded n_vocab: 248044 tiktoken ranks + 276 special / reserved slots
COMPAT_DIR = "tokenizer-compat"


def _tokenizer_dir(model_dir):
    """The directory with the HF tokenizer files: model_dir/tokenizer-compat, or model_dir itself when it has tokenizer.json."""
    d = os.path.join(model_dir, COMPAT_DIR)
    if os.path.exists(os.path.join(d, "tokenizer.json")):
        return d
    if os.path.exists(os.path.join(model_dir, "tokenizer.json")):
        return model_dir
    raise RuntimeError(f"no tokenizer.json in {d} or {model_dir}")


class Tok4:
    SEG_CACHE_TOKENS = 1 << 20  # about 4 MB of ids plus the piece texts (about 4 MB)
    SEG_CACHE_CHARS = 8 << 20  # review fixes (L6): the keys are the piece texts: bounded in characters too (a long run of one character is few tokens)
    MIN_CACHED_CHARS = 256  # smaller pieces are cheaper to encode than to look up
    MAX_CACHED_CHARS = SEG_CACHE_CHARS // 8  # review 3 (q10 M8): a piece above this is never cached (one 8 MiB piece used to evict the whole cache, itself included)

    def __init__(self, model_dir):
        d = _tokenizer_dir(model_dir)
        path = os.path.join(d, "tokenizer.json")
        self.tk = Tokenizer.from_file(path)
        # tiktoken's special slots run to 248319; the HF file names only the first 33 (up to 248076). The reference gives the rest
        # the name <|reserved_token_N|> and recognises it when allow_special is on: so does the full tokenizer here (appended in id
        # order, so the ids are the reference's). Only the full tokenizer; data text never sees them.
        n = self.tk.get_vocab_size(with_added_tokens=True)
        if n == 248077:
            self.tk.add_special_tokens([AddedToken(f"<|reserved_token_{i}|>", special=True, normalized=False)
                                        for i in range(n, VOCAB_SIZE)])
        with open(path, encoding="utf-8") as f:
            spec = json.load(f)
        spec["added_tokens"] = []
        self.tk_data = Tokenizer.from_str(json.dumps(spec))
        del spec
        cfg_path = os.path.join(d, "tokenizer_config.json")
        if not os.path.exists(cfg_path):
            cfg_path = os.path.join(model_dir, "tokenizer_config.json")
        self.config = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}

        def spec_tok(name):
            v = self.config.get(name)
            if isinstance(v, dict):
                v = v.get("content")
            return v

        self.bos_token = spec_tok("bos_token")
        self.eos_token = spec_tok("eos_token")
        self.pad_token = spec_tok("pad_token")
        self.unk_token = spec_tok("unk_token")
        self.additional_special_tokens = self.config.get("additional_special_tokens", [])
        self._seg = OrderedDict()  # (allow_special, text) -> array('i') ids, LRU; also the string route's pieces (flag None)
        self._seg_tokens = 0
        self._seg_chars = 0
        self._seg_lock = threading.Lock()
        added = list(self.tk.get_added_tokens_decoder().values())
        self._split_ok = self.token_to_id(SPLIT_TOKEN) is not None and any(
            t.content == SPLIT_TOKEN and t.special and not t.normalized and not t.lstrip and not t.rstrip
            and not t.single_word for t in added)
        self._added = {t.content for t in added}
        self._system_id = self.tk.encode("system", add_special_tokens=False).ids[0]  # the role token after <|im_start|> (one token)
        bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        self._u2b = {chr(c): b for b, c in zip(bs, cs)}
        # model-specific output stages, picked up by server/textstream.py:OutputPipeline
        from server.toolparse_q4m import Qwen4ReasoningSplitter, Qwen4ToolCallParser
        self.tool_parser_cls = Qwen4ToolCallParser
        self.splitter_cls = Qwen4ReasoningSplitter

    # ---- encoding
    def encode(self, text):
        """Raw text with the control strings recognised (the tokenizer's normal behaviour; /v1/completions)."""
        return self.tk.encode(text, add_special_tokens=False).ids

    def tokenize_segment(self, text, allow_special=False):
        """The reference Qwen4Tokenizer.tokenize_segment."""
        return (self.tk if allow_special else self.tk_data).encode(text, add_special_tokens=False).ids

    def encode_segments(self, segments):
        """segments: [(text, allow_special)] -> the concatenated ids, each segment tokenised on its own (token-exact against
        the reference encoder). Pieces of at least MIN_CACHED_CHARS characters go through an LRU cache; the misses of one
        call are encoded as parallel batches."""
        got = [None] * len(segments)
        miss = {True: [], False: []}
        with self._seg_lock:
            for i, (t, sp) in enumerate(segments):
                if not t:
                    got[i] = ()
                    continue
                if len(t) >= self.MIN_CACHED_CHARS:
                    g = self._seg.get((bool(sp), t))
                    if g is not None:
                        self._seg.move_to_end((bool(sp), t))
                        got[i] = g
                        continue
                miss[bool(sp)].append(i)
        for sp, idx in miss.items():
            if not idx:
                continue
            enc = (self.tk if sp else self.tk_data).encode_batch([segments[i][0] for i in idx], add_special_tokens=False)
            with self._seg_lock:
                for i, e in zip(idx, enc):
                    got[i] = array("i", e.ids)
                    t = segments[i][0]
                    if self.MIN_CACHED_CHARS <= len(t) <= self.MAX_CACHED_CHARS and (sp, t) not in self._seg:
                        self._seg[(sp, t)] = got[i]
                        self._seg_tokens += len(got[i])
                        self._seg_chars += len(t)
                while (self._seg_tokens > self.SEG_CACHE_TOKENS or self._seg_chars > self.SEG_CACHE_CHARS) and self._seg:
                    k, v = self._seg.popitem(last=False)
                    self._seg_tokens -= len(v)
                    self._seg_chars -= len(k[1])
        out = []
        for g in got:
            out.extend(g)
        return out

    def encode_chat(self, text):
        """encode(text) for a rendered chat prompt (control strings recognised), through the per-message cache. The text is
        split before every <|im_start|>: a special added token (not normalized, no strip) that the tokenizer splits out before
        pre-tokenization, so the ids of the pieces concatenate to the ids of the whole (tests/server/test_q4m_tokenizer.py
        checks it on adversarial text). Not the chat route of the server (that is encode_segments)."""
        if not self._split_ok or len(text) < 4096:
            return self.encode(text)
        parts = text.split(SPLIT_TOKEN)
        pieces = [parts[0]] + [SPLIT_TOKEN + p for p in parts[1:]]
        pieces = [p for p in pieces if p]
        with self._seg_lock:
            got = [self._seg.get((None, p)) for p in pieces]
            for p, g in zip(pieces, got):
                if g is not None:
                    self._seg.move_to_end((None, p))
        miss = [i for i, g in enumerate(got) if g is None]
        if miss:
            enc = self.tk.encode_batch([pieces[i] for i in miss], add_special_tokens=False)
            with self._seg_lock:
                for i, e in zip(miss, enc):
                    got[i] = array("i", e.ids)
                    if self.MIN_CACHED_CHARS <= len(pieces[i]) <= self.MAX_CACHED_CHARS and (None, pieces[i]) not in self._seg:
                        self._seg[(None, pieces[i])] = got[i]
                        self._seg_tokens += len(got[i])
                        self._seg_chars += len(pieces[i])
                while (self._seg_tokens > self.SEG_CACHE_TOKENS or self._seg_chars > self.SEG_CACHE_CHARS) and self._seg:
                    k, v = self._seg.popitem(last=False)
                    self._seg_tokens -= len(v)
                    self._seg_chars -= len(k[1])
        out = []
        for g in got:
            out.extend(g)
        return out

    def snap_points(self, ids, im_start_id, P=None):
        """7.3.5 snapshot points (server/gen.py:snap_points) for this model's prompt layout: the first turn is always the generated
        `Reasoning effort is set to X.` system turn (with the tools), the caller's own system message follows as a second system
        turn. b_sys is the end of the whole leading run of system turns (the start of the first other turn), b_hist the start of
        the last <|im_start|>; both floored to 64. Every boundary sits before an <|im_start|> control token, so the ids up to it
        equal the ids of the prefix rendered alone."""
        if im_start_id is None:
            return []
        P = len(ids) if P is None else P
        starts = [i for i, t in enumerate(ids) if t == im_start_id]
        bs = []
        sys_id = self._system_id
        for i in starts:
            if i + 1 >= len(ids) or ids[i + 1] != sys_id:
                bs.append(i)  # the first turn that is not a system turn
                break
        if starts:
            bs.append(starts[-1])
        return sorted({b // 64 * 64 for b in bs if 256 <= b // 64 * 64 < P})

    # ---- decoding (same contract as server/tokenizer.py:Tok)
    def decode(self, ids):
        return self.tk.decode(list(ids), skip_special_tokens=False)

    def token_to_id(self, s):
        return self.tk.token_to_id(s)

    def id_to_token(self, i):
        return self.tk.id_to_token(i)

    def token_bytes(self, i):
        """(text, utf-8 bytes) of one token; byte-level BPE pieces map back to raw bytes, added tokens use their content."""
        piece = self.tk.id_to_token(int(i))
        if piece is None:
            return "", []
        if piece in self._added or any(ch not in self._u2b for ch in piece):
            raw = piece.encode("utf-8")
        else:
            raw = bytes(self._u2b[ch] for ch in piece)
        return raw.decode("utf-8", errors="replace"), list(raw)
