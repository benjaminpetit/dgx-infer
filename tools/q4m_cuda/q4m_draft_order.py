#!/usr/bin/env python3
"""Speed hunt: frequency-ordered draft vocabulary for the qwen4_moe drafter (server/draft_order_q4m.bin).

The drafter scores only `draft_vocab` rows of the lm_head. Without an order file these are the first N token ids; with it they are the N most
frequent tokens of a text corpus (gathered into a contiguous copy of the lm_head rows at load). Only the proposals change: the verify is exact.

Corpus = files under --corpus LABEL=DIR[:GLOB,GLOB..] (each label gets the same total weight, so a large code tree does not swamp prose), plus
--ids-json files (lists of generated token ids, e.g. from q4m_spec_bench outputs; label "gen"). Every 10th file is held out and used only for the
coverage report. Order = the control tokens the model emits (added tokens of the tokenizer), then the corpus tokens by weight, then the remaining
ids in id order (the old behaviour for the tail).

File format (little endian): magic "DGXIDVO1", u32 vocab, u32 n, n x u32 token ids.
usage (box, CPU only, in the build image): python3 tools/q4m_cuda/q4m_draft_order.py --model /model --out server/draft_order_q4m.bin \
          --corpus code=/usr/lib/python3.12:*.py --corpus docs=/src/docs:*.md ..."""
import argparse
import fnmatch
import json
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
VOCAB = 248320
MAGIC = b"DGXIDVO1"


def files_of(spec, max_bytes):
    d, _, globs = spec.partition(":")
    globs = globs.split(",") if globs else ["*"]
    out, tot = [], 0
    for root, dirs, names in os.walk(d):
        dirs.sort()
        for n in sorted(names):
            if any(fnmatch.fnmatch(n, g) for g in globs):
                p = os.path.join(root, n)
                try:
                    sz = os.path.getsize(p)
                except OSError:
                    continue
                if 200 < sz < 2_000_000:
                    out.append(p)
                    tot += sz
                    if tot > max_bytes:
                        return out
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=65536)
    ap.add_argument("--corpus", action="append", default=[])
    ap.add_argument("--ids-json", action="append", default=[], help="JSON file with lists of token ids anywhere inside (label gen)")
    ap.add_argument("--gen-weight", type=float, default=2.0)
    ap.add_argument("--max-mb", type=float, default=24.0)
    a = ap.parse_args()
    from server.model_select import make_tok
    tok = make_tok(a.model)
    enc = tok.tk_data
    w = np.zeros(VOCAB, np.float64)
    held = {}
    for spec in a.corpus:
        label, _, rest = spec.partition("=")
        fs = files_of(rest, a.max_mb * 1e6)
        cnt = np.zeros(VOCAB, np.int64)
        hc = np.zeros(VOCAB, np.int64)
        for i in range(0, len(fs), 64):
            texts = []
            for p in fs[i:i + 64]:
                try:
                    texts.append(open(p, encoding="utf-8", errors="strict").read())
                except (OSError, UnicodeError):
                    texts.append("")
            for j, e in enumerate(enc.encode_batch(texts)):
                ids = np.asarray(e.ids, np.int64)
                if ids.size == 0:
                    continue
                np.add.at(hc if (i + j) % 10 == 9 else cnt, ids, 1)
        tot = int(cnt.sum())
        print(f"corpus {label}: {len(fs)} files, {tot} tokens, {int((cnt > 0).sum())} distinct; held out {int(hc.sum())} tokens", flush=True)
        if tot:
            w += cnt / tot
        held[label] = hc
    gen = np.zeros(VOCAB, np.int64)

    def walk(x):
        if isinstance(x, list):
            if x and all(isinstance(v, int) for v in x):
                if len(x) >= 8:
                    np.add.at(gen, np.asarray([v for v in x if 0 <= v < VOCAB], np.int64), 1)
            else:
                for v in x:
                    walk(v)
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)

    for p in a.ids_json:
        walk(json.load(open(p)))
    if gen.sum():
        print(f"gen: {int(gen.sum())} tokens, {int((gen > 0).sum())} distinct", flush=True)
        w += a.gen_weight * gen / gen.sum()
    specials = [i for i in range(248044, 248077)]
    seen = np.zeros(VOCAB, bool)
    order = []
    for t in specials:
        order.append(t)
        seen[t] = True
    by_w = np.argsort(-w, kind="stable")
    for t in by_w:
        if w[t] <= 0 or len(order) >= a.n:
            break
        if not seen[t]:
            order.append(int(t))
            seen[t] = True
    n_corpus = len(order)
    t = 0
    while len(order) < a.n:
        if not seen[t]:
            order.append(t)
            seen[t] = True
        t += 1
    order = np.asarray(order, np.uint32)
    assert len(set(order.tolist())) == a.n and int(order.max()) < VOCAB
    with open(a.out, "wb") as f:
        f.write(MAGIC + struct.pack("<II", VOCAB, a.n) + order.tobytes())
    print(f"wrote {a.out}: {a.n} ids ({n_corpus} from the corpus / specials, {a.n - n_corpus} filled in id order)")
    # coverage on the held-out files: share of tokens inside the first N ids (old) and inside the first N of the order (new)
    for label, hc in list(held.items()) + ([("gen (in-sample)", gen)] if gen.sum() else []):
        tot = max(1, int(hc.sum()))
        row = []
        for n in (16384, 32768, 49152, 65536):
            if n > a.n:
                continue
            row.append(f"N={n}: ids {hc[:n].sum() / tot:.4f} -> ordered {hc[order[:n]].sum() / tot:.4f}")
        print(f"coverage {label}: " + "; ".join(row))


if __name__ == "__main__":
    main()
