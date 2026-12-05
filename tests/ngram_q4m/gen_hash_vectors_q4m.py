#!/usr/bin/env python3
"""Regenerates tests/ngram_q4m/hash_vectors_q4m.json: PLE n-gram row ids of the Qwen4-35B-A3B table from a literal pure-Python port of the
vLLM kernel (third_party/ref_qwen4/vllm_image/models_qwen4_exp/common/ops/ple.py::_ple_ngram_ids_kernel: shift 1 and 2, `crossed` rule at EOS,
heads 0-7 hash (t, t-1), heads 8-15 hash (t, t-1, t-2)) with the real multipliers / head layout derived by tools/q4m_ref/ple_hash_port.py
(vocab 248320, seed 1234, ngram_vocab_size_base 10,000,000, 16 heads, padded to 128 x 1,250,028 rows). The C++ unit test (ngram_tests) loads the
fixture and compares dgxi::ngram_q4m::hash_ids with it. `--check` regenerates and compares with the committed file. Pure Python, no numpy."""
import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools", "q4m_ref"))
import ple_hash_port as port  # noqa: E402

EOS = 248044
VOCAB = 248320
MASK = (1 << 64) - 1


def to_i64(x):
    x &= MASK
    return x - (1 << 64) if x >> 63 else x


def py_ids(toks, ctx, mult, sizes, offsets):
    """ids [T][16]; ctx = the two tokens before toks[0]."""
    seq = list(ctx) + list(toks)
    out = []
    for t in range(len(toks)):
        i = t + 2
        crossed = False
        sh = [seq[i]]
        for shift in (1, 2):
            cand = seq[i - shift]
            if crossed:
                cand = EOS
            crossed = crossed or (cand == EOS)
            sh.append(cand)
        row = []
        for h in range(16):
            ng = 2 if h < 8 else 3
            mixed = 0
            for j in range(ng):
                mixed ^= (sh[j] * mult[j]) & MASK
            m = to_i64(mixed)
            r = m % sizes[h]  # Python modulo takes the divisor's sign, like torch / the kernels
            row.append(r + offsets[h])
        out.append(row)
    return out


def build():
    mult = port.layer_multipliers(VOCAB, 3, 0, 1234)
    sizes, offsets, total = port.head_tables(10_000_000, 16, 0)
    padded = math.ceil(total / 512) * 512
    assert padded == 128 * 1250028, padded
    rng = random.Random(20261204)
    cases = []
    for n in (1, 2, 3, 7, 40):
        for ctx in ([EOS, EOS], [5, EOS], [EOS, 9], [100, 200]):
            for _ in range(3):
                toks = [rng.randrange(VOCAB) for _ in range(n)]
                for k in range(n):  # EOS inside the chunk exercises the crossed rule
                    if rng.random() < 0.2:
                        toks[k] = EOS
                cases.append({"ctx": ctx, "toks": toks, "ids": py_ids(toks, ctx, mult, sizes, offsets)})
    return {"eos": EOS, "mult": [int(m) for m in mult], "sizes": sizes, "offsets": offsets, "total_rows": total, "padded_rows": padded, "cases": cases}


if __name__ == "__main__":
    doc = build()
    path = os.path.join(HERE, "hash_vectors_q4m.json")
    if "--check" in sys.argv:
        old = json.load(open(path))
        assert old == doc, "hash_vectors_q4m.json differs from the Python port"
        print("hash_vectors_q4m.json matches the Python port")
    else:
        json.dump(doc, open(path, "w"))
        print("wrote", path, len(doc["cases"]), "cases, rows", doc["total_rows"], "padded", doc["padded_rows"])
