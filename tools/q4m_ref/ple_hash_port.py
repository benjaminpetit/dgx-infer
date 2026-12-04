"""Pure-Python port of HF-moe `_build_layer_multipliers` / `_find_nth_prime_after` / head offsets
(third_party/ref_qwen4/transformers/.../qwen4_moe/modeling_qwen4_moe.py:750-830), for the PLE hash buffer check."""
import math

MASK64 = (1 << 64) - 1
GAMMA = 0x9E3779B97F4A7C15
M1 = 0xBF58476D1CE4E5B9
M2 = 0x94D049BB133111EB
PRIME_1 = 10007


def splitmix64(v):
    v = (v + GAMMA) & MASK64
    v = ((v ^ (v >> 30)) * M1) & MASK64
    v = ((v ^ (v >> 27)) * M2) & MASK64
    return (v ^ (v >> 31)) & MASK64


def layer_multipliers(vocab, ngram_size, ple_layer_index, seed):
    max_long = (1 << 63) - 1
    half_bound = max(1, (max_long // max(vocab, 1)) // 2)
    base = seed + PRIME_1 * ple_layer_index
    out = []
    for i in range(ngram_size):
        v = (base + GAMMA * (i + 1)) & MASK64
        out.append(2 * (splitmix64(v) % half_bound) + 1)
    return out


def is_prime(v):
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    for d in range(3, math.isqrt(v) + 1, 2):
        if v % d == 0:
            return False
    return True


def nth_prime_after(start, count):
    p = start
    for _ in range(count):
        p += 1
        while not is_prime(p):
            p += 1
    return p


def head_tables(base, nheads, ple_layer_index=0):
    sizes, offs, tot = [], [], 0
    for h in range(nheads):
        s = nth_prime_after(base - 1, ple_layer_index * nheads + h + 1)
        sizes.append(s)
        offs.append(tot)
        tot += s
    return sizes, offs, tot


def check(t, mult, offs, sizes, seed=1234):
    ng = t["ngram_size"]
    heads = (ng - 1) * t["heads_per_ngram"]
    wm = layer_multipliers(t["vocab_size"], ng, 0, seed)
    ws, wo, tot = head_tables(t["ngram_vocab_size_base"], heads, 0)
    if [int(x) for x in mult] != wm:
        return f"multipliers {mult} != port {wm}"
    if list(sizes) != ws:
        return f"head sizes {sizes} != port {ws}"
    if list(offs) != wo:
        return f"head offsets {offs} != port {wo}"
    div = t["make_ngram_vocab_size_divisible_by"]
    padded = math.ceil(tot / div) * div
    if padded != 128 * 1250028:
        return f"padded table rows {padded} != 160003584"
    return True
