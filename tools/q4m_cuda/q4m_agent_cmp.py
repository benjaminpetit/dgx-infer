#!/usr/bin/env python3
"""Paired comparison of q4m_agent_long.py results of two drafters: usage q4m_agent_cmp.py A_label:a1.json,a2.json B_label:b1.json,b2.json
Pairs rows by (prompt, rep) over the windows in order (window i of A with window i of B: same salt, same prompts, same seeds); requests with a completion
shorter than 150 tokens (a tool call right away, decode window too short) are dropped from both sides."""
import json
import statistics as st
import sys


def load(spec):
    lab, fs = spec.split(":")
    wins = [json.load(open(f))["rows"] for f in fs.split(",")]
    return lab, wins


def main():
    (la, wa), (lb, wb) = load(sys.argv[1]), load(sys.argv[2])
    pairs = []
    for ra, rb in zip(wa, wb):
        ib = {(r["prompt"], r["rep"]): r for r in rb}
        for r in ra:
            o = ib.get((r["prompt"], r["rep"]))
            if o and r["completion"] >= 150 and o["completion"] >= 150 and r["decode_tok_s"] > 0 and o["decode_tok_s"] > 0:
                pairs.append((r["prompt"], r["prompt_tokens"], r["decode_tok_s"], o["decode_tok_s"]))
    print(f"{len(pairs)} pairs; {la} vs {lb}")
    print("| prompt | prompt tokens | n | %s median tok/s | %s median tok/s | %s / %s |" % (la, lb, la, lb))
    print("|---:|---:|---:|---:|---:|---:|")
    for p in sorted({x[0] for x in pairs}):
        xs = [x for x in pairs if x[0] == p]
        a, b = st.median(x[2] for x in xs), st.median(x[3] for x in xs)
        print(f"| {p} | {xs[0][1]} | {len(xs)} | {a:.1f} | {b:.1f} | {a / b - 1:+.1%} |")
    for lo, hi in ((0, 10 ** 9), (0, 32000), (32000, 10 ** 9)):
        xs = [x for x in pairs if lo <= x[1] < hi]
        if xs:
            r = [x[2] / x[3] - 1 for x in xs]
            print(f"prompt tokens [{lo}, {hi}): n {len(xs)}  {la} median {st.median(x[2] for x in xs):.1f}  {lb} median {st.median(x[3] for x in xs):.1f}  "
                  f"paired change median {st.median(r):+.1%} mean {st.mean(r):+.1%}  ({la} faster in {sum(1 for v in r if v > 0)}/{len(r)})")


if __name__ == "__main__":
    main()
