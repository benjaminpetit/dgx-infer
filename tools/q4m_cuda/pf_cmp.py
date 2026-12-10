#!/usr/bin/env python3
"""PF: bitwise comparison of two pf_prof.py JSON files (digest = KV rows + MTP KV + GDN state + PLE history, DFlash ring hash, greedy tokens) per prompt length;
`speed` / `ab` files (rows with n, digest, ring, toks) and `digest` files alike. Exit 1 on any difference.
usage: pf_cmp.py A.json B.json"""
import json
import sys


def rows(p):
    d = json.load(open(p))
    return {r["n"]: r for r in d["rows"] if "n" in r}


def main():
    a, b = rows(sys.argv[1]), rows(sys.argv[2])
    bad = 0
    for n in sorted(set(a) & set(b)):
        ra, rb = a[n], b[n]
        same = ra.get("digest") == rb.get("digest") and ra.get("ring") == rb.get("ring") and ra.get("toks") == rb.get("toks")
        bad += not same
        print(f"n={n:7d} digest {'==' if ra.get('digest') == rb.get('digest') else '!='} ring {'==' if ra.get('ring') == rb.get('ring') else '!='} "
              f"tokens {'==' if ra.get('toks') == rb.get('toks') else '!='}  {'PASS' if same else 'FAIL'}")
    only = set(a) ^ set(b)
    if only:
        print("lengths only in one file:", sorted(only))
    print("RESULT", "FAIL" if bad else "PASS", f"({len(set(a) & set(b))} lengths)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
