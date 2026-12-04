#!/usr/bin/env python3
"""Compare a re-run of a Q2 / Q3 gate json against the recorded one: failures per run, checks whose verdict flipped, and the largest value changes.
usage: q4m_regate_compare.py OLD.json NEW.json   (gates json with {"results": [{name, ok, rr...}]} or a plain list)"""
import json
import sys


def load(p):
    d = json.load(open(p))
    r = d["results"] if isinstance(d, dict) and "results" in d else d
    return {x["name"]: x for x in r if isinstance(x, dict) and "name" in x}


old, new = load(sys.argv[1]), load(sys.argv[2])
common = sorted(set(old) & set(new))
fo = sum(1 for n in common if not old[n].get("ok", True))
fn = sum(1 for n in common if not new[n].get("ok", True))
print(f"checks old {len(old)} new {len(new)} common {len(common)}; failures on the common set: old {fo}, new {fn}")
flip = [n for n in common if bool(old[n].get("ok", True)) != bool(new[n].get("ok", True))]
print(f"verdict flips: {len(flip)}")
for n in flip[:20]:
    print("  ", n, "old ok", old[n].get("ok"), "new ok", new[n].get("ok"), "rr", old[n].get("rr"), "->", new[n].get("rr"))
diff = []
for n in common:
    a, b = old[n].get("rr"), new[n].get("rr")
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        diff.append((abs(a - b), n, a, b))
diff.sort(reverse=True)
same = sum(1 for d in diff if d[0] == 0.0)
print(f"rr identical on {same} of {len(diff)} checks with an rr; largest changes:")
for d in diff[:5]:
    print("  ", d[1], d[2], "->", d[3])
