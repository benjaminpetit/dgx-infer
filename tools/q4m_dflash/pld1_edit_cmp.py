#!/usr/bin/env python3
"""Paired comparison of two pld_edit_tasks.py result files (PLD off = A, PLD on = B, same build, greedy: the trajectories must be identical, so wall time compares directly).
usage: pld1_edit_cmp.py A.json B.json"""
import collections
import json
import sys

A = {(r["task"], r["config"]): r for r in json.load(open(sys.argv[1])) if r.get("status") == 200}
B = {(r["task"], r["config"]): r for r in json.load(open(sys.argv[2])) if r.get("status") == 200}
keys = sorted(set(A) & set(B))
same = sum(1 for k in keys if A[k]["completion_tokens"] == B[k]["completion_tokens"] and A[k]["turns"] == B[k]["turns"] and A[k]["ok_edits"] == B[k]["ok_edits"])
print(f"{len(keys)} paired trajectories; identical (turns, completion tokens, applied edits): {same}")
grp = collections.defaultdict(lambda: [0.0, 0.0, 0, 0])
for k in keys:
    for g in ("all", k[1], A[k]["kind"]):
        x = grp[g]
        x[0] += A[k]["wall_s"]
        x[1] += B[k]["wall_s"]
        x[2] += A[k]["completion_tokens"]
        x[3] += 1
for g, (wa, wb, tok, n) in sorted(grp.items()):
    print(f"{g:16s} n={n:3d} tokens={tok:6d}  wall A {wa:7.1f} s ({tok / wa:6.1f} tok/s)  wall B {wb:7.1f} s ({tok / wb:6.1f} tok/s)  speed B/A {100 * (wa / wb - 1):+.1f} %")
per = sorted(100 * (A[k]["wall_s"] / B[k]["wall_s"] - 1) for k in keys)
if per:
    print(f"per trajectory B/A: min {per[0]:+.1f} %, median {per[len(per) // 2]:+.1f} %, max {per[-1]:+.1f} %")
