#!/usr/bin/env python3
"""Expert-union analysis of the BG id log (bg_measure.py ids): measured batched unions and unions of offline combinations of solo cycles."""
import json
import sys

import numpy as np

path = sys.argv[1]
raw = np.fromfile(path, dtype=np.int32)
recs = []
i = 0
while i < len(raw):
    h = raw[i:i + 12]
    assert h[0] == 0x42474944, (i, h[0])
    kind, rows, n = int(h[1]), int(h[2]), int(h[3])
    T = [int(x) for x in h[8:8 + n]]
    i += 12
    ids = raw[i:i + 40 * rows * 8].reshape(40, rows, 8)
    i += 40 * rows * 8
    recs.append(dict(kind=kind, rows=rows, n=n, T=T, ids=ids))

# segment into runs
runs = []
for r in recs:
    new = not runs or runs[-1][0]["kind"] != r["kind"] or runs[-1][0]["n"] != r["n"] or (r["kind"] == 0 and r["rows"] == 2 and runs[-1][-1]["rows"] > 2)
    if new:
        runs.append([r])
    else:
        runs[-1].append(r)
log = json.load(open(sys.argv[2]))["log"] if len(sys.argv) > 2 else None
print("records", len(recs), "runs", len(runs), "log entries", len(log) if log else None)
for k, run in enumerate(runs):
    rs = [x["rows"] for x in run]
    print(k, log[k] if log and k < len(log) else "", "kind", run[0]["kind"], "n", run[0]["n"], "cycles", len(run), "rows hist", {v: rs.count(v) for v in sorted(set(rs))})


def union_sizes(rows_list):
    """rows_list: list of arrays [40][t_i][8] (one per sequence) -> per-layer union size [40]"""
    a = np.concatenate(rows_list, axis=1).reshape(40, -1)
    return np.array([len(np.unique(a[L])) for L in range(40)])


out = {}
# measured batched unions
for k, run in enumerate(runs):
    if run[0]["kind"] == 1:
        full = [x for x in run if all(t == max(run[-1]["T"]) for t in x["T"])] or run
        u = np.array([union_sizes([x["ids"]]) for x in full])
        lab = f"measured batch n={run[0]['n']} rows={full[0]['rows']} ({(log[k][1] if log else '')})"
        out[lab] = (float(u.mean()), len(full))
        print(f"{lab:55s} mean union per layer {u.mean():6.2f}  (cycles {len(full)})")

# offline: solo K = 2 (T = 3) runs and K = 3 (T = 4) runs of the 4 prompts, per mode
for mode_i, mode in enumerate(["greedy", "sampled"]):
    solo3, solo4 = [], []
    for k, run in enumerate(runs):
        if not log or log[k][0] != "solo" or log[k][1] != mode:
            continue
        cyc = [x["ids"] for x in run if x["rows"] == (log[k][3] + 1)]
        (solo3 if log[k][3] == 2 else solo4).append(cyc)
    if len(solo3) < 4:
        continue
    for src, T in ((solo3, 3), (solo4, 4)):
        nc = min(len(c) for c in src)
        for nseq in (1, 2, 3, 4):
            for t in range(1, T + 1):
                us = []
                for c in range(nc):
                    for off in range(4):  # rotate which prompts form the group
                        grp = [src[(off + j) % 4][c][:, :t, :] for j in range(nseq)]
                        us.append(union_sizes(grp).mean())
                lab = f"{mode} offline {nseq} seq x {t} rows (from T={T} solo cycles)"
                out[lab] = (float(np.mean(us)), nc)
                print(f"{lab:55s} mean union per layer {np.mean(us):6.2f}  (cycles {nc})")
    # mixed: 4 sequences with 3,3,2 / 2 x 4
json.dump(out, open(path + ".json", "w"), indent=1)
