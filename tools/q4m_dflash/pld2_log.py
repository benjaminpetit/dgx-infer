#!/usr/bin/env python3
"""Sums the PLD2 counters of the per-request lines of a server log (`pld[live cyc=.. acc=.. full=.. zero=.. flush=.. trans=.. mtpcyc=.. kh=k1/../k7]` and `cycles=NsoloMbatch`):
PLD cycles, accepted drafts, PLD -> MTP transitions, MTP cycles, the K histogram of the MTP cycles (auto-K check, PLD on against off), solo / batched cycle share.
usage: pld2_log.py SERVER_LOG [SERVER_LOG ...]"""
import re
import sys

for path in sys.argv[1:]:
    cyc = acc = trans = mtp = req = solo = batch = full = zero = 0
    kh = [0] * 7
    for ln in open(path, errors="replace"):
        m = re.search(r"cycles=(\d+)solo\+(\d+)batch", ln)
        if m:
            solo += int(m.group(1))
            batch += int(m.group(2))
        m = re.search(r"live cyc=(\d+)(?: acc=(\d+) full=(\d+) zero=(\d+) flush=\d+ trans=(\d+))? mtpcyc=(\d+) kh=([\d/]+)", ln)
        if m:
            req += 1
            cyc += int(m.group(1))
            acc += int(m.group(2) or 0)
            full += int(m.group(3) or 0)
            zero += int(m.group(4) or 0)
            trans += int(m.group(5) or 0)
            mtp += int(m.group(6))
            for i, v in enumerate(m.group(7).split("/")):
                kh[i] += int(v)
    tk = sum(kh) or 1
    print(f"{path}: requests with counters {req}; PLD cycles {cyc} (accepted {acc}, full {full}, none {zero}), PLD->MTP transitions {trans}; MTP cycles {mtp}; "
          f"K histogram {[round(v / tk, 3) for v in kh]} (mean K {sum((i + 1) * v for i, v in enumerate(kh)) / tk:.3f}); solo cycles {solo}, batched cycles {batch}, "
          f"batched share {100.0 * batch / max(1, solo + batch):.1f} %")
