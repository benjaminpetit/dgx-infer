#!/usr/bin/env python3
"""Summarise one .nsys-rep of the qwen4_moe engine (docs/qwen4_profile.md). Exports it to sqlite (nsys export), splits the capture into steps /
cycles (NVTX range "cycleN", else a marker kernel), assigns every kernel a ROLE (GEMV kernels by the kernel that follows / precedes them in
stream order) and, for speculative cycles, a PHASE (verify / accept+replay+commit / drafter catch-up / chain steps), and prints per step:
wall, busy (union of kernel intervals), sum of kernel durations, gaps (wall - busy), PDL overlap (sum - busy), launches.
Time per kernel is the CRITICAL-PATH share: end - max(start, latest end of the kernels before it). With PDL a kernel starts while its predecessor
still runs, so its raw duration includes the wait; the shares add up to the busy time. Raw durations are printed as "dur".
Runs on the host (no GPU).  usage: prof_nsys_report.py REP [--marker embed_tok] [--top 30] [--json OUT] [--dump N]"""
import argparse
import collections
import json
import os
import re
import sqlite3
import statistics
import subprocess

NSYS = "/usr/local/cuda-13.0/bin/nsys"


def export(rep):
    db = re.sub(r"\.nsys-rep$", ".sqlite", rep)
    if not os.path.exists(db) or os.path.getmtime(db) < os.path.getmtime(rep):
        subprocess.run([NSYS, "export", "--type", "sqlite", "--force-overwrite", "true", "-o", db, rep], check=True, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
    return db


def short(n):
    n = re.sub(r"^void ", "", n)
    n = n.replace("q4m::<unnamed>::", "")
    m = re.match(r"([A-Za-z0-9_]+)(<[^(]*>)?\(", n)
    if not m:
        return n[:60]
    return m.group(1) + (m.group(2) or "")


def roles(names):
    """role label for every kernel of a step (list of short names in stream order)"""
    n = len(names)
    out = []
    for i, s in enumerate(names):
        prv = names[i - 1] if i else ""
        nxt = names[i + 1] if i + 1 < n else ""
        base = s.split("<")[0]
        if base in ("gemv_kernel", "rgemv_kernel"):
            if re.match(r"r?gdn", nxt):
                r = "GDN in-proj GEMV (qkv,z,b,a)"
            elif nxt.startswith("attn_prep"):
                r = "QSA in-proj GEMV (q,k,v,idx)"
            elif "moe_topk" in nxt:
                r = "router+shared-gate GEMV"
            elif nxt.startswith("ple_") or nxt.startswith("rple_"):
                r = "PLE key/value GEMV"
            elif nxt in ("step_end_kernel", "argmax_rows_kernel") or nxt.startswith("argmax"):
                r = "lm_head GEMV"
            elif "draft_pick" in nxt:
                r = "drafter lm_head (draft vocab)"
            elif "4096" in s or "4097" in s:
                r = "GDN out_proj" if re.match(r"r?gdn", prv) or prv.startswith("rgnorm_rows") else ("QSA o_proj" if prv.startswith("attn_") or prv.startswith("rquant_rows") else "o_proj")
            elif nxt.startswith("mtp_") or nxt.startswith("r") and prv.startswith("mtp_"):
                r = "drafter fc GEMV"
            else:
                r = "GEMV other"
        elif base in ("hc_down_kernel", "rhc_down_kernel"):
            r = "HC down+inject"
        elif base in ("hc_up_mix_kernel", "rhc_up_mix_kernel"):
            r = "HC up+mix"
        elif base in ("gdn_step_kernel", "rgdn_rec_kernel"):
            r = "GDN recurrence"
        elif base == "rgdn_conv_kernel":
            r = "GDN conv"
        elif base in ("moe_topk_kernel", "rmoe_topk_kernel"):
            r = "MoE top-k"
        elif base == "rmoe_union_kernel":
            r = "MoE union"
        elif base in ("rquant_rows_kernel", "rgnorm_rows_kernel"):
            r = "o_proj / out_proj input quant (once per row)"
        elif base in ("moe_gate_up_kernel", "rmoe_gate_up_kernel"):
            r = "MoE gate/up"
        elif base == "rmoe_requant_kernel":
            r = "MoE requant"
        elif base in ("moe_down_combine_kernel", "rmoe_down_nv_kernel", "rmoe_down_bf_kernel"):
            r = "MoE down+combine"
        elif base == "attn_prep_kernel":
            r = "QSA prep"
        elif base == "qsa_select_kernel":
            r = "QSA select"
        elif base in ("attn_split_kernel", "attn_combine_kernel"):
            r = "QSA attention split/combine"
        elif base.startswith("ple_") or base.startswith("rple_"):
            r = "PLE"
        elif base in ("argmax_rows_kernel", "spec_accept_kernel", "spec_commit_kernel", "step_end_kernel"):
            r = "argmax/accept/commit/step_end"
        elif base == "draft_pick_kernel":
            r = "draft pick"
        else:
            r = "ctl/embed/other:" + base[:24]
        out.append(r)
    return out


def phases(names):
    """phase per kernel for a speculative cycle; all 'step' for a plain decode step"""
    if not any(s.startswith("spec_prep") for s in names):
        return ["step"] * len(names)
    ph, cur, chain = [], "verify", 0
    seen_argmax = False
    for s in names:
        b = s.split("<")[0]
        if b == "argmax_rows_kernel":
            cur, seen_argmax = "accept+replay+commit", True
        elif b == "mtp_catch_ctl_kernel":
            cur = "drafter catch-up"
        elif b == "mtp_chain_arm_kernel":
            cur = "chain arm"
        elif b == "mtp_chain_ctl_kernel":
            chain += 1
            cur = f"chain step {chain}"
        ph.append(cur)
    return ph


def union_len(iv):
    iv = sorted(iv)
    tot, (cs, ce) = 0, iv[0]
    for s, e in iv[1:]:
        if s > ce:
            tot += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    return tot + ce - cs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rep")
    ap.add_argument("--marker", default="")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--json", default="")
    ap.add_argument("--skip", type=int, default=1)
    ap.add_argument("--dump", type=int, default=0, help="print the kernel sequence of step 2 (first N kernels)")
    a = ap.parse_args()
    db = export(a.rep)
    con = sqlite3.connect(db)
    ks = con.execute("select k.start,k.end,s.value,k.gridX,k.blockX,k.registersPerThread from CUPTI_ACTIVITY_KIND_KERNEL k "
                     "join StringIds s on s.id=k.demangledName order by k.start").fetchall()
    nv = []
    try:
        nv = con.execute("select start,end,text from NVTX_EVENTS where text is not null order by start").fetchall()
    except sqlite3.Error:
        pass
    steps = []
    rng = [r for r in nv if re.match(r"cycle\d+$", r[2] or "")]
    if a.marker:
        idx = [i for i, k in enumerate(ks) if re.search(a.marker, k[2])]
        steps = [ks[i:(idx[j + 1] if j + 1 < len(idx) else len(ks))] for j, i in enumerate(idx)]
    elif rng:
        steps = [[k for k in ks if s <= k[0] < e] for s, e, _ in rng]
    else:
        steps = [ks]
    steps = [s for s in steps if s]
    print(f"{os.path.basename(a.rep)}: {len(ks)} kernels, {len(steps)} steps; nvtx {sorted({r[2] for r in nv if not re.match('cycle', r[2] or '')})[:3]}")
    stats, rolesum, phsum, namesum = [], collections.defaultdict(lambda: [0, 0, 0]), collections.defaultdict(lambda: [0, 0.0]), collections.defaultdict(lambda: [0, 0, 0])
    out = dict(rep=os.path.basename(a.rep), steps=[])
    for si, st in enumerate(steps):
        nm = [short(k[2]) for k in st]
        rl, ph = roles(nm), phases(nm)
        if a.dump and si == 2:
            for k, r, p, s in zip(st, rl, ph, nm):
                print(f"{(k[0] - st[0][0]) / 1e3:9.1f} {(k[1] - k[0]) / 1e3:8.1f}  {p:22s} {r:34s} {s} g{k[3]}")
        t0, t1 = st[0][0], max(k[1] for k in st)
        wall, ssum = t1 - t0, sum(k[1] - k[0] for k in st)
        busy = union_len([(k[0], k[1]) for k in st])
        run = st[0][0]
        crit = []
        for k in st:
            c = max(0, k[1] - max(k[0], run))
            run = max(run, k[1])
            crit.append(c)
        gaps = [max(0, st[i + 1][0] - max(x[1] for x in st[max(0, i - 4):i + 1])) for i in range(len(st) - 1)]
        row = dict(step=si, wall_us=wall / 1e3, busy_us=busy / 1e3, sum_us=ssum / 1e3, gap_us=(wall - busy) / 1e3, overlap_us=(ssum - busy) / 1e3, n=len(st),
                   gaps_gt2us=sum(1 for g in gaps if g > 2000), gap_total_gt2us=sum(g for g in gaps if g > 2000) / 1e3)
        out["steps"].append(row)
        if si >= a.skip or len(steps) <= a.skip:
            stats.append(row)
            for k, r, p, s, c in zip(st, rl, ph, nm, crit):
                rolesum[(p, r)][0] += 1
                rolesum[(p, r)][1] += c
                rolesum[(p, r)][2] += k[1] - k[0]
                phsum[p][0] += 1
                phsum[p][1] += c
                e = namesum[(r, s)]
                e[0] += 1
                e[1] += c
                e[2] += k[1] - k[0]
    n = len(stats)
    med = lambda f: statistics.median(r[f] for r in stats)  # noqa: E731
    print(f"per step (median of {n}): wall {med('wall_us'):.0f} us | busy {med('busy_us'):.0f} | sum of kernel durations {med('sum_us'):.0f} | gaps (wall-busy) {med('gap_us'):.1f} "
          f"({100 * med('gap_us') / med('wall_us'):.2f} %) | PDL overlap {med('overlap_us'):.0f} | launches {med('n'):.0f} | gaps >2us: {med('gaps_gt2us'):.0f} ({med('gap_total_gt2us'):.1f} us)")
    out["median"] = {f: med(f) for f in ("wall_us", "busy_us", "sum_us", "gap_us", "overlap_us", "n", "gaps_gt2us", "gap_total_gt2us")}
    tot = sum(v[1] for v in phsum.values())
    if len(phsum) > 1:
        print("phase                      us/step  % ")
        out["phases"] = {}
        for p, (c, t) in phsum.items():
            print(f"  {p:24s} {t / n / 1e3:9.1f} {100 * t / tot:5.1f}   ({c / n:.0f} kernels)")
            out["phases"][p] = dict(us=t / n / 1e3, n=c / n)
    print(f"{'phase':22s} {'role':34s} {'crit us/step':>12s} {'%':>5s} {'n/step':>7s} {'us/launch':>9s} {'dur us/launch':>13s}")
    out["roles"] = []
    for (p, r), (c, t, d) in sorted(rolesum.items(), key=lambda kv: -kv[1][1])[:a.top]:
        print(f"{p:22s} {r:34s} {t / n / 1e3:12.1f} {100 * t / tot:5.1f} {c / n:7.1f} {t / c / 1e3:9.2f} {d / c / 1e3:13.2f}")
        out["roles"].append(dict(phase=p, role=r, us_step=t / n / 1e3, pct=100 * t / tot, n_step=c / n, us_launch=t / c / 1e3, dur_launch=d / c / 1e3))
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
