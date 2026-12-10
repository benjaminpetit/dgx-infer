#!/usr/bin/env python3
"""Per-kernel-class summary of an nsys prefill capture (docs/qwen4_profile.md section 4): wall, busy, idle gaps (split into small < 20 us and large),
critical-path time per kernel class and per kernel name, MoE prefill vs GEMM share. usage: prof_nsys_prefill.py REP [--top 40] [--json OUT]"""
import argparse
import collections
import json
import os
import re
import sqlite3
import subprocess

NSYS = "/usr/local/cuda-13.0/bin/nsys"

CLASSES = [
    ("MoE experts (grouped GEMM)", r"pg_moe|moe_.*gemm|moe_tiles|moe_grouped|pf_moe|moe_gate|moe_down|moe_up"),
    ("MoE finalize/quant/route", r"moe_|route|topk|combine|finalize"),
    ("HC", r"(^|_)hc|hc_"),
    ("GDN core (recurrence/chunk)", r"gdn|chunk_|delta|recur"),
    ("QSA attention", r"attn|flash|splitk|sparse"),
    ("QSA select/indexer", r"select|index|sel_"),
    ("GEMM (dense proj)", r"gemm|mma|cutlass|proj"),
    ("quant / norm / elementwise", r"quant|norm|rope|silu|mul|copy|cast|add|embed"),
]


def short(n):
    n = re.sub(r"^void ", "", n).replace("q4m::<unnamed>::", "").replace("q4m::", "")
    m = re.match(r"([A-Za-z0-9_:]+)(<[^(]*>)?\(", n)
    return (m.group(1) + (m.group(2) or "")) if m else n[:70]


def role(names, i):
    n = names[i]
    prv = names[i - 1] if i else ""
    nxt = names[i + 1] if i + 1 < len(names) else ""
    m = re.match(r"pg_kernel<\(int\)(\d), \(int\)(\d), \(int\)(\d+), \(int\)(\d)>", n)
    if m:
        af, wm, bm, epi = (int(x) for x in m.groups())
        if epi == 3:
            return "HC mix (up + mix GEMM)"
        if epi == 5:
            return "attn out_proj (GDN/QSA, combine)"
        if epi == 4:
            return "MoE shared gate/up (SwiGLU)"
        if epi == 0 and af == 1:
            return "attn in-proj (GDN/QSA qkv..., MXFP8)"
        if epi == 0 and bm == 64:
            return "small BF16 GEMM (GDN b/a etc.)"
        if epi == 0:
            if prv.startswith("rms_kernel"):
                return "HC down (GEMM, split-K 4)"
            if nxt.startswith("router_kernel"):
                return "router + shared-gate GEMM"
            if prv.startswith("pg_kernel<(int)0, (int)0, (int)128, (int)4>"):
                return "MoE shared down"
            return "BF16 GEMM other"
    if n.startswith("rms_kernel"):
        return "HC rms-norm (xn)"
    if n.startswith("pg_splitk_reduce"):
        return "split-K reduce (HC down)"
    if n.startswith("pg_moe_kernel<(bool)1"):
        return "MoE routed gate/up (grouped NVFP4 GEMM)"
    if n.startswith("pg_moe_kernel<(bool)0"):
        return "MoE routed down (grouped NVFP4 GEMM)"
    if n.startswith("moe_finalize"):
        return "MoE finalize (weighted sum + combine)"
    if n.startswith(("moe_quant", "moe_tiles", "moe_inv", "router_kernel", "cub::")):
        return "MoE route / quant / sort"
    if n.startswith(("gdn_chunk", "gdn_prep", "gdn_conv", "gdn_hist")):
        return "GDN core: " + n.split("<")[0]
    if n.startswith("gated_rmsnorm"):
        return "GDN gated norm"
    if n.startswith("attn_prefill"):
        return "QSA attention (prefill)"
    if n.startswith(("long_select", "long_pf_score", "pfq_select", "qsa_compress")):
        return "QSA select / indexer"
    if n.startswith("qsa_prepare"):
        return "QSA prepare (rope, norm, cache write)"
    if n.startswith("ple_") or n.startswith("embed"):
        return "PLE / embed"
    return "other: " + n.split("<")[0][:30]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rep")
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    db = a.rep.replace(".nsys-rep", ".sqlite")
    if not os.path.exists(db) or os.path.getmtime(db) < os.path.getmtime(a.rep):
        subprocess.run([NSYS, "export", "--type", "sqlite", "--force-overwrite", "true", "-o", db, a.rep], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    con = sqlite3.connect(db)
    ks = con.execute("select k.start,k.end,s.value,k.gridX*k.gridY*k.gridZ from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.demangledName order by k.start").fetchall()
    try:
        nv = con.execute("select start,end,text from NVTX_EVENTS where text is not null").fetchall()
    except sqlite3.OperationalError:
        nv = []  # PF: captures without NVTX
    t0, t1 = ks[0][0], max(k[1] for k in ks)
    wall = t1 - t0
    run = ks[0][0]
    csum = collections.defaultdict(lambda: [0, 0.0])
    nsum = collections.defaultdict(lambda: [0, 0.0, 0.0])
    busy = 0.0
    gaps_small = gaps_big = 0.0
    n_big = 0
    big = []
    names = [short(k[2]) for k in ks]
    for i, k in enumerate(ks):
        c = max(0, k[1] - max(k[0], run))
        if k[0] > run:
            g = k[0] - run
            if g < 20000:
                gaps_small += g
            else:
                gaps_big += g
                n_big += 1
                big.append((g, i))
        run = max(run, k[1])
        busy += c
        nm = names[i]
        rl = role(names, i)
        csum[rl][0] += 1
        csum[rl][1] += c
        nsum[nm][0] += 1
        nsum[nm][1] += c
        nsum[nm][2] += k[1] - k[0]
    print(f"{os.path.basename(a.rep)}: {len(ks)} kernels, nvtx {sorted({r[2] for r in nv})[:3]}, wall {wall / 1e6:.1f} ms, busy {busy / 1e6:.1f} ms ({100 * busy / wall:.1f} %), "
          f"idle gaps <20us: {gaps_small / 1e6:.2f} ms, >=20us: {gaps_big / 1e6:.2f} ms in {n_big} gaps")
    big.sort(reverse=True)
    print("largest gaps (us):", [round(g / 1e3) for g, _ in big[:8]], " after kernels:", [short(ks[i - 1][2])[:28] for _, i in big[:3]])
    print(f"{'role':44s} {'ms':>9s} {'%':>6s} {'launches':>9s}")
    out = dict(rep=os.path.basename(a.rep), wall_ms=wall / 1e6, busy_ms=busy / 1e6, gap_small_ms=gaps_small / 1e6, gap_big_ms=gaps_big / 1e6, n_big=n_big, classes={}, kernels=[])
    for c, (n, t) in sorted(csum.items(), key=lambda kv: -kv[1][1]):
        print(f"{c:44s} {t / 1e6:9.1f} {100 * t / busy:6.1f} {n:9d}")
        out["classes"][c] = dict(ms=t / 1e6, pct=100 * t / busy, n=n)
    print(f"{'kernel':72s} {'ms':>8s} {'%':>5s} {'n':>6s} {'mean us':>8s}")
    for nm, (n, t, d) in sorted(nsum.items(), key=lambda kv: -kv[1][1])[:a.top]:
        print(f"{nm[:72]:72s} {t / 1e6:8.1f} {100 * t / busy:5.1f} {n:6d} {d / n / 1e3:8.1f}")
        out["kernels"].append(dict(name=nm, ms=t / 1e6, n=n, mean_us=d / n / 1e3))
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
