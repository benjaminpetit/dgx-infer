#!/usr/bin/env python3
"""Per-cycle anatomy of a DFlash2 speculative cycle from an nsys report (docs/qwen4_profile2.md). Uses the sqlite export, NVTX ranges cycleN,
critical-path shares (end - max(start, latest earlier end)). usage: prof2_nsys_df.py REP [--json OUT] [--top 40] [--committed J,tag]"""
import argparse, collections, json, os, re, sqlite3, statistics, subprocess
NSYS = "/usr/local/cuda-13.0/bin/nsys"

def export(rep):
    db = re.sub(r"\.nsys-rep$", ".sqlite", rep)
    if not os.path.exists(db) or os.path.getmtime(db) < os.path.getmtime(rep):
        subprocess.run([NSYS, "export", "--type", "sqlite", "--force-overwrite", "true", "-o", db, rep], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return db

def short(n):
    n = re.sub(r"^void ", "", n).replace("q4m::<unnamed>::", "").replace("q4m::", "")
    m = re.match(r"([A-Za-z0-9_]+)(<[^(]*>)?\(", n)
    return n[:50] if not m else m.group(1) + (m.group(2) or "").replace("(int)", "").replace("(bool)", "")

def classify(ks):
    """ks: list of (start,end,short,gx,gy,gz,bx,regs). returns phase list, role list"""
    n = len(ks); nm = [k[2] for k in ks]; base = [s.split("<")[0] for s in nm]
    ph, cur = [], "verify"
    for i, b in enumerate(base):
        if b == "argmax_rows_kernel": ph.append("verify"); cur = "accept+replay+commit"; continue
        if b == "spec_accept_kernel": cur = "accept+replay+commit"
        if b == "spec_commit_kernel": ph.append("accept+replay+commit"); cur = "drafter query pass"; continue
        ph.append("drafter ctx step" if (cur == "verify" and b.startswith("df_")) else cur)
    # tap HC pairs: runs of >= 3 consecutive (rhc_down, rhc_up_mix) pairs: the middle pair is the duplicate tap pair
    tap = set(); i = 0
    while i < n:
        if base[i] == "rhc_down_kernel":
            j = i
            while j + 1 < n and base[j] == "rhc_down_kernel" and base[j + 1] == "rhc_up_mix_kernel" and j + 2 < n and base[j + 2] == "rhc_down_kernel": j += 2
            # j is now the last pair start of the run
            runpairs = (j - i) // 2 + 1
            if runpairs >= 2 and ph[i] == "verify": tap.add(i); tap.add(i + 1)
            i = j + 2
        else: i += 1
    out = []
    dfseen_fc = False
    for i, (s, b) in enumerate(zip(nm, base)):
        nx = base[i + 1] if i + 1 < n else ""; pv = base[i - 1] if i else ""
        g = ks[i]; gy = g[4]
        if b in ("spec_prep_kernel", "embed_rows_kernel"): r = "ctl/embed"
        elif b == "rhc_down_kernel": r = "DFlash tap HC (5 extra pairs)" if i in tap else "HC down+inject"
        elif b == "rhc_up_mix_kernel": r = "DFlash tap HC (5 extra pairs)" if i in tap else "HC up+mix"
        elif b == "rgemv_kernel":
            if "2048" in s:
                if nx == "rgdn_conv_kernel": r = "GDN in-proj GEMV"
                elif nx == "attn_prep_kernel": r = "QSA in-proj GEMV"
                elif nx == "rmoe_topk_kernel": r = "router+shared-gate GEMV"
                elif nx == "rple_gate_kernel": r = "PLE GEMV"
                elif nx == "argmax_rows_kernel": r = "lm_head GEMV (verify)"
                elif nx.startswith("df_top16"): r = "drafter head GEMV (65536 rows)"
                else: r = "GEMV 2048 other"
            else:
                r = "GDN out_proj GEMV" if pv == "rgnorm_rows_kernel" else ("QSA o_proj GEMV" if pv == "rquant_rows_kernel" else "GEMV 4096 other")
        elif b == "rgnorm_rows_kernel": r = "GDN gated-norm rows"
        elif b == "rquant_rows_kernel": r = "QSA o_proj quant rows"
        elif b == "rgdn_conv_kernel": r = "GDN conv"
        elif b == "rgdn_rec_kernel": r = "GDN replay (after accept)" if ph[i] != "verify" else "GDN recurrence"
        elif b == "rmoe_topk_kernel": r = "MoE top-k+union"
        elif b == "rmoe_gate_up_kernel": r = "MoE gate/up"
        elif b == "rmoe_down_nv_kernel": r = "MoE down+combine"
        elif b == "attn_prep_kernel": r = "QSA prep"
        elif b == "qsa_select_kernel": r = "QSA select"
        elif b == "attn_split_kernel": r = "QSA attn split"
        elif b == "attn_combine_kernel": r = "QSA attn combine"
        elif b in ("ple_lookup_kernel", "rple_gate_kernel", "rple_conv_kernel"): r = "PLE other"
        elif b == "argmax_rows_kernel": r = "argmax rows"
        elif b == "spec_accept_kernel": r = "accept"
        elif b == "spec_commit_kernel": r = "commit"
        elif b == "df_gemv_fp8_kernel":
            if ph[i] == "drafter ctx step":
                r = "dr ctx fc GEMV" if gy == 512 else "dr ctx K/V GEMV"
            else:
                r = {640: "dr qkv GEMV", 3072: "dr gate/up GEMV"}.get(gy, None) or ("dr o_proj GEMV" if pv == "df_attn_comb_kernel" else "dr down GEMV")
        elif b == "df_gemv_kernel": r = "dr bf16 GEMV (conv-kp / selector)"
        elif b == "df_attn_part_kernel": r = "dr attn part"
        elif b == "df_attn_comb_kernel": r = "dr attn combine"
        elif b == "df_rope_kernel": r = "dr rope+KV store"
        elif b in ("df_rmsnorm_kernel", "df_embed_kernel", "df_conv_kernel"): r = "dr norm/conv/embed"
        elif b in ("df_top16_part_kernel", "df_top16_merge_kernel"): r = "dr top-16"
        elif b == "df_walk_kernel": r = "dr walk"
        else: r = "other:" + b[:24]
        out.append(r)
    return ph, out

def union_len(iv):
    iv = sorted(iv); tot, (cs, ce) = 0, iv[0]
    for s, e in iv[1:]:
        if s > ce: tot += ce - cs; cs, ce = s, e
        else: ce = max(ce, e)
    return tot + ce - cs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rep"); ap.add_argument("--json", default=""); ap.add_argument("--top", type=int, default=45)
    ap.add_argument("--committed", default="", help="driver json,tag: committed_per_cycle to split full / partial accept")
    ap.add_argument("--skip", type=int, default=2)
    a = ap.parse_args()
    con = sqlite3.connect(export(a.rep))
    ks = [(s, e, short(v), gx, gy, gz, bx, rg) for s, e, v, gx, gy, gz, bx, rg in con.execute(
        "select k.start,k.end,s.value,k.gridX,k.gridY,k.gridZ,k.blockX,k.registersPerThread from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.demangledName order by k.start")]
    nv = [r for r in con.execute("select start,end,text from NVTX_EVENTS where text is not null order by start") if re.match(r"cycle\d+$", r[2] or "")]
    api = con.execute("select r.start,r.end,s.value from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on s.id=r.nameId order by r.start").fetchall()
    committed = None
    if a.committed:
        jf, tag = a.committed.split(",")
        committed = json.load(open(jf))[tag]["committed_per_cycle"]; T = json.load(open(jf))[tag]["K"] + 1
    cyc = []
    for ci, (s, e, _) in enumerate(nv):
        st = [k for k in ks if s <= k[0] < e]
        if not st: continue
        ph, rl = classify(st)
        t0, t1 = st[0][0], max(k[1] for k in st)
        run = t0; crit = []
        for k in st:
            c = max(0, k[1] - max(k[0], run)); run = max(run, k[1]); crit.append(c)
        busy = union_len([(k[0], k[1]) for k in st])
        calls = [(x[2], x[1] - x[0]) for x in api if s <= x[0] < e]
        cyc.append(dict(i=ci, n=len(st), wall=t1 - t0, busy=busy, host=e - s, ssum=sum(k[1] - k[0] for k in st), ph=ph, rl=rl, crit=crit, st=st, calls=calls,
                        full=(committed is not None and ci < len(committed) and committed[ci] == T)))
    # NVTX cycle i of the driver corresponds to committed[i]; the sqlite ranges are in order
    cyc = cyc[a.skip:]
    for c in cyc:
        pass
    med = lambda f, cs=cyc: statistics.median(f(c) for c in cs)
    res = dict(rep=os.path.basename(a.rep), cycles=len(cyc))
    print(f"{os.path.basename(a.rep)}: {len(cyc)} cycles (first {a.skip} dropped); launches {med(lambda c: c['n']):.0f}")
    M = lambda f: med(f) / 1e6  # noqa: E731
    print(f"GPU wall (first to last kernel) median {M(lambda c: c['wall']):.2f} ms | busy {M(lambda c: c['busy']):.2f} | gaps {M(lambda c: c['wall'] - c['busy']):.3f} ms | sum of durations {M(lambda c: c['ssum']):.2f} | host call (NVTX range) {M(lambda c: c['host']):.2f} ms")
    res.update(wall_ms=med(lambda c: c["wall"]) / 1e6, busy_ms=med(lambda c: c["busy"]) / 1e6, host_ms=med(lambda c: c["host"]) / 1e6, sum_ms=med(lambda c: c["ssum"]) / 1e6, n=med(lambda c: c["n"]))
    # host gap: end of GPU of cycle i -> start of cycle i+1
    gaps = []
    for x, y in zip(cyc, cyc[1:]):
        if y["i"] == x["i"] + 1: gaps.append((y["st"][0][0] - max(k[1] for k in x["st"])) / 1e3)
    if gaps: print(f"gap last kernel of cycle -> first kernel of next: median {statistics.median(gaps):.0f} us (min {min(gaps):.0f}, max {max(gaps):.0f})"); res["gap_us"] = statistics.median(gaps)
    # API calls in cycle
    apis = collections.defaultdict(list)
    for c in cyc:
        d = collections.defaultdict(float)
        for nme, dur in c["calls"]: d[nme] += dur
        for k_, v in d.items(): apis[k_].append(v)
    print("runtime API per cycle (host time, median us): " + ", ".join(f"{k_} {statistics.median(v) / 1e3:.0f}" for k_, v in sorted(apis.items(), key=lambda kv: -statistics.median(kv[1]))[:6]))
    def agg(cs):
        phs, rls = collections.defaultdict(float), collections.defaultdict(lambda: [0, 0.0, 0.0])
        for c in cs:
            for p, r, cr, k in zip(c["ph"], c["rl"], c["crit"], c["st"]):
                phs[p] += cr
                e = rls[(p, r)]; e[0] += 1; e[1] += cr; e[2] += k[1] - k[0]
        n = len(cs)
        return {p: v / n / 1e6 for p, v in phs.items()}, {k_: (v[0] / n, v[1] / n / 1e6, v[2] / n / 1e6) for k_, v in rls.items()}
    for label, cs in [("all", cyc)] + ([("full accept", [c for c in cyc if c["full"]]), ("partial accept", [c for c in cyc if not c["full"]])] if committed else []):
        if not cs: continue
        phs, rls = agg(cs)
        print(f"--- {label} ({len(cs)} cycles): phase ms (critical path) ---")
        for p, v in phs.items(): print(f"  {p:24s} {v:7.3f}")
        res.setdefault("phases", {})[label] = phs
        res.setdefault("roles", {})[label] = {f"{p}|{r}": dict(n=v[0], ms=v[1], dur_ms=v[2]) for (p, r), v in rls.items()}
        if label == "all":
            tot = sum(phs.values())
            print(f"{'phase':22s} {'role':34s} {'n':>6s} {'ms/cyc':>8s} {'%':>5s} {'us/launch':>9s} {'dur us/launch':>13s}")
            for (p, r), v in sorted(rls.items(), key=lambda kv: -kv[1][1])[:a.top]:
                print(f"{p:22s} {r:34s} {v[0]:6.1f} {v[1]:8.3f} {100 * v[1] * 1e6 / (tot * 1e6):5.1f} {v[1] * 1e3 / max(v[0], 1e-9):9.1f} {v[2] * 1e3 / max(v[0], 1e-9):13.1f}")
    if a.json: json.dump(res, open(a.json, "w"), indent=1, default=float)

if __name__ == "__main__":
    main()
