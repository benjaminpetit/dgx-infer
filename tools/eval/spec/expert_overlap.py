#!/usr/bin/env python3
"""Benchmark M1: expert union across UNRELATED sequences.  CPU only, numpy only.

Reads the router top-10 ids of the vLLM-sourced goldens (<root>/<prompt>/c{0,1,2}/L%02d.router_topk_ids.npy; c0 = prefill
rows, c1 / c2 = the two recorded decode rows) and computes
  1. rho(T)  same-sequence overlap of consecutive rows,
  2. rho_x   row-level overlap |A n B| / 10 of two rows of unrelated prompts (per prompt-group pair, bootstrap CI),
  3. U(R,T)  mean distinct experts per layer for R unrelated sequences x T consecutive rows (and the same-prompt-far-apart case),
  4. bounds  independent uniform routing and independent routing with the measured per-expert popularity,
  5. sensitivity (think / nothink, code / prose / french, hot experts), decode rows,
  6. the cost model (t = D + R S + U m + extra rows) evaluated on the measured U.
Row selection: "content rows" are the prompt's own rows, i.e. without the chat-template prefix that is token-identical across
prompts (a shared prefix has identical routing, which would fake overlap) and without the template tail (from the last <|im_end|>).
Usage: python3 tools/eval/spec/expert_overlap.py --goldens <dir> [--json out.json] [--draws 4000]
"""
import argparse
import json
import os

import numpy as np

NL, NE, TOPK = 48, 512, 10
IM_END = 248046
MINROWS = 32
# prompt -> (group, kind).  p0/p0_nothink and p1/p1_nothink are the same user text; p3/p4 are the same story: one group each.
GROUPS = {"p0": "hello", "p0_nothink": "hello", "p1": "code", "p1_nothink": "code", "p2": "french", "p3": "prose", "p4": "prose"}
NOTHINK = {"p0_nothink", "p1_nothink"}
FULL = ["p0", "p1", "p2", "p0_nothink", "p1_nothink"]  # expert_union.py: all rows; p3/p4: the last 64 rows only


def load(root):
    m = json.load(open(os.path.join(root, "manifest.json")))
    P = {}
    for p in m["prompts"]:
        if p not in GROUPS:
            continue
        ids = [np.load(f"{root}/{p}/c0/L{L:02d}.router_topk_ids.npy") for L in range(NL)]
        dec = [np.stack([np.load(f"{root}/{p}/{c}/L{L:02d}.router_topk_ids.npy")[0] for L in range(NL)]) for c in ("c1", "c2")]
        tj = json.load(open(f"{root}/{p}/tokens.json"))
        toks = tj["input_ids"]
        P[p] = {"ids": np.stack(ids).astype(np.int16), "dec": np.stack(dec, 1).astype(np.int16), "toks": toks, "dec_toks": tj["output_ids"][:2]}  # ids [NL, n, 10]
        n = P[p]["ids"].shape[1]
        P[p]["toks"] = toks[-n:]
    # shared chat-template prefix per family (think / nothink): token-identical rows
    for fam in (set(P) - NOTHINK, set(P) & NOTHINK):
        full = [p for p in fam if P[p]["ids"].shape[1] == len(json.load(open(f"{root}/{p}/tokens.json"))["input_ids"])]
        lcp = 0
        if len(full) > 1:
            while all(len(P[p]["toks"]) > lcp for p in full) and len({P[p]["toks"][lcp] for p in full}) == 1:
                lcp += 1
        for p in fam:
            n = P[p]["ids"].shape[1]
            full_p = p in full
            t = P[p]["toks"]
            end = n - 1 - t[::-1].index(IM_END)  # index of the last <|im_end|>: template tail starts here
            lo = lcp if full_p else 0
            mask = np.zeros(n, bool)
            mask[lo:end] = True
            P[p]["content"] = mask
            P[p]["lcp"] = lo
    return P


def seqrho(P, Ts=range(2, 9)):
    """same-sequence rho(T), expert_union.py protocol: all rows of FULL prompts, last 64 rows of the others."""
    out = {}
    for T in Ts:
        s = c = 0
        pp = {}
        for p, d in P.items():
            ids = d["ids"] if p in FULL else d["ids"][:, -64:]
            n = ids.shape[1]
            if n < T:
                continue
            w = np.stack([ids[:, i:i + T].reshape(NL, -1) for i in range(n - T + 1)], 1)  # [NL, nw, T*10]
            w.sort(-1)
            u = 1 + (np.diff(w, axis=-1) != 0).sum(-1)
            s += u.sum()
            c += u.size
            pp[p] = float(1 - (u.mean() - 10) / (10 * (T - 1)))
        mu = s / c
        out[T] = {"union": float(mu), "rho": float(1 - (mu - 10) / (10 * (T - 1))), "per_prompt": pp}
    return out


def indicator(ids):  # [NL, n, 10] -> [NL, n, 512] float32
    X = np.zeros((ids.shape[0], ids.shape[1], NE), np.float32)
    np.put_along_axis(X, ids.astype(np.int64), 1.0, axis=-1)
    return X


def pools(P, include_template=False):
    """rows per prompt used for cross-sequence work: dict prompt -> (ids [NL, n, 10] of the selected consecutive rows, start offset)."""
    out = {}
    for p, d in P.items():
        m = d["content"] if not include_template else np.ones(len(d["content"]), bool)
        if include_template:
            m = np.arange(len(m)) >= d["lcp"]
        idx = np.nonzero(m)[0]
        out[p] = d["ids"][:, idx[0]:idx[-1] + 1] if len(idx) else d["ids"][:, :0]
    return out


def pool_tokens(P, include_template=False):
    out = {}
    for p, d in P.items():
        m = d["content"] if not include_template else np.arange(len(d["content"])) >= d["lcp"]
        idx = np.nonzero(m)[0]
        out[p] = np.array(d["toks"])[idx[0]:idx[-1] + 1] if len(idx) else np.zeros(0, int)
    return out


def token_split(rows, toks):
    """cross-group row pairs split by whether the two rows carry the same input token id."""
    names = [p for p in rows if rows[p].shape[1] > 0]
    X = {p: indicator(rows[p]).mean(0) for p in names}  # average over layers is not valid for overlap; recompute per layer below
    ssum = dsum = 0.0
    sn = dn = 0
    for a in names:
        for b in names:
            if GROUPS[a] >= GROUPS[b]:
                continue
            Xa, Xb = indicator(rows[a]), indicator(rows[b])
            O = np.einsum("lie,lje->ij", Xa, Xb) / TOPK / NL
            same = toks[a][:, None] == toks[b][None, :]
            ssum += O[same].sum()
            sn += same.sum()
            dsum += O[~same].sum()
            dn += (~same).sum()
    return {"same_token": ssum / max(sn, 1), "diff_token": dsum / max(dn, 1), "frac_same": sn / (sn + dn), "n_same": int(sn)}


def rho_x(P, rows, boot=300, seed=0):
    """Mean overlap fraction of row pairs from different groups.  Returns dict with group-pair matrix etc."""
    names = [p for p in rows if rows[p].shape[1] > 0]
    ov = {}  # prompt pair -> overlap matrix [na, nb] averaged over layers; per-layer in ovl
    X = {p: indicator(rows[p]) for p in names}
    ovl = {}
    for a in names:
        for b in names:
            ovl[(a, b)] = np.einsum("lie,lje->lij", X[a], X[b]) / TOPK  # [NL, na, nb]
    gp = {}
    for a in names:
        for b in names:
            if GROUPS[a] != GROUPS[b]:
                g = tuple(sorted((GROUPS[a], GROUPS[b])))
                gp.setdefault(g, []).append((a, b))
    gmat = {}
    for g, prs in gp.items():
        prs = [(a, b) for a, b in prs if a < b or True]
        tot = sum(ovl[(a, b)].sum(axis=(1, 2)) for a, b in prs)  # per layer
        cnt = sum(ovl[(a, b)].shape[1] * ovl[(a, b)].shape[2] for a, b in prs)
        gmat[g] = (tot / cnt, cnt)
    pooled_layer = sum(v[0] * v[1] for v in gmat.values()) / sum(v[1] for v in gmat.values())
    equal_layer = np.mean([v[0] for v in gmat.values()], axis=0)
    # bootstrap over rows (resample rows inside each prompt), statistic = equal-weighted mean over group pairs
    rng = np.random.default_rng(seed)
    Ol = {k: v.mean(0) for k, v in ovl.items()}
    stat = []
    for _ in range(boot):
        sel = {p: rng.integers(0, rows[p].shape[1], rows[p].shape[1]) for p in names}
        vals = []
        for g, prs in gp.items():
            t = c = 0.0
            for a, b in prs:
                M = Ol[(a, b)][np.ix_(sel[a], sel[b])]
                t += M.sum()
                c += M.size
            vals.append(t / c)
        stat.append(np.mean(vals))
    return {"pooled": float(pooled_layer.mean()), "equal": float(equal_layer.mean()), "per_layer_equal": equal_layer.tolist(),
            "groups": {"/".join(g): float(v[0].mean()) for g, v in gmat.items()}, "pairs_n": {"/".join(g): int(v[1]) for g, v in gmat.items()},
            "ci": [float(np.percentile(stat, 2.5)), float(np.percentile(stat, 97.5))], "ovl": ovl, "names": names}


def prompt_pair_matrix(R):
    names = R["names"]
    return {a: {b: float(R["ovl"][(a, b)].mean()) for b in names} for a in names}


# ---------------------------------------------------------------- U(R, T)
def windows(rows, T):
    return [(p, s) for p, r in rows.items() for s in range(r.shape[1] - T + 1)]


def union_count(ids):  # ids [NL, k] -> mean over layers of distinct
    s = np.sort(ids, axis=1)
    return 1 + (np.diff(s, axis=1) != 0).sum(1)


def sample_U(rows, R, T, mode, draws, rng, gap=16, only=None):
    """mode: 'distinct' R different groups; 'mixed' groups with replacement (same-prompt windows >= gap rows apart);
    'same' R windows of one prompt >= gap rows apart."""
    W = windows(rows, T)
    bygroup = {}
    for p, s in W:
        bygroup.setdefault(GROUPS[p], []).append((p, s))
    if mode == "same":
        cand = [p for p in rows if (only is None or p in only) and rows[p].shape[1] >= R * (T + gap)]
        if not cand:
            return None
    res = np.zeros((draws, NL))
    n = 0
    tries = 0
    while n < draws and tries < draws * 50:
        tries += 1
        if mode == "distinct":
            if len(bygroup) < R:
                return None
            gs = rng.choice(list(bygroup), R, replace=False)
            picks = [bygroup[g][rng.integers(len(bygroup[g]))] for g in gs]
        elif mode == "mixed":
            gs = rng.choice(list(bygroup), R, replace=True)
            picks = []
            ok = True
            for g in gs:
                pk = bygroup[g][rng.integers(len(bygroup[g]))]
                if any(q[0] == pk[0] and abs(q[1] - pk[1]) < T + gap for q in picks):
                    ok = False
                    break
                picks.append(pk)
            if not ok:
                continue
        else:
            p = cand[rng.integers(len(cand))]
            L = rows[p].shape[1]
            st = rng.integers(0, L - T + 1, R)
            sts = np.sort(st)
            if R > 1 and np.diff(sts).min() < T + gap:
                continue
            picks = [(p, s) for s in st]
        ids = np.concatenate([rows[p][:, s:s + T].reshape(NL, -1) for p, s in picks], 1).astype(np.int64)
        res[n] = union_count(ids)
        n += 1
    if n < draws:
        return None
    return res.mean(0)  # per layer mean over draws


def U_table(rows, Rs, Ts, draws, seed=1):
    rng = np.random.default_rng(seed)
    out = {}
    for mode in ("distinct", "mixed", "same"):
        for R in Rs:
            for T in Ts:
                if mode == "same" and R == 1:
                    continue
                u = sample_U(rows, R, T, mode, draws, rng)
                if u is not None:
                    out[(mode, R, T)] = u
    return out


# ---------------------------------------------------------------- bounds and hot experts
def freq(rows):
    """per layer, per expert inclusion probability of one content row (sums to 10)."""
    allr = np.concatenate([r for r in rows.values() if r.shape[1]], 1)
    n = allr.shape[1]
    f = np.zeros((NL, NE))
    for L in range(NL):
        f[L] = np.bincount(allr[L].reshape(-1).astype(np.int64), minlength=NE) / n
    return f, n


def bound_uniform(n):
    return NE * (1 - (1 - TOPK / NE) ** n)


def bound_skew(f, n):
    return float((1 - (1 - f) ** n).sum(1).mean())


def overlap_in_hot(rows, f, Hs=(8, 16, 32, 64)):
    """cross-group intersecting experts that lie in the layer's top-H experts: (1) by pooled frequency (includes the pair itself),
    (2) by the frequency of the THIRD group only (a hot set that transfers); also rho_x with that third-group hot set removed."""
    names = [p for p in rows if rows[p].shape[1] > 0]
    groups = sorted({GROUPS[p] for p in names})
    X = {p: indicator(rows[p]) for p in names}
    fg = {}
    for g in groups:
        r = np.concatenate([rows[p] for p in names if GROUPS[p] == g], 1)
        fg[g] = np.stack([np.bincount(r[L].reshape(-1).astype(np.int64), minlength=NE) / r.shape[1] for L in range(NL)])
    res = {}
    for H in Hs:
        inh = tot = pairs = 0.0
        i3 = t3 = c3 = 0.0
        for L in range(NL):
            hot = np.zeros(NE, np.float32)
            hot[np.argsort(-f[L])[:H]] = 1
            for a in names:
                for b in names:
                    if GROUPS[a] >= GROUPS[b]:
                        continue
                    O = X[a][L] @ X[b][L].T
                    tot += float(O.sum())
                    inh += float(((X[a][L] * hot) @ X[b][L].T).sum())
                    others = [g for g in groups if g not in (GROUPS[a], GROUPS[b])]
                    if others:
                        h3 = np.zeros(NE, np.float32)
                        h3[np.argsort(-np.mean([fg[g][L] for g in others], 0))[:H]] = 1
                        t3 += float(O.sum())
                        i3 += float(((X[a][L] * h3) @ X[b][L].T).sum())
                        c3 += O.size
        res[H] = {"hot_share_of_overlap": inh / tot, "uniform_share": H / NE, "third_group_share": i3 / max(t3, 1e-9),
                  "rho_cold_third": (t3 - i3) / max(c3, 1) / TOPK}
    return res


# ---------------------------------------------------------------- union model and cost model
def U_model41(rho, R, T, u1):
    """for each new sequence with own union u1, q = min(1, c U_existing / 512), c = rho 512 / 10."""
    c = rho * NE / TOPK
    U = u1
    for _ in range(R - 1):
        U = U + u1 * (1 - min(1.0, c * U / NE))
    return U


D_MS, M_MS, R_MS = 19.5, 0.706, 0.4
S_MS = 1.9  # per-sequence ms at 8K context (reproduces the 13.1 table)
EK = {0: 1.0, 1: 1.8, 2: 2.4, 3: 2.8}
DRAFT = {0: 0.0, 1: 5.0, 2: 11.0, 3: 16.0}  # batched drafter ms at R = 8 (13.1)
SYNC = 0.0


def cost(R, K, U, eff, S=S_MS, draft=None):
    rows = R * (K + 1)
    raw = D_MS + R * S + U * M_MS + (rows - R) * R_MS
    ver = raw / eff
    dr = DRAFT[K] if draft is None else draft
    cyc = ver + dr
    return {"rows": rows, "verify": ver, "draft": dr, "cycle": cyc, "agg": R * EK[K] / cyc * 1000, "per_user": EK[K] / cyc * 1000}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--goldens", required=True)
    ap.add_argument("--draws", type=int, default=3000)
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    P = load(a.goldens)
    print("prompts: " + ", ".join(f"{p}[{GROUPS[p]}] rows {d['ids'].shape[1]} content {int(d['content'].sum())} (lcp {d['lcp']})" for p, d in P.items()))
    res = {}

    # 1. same-sequence check
    sr = seqrho(P)
    print("\n== same-sequence rho(T)")
    for T, v in sr.items():
        print(f"T={T} union {v['union']:.2f} rho {v['rho']:.3f}   " + " ".join(f"{p}:{r:.2f}" for p, r in v["per_prompt"].items()))
    res["same_seq"] = {str(T): {k: v[k] for k in ("union", "rho")} for T, v in sr.items()}

    # 2. rho_x
    rows_all = pools(P)
    toks_all = pool_tokens(P)
    gcount = {}
    for p_, r_ in rows_all.items():
        gcount[GROUPS[p_]] = gcount.get(GROUPS[p_], 0) + r_.shape[1]
    small = {g for g, n in gcount.items() if n < MINROWS}
    rows = {p_: r_ for p_, r_ in rows_all.items() if GROUPS[p_] not in small}
    toks = {p_: t_ for p_, t_ in toks_all.items() if GROUPS[p_] not in small}
    print(f"content rows per group {gcount}; groups below {MINROWS} rows are excluded from rho_x / U: {sorted(small)}")
    res["group_rows"] = gcount
    f, nrows = freq(rows)
    Rx = rho_x(P, rows, a.boot)
    print(f"\n== rho_x, content rows ({nrows} rows), cross-group pairs")
    print(f"pooled over row pairs {Rx['pooled']:.4f}; equal weight per group pair {Rx['equal']:.4f}; bootstrap 95% CI (rows) {Rx['ci'][0]:.4f}-{Rx['ci'][1]:.4f}")
    for g, v in Rx["groups"].items():
        print(f"  {g:16s} {v:.4f}  ({Rx['pairs_n'][g]} row pairs)")
    pl = np.array(Rx["per_layer_equal"])
    print("  per layer (equal weight): min %.3f max %.3f; layers 0-11 %.3f 12-23 %.3f 24-35 %.3f 36-47 %.3f" % (pl.min(), pl.max(), *[pl[i:i + 12].mean() for i in (0, 12, 24, 36)]))
    pm = prompt_pair_matrix(Rx)
    print("  prompt x prompt mean overlap fraction (same group / same prompt entries are not unrelated):")
    nm = Rx["names"]
    print("  " + " " * 12 + " ".join(f"{b[:10]:>10s}" for b in nm))
    for x in nm:
        print("  " + f"{x:12s}" + " ".join(f"{pm[x][b]:10.3f}" for b in nm))
    res["rho_x"] = {k: v for k, v in Rx.items() if k not in ("ovl", "names", "per_layer_equal")}
    res["rho_x"]["per_layer_equal"] = Rx["per_layer_equal"]
    res["rho_x"]["prompt_matrix"] = pm
    # with the template rows
    rows_t = {p_: r_ for p_, r_ in pools(P, include_template=True).items() if GROUPS[p_] not in small}
    Rt = rho_x(P, rows_t, 50)
    print(f"  incl. template tail rows (not the shared prefix): pooled {Rt['pooled']:.4f} equal {Rt['equal']:.4f}")
    res["rho_x_with_template_tail"] = {"pooled": Rt["pooled"], "equal": Rt["equal"]}
    ts = token_split(rows, toks)
    print("  sensitivity to the share s of same-token row pairs in real decode streams (frequent tokens, structured output): "
          + " ".join(f"s={sv:.0%}: {(1 - sv) * ts['diff_token'] + sv * ts['same_token']:.3f}" for sv in (0.005, 0.02, 0.05, 0.10)))
    print(f"  by input-token identity: pairs with the SAME token {ts['same_token']:.3f} ({100 * ts['frac_same']:.1f}% of pairs), different tokens {ts['diff_token']:.3f}")
    res["token_split"] = ts
    # uniform
    print(f"  uniform independent routing: {TOPK / NE:.4f}; measured / uniform = {Rx['equal'] / (TOPK / NE):.2f}x")

    # think vs nothink: code rows of p1 (think) vs p1_nothink against french / prose rows
    def sub(names_):
        return {p: rows[p] for p in names_}
    sens = {}
    for lab, ns in (("think code (p1) vs french, prose", ["p1", "p2", "p3", "p4"]), ("nothink code (p1_nothink) vs french, prose", ["p1_nothink", "p2", "p3", "p4"])):
        r = rho_x(P, sub(ns), 20)
        sens[lab] = r["equal"]
    print("  sensitivity to template (code row set from p1 vs from p1_nothink, against french/prose rows): " + "; ".join(f"{k} {v:.4f}" for k, v in sens.items()))
    res["sens_template"] = sens
    kinds = {"code": Rx["groups"]}
    # 3. hot experts
    srt = -np.sort(-f, axis=1)
    top = {H: float(srt[:, :H].sum(1).mean() / TOPK) for H in (8, 16, 32, 64)}
    rm = float((f ** 2).sum(1).mean() / TOPK)
    unb = float(((f ** 2).sum(1) - (f * (1 - f)).sum(1) / (nrows - 1)).mean() / TOPK)
    print(f"\n== popularity skew (all content rows pooled, {nrows} rows)")
    print("  routing mass in the H hottest experts per layer (uniform = H/512): " + " ".join(f"H={H}: {v:.3f} ({H / NE:.3f})" for H, v in top.items()))
    oh = overlap_in_hot(rows, f)
    for H, v in oh.items():
        print(f"  H={H:3d}: pooled hot set: share of cross-group overlap inside it {v['hot_share_of_overlap']:.3f} (uniform {v['uniform_share']:.3f}); hot set taken from the THIRD group only: {v['third_group_share']:.3f}; rho_x without that hot set {v['rho_cold_third']:.4f}")
    res["hot"] = {"mass_top": top, "rho_from_marginals": rm, "rho_from_marginals_unbiased": unb, "overlap_in_hot": {str(H): v for H, v in oh.items()}}
    # experts never used
    never = float((f.sum(0) * 0 + (f == 0)).sum(1).mean())
    print(f"  experts never routed to in the sample (per layer mean): {never:.0f} of 512")

    # 4. U(R,T)
    Rs, Ts = (1, 2, 3, 4, 8), (1, 2, 4)
    ut = U_table(rows, Rs, Ts, a.draws)
    print("\n== U(R,T): mean distinct experts per layer (avg over 48 layers), draws=%d" % a.draws)
    print("  R x T rows = rows; bound_u = independent uniform routing; bound_s = independent routing with measured popularity")
    print(f"{'mode':9s} {'R':>2} {'T':>2} {'rows':>4} {'U':>7} {'bound_u':>8} {'bound_s':>8} {'U/bound_u':>9} {'U/bound_s':>9} {'model41@rho_x':>13}")
    rx = Rx["equal"]
    u1 = {T: ut[("distinct", 1, T)].mean() if ("distinct", 1, T) in ut else None for T in Ts}
    for key in sorted(ut, key=lambda k: (["distinct", "mixed", "same"].index(k[0]), k[1], k[2])):
        mode, R, T = key
        u = ut[key].mean()
        n = R * T
        bu, bs = bound_uniform(n * 1.0), bound_skew(f, n)
        mdl = U_model41(rx, R, T, u1[T]) if u1[T] else float("nan")
        print(f"{mode:9s} {R:>2} {T:>2} {n:>4} {u:7.2f} {bu:8.2f} {bs:8.2f} {u / bu:9.3f} {u / bs:9.3f} {mdl:13.2f}")
    res["U"] = {f"{m}|{R}|{T}": float(v.mean()) for (m, R, T), v in ut.items()}
    # R=1 reference is the same-sequence union of random content windows
    # effective rho_x implied by the measured U (invert the union model)
    from math import isfinite
    print("\n== effective rho_x implied by measured U via the 4.1 formula")
    for key in sorted(ut):
        mode, R, T = key
        if R < 2 or mode == "same":
            continue
        tgt = ut[key].mean()
        lo, hi = 0.0, 1.0
        for _ in range(50):
            mid = (lo + hi) / 2
            if U_model41(mid, R, T, u1[T]) > tgt:
                lo = mid
            else:
                hi = mid
        print(f"  {mode:9s} R={R} T={T}: U {tgt:.1f} -> rho_x_eff {lo:.3f}")
        res.setdefault("rho_eff", {})[f"{mode}|{R}|{T}"] = lo

    # decode rows
    Xd = {p_: indicator(P[p_]["dec"]) for p_ in P}  # [NL, 2, 512]
    sums = {"all": [0.0, 0], "diff": [0.0, 0]}
    gt = {}
    for p_ in P:
        for q_ in P:
            if GROUPS[p_] < GROUPS[q_]:
                O = np.einsum("lie,lje->ij", Xd[p_], Xd[q_]) / TOPK / NL
                same = np.array(P[p_]["dec_toks"])[:, None] == np.array(P[q_]["dec_toks"])[None, :]
                gt.setdefault((GROUPS[p_], GROUPS[q_]), []).append((O, same))
    allv = np.concatenate([np.concatenate([o.ravel() for o, _ in v]) for v in gt.values()])
    alls = np.concatenate([np.concatenate([s_.ravel() for _, s_ in v]) for v in gt.values()])
    print(f"\n== decode rows (c1, c2 = first two generated tokens of each of the {len(P)} prompts): cross-group row pairs {len(allv)}")
    print(f"  all pairs {allv.mean():.3f}; pairs with the same input token {allv[alls].mean():.3f} ({alls.mean() * 100:.0f}% of pairs); pairs with different tokens {allv[~alls].mean():.3f} ({(~alls).sum()} pairs)")
    print("  all thinking prompts start with the same tokens (We / need), so the decode rows are token-confounded: use the different-token figure only as a weak check")
    adj = np.mean([np.einsum("le,le->l", Xd[p_][:, 0], Xd[p_][:, 1]).mean() / TOPK for p_ in P])
    print(f"  adjacent decode rows of the same sequence (c1 vs c2): overlap {adj:.3f}")
    res["decode"] = {"all": float(allv.mean()), "same_token": float(allv[alls].mean()), "diff_token": float(allv[~alls].mean()), "n_diff": int((~alls).sum()), "adjacent": float(adj)}

    # 5. cost model
    print("\n== cost model: D 19.5, m 0.706, r 0.4, S %.1f, E(K) 1/1.8/2.4/2.8, batched drafter 0/5/11/16 ms, eval = steady x 0.95" % S_MS)
    print("  check against 13.1 (R=8, rho_x 0.10, eff 0.85; expect 88/113/131/145 ms, 90/127/146/154 tok/s)")
    chk = []
    for K in range(4):
        T = K + 1
        u1m = u1[T] if T in u1 else None
        U = U_model41(0.10, 8, T, {1: 10.0, 2: sr[2]["union"], 3: sr[3]["union"], 4: sr[4]["union"]}[T])
        c = cost(8, K, U, 0.85)
        chk.append(f"K{K} U {U:.0f} cycle {c['cycle']:.0f} agg {c['agg']:.0f}")
    print("  " + "; ".join(chk))
    rcost = {}
    print(f"{'U source':26s} {'eff':>4} " + " ".join(f"K{K}: U/cycle/steady/eval" .rjust(26) for K in range(4)) + "   best K eval")
    srcs = {"measured mixed 8 x T": [ut[("mixed", 8, T)].mean() for T in (1, 2, 4)]}
    # T = 3 is not tabulated: interpolate U(8,3) from a direct draw
    rng = np.random.default_rng(7)
    u83 = sample_U(rows, 8, 3, "mixed", a.draws, rng).mean()
    meas = {1: srcs["measured mixed 8 x T"][0], 2: srcs["measured mixed 8 x T"][1], 3: u83, 4: srcs["measured mixed 8 x T"][2]}
    u1_3 = sr[3]["union"]
    allsrc = {"measured (mixed R=8)": meas}
    for lab, Rho in (("model41 rho_x 0.075", 0.075), ("model41 rho_x 0.02", 0.02), ("model41 rho_x 0.20", 0.20)):
        allsrc[lab] = {T: U_model41(Rho, 8, T, {1: 10.0, 2: sr[2]["union"], 3: u1_3, 4: sr[4]["union"]}[T]) for T in (1, 2, 3, 4)}
    allsrc["independent uniform bound"] = {T: bound_uniform(8 * T) for T in (1, 2, 3, 4)}
    for lab, Us in allsrc.items():
        for eff in (1.0, 0.85, 0.70):
            cs = [cost(8, K, Us[K + 1], eff) for K in range(4)]
            best = max(range(4), key=lambda K: cs[K]["agg"])
            cells = " ".join(f"{Us[K + 1]:5.1f}/{cs[K]['cycle']:5.0f}/{cs[K]['agg']:4.0f}/{cs[K]['agg'] * 0.95:4.0f}".rjust(26) for K in range(4))
            print(f"{lab:26s} {eff:4.2f} {cells}   K{best} {cs[best]['agg'] * 0.95:.0f}")
            rcost[f"{lab}|{eff}"] = {"U": [Us[K + 1] for K in range(4)], "agg": [cs[K]["agg"] for K in range(4)], "best_eval": cs[best]["agg"] * 0.95}
    res["cost"] = rcost
    # break-even rho_x (4.1 model) for 147 at eval level, and odds
    u1v = {1: 10.0, 2: sr[2]["union"], 3: sr[3]["union"], 4: sr[4]["union"]}

    def best_eval(rho, eff, up=1.0):
        return max(cost(8, K, U_model41(rho, 8, K + 1, u1v[K + 1]), eff)["agg"] for K in range(4)) * 0.95 * up

    print("\n== break-even: rho_x (4.1 model) at which the best-K eval-level aggregate reaches 147")
    for eff in (1.0, 0.85, 0.70):
        for up in (1.0, 1.05):
            lo, hi = 0.0, 1.0
            for _ in range(40):
                mid = (lo + hi) / 2
                if best_eval(mid, eff, up) < 147:
                    lo = mid
                else:
                    hi = mid
            print(f"  eff {eff:.2f}, per-sequence-K upside x{up:.2f}: rho_x >= {hi:.3f}" if hi < 0.999 else f"  eff {eff:.2f}, upside x{up:.2f}: not reachable")
            res.setdefault("breakeven", {})[f"{eff}|{up}"] = hi
    effp = {1.0: 0.20, 0.85: 0.45, 0.70: 0.35}
    for lab, rp in (("measured-centred prior", {0.03: .25, 0.04: .35, 0.05: .20, 0.075: .12, 0.10: .08}), ("wide prior", {0.03: .15, 0.05: .20, 0.075: .30, 0.10: .20, 0.15: .15})):
        for up in (1.0, 1.05):
            P_ = sum(wr * we for r_, wr in rp.items() for e_, we in effp.items() if best_eval(r_, e_, up) >= 147)
            print(f"  P(beat 147) with {lab}, upside x{up:.2f}: {P_:.2f}")
            res.setdefault("odds", {})[f"{lab}|{up}"] = P_
    res["U_8_by_T"] = meas
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
