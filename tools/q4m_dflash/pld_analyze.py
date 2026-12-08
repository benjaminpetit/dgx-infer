#!/usr/bin/env python3
"""Offline analysis of the PLD shadow dumps (docs/qwen4_pld_shadow.md). Runs on the box in a throwaway CPU container (numpy + the server tokenizer):
  docker run --rm --entrypoint python3 -v MODEL:/model:ro -v REPO:/src -v DUMPS:/dumps:ro -w /src dgxi:q4m tools/q4m_dflash/pld_analyze.py --model /model --out /dumps/analysis.json /dumps/pld1/edit ...
Per dump file (one request): header [magic, prompt_len, n_out, n_cyc, sampled, 0, id, 0], int32 tokens (prompt + emitted), n_cyc records of 10 int32
(pos, n_emit, drafter, rows, n, L, m, a, cls, dist) written by csrc/engine_q4m/pld_shadow.hpp.
1. validate: the engine's per-cycle lookup (n, L, m, a) against an independent vectorised recomputation from the token stream;
2. classes of every output position (think / prose / prose code block / Edit-Write tool call / Bash tool call / other tool call);
3. PLD statistics per class and per rule (any hit, total match L >= 8 / 12 / 16): hit rate at the real cycle starts, accepted-count distribution, false positives;
4. the speed model of the study (21.77 ms T=4 verify, 1.6 ms per row, 0.95 ms host / drafter context / commit, 4.24 ms query, 0.8 ms sampled surcharge) with the DFlash side taken
   from the MEASURED cycles of the same request (tokens and rows of the DFlash cycles within +-W tokens of the position), PLD replacing the DFlash cycle where the rule fires."""
import argparse
import bisect
import collections
import glob
import json
import os
import random
import sys

import numpy as np

THINK_O, THINK_C, TOOL_O, TOOL_C = 248068, 248069, 248058, 248059
CL = ["think", "prose", "code", "edit", "bash", "toolother"]
GATES = [("any", 0), ("L8", 8), ("L12", 12), ("L16", 16)]
R_ROW, BASE, HOST, QUERY, SAMP = 1.6, 21.77, 0.95, 4.24, 0.8
W_DF = 48  # window (tokens) for the local DFlash model


def load(path):
    h = np.fromfile(path, dtype=np.int32, count=8)
    assert h[0] in (0x31444C50, 0x32444C50), path  # PLD1 (10 int32) and PLD2 (12 int32) dump records
    plen, nout, ncyc, sampled = int(h[1]), int(h[2]), int(h[3]), int(h[4])
    d = np.fromfile(path, dtype=np.int32, offset=32)
    toks = d[:plen + nout].astype(np.int64)
    recs = d[plen + nout:].reshape(ncyc, 12 if h[0] == 0x32444C50 else 10)[:, :10]
    return dict(plen=plen, nout=nout, sampled=sampled, id=int(h[6]), toks=toks, recs=recs, path=path)


def lookup_all(toks):
    with np.errstate(over="ignore"):
        return _lookup_all(toks)


def _lookup_all(toks):
    """per index i (suffix ending at i): n (0 = no hit), L, m, a, dist; most recent EARLIER occurrence of the longest n-gram, n in 6..3."""
    N = len(toks)
    P = np.uint64(0x9E3779B97F4A7C15)
    t = toks.astype(np.uint64) + np.uint64(1)
    nsel = np.zeros(N, np.int64)
    esel = np.full(N, -1, np.int64)
    for n in (3, 4, 5, 6):
        H = np.zeros(N, np.uint64)
        pw = np.uint64(1)
        for k in range(n):
            sh = np.zeros(N, np.uint64)
            sh[k:] = t[:N - k]
            H = H + sh * pw
            pw = pw * P
        valid = np.arange(N) >= n - 1
        idx = np.nonzero(valid)[0]
        order = idx[np.argsort(H[idx], kind="stable")]
        hs = H[order]
        prev = np.full(N, -1, np.int64)
        same = hs[1:] == hs[:-1]
        prev[order[1:][same]] = order[:-1][same]
        m = prev >= 0
        nsel[m] = n
        esel[m] = prev[m]
    ii = np.arange(N)
    hit = nsel > 0
    L = nsel.copy()
    act = np.nonzero(hit)[0]
    cur = L[act].copy()
    alive = np.ones(len(act), bool)
    for _ in range(64):
        e = esel[act]
        ok = alive & (cur < 64) & (e - cur >= 0)
        okidx = np.nonzero(ok)[0]
        eq = toks[e[okidx] - cur[okidx]] == toks[act[okidx] - cur[okidx]]
        alive[:] = False
        alive[okidx[eq]] = True
        cur += alive
        if not alive.any():
            break
    L[act] = cur
    m = np.where(hit, np.minimum(7, ii - esel), 0)
    a = np.zeros(N, np.int64)
    al = hit.copy()
    for k in range(1, 8):
        v = al & (k <= m) & (ii + k <= N - 1)
        vi = np.nonzero(v)[0]
        eq = np.zeros(N, bool)
        eq[vi] = toks[esel[vi] + k] == toks[vi + k]
        al = v & eq
        a += al
    return nsel, L, m, a, np.where(hit, ii - esel, 0)


def classes(rq, tk, name_cache):
    """class index of the state BEFORE each token index (prompt part unused)."""
    toks = rq["toks"].tolist()
    plen, N = rq["plen"], len(toks)
    state = 1
    for tok in reversed(toks[max(0, plen - 16):plen]):
        if tok == THINK_O:
            state = 0
            break
        if tok == THINK_C:
            break
    out = [1] * N
    # tool segments
    seg = {}
    t = plen
    while t < N:
        if toks[t] == TOOL_O:
            end = t + 1
            while end < N and toks[end] != TOOL_C:
                end += 1
            nm = []
            for u in range(t + 1, min(end, t + 14)):
                if toks[u] == 28 and u >= 2 and toks[u - 1] == 1628:
                    v = u + 1
                    while v < min(end, u + 8) and toks[v] != 29:
                        nm.append(toks[v])
                        v += 1
                    break
            key = tuple(nm)
            if key not in name_cache:
                name_cache[key] = tk.decode(list(key)).strip() if key else ""
            name = name_cache[key]
            c = 3 if name in ("Edit", "Write", "MultiEdit", "NotebookEdit") else 4 if name == "Bash" else 5
            for u in range(t + 1, min(end + 1, N)):
                seg[u] = c
            t = end + 1
        else:
            t += 1
    code = False
    for t in range(plen, N):
        if t in seg:
            out[t] = seg[t]
        elif state == 0:
            out[t] = 0
        else:
            out[t] = 2 if code else 1
        tok = toks[t]
        if tok == THINK_O:
            state = 0
        elif tok == THINK_C:
            state = 1
            code = False
        elif state == 1 and t not in seg:
            s = name_cache.get(("tok", tok))
            if s is None:
                s = "```" in tk.decode([tok])
                name_cache[("tok", tok)] = s
            if s:
                code = not code
    return out


def df_cost(rows, sampled):
    return BASE + R_ROW * (rows - 4) + HOST + QUERY + (SAMP if sampled else 0.0)


def simulate(rq, pl, cls, thr, skip, rnd, base=False):
    """Walk the request from the first cycle with the DFlash cycles resampled from the measured ones near each position; PLD replaces the cycle where the rule fires.
    returns per-class [tokens, ms, cycles, pld cycles, pld tokens]."""
    N, plen = len(rq["toks"]), rq["plen"]
    recs = rq["recs"]
    df = recs[recs[:, 2] == 1]
    if len(df) == 0:
        return None
    starts = df[:, 0].tolist()
    dn = df[:, 1].tolist()
    drows = df[:, 3].tolist()
    nsel, L, m, a, _ = pl
    mm, LL, aa = m.tolist(), L.tolist(), a.tolist()
    sampled = rq["sampled"]
    acc = [[0.0, 0.0, 0, 0, 0] for _ in CL]
    h = plen + 1
    prev_skip = False
    nstart = len(starts)
    while h < N:
        i = h - 1
        rem = N - h
        c = cls[h]
        use = (not base) and mm[i] >= 1 and LL[i] >= thr
        if use:
            T = 1 + mm[i]
            adv = min(aa[i] + 1, rem)
            ms = BASE + R_ROW * (T - 4) + HOST + (SAMP if sampled else 0.0)
            full = aa[i] == mm[i]
            if not (skip and full):
                ms += QUERY
            prev_skip = skip and full
            r = acc[c]
            r[3] += 1
            r[4] += adv
        else:
            lo = bisect.bisect_left(starts, h - W_DF)
            hi = bisect.bisect_right(starts, h + W_DF)
            if hi <= lo:
                k = min(max(bisect.bisect_left(starts, h), 0), nstart - 1)
            else:
                k = lo + int(rnd.random() * (hi - lo))
            adv = min(dn[k], rem)
            ms = df_cost(drows[k], sampled)
            if prev_skip:
                ms += QUERY + 0.35  # the query the PLD cycle skipped is launched now, with 0.35 ms of extra launch
            prev_skip = False
            r = acc[c]
        r[0] += adv
        r[1] += ms
        r[2] += 1
        h += max(adv, 1)
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--max-files", type=int, default=0)
    ap.add_argument("sets", nargs="+", help="directories of req*.pld; NAME=dir[,dir] to name a set")
    a = ap.parse_args()
    sys.path.insert(0, "/src")
    from server.tokenizer_q4m import Tok4
    tk = Tok4(a.model)
    name_cache = {}
    result = {"sets": {}}
    for spec in a.sets:
        name, _, dirs = spec.partition("=") if "=" in spec else (os.path.basename(spec.rstrip("/")), "", spec)
        files = sorted(f for d in dirs.split(",") for f in glob.glob(os.path.join(d, "req*.pld")))
        if a.max_files:
            files = files[:a.max_files]
        groups = collections.defaultdict(list)
        val = collections.Counter()
        for f in files:
            rq = load(f)
            if rq["nout"] < 8 or len(rq["recs"]) == 0:
                continue
            pl = lookup_all(rq["toks"])
            cls = classes(rq, tk, name_cache)
            think0 = 0
            for tok in reversed(rq["toks"][max(0, rq["plen"] - 16):rq["plen"]].tolist()):
                if tok == THINK_O:
                    think0 = 1
                    break
                if tok == THINK_C:
                    break
            # validate the engine's per-cycle lookup
            nsel, L, m, aa, dist = pl
            for r in rq["recs"]:
                if r[1] < 0:
                    continue
                i = int(r[0]) - 1
                ok = (r[4] == nsel[i] and (r[4] == 0 or (r[5] == L[i] and r[6] == m[i] and r[7] == aa[i])))
                val["ok" if ok else "bad"] += 1
            rq.update(pl=pl, cls=cls, think0=think0)
            groups[(rq["sampled"], think0)].append(rq)
        result["sets"][name] = {"files": len(files), "validate": dict(val), "groups": {}}
        for smp in (0, 1):  # merged over thinking on / off
            allr = [r for (sm, _), rs in groups.items() if sm == smp for r in rs]
            if allr and len(groups) > 1:
                groups[(smp, 2)] = allr
        for (smp, th), rqs in sorted(groups.items()):
            g = analyse(rqs, smp, a.seeds)
            result["sets"][name]["groups"][f"{'sampled' if smp else 'greedy'}_{('nothink','think','all')[th]}"] = g
            print(name, "sampled" if smp else "greedy", "think" if th else "nothink", "requests", len(rqs), "validate", dict(val), flush=True)
    json.dump(result, open(a.out, "w"), indent=1)


def analyse(rqs, sampled, seeds):
    nc = len(CL)
    out = {"requests": len(rqs), "out_tokens": int(sum(r["nout"] for r in rqs))}
    # --- statistics at the real cycle starts (every cycle of every request, drafter DFlash or not)
    st = {c: {"cycles": 0, "tok": 0, "df_rows": 0, "df_cyc": 0} for c in list(range(nc)) + ["all"]}
    hist = {g: {c: collections.Counter() for c in list(range(nc)) + ["all"]} for g, _ in GATES}
    dfhit = {c: [0, 0, 0] for c in list(range(nc)) + ["all"]}  # DFlash cycles at L>=12 hit starts: n, tokens, rows
    dfnohit = {c: [0, 0, 0] for c in list(range(nc)) + ["all"]}
    for rq in rqs:
        nsel, L, m, aa, dist = rq["pl"]
        cls = rq["cls"]
        for r in rq["recs"]:
            if r[1] <= 0:
                continue
            h = int(r[0])
            i = h - 1
            for c in (cls[h], "all"):
                s = st[c]
                s["cycles"] += 1
                s["tok"] += int(r[1])
                if r[2] == 1:
                    s["df_cyc"] += 1
                    s["df_rows"] += int(r[3])
                    tgt = dfhit if (m[i] >= 1 and L[i] >= 12) else dfnohit
                    tgt[c][0] += 1
                    tgt[c][1] += int(r[1])
                    tgt[c][2] += int(r[3])
                for g, thr in GATES:
                    if m[i] >= 1 and L[i] >= thr:
                        hist[g][c][(int(aa[i]), int(m[i]))] += 1
    tab = {}
    for c in list(range(nc)) + ["all"]:
        nm = c if c == "all" else CL[c]
        s = st[c]
        row = {"cycles": s["cycles"], "tokens": s["tok"], "df_cycles": s["df_cyc"], "df_tok_per_cycle": s["tok"] / s["cycles"] if s["cycles"] else None,
               "df_rows_per_cycle": s["df_rows"] / s["df_cyc"] if s["df_cyc"] else None}
        for g, _ in GATES:
            hc = hist[g][c]
            n = sum(hc.values())
            row[g] = {"hit_rate": n / s["cycles"] if s["cycles"] else None, "hits": n, "a0": sum(v for (x, _), v in hc.items() if x == 0) / n if n else None,
                      "mean_a": sum(x * v for (x, _), v in hc.items()) / n if n else None,
                      "a_hist": [sum(v for (x, _), v in hc.items() if x == k) / n if n else None for k in range(8)],
                      "full": sum(v for (x, mm), v in hc.items() if x == mm) / n if n else None}
        row["df_at_L12_hit"] = {"n": dfhit[c][0], "tok_per_cycle": dfhit[c][1] / dfhit[c][0] if dfhit[c][0] else None, "rows": dfhit[c][2] / dfhit[c][0] if dfhit[c][0] else None}
        row["df_at_no_hit"] = {"n": dfnohit[c][0], "tok_per_cycle": dfnohit[c][1] / dfnohit[c][0] if dfnohit[c][0] else None, "rows": dfnohit[c][2] / dfnohit[c][0] if dfnohit[c][0] else None}
        tab[nm] = row
    out["stats"] = tab
    # --- measured DFlash speed of the real cycles (cost model), for orientation
    tok = ms = 0.0
    for rq in rqs:
        for r in rq["recs"]:
            if r[1] > 0 and r[2] == 1:
                tok += r[1]
                ms += df_cost(int(r[3]), sampled)
    out["real_df_tps_model"] = tok / ms * 1000 if ms else None
    # --- policies
    pols = [("base", 0, False, True)] + [(f"{k}_L{t}", t, k == "skip", False) for t in (8, 12, 16) for k in ("keep", "skip")] + [("keep_any", 3, False, False)]
    res = {}
    for pn, thr, skip, base in pols:
        acc = [[0.0, 0.0, 0, 0, 0] for _ in range(nc)]
        for s in range(seeds):
            for qi, rq in enumerate(rqs):
                rnd = random.Random(s * 100003 + qi)
                r = simulate(rq, rq["pl"], rq["cls"], thr, skip, rnd, base=base)
                if r is None:
                    continue
                for c in range(nc):
                    for k in range(5):
                        acc[c][k] += r[c][k] / seeds
        res[pn] = acc
    b = res["base"]
    pr = {}
    for pn, acc in res.items():
        d = {}
        tt = sum(x[0] for x in acc)
        tm = sum(x[1] for x in acc)
        bt = sum(x[0] for x in b)
        bm = sum(x[1] for x in b)
        d["all"] = {"tps": tt / tm * 1000, "gain": (tt / tm) / (bt / bm) - 1 if pn != "base" else 0.0, "pld_cycle_share": sum(x[3] for x in acc) / max(1, sum(x[2] for x in acc)),
                    "pld_token_share": sum(x[4] for x in acc) / max(1, tt)}
        for c in range(nc):
            if acc[c][1] > 0 and b[c][1] > 0:
                d[CL[c]] = {"tokens": acc[c][0], "tps": acc[c][0] / acc[c][1] * 1000, "gain": (acc[c][0] / acc[c][1]) / (b[c][0] / b[c][1]) - 1 if pn != "base" else 0.0}
        pr[pn] = d
    out["policies"] = pr
    return out


if __name__ == "__main__":
    main()
