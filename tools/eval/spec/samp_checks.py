"""Sampler gate checks. Called from check_spec.py (partial load: sampler, accept_dist) and spec_e2e.py
(full load: e2e_dist, seed).

sampler      processed probabilities of sample_rows vs a numpy port of vLLM's sampler (penalties -> temperature -> min_p -> top_k
             -> top_p, V = full vocab) on 200 logit rows x 12 parameter sets: same support, max relative error <= 1e-5 on the kept
             probabilities, pacc == p(draft); plus draws from the production inverse CDF (residual / full) vs the port.
accept_dist  8 synthetic cases (V = 50, K = 1..4): first-token and token-pair histograms of 1e6 two-token generations through the
             production decision rule vs the analytic p, plus the first-cycle emitted-count histogram vs its closed form.
e2e_dist     first tokens of 4000 sampled generations, spec K = 3 vs non-spec, two-sample chi-square.
seed         same seed -> identical output (spec, non-spec, graph vs eager); a different seed differs.
"""
import math

import numpy as np

# ------------------------------------------------------------------------------------------------ statistics


def _gammainc_upper(a, x):
    """Regularised upper incomplete gamma Q(a, x) (Numerical Recipes: series for x < a + 1, continued fraction otherwise)."""
    if x <= 0:
        return 1.0
    gln = math.lgamma(a)
    if x < a + 1:
        ap, s, d = a, 1.0 / a, 1.0 / a
        for _ in range(10000):
            ap += 1
            d *= x / ap
            s += d
            if abs(d) < abs(s) * 1e-15:
                break
        return 1.0 - s * math.exp(-x + a * math.log(x) - gln)
    b = x + 1 - a
    c = 1e300
    d = 1.0 / b
    h = d
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1) < 1e-15:
            break
    return math.exp(-x + a * math.log(x) - gln) * h


def chi2_sf(x, k):
    try:
        from scipy import stats
        return float(stats.chi2.sf(x, k))
    except Exception:  # noqa
        return _gammainc_upper(k / 2.0, x / 2.0)


def chi2_gof(obs, p, min_exp=5.0):
    """Goodness of fit of counts obs against probabilities p (cells with expected < min_exp are pooled). Returns (stat, dof, pval)."""
    obs = np.asarray(obs, dtype=np.float64).ravel()
    p = np.asarray(p, dtype=np.float64).ravel()
    n = obs.sum()
    exp = p * n
    big = exp >= min_exp
    o = list(obs[big]) + [obs[~big].sum()]
    e = list(exp[big]) + [exp[~big].sum()]
    o, e = np.array(o), np.array(e)
    keep = e > 0
    # a pooled cell that is impossible under p but was observed would be an outright failure
    if (e[~keep] == 0).any() and o[~keep].sum() > 0:
        return float("inf"), 1, 0.0
    o, e = o[keep], e[keep]
    if len(o) < 2:
        return 0.0, 1, 1.0
    stat = float(((o - e) ** 2 / e).sum())
    dof = len(o) - 1
    return stat, dof, chi2_sf(stat, dof)


def chi2_two_sample(a, b, min_exp=10.0):
    """Homogeneity of two count vectors (cells with a combined count below min_exp are pooled)."""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    tot = a + b
    big = tot >= min_exp
    A = list(a[big]) + [a[~big].sum()]
    B = list(b[big]) + [b[~big].sum()]
    A, B = np.array(A), np.array(B)
    keep = (A + B) > 0
    A, B = A[keep], B[keep]
    na, nb = A.sum(), B.sum()
    if len(A) < 2:
        return 0.0, 1, 1.0
    ea = (A + B) * na / (na + nb)
    eb = (A + B) * nb / (na + nb)
    stat = float(((A - ea) ** 2 / ea).sum() + ((B - eb) ** 2 / eb).sum())
    dof = len(A) - 1
    return stat, dof, chi2_sf(stat, dof)


def bf16_round(x):
    """float32 -> bf16 bits (round to nearest even) and back."""
    u = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    bits = u.astype(np.uint16)
    return bits, (bits.astype(np.uint32) << 16).view(np.float32)


# ------------------------------------------------------------------------------------------------ the numpy port of vLLM's sampler
def vllm_port(logits, counts, in_prompt, P):
    """logits float32 [V] (already bf16-valued), counts int [V] output counts, in_prompt bool [V], P dict.
    Order (vllm/v1/sample/sampler.py + ops/topk_topp_sampler.py): repetition (prompt | output), frequency, presence -> divide by
    temperature -> min_p (probs < min_p * max prob) -> top_k (logits < k-th largest, ties kept) -> top_p on the sorted, top_k
    renormalised probabilities (ascending cumsum <= 1 - p removed; the top token is always kept) -> softmax.
    A tie group at the top_p boundary is decided as a unit (the device keeps ties): the vLLM test is applied at the group's last
    (largest-cumsum) element. Returns (p float64 [V], ambiguous bool [V]); ambiguous marks the tokens whose keep decision is within
    float noise of a threshold (the device and the port may legitimately differ there)."""
    x = logits.astype(np.float32).copy()
    V = x.shape[0]
    amb = np.zeros(V, dtype=bool)
    rep = np.float32(P.get("repetition_penalty", 1.0))
    if rep != 1.0:
        m = in_prompt | (counts > 0)
        xm = x[m]
        x[m] = np.where(xm > 0, xm / rep, xm * rep)
    cnt = counts.astype(np.float32)
    if P.get("frequency_penalty", 0.0) != 0.0:
        x = x - np.float32(P["frequency_penalty"]) * cnt
    if P.get("presence_penalty", 0.0) != 0.0:
        x = x - np.float32(P["presence_penalty"]) * (counts > 0).astype(np.float32)
    x = x / np.float32(P["temperature"])
    mn = P.get("min_p", 0.0)
    if mn > 0:
        e = np.exp(x - x.max())
        probs = e / e.sum(dtype=np.float64)
        thr = np.float32(mn) * probs.max()
        rel = np.abs(probs - thr) / thr
        amb |= rel < 2e-5
        x[probs < thr] = -np.inf
    k = P.get("top_k", 0)
    if 0 < k < V:
        kth = np.partition(x, V - k)[V - k]
        x[x < kth] = -np.inf
    tp = P.get("top_p", 1.0)
    if tp < 1.0:
        order = np.argsort(x, kind="stable")  # ascending
        xs = x[order]
        fin = np.isfinite(xs)
        e = np.zeros(V, dtype=np.float64)
        mx = xs[fin].max()
        e[fin] = np.exp((xs[fin] - mx).astype(np.float32)).astype(np.float64)
        probs = e / e.sum()
        cs = np.cumsum(probs)
        ends = np.searchsorted(xs, xs, side="right") - 1
        csg = cs[ends]
        remove = csg <= (1.0 - tp)
        remove[-1] = False
        amb[order[np.abs(csg - (1.0 - tp)) < 4e-6]] = True
        x[order[remove]] = -np.inf
    fin = np.isfinite(x)
    e = np.zeros(V, dtype=np.float32)
    e[fin] = np.exp(x[fin] - x[fin].max())
    p = e.astype(np.float64) / e.sum(dtype=np.float64)
    return p, amb


PARAM_SETS = [
    dict(temperature=1.0),
    dict(temperature=0.7),
    dict(temperature=1.3, top_k=50),
    dict(temperature=1.0, top_p=0.9),
    dict(temperature=0.8, top_k=20, top_p=0.95),
    dict(temperature=1.0, min_p=0.05),
    dict(temperature=1.0, top_k=1),
    dict(temperature=1.0, repetition_penalty=1.2),
    dict(temperature=1.0, frequency_penalty=0.5, presence_penalty=0.3),
    dict(temperature=0.9, repetition_penalty=1.1, frequency_penalty=0.2, presence_penalty=0.1, top_k=40, top_p=0.9, min_p=0.02),
    dict(temperature=2.0, top_p=0.5),
    dict(temperature=0.6, top_k=5, min_p=0.1),
]


def make_rows(rng, n, V):
    """n bf16-valued logit rows of mixed sharpness (planted peaks, flat rows, ties from the bf16 grid)."""
    rows = []
    for i in range(n):
        scale = [0.5, 1.0, 2.0, 4.0][i % 4]
        x = rng.standard_normal(V).astype(np.float32) * scale
        npk = int(rng.integers(0, 6))
        if npk:
            idx = rng.choice(V, npk, replace=False)
            x[idx] += rng.uniform(3, 12, npk).astype(np.float32)
        rows.append(bf16_round(x)[0])
    return np.stack(rows)


def check_sampler(ops, rec, n_rows=200, n_draws=20000, v_valid=None, sets=None):
    """v_valid (6e.0): ids >= v_valid are padded vocabulary; the rows plant the highest logits there, the device must give them
    p = 0, and the port is run with those ids at -inf. The device is told through ops.set_vocab_valid."""
    V = ops.cfg_vocab() if hasattr(ops, "cfg_vocab") else 248320
    masked = v_valid is not None and v_valid < V
    ops.set_vocab_valid(v_valid if masked else V)
    tag = f"sampler mask(v_valid={v_valid})" if masked else "sampler"
    rng = np.random.default_rng(6001)
    rows_bits = make_rows(rng, n_rows, V)
    if masked:
        pad = np.arange(v_valid, V)
        for r in range(n_rows):
            rows_bits[r, rng.choice(pad, 12, replace=False)] = bf16_round(np.float32(30.0 + r % 5))[0]
    rows_f = (rows_bits.astype(np.uint32) << 16).view(np.float32)
    rows_m = rows_f.copy()  # what the port sees
    if masked:
        rows_m[:, v_valid:] = -np.inf
    nb = (n_rows + 7) // 8
    for si, P in enumerate(PARAM_SETS):
        if sets is not None and si not in sets:
            continue
        P = dict(P)
        kw = dict(temperature=P["temperature"], top_k=P.get("top_k", 0), top_p=P.get("top_p", 1.0), min_p=P.get("min_p", 0.0),
                  repetition_penalty=P.get("repetition_penalty", 1.0), presence_penalty=P.get("presence_penalty", 0.0),
                  frequency_penalty=P.get("frequency_penalty", 0.0), seed=1234 + si)
        worst_rel, worst_row = 0.0, -1
        n_supp_bad = n_amb = n_pacc_bad = n_res_bad = 0
        n_tot = 0
        for b in range(nb):
            r0, r1 = b * 8, min(n_rows, b * 8 + 8)
            R = r1 - r0
            lg = rows_bits[r0:r1]
            top = np.argsort(-rows_m[r0])[:100]
            counts = np.zeros(V, dtype=np.int32)
            counts[rng.choice(V, 60, replace=False)] = rng.integers(1, 4, 60)
            counts[rng.choice(top, 20, replace=False)] = rng.integers(1, 5, 20)
            prompt = np.zeros(V, dtype=bool)
            prompt[rng.choice(V, 300, replace=False)] = True
            prompt[rng.choice(top, 20, replace=False)] = True
            pbits = np.zeros(V // 32 + 2, dtype=np.uint32)
            ids = np.nonzero(prompt)[0]
            np.bitwise_or.at(pbits, ids >> 5, (np.uint32(1) << (ids & 31).astype(np.uint32)))
            vtok = np.zeros(R, dtype=np.int32)
            for t in range(R):
                vtok[t] = int(np.argmax(rows_m[r0 + t])) if rng.random() < 0.5 else int(rng.choice(top[:8]))
            o = ops.sampler_test(lg, counts, pbits.view(np.int32), vtok, 5000 + b, **kw)
            for t in range(R):
                c_t = counts.copy()
                for j in range(1, t + 1):
                    c_t[vtok[j]] += 1
                pr, amb = vllm_port(rows_m[r0 + t], c_t, prompt, dict(P))
                pd = o["p"][t].astype(np.float64)
                if masked and (pd[v_valid:] != 0).any():
                    n_supp_bad += 1
                n_tot += 1
                sd, sr = pd > 0, pr > 0
                diff = sd != sr
                if diff.any():
                    if (diff & ~amb).any():
                        n_supp_bad += 1
                    else:
                        n_amb += 1
                m = sd & sr
                if diff.any():  # boundary tokens: compare on the common support, both renormalised
                    pd = pd * m / (pd * m).sum()
                    pr = pr * m / (pr * m).sum()
                rel = np.abs(pd[m] - pr[m]) / pr[m]
                mr = float(rel.max()) if rel.size else 0.0
                if mr > worst_rel:
                    worst_rel, worst_row = mr, r0 + t
                if t < R - 1:
                    x = int(vtok[t + 1])
                    ref = pr[x]
                    if not (abs(float(o["pacc"][t]) - ref) <= 1e-5 * max(ref, 1e-30)):
                        n_pacc_bad += 1
                    rt = int(o["res"][t])
                    # a draft that carries all the mass leaves no residual (res = x is then never used: it is accepted with prob 1)
                    if (rt == x and not (pr.sum() - pr[x] <= 1e-6)) or not sd[rt]:
                        n_res_bad += 1
                else:
                    ft = int(o["full"][t])
                    if not sd[ft]:
                        n_res_bad += 1
        ok = n_supp_bad == 0 and worst_rel <= 1e-5 and n_pacc_bad == 0 and n_res_bad == 0
        rec(f"{tag} set{si:02d} {P}: {n_tot} rows vs the vLLM port", ok, support_mismatch_rows=n_supp_bad,
            boundary_ambiguous_rows=n_amb, max_rel_err=worst_rel, worst_row=worst_row, pacc_bad=n_pacc_bad, token_bad=n_res_bad)
    if masked or sets is not None:
        ops.set_vocab_valid(V)
        return
    # draws: the production inverse CDF (residual and full) vs the port, on three rows x three parameter sets
    for ri, si in ((0, 0), (1, 4), (2, 9)):
        P = dict(PARAM_SETS[si])
        row = rows_bits[ri * 17]
        rowf = (row.astype(np.uint32) << 16).view(np.float32)
        counts = np.zeros(V, dtype=np.int32)
        prompt = np.zeros(V, dtype=bool)
        pr, _ = vllm_port(rowf, counts, prompt, dict(P))
        kw = dict(temperature=P["temperature"], top_k=P.get("top_k", 0), top_p=P.get("top_p", 1.0), min_p=P.get("min_p", 0.0),
                  repetition_penalty=P.get("repetition_penalty", 1.0), presence_penalty=P.get("presence_penalty", 0.0),
                  frequency_penalty=P.get("frequency_penalty", 0.0), seed=777)
        x = int(np.argmax(pr))
        d = ops.sampler_draws(row, x, n_draws, **kw)
        # full: ~ p ; res: ~ p without x, renormalised
        # the full row is row 1 of the two-row launch: its penalty counts include the draft x of row 0
        c1 = counts.copy()
        c1[x] += 1
        pr1, _ = vllm_port(rowf, c1, prompt, dict(P))
        for name, draws, pt in (("full", d["full"], pr1), ("residual", d["res"], np.where(np.arange(V) == x, 0.0, pr))):
            pt = pt / pt.sum()
            sel = np.argsort(-pt)[:400]
            obs = np.bincount(draws, minlength=V)
            ok_support = bool((pt[draws] > 0).all())
            stat, dof, pv = chi2_gof(np.concatenate([obs[sel], [obs.sum() - obs[sel].sum()]]),
                                     np.concatenate([pt[sel], [1.0 - pt[sel].sum()]]))
            rec(f"sampler draws {name} set{si:02d} row{ri * 17}: {n_draws} draws vs the port", ok_support and pv > 1e-3,
                chi2=stat, dof=dof, pvalue=pv, in_support=ok_support)


# ------------------------------------------------------------------------------------------------ 6e.0: temperature 0 + penalties
GREEDY_PEN_SETS = [dict(temperature=0.0, repetition_penalty=1.3), dict(temperature=0.0, presence_penalty=0.8, frequency_penalty=0.5)]


def greedy_port(logits, counts, in_prompt, P):
    """argmax (lowest index among equals) of the penalised logits: vLLM's penalties without the temperature division."""
    x = logits.astype(np.float32).copy()
    rep = np.float32(P.get("repetition_penalty", 1.0))
    if rep != 1.0:
        m = in_prompt | (counts > 0)
        xm = x[m]
        x[m] = np.where(xm > 0, xm / rep, xm * rep)
    cnt = counts.astype(np.float32)
    if P.get("frequency_penalty", 0.0) != 0.0:
        x = x - np.float32(P["frequency_penalty"]) * cnt
    if P.get("presence_penalty", 0.0) != 0.0:
        x = x - np.float32(P["presence_penalty"]) * (counts > 0).astype(np.float32)
    return int(np.argmax(x))


def check_sampler_greedy_pen(ops, rec, n_rows=200):
    V = 248320
    ops.set_vocab_valid(V)
    rng = np.random.default_rng(6002)
    rows_bits = make_rows(rng, n_rows, V)
    rows_f = (rows_bits.astype(np.uint32) << 16).view(np.float32)
    for si, P in enumerate(GREEDY_PEN_SETS):
        kw = dict(temperature=0.0, top_k=0, top_p=1.0, min_p=0.0, repetition_penalty=P.get("repetition_penalty", 1.0),
                  presence_penalty=P.get("presence_penalty", 0.0), frequency_penalty=P.get("frequency_penalty", 0.0), seed=99 + si)
        bad_tok = bad_pacc = bad_p = n_tot = n_acc = 0
        for b in range((n_rows + 7) // 8):
            r0, r1 = b * 8, min(n_rows, b * 8 + 8)
            R = r1 - r0
            top = np.argsort(-rows_f[r0])[:100]
            counts = np.zeros(V, dtype=np.int32)
            counts[rng.choice(V, 60, replace=False)] = rng.integers(1, 4, 60)
            counts[rng.choice(top, 20, replace=False)] = rng.integers(1, 5, 20)
            prompt = np.zeros(V, dtype=bool)
            prompt[rng.choice(V, 300, replace=False)] = True
            prompt[rng.choice(top, 20, replace=False)] = True
            pbits = np.zeros(V // 32 + 2, dtype=np.uint32)
            ids = np.nonzero(prompt)[0]
            np.bitwise_or.at(pbits, ids >> 5, (np.uint32(1) << (ids & 31).astype(np.uint32)))
            vtok = np.zeros(R, dtype=np.int32)
            am = np.zeros(R, dtype=np.int64)
            for t in range(R):  # row t sees counts + vtok[1..t]; vtok[t + 1] is the draft it judges
                c_t = counts.copy()
                for j in range(1, t + 1):
                    c_t[vtok[j]] += 1
                am[t] = greedy_port(rows_f[r0 + t], c_t, prompt, kw)
                if t + 1 < R:
                    vtok[t + 1] = am[t] if rng.random() < 0.5 else int(rng.choice(top[:8]))
            o = ops.sampler_test(rows_bits[r0:r1], counts, pbits.view(np.int32), vtok, 5000 + b, **kw)
            for t in range(R):
                n_tot += 1
                tok = int(o["res"][t]) if t < R - 1 else int(o["full"][t])
                bad_tok += tok != am[t]
                if t < R - 1:
                    want = 1.0 if vtok[t + 1] == am[t] else 0.0
                    n_acc += want
                    bad_pacc += float(o["pacc"][t]) != want
                hot = np.zeros(V, dtype=np.float32)
                hot[am[t]] = 1.0
                bad_p += not np.array_equal(o["p"][t], hot)
        rec(f"sampler greedy_pen set{si} {P}: device token == argmax of the penalised logits ({n_tot} rows)",
            bad_tok == 0 and bad_pacc == 0 and bad_p == 0, token_mismatch=bad_tok, pacc_mismatch=bad_pacc, onehot_mismatch=bad_p,
            accepted_drafts=int(n_acc))


# ------------------------------------------------------------------------------------------------ accept_dist
def accept_cases(rng, V=50):
    def norm(a):
        a = np.asarray(a, dtype=np.float64)
        return (a / a.sum()).astype(np.float32)
    cases = []
    # 1: K=1 peaked, draft = the mode
    P = np.stack([norm(np.where(np.arange(V) == 7, 0.9 * 49 / 0.1, 1.0)) for _ in range(3)])
    cases.append(("K1 peaked, draft = mode", 1, P, np.array([7, 7, 7])))
    # 2: K=1 flat
    P = np.stack([norm(np.ones(V)) for _ in range(3)])
    cases.append(("K1 flat", 1, P, np.array([3, 11, 0])))
    # 3: K=2 peaked, draft = a low-probability token (adversarial)
    P = np.stack([norm(np.where(np.arange(V) == 5 + i, 40.0, 1.0)) for i in range(4)])
    cases.append(("K2 peaked, draft = rare token", 2, P, np.array([20, 30, 40, 1])))
    # 4: K=2 flat
    P = np.stack([norm(np.ones(V)) for _ in range(4)])
    cases.append(("K2 flat", 2, P, np.array([1, 2, 3, 4])))
    # 5: K=3 geometric rows, draft = argmax
    g = 0.5 ** np.arange(V)
    P = np.stack([norm(np.roll(g, 3 * i)) for i in range(5)])
    cases.append(("K3 geometric, draft = argmax", 3, P, np.array([int(np.argmax(P[i])) for i in range(5)])))
    # 6: K=3 adversarial: zero-probability draft, one-hot row at its draft, flat rows
    P = np.stack([norm(np.where(np.arange(V) == 9, 0.0, 1.0 + np.arange(V) % 3)), norm(np.where(np.arange(V) == 4, 1.0, 0.0)),
                  norm(rng.random(V) + 0.01), norm(np.where(np.arange(V) < 10, 1.0, 0.0)), norm(np.ones(V))])
    cases.append(("K3 zero-mass draft, one-hot row, uniform-on-10", 3, P, np.array([9, 4, 12, 3, 0])))
    # 7: K=4 sparse Dirichlet rows, random drafts
    P = np.stack([norm(rng.dirichlet(np.full(V, 0.15))) for _ in range(6)]).astype(np.float32)
    P = np.stack([norm(np.maximum(p_, 0)) for p_ in P])
    cases.append(("K4 Dirichlet(0.15), random drafts", 4, P, rng.integers(0, V, 6)))
    # 8: K=4 two-point rows, draft on one of the points
    P = np.stack([norm(np.where((np.arange(V) == 2 + i) | (np.arange(V) == 30 - i), 1.0, 0.0)) for i in range(6)])
    cases.append(("K4 two-point rows, draft on a point", 4, P, np.array([2, 29, 4, 27, 6, 25])))
    return cases


def check_accept_dist(ops, rec, N=1_000_000):
    rng = np.random.default_rng(99)
    for ci, (name, K, P, d) in enumerate(accept_cases(rng)):
        V = P.shape[1]
        P = np.ascontiguousarray(P.astype(np.float32))
        d = np.ascontiguousarray(np.asarray(d, dtype=np.int32))
        o = ops.spec_accept_test(P, d, K, N, 1000 + ci)
        p64 = P.astype(np.float64)
        p64 /= p64.sum(axis=1, keepdims=True)
        h1, h2, hc = o["h1"].astype(np.float64), o["h2"].astype(np.float64), o["hc"].astype(np.float64)
        assert h1.sum() == N and h2.sum() == N, (h1.sum(), h2.sum())
        s1, dof1, pv1 = chi2_gof(h1, p64[0])
        tv1 = 0.5 * np.abs(h1 / N - p64[0]).sum()
        pair = np.outer(p64[0], p64[1])
        s2, dof2, pv2 = chi2_gof(h2, pair)
        tv2 = 0.5 * np.abs(h2 / N - pair).sum()
        lim1 = 4.0 / math.sqrt(N)
        # the pair histogram has up to 2500 cells: its sampling-noise floor E[TV] ~ 0.4 sum(sqrt(p)) / sqrt(N) exceeds 4/sqrt(N) for
        # flat cases, so the bound is scaled by max(1, sum(sqrt(p)) / 5) (2x the noise floor); first-token TV keeps 4/sqrt(N).
        lim2 = 4.0 / math.sqrt(N) * max(1.0, float(np.sqrt(pair).sum()) / 5.0)
        # first-cycle count: P(n_acc >= j) = prod_{i<j} p_i[d_i]
        pa = np.array([p64[i][d[i]] for i in range(K)])
        cum = np.concatenate([[1.0], np.cumprod(pa)])
        pc = np.array([cum[j] * (1 - pa[j]) if j < K else cum[K] for j in range(K + 1)])
        sc, dofc, pvc = chi2_gof(hc, pc)
        tvc = 0.5 * np.abs(hc / N - pc).sum()
        ok = pv1 > 1e-3 and tv1 <= lim1 and pv2 > 1e-3 and tv2 <= lim2 and pvc > 1e-3 and tvc <= lim1
        rec(f"accept_dist case{ci + 1} {name} (N={N})", ok, p_first=pv1, tv_first=tv1, lim_first=lim1, p_pair=pv2, tv_pair=tv2,
            lim_pair=lim2, p_count=pvc, tv_count=tvc, mean_c=float((hc * (np.arange(K + 1) + 1)).sum() / N))


# ------------------------------------------------------------------------------------------------ e2e_dist / seed
def check_e2e_dist(eng, prompts, rec, N=4000, n_tok=5, k=3, top_k=20, temperature=1.0, extra=None, tag="e2e_dist"):
    extra = extra or {}
    import time
    for nm, (ids, _kind) in prompts.items():
        outs = {}
        for arm in ("nonspec", "spec"):
            eng.clear_pool()
            t0 = time.time()
            res = np.zeros((N, n_tok), dtype=np.int64)
            for i in range(N):
                if arm == "spec":
                    o = eng.generate_spec(ids, n_tok, [], k, temperature=temperature, top_k=top_k, seed=i + 1, **extra)
                else:
                    o = eng.generate_sampled(ids, n_tok, [], temperature=temperature, top_k=top_k, seed=1000003 + i, **extra)  # independent seeds: the arms are independent samples
                res[i, :len(o)] = o[:n_tok]
                if i % 500 == 499:
                    print(f"  [{nm}] {arm}: {i + 1}/{N} ({time.time() - t0:.0f}s)", flush=True)
            outs[arm] = res
        a, b = outs["spec"], outs["nonspec"]
        V = 248320
        # token 0 is sampled by the same code in both arms (prefill logits); tokens 1.. exercise the cycle machinery
        for j in range(n_tok):
            ha, hb = np.bincount(a[:, j], minlength=V), np.bincount(b[:, j], minlength=V)
            stat, dof, pv = chi2_two_sample(ha, hb)
            rec(f"{tag} {nm} token {j}: spec K={k} vs non-spec (N={N}, T={temperature}, top_k={top_k}, {extra})", pv > 1e-3, chi2=stat,
                dof=dof, pvalue=pv, support=int((ha > 0).sum()))
        pa = a[:, 0] * V + a[:, 1]
        pb = b[:, 0] * V + b[:, 1]
        u = np.unique(np.concatenate([pa, pb]))
        ha = np.array([(pa == x).sum() for x in u])
        hb = np.array([(pb == x).sum() for x in u])
        stat, dof, pv = chi2_two_sample(ha, hb)
        rec(f"{tag} {nm} pair (tokens 0,1): spec K={k} vs non-spec (N={N})", pv > 1e-3, chi2=stat, dof=dof, pvalue=pv,
            cells=len(u))
        np.save(f"/src/build/{tag}_{nm}.npy", np.stack([a, b]))


def check_seed(eng, prompts, rec, n=64):
    for nm, (ids, _kind) in prompts.items():
        eng.clear_pool()
        kw = dict(temperature=0.9, top_k=40, top_p=0.95, seed=4242)
        a = list(map(int, eng.generate_spec(ids, n, [], 3, **kw)))
        b = list(map(int, eng.generate_spec(ids, n, [], 3, **kw)))
        c = list(map(int, eng.generate_spec(ids, n, [], 3, graph=False, **kw)))
        d = list(map(int, eng.generate_spec(ids, n, [], 3, **dict(kw, seed=4243))))
        rec(f"seed {nm}: spec K=3 same seed twice identical ({n} tokens)", a == b)
        rec(f"seed {nm}: spec K=3 graph == eager", a == c)
        rec(f"seed {nm}: spec K=3 different seed differs", a != d)
        e = list(map(int, eng.generate_sampled(ids, n, [], **kw)))
        f = list(map(int, eng.generate_sampled(ids, n, [], **kw)))
        g = list(map(int, eng.generate_sampled(ids, n, [], **dict(kw, seed=4243))))
        rec(f"seed {nm}: non-spec same seed twice identical ({n} tokens)", e == f)
        rec(f"seed {nm}: non-spec different seed differs", e != g)
        # greedy is untouched by the sampling code: temperature 0 == generate_fast
        h = list(map(int, eng.generate_spec(ids, n, [], 3, temperature=0.0, top_k=20, seed=1)))
        ref = list(map(int, eng.generate_fast(ids, n, [])))
        rec(f"seed {nm}: temperature 0 == generate_fast ({n} tokens)", h == ref)


def check_e2e_extra(eng, tok, rec, N=1500):
    """Supplementary (not a plan gate): a high-entropy prompt with every parameter active, so the penalty counts of the committed
    tokens and the top_p / min_p paths are exercised across cycle boundaries (tokens 0..5)."""
    ids = np.asarray(tok.encode(tok.apply_chat_template([{"role": "user", "content": "Pick one random English word and reply with only that word."}],
                                                        tokenize=False, add_generation_prompt=True, enable_thinking=False),
                                add_special_tokens=False), dtype=np.int32)
    check_e2e_dist(eng, {"rand_word": (ids, "chat")}, rec, N=N, n_tok=6, temperature=1.3, top_k=0,
                   extra=dict(top_p=0.95, min_p=0.01, presence_penalty=0.8, frequency_penalty=0.8, repetition_penalty=1.1),
                   tag="e2e_extra")


# ------------------------------------------------------------------------------------------------ 6e.0 e2e checks
def _first_prompt(prompts, prefer=("p0_nothink", "bench128", "strata128")):
    for nm in prefer:
        if nm in prompts:
            return nm
    return list(prompts)[0]


def check_vmask(eng, prompts, rec):
    vv = int(eng.vocab_valid())
    rec(f"vmask: vocab_valid from tokenizer.json = {vv} (model vocab 248320)", 1 <= vv <= 248320, vocab_valid=vv)
    nm = _first_prompt(prompts)
    ids = prompts[nm][0]
    eng.clear_pool()
    o = np.asarray(eng.generate_sampled(ids, 2000, [], temperature=1.5, seed=7))
    rec(f"vmask {nm}: generate_sampled(n=2000, T=1.5, seed=7) emits no id >= v_valid", len(o) == 2000 and int(o.max()) < vv,
        n=len(o), max_id=int(o.max()))
    o2 = np.asarray(eng.generate_spec(ids, 1000, [], 3, temperature=1.5, seed=7))
    rec(f"vmask {nm}: generate_spec K=3 (n=1000, T=1.5, seed=7) emits no id >= v_valid", int(o2.max()) < vv, max_id=int(o2.max()))
    # a tighter mask on the same stream: the unmasked count is informational, the masked runs must have none
    lim = 100000
    n_over = int((o >= lim).sum())
    eng.set_vocab_valid(lim)
    try:
        m = np.asarray(eng.generate_sampled(ids, 2000, [], temperature=1.5, seed=7))
        ms = np.asarray(eng.generate_spec(ids, 1000, [], 3, temperature=1.5, seed=7))
    finally:
        eng.set_vocab_valid(vv)
    rec(f"vmask {nm}: v_valid forced to {lim}: no id >= {lim} (the unmasked stream has {n_over})",
        int(m.max()) < lim and int(ms.max()) < lim, unmasked_over_limit=n_over, max_masked=int(m.max()), max_masked_spec=int(ms.max()))


def check_greedy_pen(eng, prompts, rec, n=256):
    for nm in [x for x in ("p0_nothink", "p1_nothink", "chat1") if x in prompts] or list(prompts)[:1]:
        ids = prompts[nm][0]
        eng.clear_pool()
        plain = list(map(int, eng.generate_fast(ids, n, [])))
        for kw in (dict(repetition_penalty=1.1), dict(presence_penalty=0.8, frequency_penalty=0.5)):
            ref = list(map(int, eng.generate_sampled(ids, n, [], temperature=0.0, **kw)))
            for k in (3, -1):
                out = list(map(int, eng.generate_spec(ids, n, [], k, temperature=0.0, **kw)))
                rec(f"greedy_pen {nm} {kw} K={'auto' if k < 0 else k}: generate_spec == generate_sampled (temp 0), {n} tokens", out == ref,
                    first_diff=next((i for i, (a, b) in enumerate(zip(out, ref)) if a != b), -1), penalty_changes_output=ref != plain)


def _drive(eng):
    """Runs spec_step until finished; returns the emitted tokens."""
    toks = []
    while True:
        em, r = eng.spec_step()
        toks += list(map(int, em))
        if r <= 0:
            if r < 0:
                raise RuntimeError("spec_step: tail (-1) in a stream check")
            break
    return toks


def check_stream(eng, tok, prompts, rec, N=1500, k=3):
    nm = _first_prompt(prompts)
    ids = prompts[nm][0]
    kw = dict(temperature=0.9, top_k=40, top_p=0.95, seed=31337)
    eng.clear_pool()
    ref = list(map(int, eng.generate_spec(ids, 200, [], k, **kw)))
    t = [int(eng.spec_begin(ids, 200, [], k, **kw))]
    t += _drive(eng)
    eng.spec_end()
    rec(f"stream {nm}: spec_begin(sampled) + spec_step loop == generate_spec (K={k}, 200 tokens)", t == ref, n=len(t),
        first_diff=next((i for i, (a, b) in enumerate(zip(t, ref)) if a != b), -1))

    def split_run(seed, counted_extra=0):
        kw2 = dict(kw, seed=seed)
        eng.clear_pool()
        toks = [int(eng.spec_begin(ids, 100, [], k, **kw2))]
        toks += _drive(eng)
        eng.spec_end()
        counted = []
        if counted_extra:  # host T=1 steps in between (argmax, not sampled): they must be passed as counted tokens
            cur = toks[-1]
            for _ in range(counted_extra):
                lg = np.asarray(eng.decode(cur), dtype=np.float32)
                cur = int(np.argmax(lg))
                toks.append(cur)
                counted.append(cur)
        eng.spec_resume(toks[-1], 100, [], k, **kw2, counted_tokens=counted)
        toks += _drive(eng)
        eng.spec_end()
        cnt = np.asarray(eng.samp_counts())
        return toks, cnt

    a, ca = split_run(11)
    b, cb = split_run(11)
    hist = np.bincount(np.asarray(a), minlength=len(ca))
    rec(f"stream {nm}: spec_begin(100) / spec_end / spec_resume(100), same seed twice identical", a == b and len(a) == 200, n=len(a))
    rec(f"stream {nm}: samp_counts == histogram of the 200 generated tokens", np.array_equal(ca, hist) and np.array_equal(cb, hist),
        mismatched_ids=int((ca != hist).sum()), total=int(ca.sum()))
    c, cc = split_run(12, counted_extra=7)
    hist = np.bincount(np.asarray(c), minlength=len(cc))
    rec(f"stream {nm}: with 7 host T=1 tokens in between (counted_tokens): samp_counts == histogram of all {len(c)} tokens",
        np.array_equal(cc, hist), mismatched_ids=int((cc != hist).sum()), total=int(cc.sum()), n=len(c))
    eng.clear_pool()
    eng.generate_fast(ids, 4, [])
    try:
        eng.spec_resume(5, 10, [], k, temperature=1.0, seed=1)
        refused = False
        eng.spec_end()
    except Exception as e:  # noqa
        refused = "sampler state" in str(e)
    rec("stream: sampled spec_resume without a sampled spec_begin on this sequence throws", refused)
    # distribution: a resumed generation vs non-spec generate_sampled (e2e_extra parameters, tokens 0..5)
    ids2 = np.asarray(tok.encode(tok.apply_chat_template([{"role": "user", "content": "Pick one random English word and reply with only that word."}],
                                                         tokenize=False, add_generation_prompt=True, enable_thinking=False),
                                 add_special_tokens=False), dtype=np.int32)
    extra = dict(temperature=1.3, top_p=0.95, min_p=0.01, presence_penalty=0.8, frequency_penalty=0.8, repetition_penalty=1.1)
    V = 248320
    res = np.zeros((N, 6), dtype=np.int64)
    non = np.zeros((N, 6), dtype=np.int64)
    eng.clear_pool()
    for i in range(N):
        s = i + 1
        toks = [int(eng.spec_begin(ids2, 3, [], k, seed=s, **extra))]
        toks += _drive(eng)
        eng.spec_end()
        eng.spec_resume(toks[-1], 3, [], k, seed=s, **extra)
        toks += _drive(eng)
        eng.spec_end()
        res[i, :len(toks)] = toks[:6]
        o = eng.generate_sampled(ids2, 6, [], seed=1000003 + i, **extra)
        non[i, :len(o)] = o[:6]
        if i % 500 == 499:
            print(f"  [stream chi2] {i + 1}/{N}", flush=True)
    for j in range(6):
        ha, hb = np.bincount(res[:, j], minlength=V), np.bincount(non[:, j], minlength=V)
        stat, dof, pv = chi2_two_sample(ha, hb)
        rec(f"stream chi2 token {j}: resumed (begin 3 + resume 3) vs non-spec sampled (N={N})", pv > 1e-3, chi2=stat, dof=dof, pvalue=pv,
            support=int((ha > 0).sum()))
    pa, pb = res[:, 0] * V + res[:, 1], non[:, 0] * V + non[:, 1]
    u = np.unique(np.concatenate([pa, pb]))
    stat, dof, pv = chi2_two_sample(np.array([(pa == x).sum() for x in u]), np.array([(pb == x).sum() for x in u]))
    rec(f"stream chi2 pair (tokens 0,1): resumed vs non-spec (N={N})", pv > 1e-3, chi2=stat, dof=dof, pvalue=pv, cells=len(u))


def check_long(eng, prompts, rec):
    short = [n for n, (ids, _k) in prompts.items() if len(ids) <= 512]
    nm = short[0] if short else list(prompts)[0]
    ids = prompts[nm][0]
    kw = dict(temperature=1.0, seed=2026)
    eng.clear_pool()
    try:
        a = list(map(int, eng.generate_sampled(ids, 6000, [], **kw)))
        threw = False
    except Exception as e:  # noqa
        a, threw = [], str(e)
    rec(f"long {nm}: generate_sampled(n=6000) does not throw", not threw and len(a) == 6000, n=len(a), error=str(threw)[:80])
    if threw:
        return
    b = list(map(int, eng.generate_sampled(ids, 6000, [], **kw)))
    c = list(map(int, eng.generate_sampled(ids, 4000, [], **kw)))
    rec(f"long {nm}: same seed twice identical (6000 tokens)", a == b)
    rec(f"long {nm}: first 4000 tokens of n=6000 == the n=4000 run (position-keyed Philox)", a[:4000] == c,
        first_diff=next((i for i, (x, y) in enumerate(zip(a, c)) if x != y), -1))
    f5 = list(map(int, eng.generate_fast(ids, 5000, [])))
    f4 = list(map(int, eng.generate_fast(ids, 4096, [])))
    rec(f"long {nm}: generate_fast(n=5000)[:4096] == generate_fast(n=4096)", len(f5) == 5000 and f5[:4096] == f4,
        n5=len(f5), first_diff=next((i for i, (x, y) in enumerate(zip(f5, f4)) if x != y), -1))


# ------------------------------------------------------------------------------------------------ 6e.7: restricted select A/B
SAMP_F_FULL_RADIX, SAMP_F_STATS = 1, 4
AB_SETS = PARAM_SETS + [
    dict(temperature=0.7, top_k=20, top_p=0.95),  # the sbench sampling setting
    dict(temperature=0.7, top_p=0.95),
    dict(temperature=1.0, top_k=20, top_p=0.95, min_p=0.05),
    dict(temperature=1.0, top_k=20, top_p=0.95, repetition_penalty=1.1, presence_penalty=0.2),
]


def make_peaky_rows(rng, n, V):
    """LM-like rows: a Gaussian bulk and a few tens of tokens 8-25 nats above it (the hl window holds them)."""
    rows = []
    for i in range(n):
        x = rng.standard_normal(V).astype(np.float32) * float([0.8, 1.2, 1.8][i % 3])
        nt = int(rng.integers(3, 60))
        idx = rng.choice(V, nt, replace=False)
        x[idx] += (rng.uniform(8, 25, nt) * np.linspace(1.0, 0.5, nt)).astype(np.float32)
        rows.append(bf16_round(x)[0])
    return np.stack(rows)


def radix_ab_rows(ops, rec, tag, rows_bits, sets=None):
    """sample_rows with the restricted select (default) and with SAMP_F_FULL_RADIX: bitwise identical processed probabilities,
    pacc, res and full per row x parameter set. Returns {set index: (topk_fast, topk_rows, topp_fast, topp_rows)}."""
    V = rows_bits.shape[1]
    n_rows = rows_bits.shape[0]
    rng = np.random.default_rng(6007)
    out = {}
    for si, P in enumerate(AB_SETS):
        if sets is not None and si not in sets:
            continue
        kw = dict(temperature=P["temperature"], top_k=P.get("top_k", 0), top_p=P.get("top_p", 1.0), min_p=P.get("min_p", 0.0),
                  repetition_penalty=P.get("repetition_penalty", 1.0), presence_penalty=P.get("presence_penalty", 0.0),
                  frequency_penalty=P.get("frequency_penalty", 0.0), seed=4321 + si)
        bad = 0
        ops.sampler_fast_stats(True)
        st = np.zeros(8, dtype=np.uint64)
        for b in range((n_rows + 7) // 8):
            r0, r1 = b * 8, min(n_rows, b * 8 + 8)
            R = r1 - r0
            counts = np.zeros(V, dtype=np.int32)
            counts[rng.choice(V, 60, replace=False)] = rng.integers(1, 4, 60)
            pbits = np.zeros(V // 32 + 2, dtype=np.uint32)
            ids = rng.choice(V, 300, replace=False)
            np.bitwise_or.at(pbits, ids >> 5, (np.uint32(1) << (ids & 31).astype(np.uint32)))
            vtok = np.zeros(R, dtype=np.int32)
            rf = (rows_bits[r0:r1].astype(np.uint32) << 16).view(np.float32)
            for t in range(R):
                vtok[t] = int(np.argmax(rf[t])) if rng.random() < 0.5 else int(np.argsort(-rf[t])[rng.integers(0, 8)])
            oa = ops.sampler_test(rows_bits[r0:r1], counts, pbits.view(np.int32), vtok, 5000 + b, flags=SAMP_F_STATS, **kw)
            st += ops.sampler_fast_stats(True)
            ob = ops.sampler_test(rows_bits[r0:r1], counts, pbits.view(np.int32), vtok, 5000 + b, flags=SAMP_F_FULL_RADIX, **kw)
            same = (np.array_equal(oa["p"].view(np.uint32), ob["p"].view(np.uint32))
                    and np.array_equal(oa["pacc"].view(np.uint32), ob["pacc"].view(np.uint32))
                    and np.array_equal(oa["res"], ob["res"]) and np.array_equal(oa["full"], ob["full"]))
            bad += 0 if same else 1
        out[si] = (int(st[2]), int(st[1]), int(st[4]), int(st[3]))
        hk = f"{int(st[2])}/{int(st[1])}" if st[1] else "-"
        hp = f"{int(st[4])}/{int(st[3])}" if st[3] else "-"
        rec(f"radix_ab {tag} set{si:02d} {P}: restricted == full radix, bitwise", bad == 0, batches_differing=bad,
            topk_fast=hk, topp_fast=hp, hl_overflow=int(st[5]))
    return out


def check_radix_ab(ops, rec, n_rows=96):
    """6e.7 gate (synthetic rows): the A/B over Gaussian and LM-like rows x all parameter sets."""
    V = ops.cfg_vocab() if hasattr(ops, "cfg_vocab") else 248320
    ops.set_vocab_valid(V)
    rng = np.random.default_rng(6008)
    radix_ab_rows(ops, rec, "gauss", make_rows(rng, n_rows, V))
    radix_ab_rows(ops, rec, "peaky", make_peaky_rows(rng, n_rows, V))
