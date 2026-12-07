import numpy as np
STRATA = {"strata128", "bench128", "chat1", "code2", "strata8k", "l8k"}
BASE, RP = 28.71, 0.58          # K1 cycle at T=4,kq=3 without the partial-accept replay share; replay extra on a partial accept
def C(T, kq, full):
    v = BASE
    v += 2.0 * (min(T, 4) - 4) + 1.9 * max(T - 4, 0)
    v += 0.24 * (kq - 3)
    return v + (0.07 if full else 0.07 + RP)
def run(acc, n, kq):
    tok = 1 + np.minimum(acc, n)
    cost = np.array([C(int(ni) + 1, kq, a >= ni) for a, ni in zip(acc, n)])
    return tok.sum() / cost.sum() * 1000, tok.mean(), cost.mean(), n.mean()
def nthr(cum, tau, kmax):
    ok = cum[:, :kmax] >= tau
    n = np.where(ok.all(1), kmax, ok.argmin(1))
    return np.maximum(n, 1)
def nrate(cum, kmax, kq, lam=None):
    # n* = argmax (1 + sum_{i<=n} cum_i) / C(n+1)  (expected-cost, partial replay at its mean)
    best = None
    N = cum.shape[0]
    E = 1 + np.cumsum(cum[:, :kmax], 1)
    sc = np.stack([E[:, n - 1] / (C(n + 1, kq, False) - 0.3) for n in range(1, kmax + 1)], 1)
    return sc.argmax(1) + 1
for cfg, kq in [("tap_block_input_k3", 3), ("tap_block_input_k7", 7)]:
    f = np.load(f"{cfg}_feat.npz"); acc, cum, case = f["acc"], f["cum"], f["case"]
    for grp, m in [("Strata6", np.isin(case, list(STRATA))), ("p0-p4", ~np.isin(case, list(STRATA))), ("all", np.ones(len(acc), bool))]:
        a, c = acc[m], cum[m]
        print(f"== {cfg} {grp} rounds {m.sum()}")
        for n in range(1, kq + 1):
            r = run(a, np.full(len(a), n), kq); print(f"   fixed n={n} kq={kq}: {r[0]:6.1f} tok/s  tok/cyc {r[1]:.3f}  ms {r[2]:.2f}")
        for kmax in sorted({3, min(5, kq), kq}):
            for tau in [0.1, 0.15, 0.2, 0.25, 0.3, 0.4]:
                r = run(a, nthr(c, tau, kmax), kq); print(f"   thr tau={tau:.2f} kmax={kmax}: {r[0]:6.1f}  tok/cyc {r[1]:.3f}  ms {r[2]:.2f}  rows {r[3]+1:.2f}")
            r = run(a, nrate(c, kmax, kq), kq); print(f"   rate-opt kmax={kmax}: {r[0]:6.1f}  tok/cyc {r[1]:.3f}  ms {r[2]:.2f}  rows {r[3]+1:.2f}")
