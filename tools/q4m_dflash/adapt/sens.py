import numpy as np
def mk(r, kqc=0.24, base=28.71, rp=0.58):
    def C(T, kq, full):
        return base + r * (T - 4) + kqc * (kq - 3) + (0.07 if full else 0.07 + rp)
    return C
def rate(acc, n, kq, C):
    tok = 1 + np.minimum(acc, n); cost = np.array([C(int(x) + 1, kq, a >= x) for a, x in zip(acc, n)]); return tok.sum() / cost.sum() * 1000
def nthr(cum, tau, kmax):
    ok = cum[:, :kmax] >= tau; n = np.where(ok.all(1), kmax, ok.argmin(1)); return np.maximum(n, 1)
k3 = np.load("tap_block_input_k3_feat.npz"); k7 = np.load("tap_block_input_k7_feat.npz")
for r in [1.5, 2.0, 2.5]:
    C = mk(r)
    b = rate(k3["acc"], np.full(len(k3["acc"]), 3), 3, C)
    best3 = max((rate(k3["acc"], nthr(k3["cum"], t, 3), 3, C), t) for t in [.1,.15,.2,.25,.3,.35,.4,.5])
    best5 = max((rate(k7["acc"], nthr(k7["cum"], t, 5), 5, C), t) for t in [.1,.15,.2,.25,.3,.35,.4,.5])
    best7 = max((rate(k7["acc"], nthr(k7["cum"], t, 7), 7, C), t) for t in [.1,.15,.2,.25,.3,.35,.4,.5])
    f7 = {n: rate(k7["acc"], np.full(len(k7["acc"]), n), 7, C) for n in (3, 4, 5)}
    print(f"r={r}: fixed k3 {b:.1f} | drop-only kq3 {best3[0]:.1f} (tau {best3[1]}) {100*(best3[0]/b-1):+.1f}% | kmax5 kq5* {best5[0]:.1f} (tau {best5[1]}) {100*(best5[0]/b-1):+.1f}% | kmax7 kq7 {best7[0]:.1f} (tau {best7[1]}) {100*(best7[0]/b-1):+.1f}% | k7dump fixed n3/4/5 {f7[3]:.1f}/{f7[4]:.1f}/{f7[5]:.1f}")
# tau chosen on Strata, applied to p-set (and reverse), kmax 7, r = 2
STR = {"strata128","bench128","chat1","code2","strata8k","l8k"}
C = mk(2.0)
for tr, te in [(True, False), (False, True)]:
    m = np.isin(k7["case"], list(STR)); mtr = m if tr else ~m; mte = ~mtr
    tbest = max((rate(k7["acc"][mtr], nthr(k7["cum"][mtr], t, 7), 7, C), t) for t in [.1,.15,.2,.25,.3,.35,.4,.5])[1]
    m3 = np.isin(k3["case"], list(STR)); m3te = m3 if te else ~m3
    base = rate(k3["acc"][m3te], np.full(m3te.sum(), 3), 3, C)
    print("train", "Strata" if tr else "p-set", "tau", tbest, "-> test gain", f"{100*(rate(k7['acc'][mte], nthr(k7['cum'][mte], tbest, 7), 7, C)/base-1):+.1f}%")
# per-prompt gains (kmax 7, tau 0.3) vs fixed k3 per prompt
for c in sorted(set(k7["case"])):
    a = k7["case"] == c; b = k3["case"] == c
    if b.sum() == 0: continue
    print(f"  {c:10s} k3 rounds {b.sum():3d} fixed {rate(k3['acc'][b], np.full(b.sum(),3), 3, C):5.1f} | adapt {rate(k7['acc'][a], nthr(k7['cum'][a], .3, 7), 7, C):5.1f}")
# sharper: pooled calibration table (k7), P(acc>=i | cumP_i in bin), positions 1..7 pooled
cum, acc = k7["cum"], k7["acc"]
edges = [0, .1, .2, .3, .4, .5, .7, .9, 1.01]
x = cum.ravel(); y = (acc[:, None] >= np.arange(1, 8)[None]).ravel()
b = np.digitize(x, edges) - 1
print("pooled calibration:", " ".join(f"[{edges[j]:.1f},{edges[j+1]:.1f}): {y[b==j].mean():.2f} (n {(b==j).sum()})" for j in range(len(edges)-1)))
