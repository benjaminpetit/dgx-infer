import numpy as np
def sm(x):
    x = x - x.max(-1, keepdims=True); e = np.exp(x); return e / e.sum(-1, keepdims=True)
for cfg in ["tap_block_input_k3", "tap_block_input_k7"]:
    d = np.load(f"{cfg}.npz")
    R, acc = d["realised"], d["acc"]; N, k, _ = R.shape
    am = R.argmax(-1)
    cand_pick = np.take_along_axis(d["cand"], am[..., None], -1)[..., 0]
    print(cfg, "N", N, "draft==cand[argmax realised]", (cand_pick == d["draft"]).mean())
    P = sm(R).max(-1)                         # max softmax of the walk scores per step
    srt = np.sort(R, -1); marg = srt[..., -1] - srt[..., -2]
    U = sm(d["unary"]).max(-1)                # unary (context-only) peakedness
    cum = np.cumprod(P, 1)
    print(" per-pos P(acc>=i):", np.round([(acc >= i).mean() for i in range(1, k + 1)], 3), " tok/round", round((1 + acc).mean(), 3))
    # conditional acceptance of position i given reached (acc >= i-1), by quintile of cum product
    for i in range(1, k + 1):
        reach = acc >= i - 1
        x = cum[reach, i - 1]; y = (acc[reach] >= i)
        qs = np.quantile(x, [0.2, 0.4, 0.6, 0.8])
        b = np.digitize(x, qs)
        print(f"  pos{i} reached {reach.sum():4d} cond {y.mean():.3f} | by cumP quintile:", " ".join(f"{y[b==j].mean():.2f}" for j in range(5)),
              "| cumP edges", np.round(qs, 3))
    # unconditional P(acc>=i) vs cum product bucket (what the policy needs: pi_i given features)
    for i in range(1, k + 1):
        x = cum[:, i - 1]; y = acc >= i
        edges = [0, .05, .1, .2, .3, .5, .7, 1.01]
        b = np.digitize(x, edges) - 1
        print(f"  pos{i} P(acc>={i}|cumP bin):", " ".join(f"[{edges[j]:.2f}+:{y[b==j].mean():.2f} n{(b==j).sum()}]" for j in range(len(edges) - 1) if (b == j).sum() > 0))
    np.savez(f"{cfg}_feat.npz", P=P, marg=marg, U=U, cum=cum, acc=acc, case=d["case"])
