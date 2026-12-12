#!/usr/bin/env python3
"""7.4.5 sampled logprobs path against a running server (no engine load, so no downtime).

  tools/server/run_cpu.sh tools/eval/server/logprobs_http_check.py --base http://127.0.0.1:8000

H1: the same seed twice gives the same text (T 1.0, top_k 20, top_p 0.95, logprobs on = host sampler).
H2: first-token distribution of `--draws` seeded single-token draws on a flat prompt ("name a random animal") against
    the exact truncated distribution built from the greedy request's top-20 log-probs: no draw outside the kept set and
    a chi-square p > 1e-3 (bins with expected count < 5 merged).
"""
import argparse
import json
import math
import sys
import time
import urllib.request


def chi2_sf(x, k):
    """Upper tail of chi-square(k) at x: the regularised upper incomplete gamma Q(k/2, x/2) (series / continued fraction)."""
    a, x = k / 2.0, x / 2.0
    if x <= 0:
        return 1.0
    lg = a * math.log(x) - x - math.lgamma(a)
    if x < a + 1:  # P by series
        s = t = 1.0 / a
        n = a
        for _ in range(1000):
            n += 1
            t *= x / n
            s += t
            if abs(t) < abs(s) * 1e-15:
                break
        return max(0.0, 1.0 - s * math.exp(lg))
    b, c, d = x + 1 - a, 1e300, 1 / (x + 1 - a)  # Q by Lentz continued fraction
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1 / d
        h *= d * c
        if abs(d * c - 1) < 1e-15:
            break
    return math.exp(lg) * h


PROMPT = ("<|im_start|>user\nName a random animal. Reply with one word only.<|im_end|>\n"
          "<|im_start|>assistant\n<think></think>")
SP = {"temperature": 1.0, "top_k": 20, "top_p": 0.95}


def post(base, body):
    req = urllib.request.Request(base + "/v1/completions", json.dumps(body).encode(), {"content-type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=600).read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--draws", type=int, default=600)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    fails = []
    r1 = post(a.base, dict(prompt=PROMPT, max_tokens=32, logprobs=1, seed=11, **SP))
    r2 = post(a.base, dict(prompt=PROMPT, max_tokens=32, logprobs=1, seed=11, **SP))
    ok = r1["choices"][0]["text"] == r2["choices"][0]["text"]
    print(f"{'PASS' if ok else 'FAIL'} H1 seed reproducible text={r1['choices'][0]['text']!r}", flush=True)
    fails += [] if ok else ["H1"]
    ref = post(a.base, dict(prompt=PROMPT, max_tokens=1, temperature=0, logprobs=20))
    top = sorted(ref["choices"][0]["logprobs"]["top_logprobs"][0].items(), key=lambda kv: -kv[1])
    m = top[0][1]
    p = [math.exp(v - m) for _, v in top]
    s = sum(p)
    p = [x / s for x in p]
    c, k = 0.0, 0
    while k < len(p):
        c += p[k]
        k += 1
        if c >= 0.95:
            break
    while k < len(p) and p[k] == p[k - 1]:
        k += 1
    kept = [t for t, _ in top[:k]]
    pk = [x / sum(p[:k]) for x in p[:k]]
    cnt = {t: 0 for t in kept}
    other = []
    t0 = time.perf_counter()
    for d in range(a.draws):
        r = post(a.base, dict(prompt=PROMPT, max_tokens=1, logprobs=0, seed=5000 + d, **SP))
        t = r["choices"][0]["logprobs"]["tokens"][0]
        if t in cnt:
            cnt[t] += 1
        else:
            other.append(t)
    exp_ = [x * a.draws for x in pk]
    big = [i for i in range(k) if exp_[i] >= 5]
    small = [i for i in range(k) if exp_[i] < 5]
    chi = sum((cnt[kept[i]] - exp_[i]) ** 2 / exp_[i] for i in big)
    if small:
        o, e = sum(cnt[kept[i]] for i in small), sum(exp_[i] for i in small)
        chi += (o - e) ** 2 / e
    dof = len(big) + (1 if small else 0) - 1
    pval = chi2_sf(chi, dof) if dof > 0 else 1.0
    ok = not other and pval > 1e-3 and dof >= 2
    print(f"{'PASS' if ok else 'FAIL'} H2 first-token distribution draws={a.draws} kept={k} dof={dof} chi2={chi:.2f} "
          f"p={pval:.3g} outside={len(other)} wall_s={time.perf_counter() - t0:.0f}", flush=True)
    print("   expected vs observed:", ", ".join(f"{kept[i]!r} {exp_[i]:.0f}/{cnt[kept[i]]}" for i in range(k)), flush=True)
    fails += [] if ok else ["H2"]
    if a.json:
        json.dump({"kept": kept, "p": pk, "counts": cnt, "outside": other, "chi2": chi, "dof": dof, "p_value": pval,
                   "fails": fails}, open(a.json, "w"), indent=1)
    print(f"{2 - len(fails)}/2 PASS", flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
