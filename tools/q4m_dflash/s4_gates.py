#!/usr/bin/env python3
"""S4 gates of the DFlash2 drafter in the server path, engine level through ServeEngine (Runner / Session / prefix cache), run inside a GPU window.

  ref     (Engine, no speculation) conversations: turn 1 (system block + source text + question), turn 2 (the model's answer + a follow-up), turn 3 (turn 2 with one token
          edited inside the turn-1 text: a partial-prefix hit); the non-speculative greedy outputs (generate_fast) -> JSON
  serve   (ServeEngine, env DGXI_SPEC_DRAFTER=dflash DGXI_DFLASH_DIR=/ckpt)  per conversation: turn 1 (cold, snapshots), turn 2 and 3 restored from the prefix cache, then the
          same prompts cold (use_cache off). Gates: every output == the non-speculative reference; restored requests ran with DFlash (stats drafter == 1);
          acceptance of the restored requests vs the cold ones within 2 pp per position (P(accepted >= i)) pooled; ring hash of the restored request == cold (DGXI_DF_RING_HASH=1)
  ttft    cold time to first token (cache on, unique prompts: the snapshots with the drafter ring are part of it), median of reps, for prompt sizes
usage: s4_gates.py MODE --model /model --ckpt /ckpt --json OUT [--ref REF.json] ..."""
import argparse
import glob
import json
import os
import statistics
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tools", "q4m_cuda"))
sys.path.insert(0, os.path.join(ROOT, "tools", "bench"))
STOP = [248046, 248044]
SIZES = [1200, 1900, 2600, 3300, 4600, 6200, 7800, 9500, 12500, 16000]  # source tokens of the 10 conversations (the ring window is 2048)
SYSTEM = ("You are a careful senior engineer. You review Python code, answer precisely, and when you propose a change you show the changed function only. "
          "Never invent APIs. Keep answers short.")


def source_text(tok, idx, n_tokens):
    files = sorted(glob.glob(os.path.join(os.path.dirname(os.__file__), "*.py")))
    txt = ""
    for j in range(len(files)):
        f = files[(idx * 7 + j) % len(files)]
        try:
            txt += f"# ---- {os.path.basename(f)}\n" + open(f).read() + "\n"
        except Exception:
            pass
        if len(txt) > n_tokens * 6:
            break
    ids = tok.encode(txt)[:n_tokens]
    return tok.decode(ids)


def gen_ref(eng, ids, n):
    from s2_gates import gen_fast
    return gen_fast(eng, ids, n, STOP)


def do_ref(a):
    import _dgxi_q4m as q
    from server.model_select import make_tok, make_template
    tok = make_tok(a.model)
    tpl = make_template(a.model, tok)
    eng = q.Engine(a.model, max_seq=32768, arena_mib=6144)

    def ids_of(msgs):
        return [int(x) for x in tpl.prompt_ids(msgs, enable_thinking=False)]

    convs = []
    for i, n in enumerate(SIZES[: a.convs]):
        src = source_text(tok, i, n)
        m1 = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": src + "\n\nQuestion: what is the most error-prone function above and why?"}]
        p1 = ids_of(m1)
        o1 = gen_ref(eng, p1, a.n)
        txt1 = tok.decode([t for t in o1 if t not in STOP])
        m2 = m1 + [{"role": "assistant", "content": txt1}, {"role": "user", "content": "Show a minimal fix for the problem you named, then list two tests for it."}]
        p2 = ids_of(m2)
        o2 = gen_ref(eng, p2, a.n)
        p3 = list(p2)
        q_pos = int(len(p1) * 0.75)  # one edited token inside the turn-1 text: the partial hit is the entry before it
        p3[q_pos] = (p3[q_pos] + 1) % 200000
        o3 = gen_ref(eng, p3, a.n)
        convs.append(dict(i=i, p1=p1, o1=o1, p2=p2, o2=o2, p3=p3, o3=o3, edit=q_pos))
        print(f"conv {i}: P1={len(p1)} P2={len(p2)} out {len(o1)}/{len(o2)}/{len(o3)}", flush=True)
    json.dump(dict(n=a.n, convs=convs), open(a.json, "w"))


def do_ref4(a):
    """Adds p4 / o4 to the reference file: turn 2 with one token edited 40 rows before its end (the HTTP partial-prefix hit), non-speculative output."""
    import _dgxi_q4m as q
    ref = json.load(open(a.ref))
    eng = q.Engine(a.model, max_seq=32768, arena_mib=6144)
    for c in ref["convs"]:
        p4 = list(c["p2"])
        p4[len(p4) - 40] = (p4[len(p4) - 40] + 1) % 200000
        c["p4"], c["o4"] = p4, gen_ref(eng, p4, ref["n"])
        print(f"conv {c['i']}: P4={len(p4)} out {len(c['o4'])}", flush=True)
    json.dump(ref, open(a.json, "w"))


def run(eng, ids, n, **kw):
    s = eng.start(np.asarray(ids, np.int32), n, STOP, spec=True, spec_k=-1 if not kw.get("k") else kw.pop("k"), **kw)
    toks = []
    while True:
        out, st = s.poll(200)
        toks += [int(x) for x in out]
        if st == 2:
            break
    if s.finish_reason == "error":
        raise RuntimeError(s.error)
    return toks, s.stats()


def P(st, i):  # P(accepted >= i + 1) per cycle
    return st["acc"][i] / max(st["cycles"], 1)


def pooled(rows, i):
    c = sum(r["cycles"] for r in rows)
    return sum(r["acc"][i] for r in rows) / max(c, 1)


def do_serve(a):
    import _dgxi_q4m as q
    ref = json.load(open(a.ref))
    n = ref["n"]
    kw = {"max_seq": 65536}
    kw.update(json.loads(os.environ.get("PF_OPTS", "{}")))  # PF: e.g. {"compute_chunk": 8192} (default: the engine's own default, 1024-row steps)
    eng = q.ServeEngine.load(a.model, kw)
    eng.set_cache_budget(float(a.cache_gib))
    res = dict(convs=[], gates=[])
    cached_rows, cold_rows = [], []

    def gate(tag, ok, info=""):
        print(("PASS " if ok else "FAIL ") + tag, info, flush=True)
        res["gates"].append(dict(gate=tag, ok=bool(ok), info=info))

    for c in ref["convs"]:
        i = c["i"]
        eng.cache_clear()
        t1, s1 = run(eng, c["p1"], n, digest=True, snap_at=[len(c["p1"]) // 2])
        gate(f"conv{i} turn1 cold == non-spec", t1 == c["o1"], f"P1={len(c['p1'])} drafter={s1.get('drafter')} tok/cycle={s1['emitted'] / max(s1['cycles'], 1):.2f}")
        row = dict(i=i, P1=len(c["p1"]), snaps=s1.get("snaps"))
        mid = (len(c["p1"]) // 2) // 1024 * 1024  # the snap_at entry of turn 1 (rows); turn 3 can only restore it
        for tag, p, o, expect in (("turn2", c["p2"], c["o2"], True), ("turn3", c["p3"], c["o3"], mid >= 1024)):
            tc, sc = run(eng, p, n, digest=True)  # restored from the cache (partial prefix: the entry is shorter than the prompt)
            gate(f"conv{i} {tag} restored == non-spec", tc == o, f"cached={sc['cached_tokens']}/{len(p)} drafter={sc.get('drafter')}/{sc.get('drafter_end')}")
            gate(f"conv{i} {tag} restored with DFlash", (sc["cached_tokens"] > 0 and sc.get("drafter") == 1) if expect else sc.get("drafter") == 1,
                 f"cached={sc['cached_tokens']} drafter={sc.get('drafter')} (hit expected: {expect})")
            tk, sk = run(eng, p, n, digest=True, use_cache=False)
            gate(f"conv{i} {tag} cold == non-spec", tk == o, f"drafter={sk.get('drafter')}")
            hc, hk = sc.get("df_ring_hash"), sk.get("df_ring_hash")
            row[tag] = dict(cached=sc["cached_tokens"], P=len(p), cycles_c=sc["cycles"], cycles_k=sk["cycles"], emitted_c=sc["emitted"], emitted_k=sk["emitted"],
                            ring_hash_equal=(hc == hk) if hc is not None else None, ttft_c=sc["ttft_ms"], ttft_k=sk["ttft_ms"])
            if sc["cached_tokens"] > 0:  # only the restored requests enter the acceptance comparison
                cached_rows.append(dict(cycles=sc["cycles"], emitted=sc["emitted"], acc=sc["acc"]))
                cold_rows.append(dict(cycles=sk["cycles"], emitted=sk["emitted"], acc=sk["acc"]))
        res["convs"].append(row)
        print(json.dumps(row), flush=True)
    pc = [pooled(cached_rows, k) for k in range(3)]
    pk = [pooled(cold_rows, k) for k in range(3)]
    tc = sum(r["emitted"] for r in cached_rows) / sum(r["cycles"] for r in cached_rows)
    tk = sum(r["emitted"] for r in cold_rows) / sum(r["cycles"] for r in cold_rows)
    res["acc_cached"], res["acc_cold"], res["tok_cycle_cached"], res["tok_cycle_cold"] = pc, pk, tc, tk
    res["cycles_cached"], res["cycles_cold"] = sum(r["cycles"] for r in cached_rows), sum(r["cycles"] for r in cold_rows)
    ok = all(abs(x - y) <= 0.02 for x, y in zip(pc, pk))
    gate("acceptance of restored requests within 2 pp of cold (pooled P(acc >= i), i = 1..3)", ok,
         f"cached {[round(x, 3) for x in pc]} tok/cycle {tc:.3f} ({res['cycles_cached']} cycles); cold {[round(x, 3) for x in pk]} tok/cycle {tk:.3f} ({res['cycles_cold']} cycles)")
    eq = [r[t]["ring_hash_equal"] for r in res["convs"] for t in ("turn2", "turn3") if r.get(t, {}).get("ring_hash_equal") is not None]
    if eq:
        gate("ring window hash of restored == cold (all restored requests)", all(eq), f"{sum(eq)}/{len(eq)}")
    cs = eng.cache_stats()
    res["cache"] = {k: v for k, v in cs.items() if k != "list"}
    nfail = sum(1 for g in res["gates"] if not g["ok"])
    print(f"==== {len(res['gates']) - nfail}/{len(res['gates'])} gates pass", flush=True)
    json.dump(res, open(a.json, "w"), indent=1)
    return nfail == 0


def do_sampled(a):
    """DGXI_DF_SAMPLED=1: sampled requests (T = 1, top_k 20, top_p 0.95, fixed seed) restored from the prefix cache draft with DFlash (ring from the entry); the same request cold must give
    the same tokens (identical ring => identical drafts and draws) and the same acceptance."""
    import _dgxi_q4m as q
    ref = json.load(open(a.ref))
    eng = q.ServeEngine.load(a.model, {"max_seq": 65536})
    eng.set_cache_budget(float(a.cache_gib))
    res = dict(gates=[], rows=[])
    kw = dict(temperature=1.0, top_k=20, top_p=0.95, seed=7)
    rc, rk = [], []

    def gate(tag, ok, info=""):
        print(("PASS " if ok else "FAIL ") + tag, info, flush=True)
        res["gates"].append(dict(gate=tag, ok=bool(ok), info=info))

    for c in ref["convs"]:
        eng.cache_clear()
        t1, s1 = run(eng, c["p1"], a.n, **kw)
        tc, sc = run(eng, c["p2"], a.n, digest=True, **kw)
        tk, sk = run(eng, c["p2"], a.n, digest=True, use_cache=False, **kw)
        gate(f"conv{c['i']} sampled restored uses DFlash", sc["cached_tokens"] > 0 and sc.get("drafter") == 1 and sk.get("drafter") == 1,
             f"cached={sc['cached_tokens']} drafter={sc.get('drafter')}/{sk.get('drafter')} t1 drafter={s1.get('drafter')}")
        gate(f"conv{c['i']} sampled restored == cold (same seed)", tc == tk, f"tokens {len(tc)}/{len(tk)} cycles {sc['cycles']}/{sk['cycles']}")
        rc.append(dict(cycles=sc["cycles"], emitted=sc["emitted"], acc=sc["acc"]))
        rk.append(dict(cycles=sk["cycles"], emitted=sk["emitted"], acc=sk["acc"]))
    pc, pk = [pooled(rc, k) for k in range(3)], [pooled(rk, k) for k in range(3)]
    gate("sampled acceptance restored within 2 pp of cold", all(abs(x - y) <= 0.02 for x, y in zip(pc, pk)), f"restored {[round(x, 3) for x in pc]} cold {[round(x, 3) for x in pk]}")
    json.dump(res, open(a.json, "w"), indent=1)
    return all(g["ok"] for g in res["gates"])


def do_ttft(a):
    import _dgxi_q4m as q
    from server.model_select import make_tok
    tok = make_tok(a.model)
    eng = q.ServeEngine.load(a.model, {"max_seq": 65536})
    eng.set_cache_budget(float(a.cache_gib))
    res = dict(rows=[])
    for n in [int(x) for x in a.sizes.split(",")]:
        ts = []
        for r in range(a.reps + 1):
            src = source_text(tok, 3 + r * 5, n)
            ids = [int(x) for x in tok.encode(f"[{r}-{n}-{time.time_ns()}] " + src)][:n]
            t, st = run(eng, ids, 8, snap_at=[len(ids) // 2])
            if r:  # the first one is a warm-up of the size
                ts.append(st["ttft_ms"])
        res["rows"].append(dict(n=n, ttft_ms=ts, median=statistics.median(ts)))
        print(f"cold TTFT n={n}: {ts} median {statistics.median(ts):.1f} ms", flush=True)
    json.dump(res, open(a.json, "w"), indent=1)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["ref", "ref4", "serve", "sampled", "ttft"])
    ap.add_argument("--model", default="/model")
    ap.add_argument("--ref")
    ap.add_argument("--json", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--convs", type=int, default=10)
    ap.add_argument("--cache-gib", type=float, default=8.0)
    ap.add_argument("--sizes", default="1500,4000,16000,32000")
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    ok = {"ref": do_ref, "ref4": do_ref4, "serve": do_serve, "sampled": do_sampled, "ttft": do_ttft}[a.mode](a)
    sys.exit(0 if ok in (None, True) else 1)


if __name__ == "__main__":
    main()
