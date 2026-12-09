#!/usr/bin/env python3
"""QB: batched-cycle cost at long context (docs/qwen4_results.md "QB: batched long-context select"). Engine level, K = 1 (2 rows per sequence).
For each context length: prefill 4 distinct long prompts (stdlib code slices) into 4 slots once, then
  - batched cycles over slots [0..n) for n in --nseq (ms of the cycle call, median of --cycles after 3 warm-up cycles), plus the solo cycle of slot 0;
  - the token streams of every slot are hashed (md5 over all committed tokens) so two builds / switch settings can be compared bit for bit.
--nsys: wrap the n = 4 batched cycles of each context in a cuProfilerStart/Stop range (run under nsys --capture-range=cudaProfilerApi --capture-range-end=repeat).
--onepass 0|1 sets Engine.set_qsa_onepass (the engine-wide flag; default: leave the env setting).
usage (container, cwd /src): qb_bench.py --ctx 8000,32000,62000,120000 --json F.json"""
import argparse, ctypes, glob, hashlib, json, os, statistics, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (HERE, ROOT, os.path.join(ROOT, "tools", "bench"), os.path.join(ROOT, "tools", "q4m_dflash")):
    sys.path.insert(0, p)
from q4m_spec_bench import STOP  # noqa: E402

DV = 32768
try:
    _cu = ctypes.CDLL("libcuda.so.1")
except OSError:
    _cu = None


def long_prompts(model, ntok, n, skip=0):
    from server.model_select import make_tok, make_template
    tok = make_tok(model)
    tpl = make_template(model, tok)
    files = sorted(glob.glob(os.path.join(os.path.dirname(os.__file__), "*.py")))
    out = []
    start = skip
    for i in range(n):
        txt = ""
        j = start
        while len(txt) < ntok * 3.6 and j < len(files):
            try:
                txt += f"# ---- {os.path.basename(files[j])}\n" + open(files[j]).read() + "\n"
            except Exception:
                pass
            j += 1
        start = j
        ids = tok.encode(txt)[:ntok - 150]
        q = tok.decode(ids) + "\n\nQuestion: pick the most complex function in the code above, explain what it does step by step and propose a simpler version."
        out.append([int(x) for x in tpl.prompt_ids([{"role": "user", "content": q}], enable_thinking=False)])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model")
    ap.add_argument("--ctx", default="8000,32000,62000,120000")
    ap.add_argument("--nseq", default="2,3,4")
    ap.add_argument("--cycles", type=int, default=40)
    ap.add_argument("--max-seq", type=int, default=131072 + 4096)
    ap.add_argument("--arena-mib", type=int, default=3072)
    ap.add_argument("--nsys", action="store_true")
    ap.add_argument("--nsys-cycles", type=int, default=8)
    ap.add_argument("--onepass", type=int, default=-1)
    ap.add_argument("--arms", default="0,1", help="DGXI_QSA_ONEPASS_B settings (Engine.set_qsa_onepass_b), interleaved in blocks of --block cycles")
    ap.add_argument("--block", type=int, default=10)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    import _dgxi_q4m as q
    eng = q.Engine(a.model, max_seq=a.max_seq, arena_mib=a.arena_mib)
    eng.set_draft_order("/src/server/draft_order_q4m.bin")
    eng.slots_init(4, a.max_seq)
    res0 = None
    if a.onepass >= 0:
        eng.set_qsa_onepass(bool(a.onepass))
    res = dict(rows=[], hashes={})
    for ntok in [int(x) for x in a.ctx.split(",")]:
        lp = long_prompts(a.model, ntok, 4)
        print("ctx", ntok, [len(p) for p in lp], flush=True)
        toks = {}
        for i, p in enumerate(lp):
            toks[i] = [int(eng.spec_begin_slot(i, np.array(p, dtype=np.int64), 1, 0.0, True, True, 2000, list(STOP), 1024, draft_vocab=DV))]

        def cyc(slots):
            t0 = time.perf_counter()
            outs = eng.spec_cycle_batch(slots) if len(slots) > 1 else [eng.spec_cycle_slot(slots[0])]
            ms = (time.perf_counter() - t0) * 1000.0
            nt = 0
            for s, o in zip(slots, outs):
                o = [int(x) for x in o]
                toks[s] += o
                nt += len(o)
            return ms, nt

        arms = [int(x) for x in a.arms.split(",")]
        for n in [int(x) for x in a.nseq.split(",")] + [1]:
            slots = list(range(n))
            for arm in arms:
                eng.set_qsa_onepass_b(bool(arm), True)
                for _ in range(3):
                    cyc(slots)
                if a.nsys and n == 4:
                    _cu.cuProfilerStart()
                    for _ in range(a.nsys_cycles):
                        cyc(slots)
                    _cu.cuProfilerStop()
            ms = {arm: [] for arm in arms}
            nts = {arm: 0 for arm in arms}
            for blk in range(max(1, a.cycles // a.block)):
                for arm in arms:
                    eng.set_qsa_onepass_b(bool(arm), True)
                    for _ in range(a.block):
                        m, nt = cyc(slots)
                        ms[arm].append(m)
                        nts[arm] += nt
            for arm in arms:
                r = dict(ctx=ntok, lens=[len(p) for p in lp], n=n, arm=arm, ms_p50=statistics.median(ms[arm]), ms_mean=statistics.mean(ms[arm]),
                         tok_per_cycle=nts[arm] / len(ms[arm]), agg_tok_s=nts[arm] / (sum(ms[arm]) / 1000.0))
                print(f"ctx {ntok:6d} n={n} B={arm} ms p50 {r['ms_p50']:6.2f} mean {r['ms_mean']:6.2f} tok/cyc {r['tok_per_cycle']:.2f} agg {r['agg_tok_s']:.1f}", flush=True)
                res["rows"].append(r)
        res["hashes"][str(ntok)] = {str(i): [len(t), hashlib.md5(np.array(t, dtype=np.int64).tobytes()).hexdigest()] for i, t in toks.items()}
        for i in range(4):
            eng.spec_end_slot(i)
        if a.json:
            json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
