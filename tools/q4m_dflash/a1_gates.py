#!/usr/bin/env python3
"""A1 GPU-window body (docs/qwen4_adaptive_plan.md stage A1): dumps of the DFlash cycle at query width 7 (greedy and sampled) and the exact greedy
trajectory replay with the engine's own drafter (df_test_draft, kq 3 / 5 / 7 at every committed position). Engine module _dgxi_q4m; env-gated debug dump only
(df_set_dump), engine behaviour with the dump off is unchanged.

  greedy   per prompt: engine dump at k = 7 (greedy, the committed sequence and the per-cycle drafts / scores / accepted counts), engine k = 3 / 5 acceptance
           (spec_stats), then the replay: for every committed position Q the drafter's block at kq in {3, 5, 7} on the committed tap rows (ring incremental),
           with the greedy truth. Output npz per prompt (no tap rows are written).
  sampled  per prompt and seed, k = 7 and k = 3 dumps with the recipe sampling (T 1.0, top_p 0.95, top_k 20): scores, max q, q(draft), pacc[T-1] = min(1, p/q), c.

usage (inside the GPU window, tools/q4m_cuda/run_gpu_conc.sh + tools/q4m_dflash/a1_w.sh): a1_gates.py MODE --prompts a,b --out-dir DIR"""
import argparse
import glob
import json
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools", "q4m_cuda"))
sys.path.insert(0, os.path.join(ROOT, "tools", "bench"))
from q4m_spec_bench import STOP, build_prompts  # noqa: E402

BASE = ["strata128", "bench128", "chat1", "code2", "strata8k", "l8k", "p0", "p1", "p2", "p3", "p4"]
EXTRA = ["agent", "l14k"]
AGENT = ("You are a coding agent with these tools: read_file(path), search(pattern, path), run_tests(target), apply_patch(diff). Think step by step about which "
         "tool to call first. Task: the test `test_parse_quoted_fields` in `csv/parser.rs` fails intermittently with an off-by-one error when a quoted field ends "
         "exactly at the end of the line and the line has a trailing carriage return. Plan the investigation, then emit the first tool call as JSON "
         "{\"tool\": ..., \"args\": ...} together with a short justification, and describe what you expect the result to show.")


def extra_ids(model, name):
    from server.model_select import make_tok, make_template
    tok = make_tok(model)
    tpl = make_template(model, tok)

    def ids_of(text, think):
        kw = {} if think else {"enable_thinking": False}
        return [int(x) for x in tpl.prompt_ids([{"role": "user", "content": text}], **kw)]
    if name == "agent":
        return ids_of(AGENT, True)
    if name == "l14k":
        files = sorted(glob.glob(os.path.join(os.path.dirname(os.__file__), "*.py")))
        txt = ""
        for f in files[::-1]:  # a different slice of the stdlib than l8k
            try:
                txt += f"# ---- {os.path.basename(f)}\n" + open(f).read() + "\n"
            except Exception:
                pass
            if len(tok.encode(txt)) > 14000:
                break
        body = tok.decode(tok.encode(txt)[:14000 - 120])
        return ids_of(body + "\n\nQuestion: list the three functions above that are the most error prone and explain why, then show a hardened version of one of them.", False)
    raise SystemExit("unknown prompt " + name)


def get_prompts(model, names):
    out = build_prompts(model, [n for n in names if n not in EXTRA])
    for n in names:
        if n in EXTRA:
            out[n] = (extra_ids(model, n), "extra")
    return {n: out[n] for n in names}


def mk(a):
    import _dgxi_q4m as q
    eng = q.Engine(a.model, max_seq=a.max_seq, arena_mib=6144)
    if a.dv_order:
        print("draft order:", eng.set_draft_order(a.dv_order), "ids", flush=True)
    eng.df_load(a.ckpt)
    print("drafter loaded", eng.df_info(), flush=True)
    return q, eng


def gen(q, eng, ids, n, k, dv, sample=None):
    q.set_dflash_default(True)
    if sample is None:
        return [int(x) for x in eng.spec_generate(np.array(ids, dtype=np.int64), k, 0.0, True, True, n, STOP, 1024, draft_vocab=dv)]
    t, tk, tp, seed = sample
    return [int(x) for x in eng.spec_generate(np.array(ids, dtype=np.int64), k, 0.0, True, True, n, STOP, 1024, t, tk, tp, 0.0, 1.0, 0.0, 0.0, seed, dv)]


def sstats(eng):
    st = eng.spec_stats()
    c = max(st["cycles"], 1)
    return dict(cycles=st["cycles"], tokens=st["tokens"], tok_per_round=st["tok_per_cycle"], acc=[st[f"acc{i}"] / c for i in range(1, 8)],
                ms_per_cycle=st["ms_cycles"] / c)


def pack_rounds(rounds, with_taps=False):
    """round i = verify cycle i (taps, c, emit, pacc) + the block drafted at its end (draft, scores, cand_val, qmax, qd) for cycle i + 1; round 0 = the prefill entry"""
    d = dict(pos0=[r["pos0"] for r in rounds], T=[r["T"] for r in rounds], c=[r["c"] for r in rounds], anchor=[r["anchor"] for r in rounds],
             kq=[r["kq"] for r in rounds], draft=np.stack([r["draft"] for r in rounds]), scores=np.stack([r["scores"] for r in rounds]),
             cand_val=np.stack([r["cand_val"] for r in rounds]), cand_tok=np.stack([r["cand_tok"] for r in rounds]))
    d = {k: np.asarray(v) for k, v in d.items()}
    emit = np.full((len(rounds), 8), -1, np.int32)
    for i, r in enumerate(rounds):
        e = np.asarray(r["emit"])
        emit[i, :len(e)] = e
    d["emit"] = emit
    if any(len(r["qmax"]) for r in rounds):
        kq = max(len(r["qmax"]) for r in rounds)
        fill = lambda key: np.stack([r[key] if len(r[key]) else np.full(kq, np.nan, np.float32) for r in rounds])  # noqa: E731
        d["qmax"], d["qd"], d["qsum"] = fill("qmax"), fill("qd"), fill("qsum")
        pa = np.full((len(rounds), 8), np.nan, np.float32)
        for i, r in enumerate(rounds):
            pa[i, :len(r["pacc"])] = r["pacc"]
        d["pacc"] = pa
    return d


def do_greedy(a, q, eng):
    names = a.prompts.split(",")
    prompts = get_prompts(a.model, names)
    os.makedirs(a.out_dir, exist_ok=True)
    gen(q, eng, prompts[names[0]][0], 24, 3, a.dv)  # warm-up (graph capture)
    gen(q, eng, prompts[names[0]][0], 24, 7, a.dv)
    for nm in names:
        try:
            greedy_one(a, q, eng, nm, prompts[nm][0])
        except Exception as ex:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print(f"[{nm}] FAILED: {ex}", flush=True)


def greedy_one(a, q, eng, nm, ids):
    if True:
        n = a.n_agent if nm == "agent" else a.n
        t0 = time.time()
        eng_acc = {}
        for k in (3, 5):
            o = gen(q, eng, ids, n, k, a.dv)
            eng_acc[k] = sstats(eng)
            eng_acc[k]["len"] = len(o)
        eng.df_set_dump(True)
        out = gen(q, eng, ids, n, 7, a.dv)
        st7 = sstats(eng)
        rounds = eng.df_dump_take()
        eng.df_set_dump(False)
        assert out == gen(q, eng, ids, n, 3, a.dv), "greedy outputs differ between k = 7 and k = 3"
        try:
            eng.spec_end()
        except Exception as ex:  # noqa: BLE001
            print("spec_end:", ex, flush=True)
        Lp = len(ids)
        # committed tap rows by position: round 0 = the last M prompt rows, round i >= 1 = its first c rows
        TAP = {}
        r0 = rounds[0]
        assert r0["T"] == 0
        M = r0["c"]
        for j in range(M):
            TAP[r0["pos0"] + j] = r0["taps"][j]
        for r in rounds[1:]:
            for j in range(r["c"]):
                TAP[r["pos0"] + j] = r["taps"][j]
        Qs = [Qp for Qp in range(Lp, Lp + len(out) - 8) if (Qp - 1) in TAP]  # states with 7 truth tokens after the anchor (anchor = out[Q - Lp] at position Q)
        assert len(Qs) >= len(out) - 12, (len(Qs), len(out), max(TAP), Lp)
        res = {kq: dict(draft=[], scores=[], cand_val=[], idx=[]) for kq in (3, 5, 7)}
        for ii, Qpos in enumerate(Qs):
            if ii == 0:
                rows = np.stack([TAP[p] for p in range(Lp - M, Lp)])
                first = (rows, Lp - M)
            else:
                first = (np.asarray(TAP[Qpos - 1])[None], Qpos - 1)
            anchor = out[Qpos - Lp]
            for j, kq in enumerate((7, 5, 3)):
                if j == 0:
                    o = eng.df_test_draft(np.ascontiguousarray(first[0]), first[1], anchor, kq, ii == 0, a.dv)
                else:
                    o = eng.df_test_draft(np.zeros((0, 10240), np.uint16), Qpos, anchor, kq, False, a.dv)
                res[kq]["draft"].append(o["draft"])
                res[kq]["scores"].append(o["scores"])
                res[kq]["cand_val"].append(o["cand_val"])
                res[kq]["idx"].append(o["idx"])
        arr = {f"{key}_kq{kq}": np.stack(v) for kq, d in res.items() for key, v in d.items()}
        arr.update({f"eng_{k}": v for k, v in pack_rounds(rounds).items()})
        arr.update(out=np.array(out), Lp=np.array([Lp]), Qs=np.array(Qs))
        np.savez_compressed(os.path.join(a.out_dir, f"greedy_{nm}.npz"), **arr)
        # drafter-block agreement between the engine's own kq = 7 block (state Q_i = pos0 + c of cycle i) and the replay at the same state
        eqs = []
        for i, r in enumerate(rounds[1:], 1):
            Qi = r["pos0"] + r["c"]
            if Qi in set(Qs):
                eqs.append(bool(np.array_equal(r["draft"], res[7]["draft"][Qi - Lp])))
        rec = dict(prompt=nm, Lp=Lp, n_out=len(out), n_states=len(Qs), eng_k7=st7, eng_k3=eng_acc[3], eng_k5=eng_acc[5],
                   engine_vs_replay_block_equal=float(np.mean(eqs)) if eqs else None, n_cmp=len(eqs), secs=time.time() - t0)
        print(json.dumps(rec), flush=True)
        with open(os.path.join(a.out_dir, "greedy_summary.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")


def do_sampled(a, q, eng):
    names = a.prompts.split(",")
    prompts = get_prompts(a.model, names)
    os.makedirs(a.out_dir, exist_ok=True)
    seeds = [int(x) for x in a.seeds.split(",")]
    sp = (1.0, 20, 0.95)
    gen(q, eng, prompts[names[0]][0], 24, 3, a.dv, sample=sp + (1,))
    gen(q, eng, prompts[names[0]][0], 24, 7, a.dv, sample=sp + (1,))
    for nm in names:
        ids = prompts[nm][0]
        n = a.n_agent if nm == "agent" else a.n
        for k in (7, 3):
            arrs = {}
            for sd in seeds:
                eng.df_set_dump(True)
                out = gen(q, eng, ids, n, k, a.dv, sample=sp + (sd,))
                st = sstats(eng)
                rounds = eng.df_dump_take()
                eng.df_set_dump(False)
                pr = pack_rounds(rounds)
                for key, v in pr.items():
                    arrs[f"s{sd}_{key}"] = v
                arrs[f"s{sd}_out"] = np.array(out)
                rec = dict(prompt=nm, k=k, seed=sd, Lp=len(ids), n_out=len(out), cycles=st["cycles"], tok_per_round=st["tok_per_round"], acc=st["acc"][:k],
                           qsum_range=[float(np.nanmin(pr["qsum"])), float(np.nanmax(pr["qsum"]))] if "qsum" in pr else None)
                print(json.dumps(rec), flush=True)
                with open(os.path.join(a.out_dir, "sampled_summary.jsonl"), "a") as f:
                    f.write(json.dumps(rec) + "\n")
            np.savez_compressed(os.path.join(a.out_dir, f"sampled_k{k}_{nm}.npz"), **arrs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["greedy", "sampled"])
    ap.add_argument("--model", default="/model")
    ap.add_argument("--ckpt", default="/ckpt")
    ap.add_argument("--prompts", default=",".join(BASE + EXTRA))
    ap.add_argument("--dv", type=int, default=65536)
    ap.add_argument("--dv-order", default="")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--n-agent", type=int, default=384)
    ap.add_argument("--seeds", default="101,102,103,104,105")
    ap.add_argument("--max-seq", type=int, default=16384)
    ap.add_argument("--out-dir", default="build/q4m/a1")
    a = ap.parse_args()
    if a.mode == "sampled":
        os.environ["DGXI_DF_SAMPLED"] = "1"
        os.environ["DGXI_DF_DUMP_NOTAPS"] = "1"
    q, eng = mk(a)
    {"greedy": do_greedy, "sampled": do_sampled}[a.mode](a, q, eng)


if __name__ == "__main__":
    main()
