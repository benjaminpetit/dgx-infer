#!/usr/bin/env python3
"""Q5 sampling gates: the Phase 6d tests (tools/eval/spec/samp_checks.py, unchanged) run against the q4m engine through thin adapters.
  sampler      processed distribution of sample_rows vs the numpy port of vLLM's sampler (200 rows x 12 parameter sets, V = 248320), draws, masked
               vocabulary sets and the temperature-0-with-penalties sets
  accept_dist  the production rejection rule on synthetic distributions (8 cases, N = 1e6)
  seed         same seed -> same output (spec, non-spec, graph vs eager), different seed differs, temperature 0 == greedy
  e2e_dist     first 5 tokens of N sampled generations: speculative K = 3 vs non-speculative, two-sample chi-square (p > 1e-3)
  e2e_extra    high-entropy prompt with every parameter active (T = 1.3, top_p, min_p, presence / frequency / repetition), 6 tokens
  greedy_pen   temperature 0 with penalties: spec == non-spec
usage: q4m_spec_samp.py --model /model --out FILE --mode sampler,accept,seed,e2e,extra [--n 4000]"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "eval", "spec"))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import samp_checks as sc  # noqa: E402

V = 248320


class Ops:
    def __init__(self, eng):
        self.e = eng

    def cfg_vocab(self):
        return V

    def set_vocab_valid(self, v):
        self.e.set_vocab_valid(int(v))

    def vocab_valid(self):
        return self.e.vocab_valid()

    def sampler_test(self, logits, counts, pbits, vtok, pos, **kw):
        return self.e.sampler_test(np.ascontiguousarray(logits.astype(np.uint16)), counts.astype(np.int32), pbits.astype(np.int32),
                                   vtok.astype(np.int32), int(pos), **kw)

    def sampler_draws(self, row, x, n, **kw):
        return self.e.sampler_draws(np.ascontiguousarray(row.astype(np.uint16)), int(x), int(n), **kw)

    def spec_accept_test(self, p, d, K, n, seed):
        return self.e.spec_accept_test(p, d, int(K), int(n), int(seed))

    def sampler_fast_stats(self, reset=True):
        return self.e.sampler_fast_stats(reset)


class Eng:
    """generate_spec / generate_sampled / generate_fast with the signatures samp_checks.py uses."""

    def __init__(self, eng):
        self.e = eng

    def clear_pool(self):
        pass

    def vocab_valid(self):
        return self.e.vocab_valid()

    def set_vocab_valid(self, v):
        self.e.set_vocab_valid(int(v))

    def _prefill(self, ids):
        e = self.e
        e.reset()
        e.mtp_reset()
        h = None
        for c0 in range(0, len(ids), 1024):
            h, _ = e.prefill(np.array(ids[c0:c0 + 1024], dtype=np.int64), -1, 1024, 1)
        return h

    def generate_fast(self, ids, n, stop):
        h = self._prefill(ids)
        t0 = int(self.e.argmax_logits(h[-1:])[0])
        self.e.fast_begin(False)
        out = [t0] + [int(x) for x in self.e.fast_generate(t0, n - 1, True)] if n > 1 else [t0]
        for i, t in enumerate(out):
            if t in stop:
                return out[:i + 1]
        return out

    def generate_spec(self, ids, n, stop, k, graph=True, temperature=0.0, top_k=0, top_p=1.0, min_p=0.0, repetition_penalty=1.0, presence_penalty=0.0,
                      frequency_penalty=0.0, seed=0, **_):
        return self.e.spec_generate(np.array(ids, dtype=np.int64), k, 0.0, graph, graph, n, list(stop), 1024, temperature, top_k, top_p, min_p,
                                    repetition_penalty, presence_penalty, frequency_penalty, seed)

    def generate_sampled(self, ids, n, stop, temperature=0.0, top_k=0, top_p=1.0, min_p=0.0, repetition_penalty=1.0, presence_penalty=0.0,
                         frequency_penalty=0.0, seed=0, **_):
        e = self.e
        ids = [int(x) for x in ids]
        T = len(ids)
        h = self._prefill(ids)
        e.samp_setup(np.array(ids, dtype=np.int64), temperature, top_k, top_p, min_p, repetition_penalty, presence_penalty, frequency_penalty, seed)
        tok = int(e.samp_token(e.logits(h[-1:]).reshape(-1), T - 1))
        out = [tok]
        e.fast_begin(False)
        i = 0
        while len(out) < n and tok not in stop:
            _, lg = e.fast_step(tok, True, True)
            tok = int(e.samp_token(np.asarray(lg).reshape(-1), T + i))
            out.append(tok)
            i += 1
        return out


class Rec:
    def __init__(self):
        self.rows = []

    def __call__(self, name, ok, **kw):
        self.rows.append(dict(name=name, ok=bool(ok), **{k: (float(v) if isinstance(v, (np.floating, float)) else (int(v) if isinstance(v, np.integer) else v)) for k, v in kw.items()}))
        print(("PASS " if ok else "FAIL ") + name + " " + json.dumps({k: v for k, v in kw.items() if isinstance(v, (int, float))})[:220], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="sampler,accept,seed,e2e,extra")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--n-extra", type=int, default=1500)
    ap.add_argument("--max-seq", type=int, default=2048)
    a = ap.parse_args()
    import _dgxi_q4m as q
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    eng = q.Engine(a.model, max_seq=a.max_seq, arena_mib=6144)
    if os.environ.get("DGXI_DV_ORDER"):  # speed hunt: run the gate with the ordered draft vocabulary
        print("draft order:", eng.set_draft_order(os.environ["DGXI_DV_ORDER"]), "ids", flush=True)
    ops, E, rec = Ops(eng), Eng(eng), Rec()
    from q4m_spec_bench import build_prompts
    modes = a.mode.split(",")
    prompts = {}
    if any(m in modes for m in ("seed", "e2e", "gpen", "vmask")):
        pr = build_prompts(a.model, ["chat1", "code2"])
        prompts = {"p0_nothink": pr["chat1"], "p1_nothink": pr["code2"]}
    t0 = time.time()
    if "sampler" in modes:
        sc.check_sampler(ops, rec)
        sc.check_sampler(ops, rec, v_valid=V - 300, sets=[0, 3, 7, 11])
        sc.check_sampler_greedy_pen(ops, rec)
    if "accept" in modes:
        sc.check_accept_dist(ops, rec)
    if "seed" in modes:
        sc.check_seed(E, {k: (np.array(v[0], dtype=np.int32), v[1]) for k, v in prompts.items()}, rec)
    if "gpen" in modes:
        sc.check_greedy_pen(E, {k: (np.array(v[0], dtype=np.int32), v[1]) for k, v in prompts.items()}, rec)
    if "vmask" in modes:
        sc.check_vmask(E, {k: (np.array(v[0], dtype=np.int32), v[1]) for k, v in prompts.items()}, rec)
    if "e2e" in modes:
        sc.check_e2e_dist(E, {k: (np.array(v[0], dtype=np.int32), v[1]) for k, v in prompts.items()}, rec, N=a.n)
    if "extra" in modes:
        from server.model_select import make_tok, make_template
        tok = make_tok(a.model)
        tpl = make_template(a.model, tok)
        ids = np.array(tpl.prompt_ids([{"role": "user", "content": "Pick one random English word and reply with only that word."}], enable_thinking=False),
                       dtype=np.int32)
        sc.check_e2e_dist(E, {"rand_word": (ids, "chat")}, rec, N=a.n_extra, n_tok=6, temperature=1.3, top_k=0,
                          extra=dict(top_p=0.95, min_p=0.01, presence_penalty=0.8, frequency_penalty=0.8, repetition_penalty=1.1), tag="e2e_extra")
    json.dump(rec.rows, open(a.out, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    bad = [r for r in rec.rows if not r["ok"]]
    print(f"==== {len(rec.rows) - len(bad)}/{len(rec.rows)} passed in {time.time() - t0:.0f}s", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
