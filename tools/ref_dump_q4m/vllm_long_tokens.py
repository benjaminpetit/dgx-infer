#!/usr/bin/env python3
"""Q4: no-hook vLLM reference for long prompts (64K): chunked prefill (8192 tokens per forward, bounded memory), greedy 64 tokens with top-20
logprobs -> <out>/<name>/tokens.json (same fields as dump_goldens). Runs inside the qwen4 vLLM image."""
import argparse
import json
import os

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
from vllm import LLM, SamplingParams  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--moe-backend", default="cutlass")
ap.add_argument("--prompts", default="l64k")
ap.add_argument("--long-dir", default="/src/goldens/q4m/long")
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=64)
ap.add_argument("--max-model-len", type=int, default=65600)
ap.add_argument("--kv-gib", type=float, default=3.0)  # TC1: 6 for the 128K prompts
a = ap.parse_args()
llm = LLM(model="/model", quantization="modelopt_mixed", trust_remote_code=True, max_model_len=a.max_model_len, max_num_seqs=1,
          max_num_batched_tokens=8192, enable_prefix_caching=False, kv_cache_dtype="bfloat16", enforce_eager=True,
          gpu_memory_utilization=0.45, kv_cache_memory_bytes=int(a.kv_gib * 1024**3), limit_mm_per_prompt={"image": 0, "video": 0},
          moe_backend=a.moe_backend, enable_flashinfer_autotune=False)
for p in a.prompts.split(","):
    ids = json.load(open(os.path.join(a.long_dir, p, "tokens.json")))["input_ids"]
    sp = SamplingParams(temperature=0.0, max_tokens=a.n, min_tokens=a.n, ignore_eos=True, logprobs=20, seed=0)
    o = llm.generate([{"prompt_token_ids": ids}], sp, use_tqdm=False)[0].outputs[0]
    steps = [[[int(k), float(v.logprob)] for k, v in sorted(lp.items(), key=lambda kv: kv[1].rank or 10**9)[:20]] for lp in o.logprobs]
    os.makedirs(os.path.join(a.out, p), exist_ok=True)
    json.dump(dict(name=p, input_ids=ids, output_ids=list(o.token_ids), top20_per_step=steps), open(os.path.join(a.out, p, "tokens.json"), "w"))
    print(p, "done", flush=True)
