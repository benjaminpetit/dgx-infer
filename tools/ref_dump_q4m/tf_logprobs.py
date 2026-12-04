#!/usr/bin/env python3
"""Teacher-forced next-token distributions of a vLLM configuration on the cutlass_a golden continuations (noise-band rule of 5f).
For each prompt: sequence = input_ids + output_ids (64 greedy tokens of goldens/q4m/cutlass_a); `prompt_logprobs=20` gives, for position
len(input)+j, the top-20 log-probs predicting output token j and the log-prob of the teacher token. Runs inside the image.
usage: tf_logprobs.py --moe-backend auto --kv bfloat16 --out /src/goldens/q4m/tf_auto.json [--prompts p0,..,p4]"""
import argparse
import json
import os

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
from vllm import LLM, SamplingParams  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--moe-backend", default="auto")
ap.add_argument("--kv", default="bfloat16")
ap.add_argument("--out", required=True)
ap.add_argument("--prompts", default="p0,p1,p2,p3,p4")
ap.add_argument("--ref", default="/src/goldens/q4m/cutlass_a")
a = ap.parse_args()
llm = LLM(model="/model", quantization="modelopt_mixed", trust_remote_code=True, max_model_len=16384, max_num_seqs=1,
          max_num_batched_tokens=16384, enable_prefix_caching=False, kv_cache_dtype=a.kv, enforce_eager=True,
          gpu_memory_utilization=0.55, kv_cache_memory_bytes=3 * 1024**3, limit_mm_per_prompt={"image": 0, "video": 0},
          moe_backend=a.moe_backend, enable_flashinfer_autotune=False)
res = {}
for p in a.prompts.split(","):
    t = json.load(open(os.path.join(a.ref, p, "tokens.json")))
    ids, out = t["input_ids"], t["output_ids"]
    r = llm.generate([{"prompt_token_ids": ids + out}], SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20), use_tqdm=False)[0]
    steps = []
    for j, tok in enumerate(out):
        d = r.prompt_logprobs[len(ids) + j]
        steps.append(dict(tok=tok, lp={int(k): float(v.logprob) for k, v in d.items()}, top=[int(k) for k, v in sorted(d.items(), key=lambda kv: kv[1].rank if kv[1].rank is not None else 10**9)][:20]))
    res[p] = steps
    print(p, "ok", flush=True)
json.dump(res, open(a.out, "w"))
