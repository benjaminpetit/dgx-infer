#!/usr/bin/env python3
"""Long-context teacher-forced log-probs of a vLLM backend (no hooks, chunked prefill, bounded memory) on the cutlass decode continuation:
sequence = input_ids + output_ids of <golden-dir>/<name>/tokens.json, `prompt_logprobs=20` gives the top-20 for each continuation step
(same layout as tf_logprobs.py, readable by q4m_cuda_tfband.py --vllm). Q4-LC: the vLLM-auto row of the long-context band.
usage (inside the qwen4 image): tf_long_logprobs.py --moe-backend auto --specs l16k=/src/goldens/q4m/long16_cutlass,l64k=/src/goldens/q4m/long64_cutlass --out FILE"""
import argparse
import json
import os

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
from vllm import LLM, SamplingParams  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--moe-backend", default="auto")
ap.add_argument("--specs", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--max-model-len", type=int, default=65700)
ap.add_argument("--chunk", type=int, default=4096)
ap.add_argument("--kv-gib", type=float, default=3.0)  # TC1: 6 for the 128K prompts
a = ap.parse_args()
llm = LLM(model="/model", quantization="modelopt_mixed", trust_remote_code=True, max_model_len=a.max_model_len, max_num_seqs=1,
          max_num_batched_tokens=a.chunk, enable_prefix_caching=False, kv_cache_dtype="bfloat16", enforce_eager=True,
          gpu_memory_utilization=0.45, kv_cache_memory_bytes=int(a.kv_gib * 1024**3), limit_mm_per_prompt={"image": 0, "video": 0},
          moe_backend=a.moe_backend, enable_flashinfer_autotune=False)
res = {}
for spec in a.specs.split(","):
    p, d = spec.split("=")
    t = json.load(open(os.path.join(d, p, "tokens.json")))
    ids, out = t["input_ids"], t["output_ids"]
    r = llm.generate([{"prompt_token_ids": ids + out}], SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20), use_tqdm=False)[0]
    steps = []
    for j, tok in enumerate(out):
        dd = r.prompt_logprobs[len(ids) + j]
        steps.append(dict(tok=tok, lp={int(k): float(v.logprob) for k, v in dd.items()},
                          top=[int(k) for k, v in sorted(dd.items(), key=lambda kv: kv[1].rank if kv[1].rank is not None else 10**9)][:20]))
    res[p] = steps
    print(p, "ok", flush=True)
    json.dump(res, open(a.out, "w"))
