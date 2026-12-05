#!/usr/bin/env python3
"""LX: vLLM needle retrieval on the needle prompts of make_needles_lx.py (token ids), chunked prefill (no hooks, bounded memory), greedy, thinking off
(the ids already carry the template), up to 64 tokens, stop at EOS. cutlass MoE backend (the reference of the Q-gates). Writes <out> JSON per length.
  inside the qwen4 image: vllm_needles_lx.py --lens 128k --max-model-len 131500 --kv-gib 4 --out FILE"""
import argparse
import json
import os
import re
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
from vllm import LLM, SamplingParams  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--needles", default="/src/goldens/q4m/needles")
ap.add_argument("--lens", default="128k")
ap.add_argument("--moe-backend", default="cutlass")
ap.add_argument("--max-model-len", type=int, required=True)
ap.add_argument("--kv-gib", type=float, required=True)
ap.add_argument("--chunk", type=int, default=4096)
ap.add_argument("--util", type=float, default=0.45)
ap.add_argument("--out", required=True)
a = ap.parse_args()
t0 = time.time()
llm = LLM(model="/model", quantization="modelopt_mixed", trust_remote_code=True, max_model_len=a.max_model_len, max_num_seqs=1,
          max_num_batched_tokens=a.chunk, enable_prefix_caching=False, kv_cache_dtype="bfloat16", enforce_eager=True,
          gpu_memory_utilization=a.util, kv_cache_memory_bytes=int(a.kv_gib * 1024**3), limit_mm_per_prompt={"image": 0, "video": 0},
          moe_backend=a.moe_backend, enable_flashinfer_autotune=False)
print("loaded in %.0f s" % (time.time() - t0), flush=True)
res = {"load_s": time.time() - t0, "rows": []}
for L in a.lens.split(","):
    for dp in (5, 25, 50, 75, 95):
        nm = f"n{L}_d{dp:02d}"
        t = json.load(open(os.path.join(a.needles, nm, "tokens.json")))
        ts = time.time()
        r = llm.generate([{"prompt_token_ids": t["input_ids"]}], SamplingParams(temperature=0.0, max_tokens=64, stop_token_ids=[248046, 248044]),
                         use_tqdm=False)[0]
        text = r.outputs[0].text
        ok = [bool(re.search(rf"{nd['word']}\s*=\s*{nd['value']}\b", text)) for nd in t["needles"]]
        res["rows"].append(dict(name=nm, ok=ok, text=text, secs=time.time() - ts))
        print(nm, ok, repr(text[:80]), round(time.time() - ts, 1), "s", flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
