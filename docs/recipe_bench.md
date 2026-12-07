# prestonlogan/Qwen4-35B-Single-DGX-Spark frozen bench against our server

Date 2026-12-06. Recipe repo commit 2020f8c (v1.6.0: vLLM + DFlash2 k=3 + Marlin NVFP4 online quantization). Their `bench/` scripts were run unchanged (FREEZE.sha256 verified) against our :8000 (c57a9f1 deploy, 512K, 4 slots), from a throwaway container on the box (`--network host`, bench mounted read-only; the quality gate executes model-written Python). Raw outputs in `docs/recipe_bench/`. Recipe numbers are their published README/CHANGELOG values, not re-measured here.

## Speed (output tok/s, decode from first to last streamed chunk)

| test | ours | recipe v1.6.0 |
|---|---:|---:|
| agent turns (`bench_realistic`, sampled, thinking high, tools) | 75.1 (tools 8/8, 0 loops) | 103.3 |
| prose / code / image, temperature 0 | 70.1 / 84.8 / 76.4 | 91.6 / 109.1 / 101.8 |
| prose / code / image, sampled T=1 | 56.5 / 67.1 / 69.1 | 84.7 / 100.3 / 98.8 |
| real 4K / 32K / 100K prompt (calibrated, see below) | 77.4 / 70.6 / 64.1 | 140.1 / 115.3 / 101.2 |
| 4 requests, total | 111.0 | 212.5 |
| 8 requests, total (ours has 4 slots, 4 queue) | 110.5 | 288.4 |
| prefill at 32K / 100K | 5,365 / 4,959 tok/s | not published |

## Prompt-length mismatch

The frozen `bench_matrix.py` defaults (4000/32000/100000) build log haystacks that are mostly digits; the Qwen4 tokenizer splits each digit, so real prompts are 9.2K / 73.2K / 228.7K tokens (our server reported 9,191 / 73,245 / 228,694; the reference tokenizer agrees). The recipe's own ledger shows the same 9.2k/73.2k/228.7k on its first runs (T00, T03), then from T05 "calibrated matrix actual 4008/32004/99949"; the calibration is not in the frozen script. To compare at the same real lengths we ran `--contexts 1652 14283 44954` (real 3,885 / 32,750 / 102,839). Uncalibrated run (real 9K/73K/229K): 69.1 / 68.4 / 60.2 tok/s.

## Quality (`gate_quality.py`, 38 runs)

| test | ours | recipe v1.6.0 | recipe v1.0.0 |
|---|---|---|---|
| 60-step chain | 10/10 | 10/10 | 10/10 |
| math | 5/5 | 5/5 | 5/5 |
| code | 4/4 | 3/4 | 3/4 |
| tools | 6/6 | 6/6 | 5/6 |
| needles (ours at real 8.6K/68K/213K) | 3/3 | 3/3 | 3/3 |
| list300 copy (sampled) | 7/10, score 0.28 | 8/10, 0.48 | 6/10 |
| loops | 0 | 0 | 0 |
| ok total | 36/38 | 35/38 | 32/38 |

`--compare` was not run (their v1.0.0 reference JSON is not in the repo).
