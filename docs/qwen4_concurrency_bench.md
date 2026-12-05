# Qwen4-35B-A3B-NVFP4: concurrency benchmark, vLLM against our server (1 / 2 / 4 / 8 concurrent requests)

Date 2026-12-04/05. Box: GX10 (`ssh gx10`). Model `~/models/qwen4-35b-a3b-nvfp4-lil`. Harness `tools/bench/conc_bench.py` (requests, metrics),
`tools/bench/conc_window.sh` (one GPU window: lock, engine start, bench, stop, watchdog), `tools/bench/conc_report.py` (tables from the JSON).
Raw JSON (every request with its timestamps, token counts and finish reason), logs, the prompt file and the status log are on the box in
**`~/q4m-conc/`**: `results/<label>.json`, `logs/<label>.{bench,vllm}.log`, `prompts.json` (sha 40f2db198f142c90), `status.txt`.

## 1. Result

**The target to beat at N=4 is vLLM's best configuration, `--kv-cache-dtype fp8` + index_share MTP with 2 draft tokens (card flags otherwise): 118.8 tok/s aggregate
greedy (118.0 at T=0.7), 32.1 tok/s per user (decode), TTFT p50 0.23 s / p95 3.0 s, request latency p50 12.4 s / p95 18.0 s.** The card's own setting (MTP 3, fp8 KV) gives
112.0 / 110.3 tok/s aggregate and 30.0 per user at N=4, so the card's MTP 3 is not the best at concurrency; MTP 1 and 2 are 6 % faster. bf16 KV costs about 2 % (116.1 at MTP 2).
To "beat vLLM at 4 concurrent calls" the engine needs more than **119 tok/s aggregate (> 32 tok/s per user)** at N=4 with TTFT p95 under about 3 s on this mix; the conservative bar
is the card setting, 112 tok/s.

Our server as deployed (`dgxi:q4m` on :8000) serves one request at a time: aggregate 67.5 / 66.2 / 67.4 / 67.2 tok/s at N=1 / 2 / 4 / 8 (greedy), i.e. flat, so at N=4 it is
**1.76x below** vLLM's best (67.4 against 118.8) and per-user effective speed (tokens / request latency) falls to 18.1 tok/s (vLLM 30.5) while TTFT p50 is 17.2 s (vLLM 0.23 s).
Its single-user speed is the strong point: **67.5 tok/s aggregate / 74.3 per-user decode at N=1, against 42.9 / 45.4 for vLLM's best (1.57x)**. The crossover: vLLM's aggregate passes
ours at N=2 (75.3 against 66.2) and vLLM scales to 176.0 at N=8.

Per-user speed required to beat vLLM at N=4 is therefore only 32 tok/s per request, less than half of our single-stream decode speed (73): continuous batching of 4 sequences has to
cost less than 2.3x the single-stream step time (or speculative decoding of the 4 sequences has to hold its acceptance) for the engine to win.

## 2. Setup

### 2.1 Prompt set (`prompts.json`, seed 20261204, 64 prompts, same file for every engine)
* 24 chat (4 question forms over 27 topics), 16 code tasks, 12 reasoning word problems with seeded numbers, 12 long "Claude-Code-like" prompts: a slice of the Python standard library
  source plus one question (summarise / find bugs / test plan / error handling), **4 x ~4K, 4 x ~8K, 4 x ~16K tokens** (measured prompt tokens with the vLLM tokenizer:
  4049-4210, 7894-8462, 15680-16144). Thinking off (`chat_template_kwargs.enable_thinking=false`), `max_tokens` 512 (16 to 21 of the 64 requests hit the cap per run), common system prompt,
  streamed with `stream_options.include_usage`.
* The list is interleaved by category (every prefix is a mix, 3 long prompts in the first 16). **Level N sends the first 16 x N prompts** (N=1: 16, N=2: 32, N=4: 64, N=8: 64 because the
  set has only 64, i.e. 8 per user), N client threads each sending the next prompt as soon as the previous finished. Greedy (temperature 0) and temperature 0.7 (seed = prompt index) are separate runs.
* Every run starts with a random salt line in the user message, so a run never hits the prefix cache of an earlier run (prefix caching stays on in both engines and still serves the common
  system prompt). One short warm-up request pair before each label (not measured). Different N use different prompt counts, so compare N within an engine by the per-user numbers and across engines at equal N.

### 2.2 Metrics
* **agg tok/s (wall)** = completion tokens / wall time of the whole level (ramp-up and ramp-down included). **agg tok/s (steady)** = from the moment all N slots are busy until the first slot runs dry
  (each request's tokens spread uniformly over its decode span); this is the number to compare. The two differ by 0 to 4 %.
* **per-user decode tok/s** = mean of (completion_tokens - 1) / (t_end - t_first_token) over requests with more than 8 tokens. **per-user effective tok/s** = completion tokens / (end - start of request), i.e. including
  queueing and prefill; for a serial server this is what a user sees at concurrency.
* TTFT = request start to the first content (or reasoning) delta, p50 / p95 over all requests, also split into prompts under 3K tokens ("short") and the 4-16K prompts ("long", 3 / 6 / 12 / 12 requests at N=1 / 2 / 4 / 8).
* Greedy decoding is not bit-identical between engines, so completion lengths differ by a few percent (23.1K-23.9K tokens per 64-request run); the same config repeated (screen and full run, section 3) agrees within 0.3 %.

### 2.3 Engines
* **vLLM**: image `vllm/vllm-openai:qwen4-arm64-cu132` (the Q0 reference image), container `qconc-vllm` (unique name, `--network host`, port 8123, removed after every window), card flags:
  `--quantization modelopt_mixed --trust-remote-code --enable-prefix-caching --tensor-parallel-size 1 --disable-flashinfer-autotune --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4`,
  `VLLM_USE_RUST_FRONTEND=1`, `--max-num-seqs 8`, `--max-num-batched-tokens 8192` (default of the matrix), `--max-model-len 32768`, `--gpu-memory-utilization 0.6` (the Q0 setting; other agents share the box),
  MoE backend default (FlashInfer), speculative config `{"method":"mtp","num_speculative_tokens":K,"index_share_for_mtp_iteration":true}`, KV `fp8` with `--attention-config.indexer_kv_dtype fp8` (as the card ships) or
  `--kv-cache-dtype bfloat16` (indexer default bf16). Start to ready 61-71 s (warm caches), MemAvailable falls from 112 GiB to 37 GiB with the server up.
* **ours**: compose service `dgxi`, image `dgxi:q4m`, started with `docker compose -f docker/compose.q4m.yml up -d` (no build) from `~/src/dgx-infer-q4m-deploy`: `--max-seq 131072 --kv-fmt bf16`, MTP auto-K, multi-entry prefix cache; one request at a time, others wait in the queue.
* One engine at a time, whole windows under `flock /tmp/q4m-gpu.lock`, MemAvailable >= 60 GiB before loading, watchdog (kills the container at MemAvailable < 5 GiB or after 75 min). No hooked forwards, no `pkill`.

## 3. vLLM configurations tried

Tuning screen = N=4, greedy, same 64 prompts (the level that matters for the target), then the two interesting configs got the full matrix. All with `--max-num-seqs 8`, prefix caching, default MoE backend.

| label | KV / indexer | MTP K | max-num-batched-tokens | agg tok/s (steady) | per-user decode tok/s | TTFT p50 / p95 s | latency p50 / p95 s | full matrix |
|---|---|---|---|---|---|---|---|---|
| s_fp8_nomtp | fp8 / fp8 | off | 8192 | 90.3 | 23.4 | 0.16 / 2.75 | 15.6 / 23.7 | no |
| s_fp8_mtp1 | fp8 / fp8 | 1 | 8192 | 119.9 | 31.6 | 0.19 / 3.00 | 12.0 / 17.8 | no |
| s_fp8_mtp2 = v_fp8_mtp2 | fp8 / fp8 | 2 | 8192 | 120.0 (full run: 120.2) | 31.7 (32.1) | 0.23 / 2.98 | 12.6 / 17.8 | **yes** |
| s_fp8_mtp2_b4096 | fp8 / fp8 | 2 | 4096 | 120.9 | 32.0 | 0.23 / 3.05 | 12.2 / 17.9 | no (+0.7 %, inside noise) |
| v_fp8_mtp3 (card) | fp8 / fp8 | 3 | 8192 | 113.4 | 30.0 | 0.26 / 3.04 | 13.3 / 18.5 | **yes** |
| s_fp8_mtp3_b4096 | fp8 / fp8 | 3 | 4096 | 114.3 | 30.2 | 0.26 / 3.13 | 13.2 / 18.8 | no |
| s_fp8_mtp3_b16384 | fp8 / fp8 | 3 | 16384 | 109.4 | 29.6 | 0.26 / 4.57 | 13.5 / 20.7 | no (larger chunks hurt p95 TTFT and speed) |
| v_bf16_mtp3 | bf16 / bf16 | 3 | 8192 | 111.1 | 29.8 | 0.26 / 3.41 | 13.4 / 19.3 | **yes** |
| s_bf16_mtp2 = v_bf16_mtp2 | bf16 / bf16 | 2 | 8192 | 117.7 (full run: 117.4) | 31.5 (31.4) | 0.23 / 3.30 | 12.7 / 18.8 | **yes** |

(the "steady" column is the N=4 greedy run; the full-matrix runs repeat it, the second figure shows the repeat). Not tried: other MoE backends (default requested), `--max-num-seqs` other than 8, MTP without index_share,
`--gpu-memory-utilization` above 0.6. Fewer draft tokens win because with 4 sequences in the batch the verification step is no longer free: the extra draft positions are paid by every sequence, while the marginal acceptance of the third token is probably low (not measured; vLLM's acceptance counters are not readable, Q0).

## 4. Full matrix

Per-user decode = mean per-request decode speed. Effective = completion tokens / request latency. TTFT short = prompts under 3K tokens, long = 4-16K tokens.
"vLLM ... (best)" is `--kv-cache-dtype fp8` + MTP 2. The same tables as markdown from the JSON: `python3 tools/bench/conc_report.py ~/q4m-conc/results/*.json`.

#### Temperature 0

| engine / config | N | agg tok/s (wall) | agg tok/s (steady) | per-user decode tok/s | per-user effective tok/s (tokens / latency) | TTFT p50 / p95 s | TTFT short (<3K) p50 / p95 | TTFT long (4-16K) p50 / p95 | latency p50 / p95 s |
|---|---|---|---|---|---|---|---|---|---|
| ours (dgxi:q4m, :8000, serial) | 1 | 67.5 | 67.4 | 74.3 | 69.4 | 0.11 / 2.28 | 0.10 / 0.11 | 1.85 / 3.40 | 5.1 / 8.0 |
| ours (dgxi:q4m, :8000, serial) | 2 | 66.2 | 65.9 | 73.0 | 34.9 | 5.92 / 9.57 | 5.74 / 9.78 | 6.09 / 8.32 | 10.3 / 14.5 |
| ours (dgxi:q4m, :8000, serial) | 4 | 67.4 | 66.9 | 73.4 | 18.1 | 17.19 / 23.03 | 17.39 / 23.16 | 16.03 / 19.99 | 21.7 / 27.9 |
| ours (dgxi:q4m, :8000, serial) | 8 | 67.2 | 67.3 | 73.4 | 10.4 | 38.00 / 45.85 | 37.85 / 46.01 | 38.28 / 44.79 | 42.6 / 51.9 |
| vLLM card: fp8 KV, MTP 3 | 1 | 40.7 | 40.6 | 42.9 | 41.1 | 0.15 / 1.95 | 0.15 / 0.16 | 1.61 / 2.84 | 8.3 / 12.8 |
| vLLM card: fp8 KV, MTP 3 | 2 | 70.8 | 72.0 | 38.3 | 36.4 | 0.22 / 2.39 | 0.22 / 0.23 | 1.72 / 3.19 | 9.5 / 14.8 |
| vLLM card: fp8 KV, MTP 3 | 4 | 112.0 | 113.4 | 30.0 | 28.7 | 0.26 / 3.04 | 0.25 / 0.52 | 1.81 / 3.29 | 13.3 / 18.5 |
| vLLM card: fp8 KV, MTP 3 | 8 | 162.3 | 167.4 | 22.4 | 21.2 | 0.32 / 3.22 | 0.32 / 2.10 | 2.24 / 3.42 | 17.8 / 23.0 |
| vLLM bf16 KV, MTP 3 | 1 | 39.7 | 39.7 | 42.3 | 40.3 | 0.15 / 2.43 | 0.15 / 0.17 | 2.00 / 3.56 | 8.0 / 13.5 |
| vLLM bf16 KV, MTP 3 | 2 | 70.7 | 70.8 | 37.5 | 35.7 | 0.22 / 2.74 | 0.22 / 0.22 | 2.11 / 3.82 | 10.3 / 15.8 |
| vLLM bf16 KV, MTP 3 | 4 | 110.2 | 111.1 | 29.8 | 28.1 | 0.26 / 3.41 | 0.25 / 0.94 | 2.16 / 4.04 | 13.4 / 19.3 |
| vLLM bf16 KV, MTP 3 | 8 | 157.7 | 161.8 | 21.8 | 20.6 | 0.32 / 3.41 | 0.32 / 2.06 | 2.28 / 4.12 | 17.9 / 25.5 |
| vLLM fp8 KV, MTP 2 (best) | 1 | 42.9 | 42.8 | 45.4 | 43.5 | 0.14 / 2.00 | 0.14 / 0.15 | 1.64 / 2.94 | 7.4 / 12.3 |
| vLLM fp8 KV, MTP 2 (best) | 2 | 75.3 | 75.5 | 40.1 | 38.0 | 0.20 / 3.03 | 0.20 / 0.20 | 1.74 / 3.20 | 9.4 / 14.6 |
| vLLM fp8 KV, MTP 2 (best) | 4 | 118.8 | 120.2 | 32.1 | 30.5 | 0.23 / 3.03 | 0.23 / 0.80 | 1.81 / 3.30 | 12.4 / 18.0 |
| vLLM fp8 KV, MTP 2 (best) | 8 | 176.0 | 181.4 | 24.2 | 23.0 | 0.28 / 3.27 | 0.28 / 2.05 | 1.95 / 3.38 | 15.8 / 23.3 |
| vLLM bf16 KV, MTP 2 | 1 | 41.7 | 41.6 | 44.5 | 42.5 | 0.14 / 2.41 | 0.14 / 0.15 | 1.97 / 3.53 | 7.2 / 13.1 |
| vLLM bf16 KV, MTP 2 | 2 | 72.4 | 73.3 | 39.3 | 37.3 | 0.20 / 2.71 | 0.20 / 0.20 | 2.07 / 3.77 | 9.3 / 14.1 |
| vLLM bf16 KV, MTP 2 | 4 | 116.1 | 117.4 | 31.4 | 29.9 | 0.23 / 3.30 | 0.23 / 0.87 | 2.11 / 3.98 | 12.4 / 18.7 |
| vLLM bf16 KV, MTP 2 | 8 | 170.6 | 175.4 | 23.6 | 22.4 | 0.28 / 3.42 | 0.28 / 2.09 | 2.32 / 4.04 | 17.1 / 23.4 |

#### Temperature 0.7

| engine / config | N | agg tok/s (wall) | agg tok/s (steady) | per-user decode tok/s | per-user effective tok/s (tokens / latency) | TTFT p50 / p95 s | TTFT short (<3K) p50 / p95 | TTFT long (4-16K) p50 / p95 | latency p50 / p95 s |
|---|---|---|---|---|---|---|---|---|---|
| ours (dgxi:q4m, :8000, serial) | 1 | 62.2 | 62.1 | 68.8 | 64.8 | 0.11 / 2.30 | 0.11 / 0.11 | 1.87 / 3.42 | 4.4 / 10.2 |
| ours (dgxi:q4m, :8000, serial) | 2 | 62.8 | 62.8 | 68.6 | 32.8 | 5.73 / 10.57 | 5.48 / 10.87 | 6.04 / 8.98 | 10.9 / 16.7 |
| ours (dgxi:q4m, :8000, serial) | 4 | 63.9 | 63.5 | 69.6 | 17.2 | 17.96 / 24.16 | 18.25 / 24.25 | 17.09 / 21.03 | 23.2 / 29.1 |
| ours (dgxi:q4m, :8000, serial) | 8 | 63.3 | 63.5 | 68.9 | 9.7 | 40.30 / 48.89 | 40.24 / 49.02 | 40.54 / 48.08 | 45.7 / 55.4 |
| vLLM card: fp8 KV, MTP 3 | 1 | 39.5 | 39.5 | 41.9 | 40.3 | 0.15 / 1.96 | 0.15 / 0.16 | 1.62 / 2.85 | 6.9 / 13.6 |
| vLLM card: fp8 KV, MTP 3 | 2 | 70.8 | 71.2 | 37.9 | 35.8 | 0.22 / 3.01 | 0.22 / 0.23 | 1.75 / 3.18 | 10.6 / 14.6 |
| vLLM card: fp8 KV, MTP 3 | 4 | 110.3 | 111.1 | 29.4 | 28.1 | 0.26 / 3.02 | 0.26 / 0.58 | 1.81 / 3.31 | 13.6 / 19.1 |
| vLLM card: fp8 KV, MTP 3 | 8 | 156.6 | 162.8 | 21.7 | 20.6 | 0.32 / 3.24 | 0.32 / 2.14 | 2.03 / 3.43 | 18.4 / 25.9 |
| vLLM bf16 KV, MTP 3 | 1 | 40.1 | 40.0 | 42.8 | 40.7 | 0.15 / 2.40 | 0.15 / 0.16 | 1.96 / 3.53 | 8.2 / 13.4 |
| vLLM bf16 KV, MTP 3 | 2 | 68.3 | 69.5 | 37.3 | 35.4 | 0.22 / 2.75 | 0.22 / 0.23 | 2.14 / 3.80 | 9.5 / 15.6 |
| vLLM bf16 KV, MTP 3 | 4 | 107.8 | 108.5 | 28.9 | 27.5 | 0.26 / 3.31 | 0.26 / 0.90 | 2.16 / 4.02 | 14.1 / 19.9 |
| vLLM bf16 KV, MTP 3 | 8 | 152.7 | 158.6 | 21.2 | 20.3 | 0.32 / 3.48 | 0.32 / 1.06 | 2.35 / 4.12 | 18.2 / 27.0 |
| vLLM fp8 KV, MTP 2 (best) | 1 | 41.8 | 41.8 | 44.4 | 42.3 | 0.14 / 1.98 | 0.14 / 0.14 | 1.63 / 2.89 | 8.1 / 11.7 |
| vLLM fp8 KV, MTP 2 (best) | 2 | 73.2 | 73.8 | 38.9 | 37.2 | 0.20 / 2.39 | 0.20 / 0.20 | 1.74 / 3.19 | 10.0 / 15.2 |
| vLLM fp8 KV, MTP 2 (best) | 4 | 118.0 | 119.3 | 31.6 | 30.2 | 0.23 / 3.02 | 0.23 / 0.49 | 1.78 / 3.29 | 12.6 / 18.1 |
| vLLM fp8 KV, MTP 2 (best) | 8 | 172.8 | 180.3 | 24.0 | 22.7 | 0.28 / 3.19 | 0.28 / 2.07 | 2.00 / 3.36 | 17.3 / 23.6 |
| vLLM bf16 KV, MTP 2 | 1 | 41.0 | 40.9 | 43.7 | 41.8 | 0.14 / 2.38 | 0.14 / 0.14 | 1.95 / 3.51 | 8.4 / 13.4 |
| vLLM bf16 KV, MTP 2 | 2 | 71.8 | 72.6 | 38.8 | 37.0 | 0.20 / 2.68 | 0.20 / 0.20 | 2.07 / 3.76 | 10.5 / 15.9 |
| vLLM bf16 KV, MTP 2 | 4 | 114.8 | 115.9 | 31.1 | 29.3 | 0.23 / 3.56 | 0.23 / 0.91 | 2.11 / 3.96 | 13.0 / 18.8 |
| vLLM bf16 KV, MTP 2 | 8 | 167.3 | 173.2 | 23.3 | 22.0 | 0.28 / 3.42 | 0.28 / 2.08 | 2.22 / 4.05 | 17.0 / 24.3 |

## 5. Reading the numbers

* **N=1**: ours 67.5 tok/s against vLLM 40.7 (card) / 42.9 (best): 1.57-1.66x. TTFT is the same order (short prompts 0.10 s against 0.14-0.15 s; 4-16K prompts 1.85 s against 1.6-2.0 s).
* **N=2**: vLLM 75.3 (best) / 70.8 (card) against ours 66.2; per user vLLM 40 tok/s, ours 73 while running but 35 effective; ours TTFT p50 5.9 s because the second user waits for the first one's whole answer.
* **N=4 (the target)**: vLLM 118.8 (best) / 112.0 (card), ours 67.4. vLLM TTFT p50 0.23 s, p95 3.0 s (the p95 is the 4-16K prompts, 3.3 s p95 for those); ours 17.2 / 23.0 s.
* **N=8**: vLLM 176.0 (best) / 162.3 (card), 24.2 per user; ours 67.2, TTFT p50 38 s, effective 10.4 tok/s per user.
* Temperature 0.7 is 1-5 % slower than greedy in both engines (probably lower draft acceptance; not measured); the ranking does not change.
* fp8 against bf16 KV in vLLM: +2.3 % at MTP 2 and +1.6 % at MTP 3 for fp8 at N=4 (greedy, wall); the long prompts have a 10-20 % lower TTFT with fp8. bf16 is what our server serves, so the bf16 rows are the fair engine-to-engine comparison (116.1 at N=4 with MTP 2).
* Long prompts do not stall the vLLM batch much: the 4-16K requests have TTFT p50 1.6-2.0 s at every N (fp8; 2.0-2.3 s with bf16) (chunked prefill at 8192 tokens), short requests 0.2-0.3 s; p95 of short prompts reaches 2.0 s at N=8 (queued behind a 16K prefill chunk).

## 6. Caveats

* One box, one 64-prompt set; N=8 reuses the same 64 prompts as N=4 (8 per user), so its ramp-down share is larger (the steady figure removes it).
* `--max-model-len 32768`, `--gpu-memory-utilization 0.6` for vLLM (box shared with other agents); a larger KV budget would not change a workload whose longest context is 16.6K tokens.
* Our server is measured as deployed: `--max-seq 131072`, bf16 KV, one request at a time; its queue wait counts in TTFT and latency, as a client would see it.
* vLLM was tuned with the 11 vLLM windows listed above (MTP 1/2/3, batched tokens 4096/8192/16384, fp8/bf16 KV, no MTP). Not tried: `moe_backend=cutlass`, other `--max-num-seqs`, `--async-scheduling` variants.
* After the series our `dgxi` service is **down**: other agents hold or wait for `/tmp/q4m-gpu.lock` (see the hand-back note), so it was not restarted (`cd ~/src/dgx-infer-q4m-deploy && docker compose -f docker/compose.q4m.yml up -d`).
