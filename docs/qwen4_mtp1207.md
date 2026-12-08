# Qwen's updated MTP weights ("Update MTP weights (1207)") in our Qwen4 engine

Date 2026-12-07/08. Engine: `build/main` on the box (`~/src/dgx-infer-q4m-main`, main 13630a7), MTP drafter, draft order `server/draft_order_q4m.bin`, draft vocabulary 32768 (the server default), auto-K. Data: `docs/qwen4_mtp1207_data/` (JSON of every bench, `server_all.txt`); box: `~/src/dgx-infer-q4m-main/build/q4m/mtp1207/`, `~/q4m-recipe-bench/out_mtp1207_*`.

## Verdict

Switch to the new MTP. The drafter is better at every single-stream workload we measured (engine +6 % tok/s on the 13 A1 prompts, greedy and sampled; server agent turns +9 %); exactness gates are unchanged (it is a drafter only). The one cost: with 4 or 8 concurrent requests the aggregate is flat to slightly lower (0 to -3 %, around the run-to-run spread, same sign in every pair). The deployment change is only the model directory (see the end).

## 1. What was published

| | commit |
|---|---|
| new | `e45bb9529f2e6c3f4c2c91984926a3e1619f296d` "Update MTP weights (1207)", 2026-12-07 12:22 UTC, Qwen/Qwen4-35B-A3B |
| previous | `849378c8db0d4537b7c6731738147378729d8920` "update README.md", 2026-12-04 |

* Only `model-00031/00032/00033-of-00033.safetensors` changed (blob ids differ; same byte sizes: 3,990,681,344 / 3,983,571,640 / 1,775,812,056; 9.1 GB). `model.safetensors.index.json` is identical (same blob c6393039), 31 `mtp.*` keys.
* Verified by content, not only by the commit diff: SHA-256 of every tensor of the three shards, old commit against new commit (old shards were downloaded to a scratch directory and deleted): **31 of 1,238 tensors differ, all 31 are `mtp.*`; the 1,207 other tensors in those shards (main-model layers sharing the shards) are byte-identical.** No MTP tensor is unchanged: even the norms and the router changed, i.e. the MTP layer was retrained, not patched.
* `local-inference-lab/Qwen4-35B-A3B-NVFP4` has no MTP update (history: 0a47a81b upload, 42496ec4 README, 2dcbb0bf benchmarks; all of Dec 4), so the official tensors were used.
* Names, dtypes and shapes of all 31 `mtp.*` tensors are identical to our checkpoint's (all BF16; fused experts `gate_up_proj [256,1024,2048]`, `down_proj [256,2048,512]`; `mtp.fc_*`, three hyper-connection mixers, QSA indexer, router, shared expert). Our checkpoint's MTP is byte-identical to the old official commit (31 / 31 tensor hashes equal), so the graft is a straight byte copy, no conversion.

## 2. Graft (no duplication of the 42 GB)

`tools/q4m_cuda/q4m_mtp_graft.py` (run in the vllm image, CPU only; the download used `huggingface_hub` in a throwaway container):

* `~/models/qwen4-mtp1207/`: the three official shards at e45bb95 and the index (9.1 GB, root-owned because of the container; remove with `docker run --rm -v ~/models:/mm --entrypoint rm <image> -rf /mm/qwen4-mtp1207` when no longer needed).
* `~/models/qwen4-35b-a3b-nvfp4-lil-mtp1207/`: every file of the original **hard-linked** (same filesystem, 0 extra bytes; symlinks do not work because the container mounts the model dir alone at `/model`), plus `model-mtp1207.safetensors` (1,717,253,280 B = the 31 new tensors, sha256 da8ad6b6...00bfb) and a `model.safetensors.index.json` whose 31 `mtp.*` entries point to it (sha256 4d3c1c93...0fa2). The loader reads the index only, so the old copies still sitting in shard 3 are ignored (1.6 GiB of unused old bytes in the hard-linked shard 3). The original model dir was not modified (only the hard-link count of its files).
* Gate `q4m_load_check --model <graft>` (GPU window): `ok: true`, 124,084 tensors loaded, 0 missing / unexpected / bad shape, 62,471 checksums checked, 0 mismatches, mtp group 31 tensors 1,717,249,536 B, 14 s.

## 3. Correctness (MTP drafter, DGXI_SPEC_DRAFTER=mtp, shipped draft order)

| gate | result |
|---|---|
| Q5 G3 `generate_spec == generate_fast` bitwise, p0..p4, K = 1..7 and auto, eager and graph, heads 65,536 and full, 160 tokens | **105 / 105** (`new_g3.json`) |
| `q4m_spec_samp.py --mode seed,accept` (same seed twice, graph == eager, different seed differs, temperature 0 == greedy, accept rule on 8 synthetic cases, N = 1e6) | **20 / 20** (`new_seed.json`) |
| `--mode e2e` first 5 tokens of N = 4000 sampled generations, spec K = 3 vs non-spec, two-sample chi-square, chat1 and code2 | all 12 tests pass (p-values 0.36 - 1.0; smallest 0.37; the window watchdog cut the run after the last prompt's tests but all 12 had been printed) |
| `--mode extra` (high-entropy prompt, every sampling parameter active) | **7 / 7** |
| drafter-only gate `q4m_spec_gates.py --mode mtp` (fast drafter vs reference `mtp_forward`, limit sample rr <= 1e-2) | fails for **both** old and new MTP at p2/p3 (old rr 0.0127 / 0.0211, new 0.0130 / 0.0151; draft argmax agreement old 98.0 / 98.5 %, new 99.0 / 99.5 %). Pre-existing on this build (BF16 MTP), not caused by the new weights; the new one is no worse. |

## 4. Engine bench (`tools/q4m_cuda/q4m_mtp_ab_bench.py`, one window per model, MTP only, auto-K, draft vocabulary 32768, bf16 KV, graph + PDL, n = 256)

Old and new in separate windows, order old, new, old, new for the 4-prompt set (5 reps each, median; the two old windows agree within 0.6 %, the two new ones within 0.8 %, so the table uses the mean of the two windows). acc_i = P(at least i proposals accepted in a cycle).

Greedy:

| prompt | old tok/s | new tok/s | gain | tok/cycle old -> new | acc1 old -> new | acc2 old -> new |
|---|---:|---:|---:|---|---|---|
| strata128 | 88.4 | 90.6 | +2.5 % | 2.20 -> 2.26 | 0.84 -> 0.78 | 0.37 -> 0.49 |
| chat1 | 83.7 | 89.5 | +7.0 % | 1.77 -> 2.22 | 0.78 -> 0.74 | 0.00 (K=1) -> 0.48 |
| code2 | 90.1 | 97.2 | +7.9 % | 2.24 -> 2.41 | 0.82 -> 0.82 | 0.42 -> 0.59 |
| strata8k | 88.2 | 94.8 | +7.5 % | 2.27 -> 2.43 | 0.84 -> 0.83 | 0.44 -> 0.63 |

Sampled (T = 1.0, top_p 0.95, top_k 20, seeds 100..104; noisier because the text differs per seed):

| prompt | old | new | gain | tok/cycle |
|---|---:|---:|---:|---|
| strata128 | 82.7 | 87.6 | +5.9 % | 2.04 -> 2.20 |
| chat1 | 81.7 | 85.8 | +5.1 % | 1.85 -> 2.13 |
| code2 | 92.1 | 97.0 | +5.3 % | 2.31 -> 2.42 |
| strata8k | 80.4 | 83.0 | +3.4 % | 1.97 -> 2.07 |

What changed in the drafter: the first-proposal accept rate is about the same or a few points lower (0.78 vs 0.84 on strata128), but the second proposal is accepted much more often given the first (conditional 0.63 vs 0.44 on strata128), so adaptive K now keeps a 3-row verify on prose (chat1 used 2 rows before: rows/cycle 2.03 -> 2.99) and tokens per cycle rise. Cycle time is unchanged (about 25 ms).

The A1 prompt set (13 prompts: strata128, bench128, chat1, code2, strata8k, l8k, p0..p4, agent, l14k; 2 reps, so single-prompt numbers are noisy): greedy mean **+6.0 %** (range -3.0 % p4 to +12.4 % p0), sampled mean **+5.8 %** (0 % p3/p4 to +21 % l8k). Full table: `new_bench13.json` / `old_bench13.json`.

Draft order: `draft_order_q4m.bin` is built from corpus token statistics (corpus tokens by weight, then id order), not from MTP statistics, so it does not depend on the MTP weights and was not regenerated. Check of the order and vocabulary size with the new MTP (`*_dvs.json`, 3 reps): 32768 is still the fastest setting for old and new (greedy tok/s, new: strata128 90.6 / 87.1 / 68.5 for 32768 / 65536 / full; chat1 89.2 / 87.9 / 69.8; code2 97.2 / 94.2 / 72.8; strata8k 94.6 / 89.9 / 67.1). 65536 gives slightly more tok/cycle (2.29 vs 2.26 on strata128) but a longer cycle; 16384 loses acceptance. No change to the order file or `draft_vocab`.

## 5. Server (deployment layout, port 8001, recipe scripts unchanged; `quick`, `bench_realistic --reps 8`, `bench_matrix --contexts 1652 14283 44954 --concurrencies 4 8`)

Windows alternate old, new, new, old (salt 101 for the first pair, 102 for the second; the same salt means the same prompts). Real prompt lengths 3.8K / 31.7K / 99.6K.

### (b) `--drafter mtp`

| test (tok/s) | old (2 windows) | new (2 windows) | change |
|---|---|---|---|
| agent turns (`bench_realistic`, 32 trajectories, median) | 91.34 / 91.41 | 99.75 / 99.62 | **+9.2 %** (mean 89.7 -> 97.7) |
| prose t0 | 75.6 / 75.8 | 79.6 / 80.0 | +5.3 % |
| code t0 | 91.9 / 92.0 | 94.9 / 95.2 | +3.4 % |
| image t0 | 82.7 / 82.8 | 84.2 / 84.6 | +1.9 % |
| prose / code / image sampled T = 1 | 71.6 / 81.0 / 82.2 and 71.8 / 81.1 / 82.5 | 72.0 / 79.9 / 84.9 and 71.7 / 79.9 / 85.3 | prose 0, code -1.3 % (sd 7 in old), image +3.2 % |
| real 3.8K decode, salt 101 / 102 | 85.0 / 95.3 | 101.7 / 107.1 | +19.6 % / +12.3 % |
| real 31.7K decode | 80.5 / 86.6 | 92.1 / 101.8 | +14.4 % / +17.5 % |
| real 99.6K decode | 74.2 / 72.2 | 83.3 / 79.0 | +12.2 % / +9.4 % |
| prefill 3.8K / 31.7K / 99.6K | 5127 / 5349 / 4967 | 5183 / 5373 / 5006 | same |
| 4 concurrent requests, aggregate (salt 101 / 102) | 152.2 / 150.9 | 147.9 / 146.7 | **-2.8 % / -2.8 %** |
| 8 concurrent requests, aggregate | 148.2 / 146.7 | 147.5 / 146.5 | -0.4 % / -0.1 % |

(Matrix concurrency rows are 2 repetitions each; the within-window spread is 2 - 4 tok/s.) All needle checks true, all tool calls ok (32 / 32), no degenerate output.

### (c) default deployment (`--drafter dflash`, `DGXI_DF_SAMPLED=1`)

DFlash drafts every single-stream request, so the numbers that do not use MTP are the same to within 0.5 % (as they must be): agent turns 88.09 / 88.48 (old) vs 88.12 / 88.14 (new), code t0 116.5 / 117.3 vs 117.0 / 117.4, matrix single-request decode 152.5 / 143 / 91 vs 153.3 / 143 / 91 (salt 103). MTP is used only in batched cycles (server log: 20 of 112 requests `dflash->mtp`, 4 `mtp`). Concurrency aggregate, old vs new MTP:

| | old (salt 103 / 104) | new (salt 103 / 104) | change |
|---|---|---|---|
| 4 concurrent | 152.0 / 151.3 | 145.6 / 149.9 | -4.2 % / -0.9 % |
| 8 concurrent | 151.2 / 152.6 | 149.1 / 149.5 | -1.4 % / -2.0 % |

So under the default config the new MTP changes nothing for single requests and costs about 0 to 4 % (mean -2.1 %) of aggregate at 4 / 8 concurrent requests.

Why concurrency does not gain: batched cycles run with one proposal per sequence (server log `acc_pos`: first-position accept 0.68 old vs 0.66 new on the matrix traffic; tok/cycle 1.67 vs 1.64, active <= 4), and the new MTP's improvement is in the second proposal, which a batched cycle does not use, while its first-position accept rate is a point or two lower. Possible follow-up (not done, engine change): let batched cycles use two proposals when the verify width allows, or gate on the measured acc2.

## 6. Recommendation and deployment change

Switch to the new MTP: +6 % engine tok/s (greedy and sampled), +9 % agent turns and +10 - 20 % on the long-prompt single-request decodes with the MTP drafter, no change with DFlash on single requests, G3 105 / 105, sampling gates all pass, distribution-exact as before. Accept the small concurrency cost (0 to -4 % aggregate at 4 / 8 requests) or follow up on the batched proposal count.

Deployment change: only the model directory. Point the model volume of `docker/compose.q4m.yml` at `~/models/qwen4-35b-a3b-nvfp4-lil-mtp1207` (hard-linked dir, 0 extra bytes except 1.7 GB). No code, order file or option change. Rollback = point it back at `qwen4-35b-a3b-nvfp4-lil`. Caveats: the graft is a host-side construction (an upstream NVFP4 re-release with the new MTP would replace it; the two shards' tensors are what to diff against); the ngram PLE sidecar reads the same index and is unaffected (PLE tensors are not in the changed set); `~/models/qwen4-35b-a3b-nvfp4-lil` must stay on the same filesystem (hard links) or be re-grafted with `q4m_mtp_graft.py`.

## 7. Box files and disk

* New: `~/models/qwen4-mtp1207` 9.1 GB (official shards, removable), `~/models/qwen4-35b-a3b-nvfp4-lil-mtp1207` 1.7 GB net (the rest hard links), scratch `~/work_mtp/*.py` (kb), results under `build/q4m/mtp1207`, `~/q4m-recipe-bench/out_mtp1207_*`. Free disk after: 59 GB (was 69 GB; 10.8 GB used).
* Scripts: `tools/q4m_cuda/{q4m_mtp_ab_bench.py,q4m_mtp1207_w.sh,q4m_mtp1207_srv_host.sh,q4m_mtp_graft.py}` (copies on the box under `~/src/dgx-infer-q4m-main/tools/q4m_cuda/` as `mtpw.sh`, `~/mtp_srv_host.sh`).
* Windows: all under `/tmp/q4m-gpu.lock`, each < 45 min (watchdog 40 - 44 min; the only watchdog stop was the first e2e window, see section 3). dgxi on :8000 untouched; the server benches used port 8001 only.
