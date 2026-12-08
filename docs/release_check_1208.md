# Release check 1208: final combined build, deployment configuration

Date 2026-12-08/09. Build `~/src/dgx-infer-q4m-main/build/main` (main 81441e0, sources identical to the repo), measurement only, no code changes. Raw outputs: `docs/release_check_1208/` (box: `~/rc1208/`).

## Configuration served (own container `q4mconc-run-<pid>`, :8001, via `tools/q4m_cuda/run_gpu_conc.sh` + `tools/q4m_dflash/s4_srv_w.sh`, flock `/tmp/q4m-gpu.lock`)

compose.q4m.yml layout: model `~/models/qwen4-35b-a3b-nvfp4-lil-mtp1207` (MODEL env of run_gpu_conc.sh; the default there is the original lil dir; mount verified with `docker inspect`: `.../lil-mtp1207 -> /model`; its `model.safetensors.index.json` maps all 31 `mtp.*` tensors to `model-mtp1207.safetensors`; the server log does not print the MTP file), `--drafter dflash --dflash-dir` (qwen4-dflash2), `DGXI_DF_SAMPLED=0`, `DGXI_PLD=1`, `DGXI_PLD_MTP=1`, `--max-seq 524288`, bf16 KV, PLE sidecar (`--ngram-table disk`), `--image-max-pixels 2457600`, 4 slots, arena_mib 1024; screening head and adaptive width at their defaults (log: "[screen-head] INT8 screening copy ready", "warm-up: adaptive DFlash graphs T=2..6", "PLD graphs", "PLD2 graphs"). Ready in about 65 s each time. Four data windows (teb, w2, w4, w5; a first matrix window w3 was wasted: my `--salt` argument was not an integer, no data). Every server was stopped after its window. Recipe scripts (`gate_quality.py`, `bench_quick.py`, `bench_realistic.py --reps 8`, `bench_matrix.py --contexts 1652 14283 44954 --concurrencies 4 8`) unchanged, from a throwaway `dgxi:q4m` container with the bench dir read-only.

## 1. Quality (`gate_quality.py`, 38 runs)

| test | today | 12-07 (combined A/C) | 12-06 | recipe v1.6.0 |
|---|---|---|---|---|
| 60-step chain / math / code / tools / needles | 10/10, 5/5, 4/4, 6/6, 3/3 | same | same | same (code 3/4) |
| list300 copy (sampled) | **5/10, score 0.43** | 7/10, 0.28 (A) / 0.42 (C) | 7/10, 0.28 | 8/10, 0.48 |
| loops | 0 | 0 | 0 | 0 |
| ok total | **33/38** | 36/38 | 36/38 | 35/38 |

Everything deterministic is perfect (28/28, 0 loops; needles at real 8.6K / 68K / 213K). The only losses are 5 of 10 sampled list300 runs (copy a 300-item list; the five failures have 287-294 distinct items, i.e. a few dropped or changed items; the mean score 0.43 is as high as C's 0.42 yesterday and above the 0.28 of A). This is below the 35/38 bar of the recipe and below the 36-37/38 earlier; the previous runs were on the old MTP and without PLD2, so the 1207 MTP and/or PLD2 (sampled prompt lookup on a copy task, where PLD fires heavily) may be involved, but 5/10 against 7/10 is within binomial noise of a 10-sample test (P(X<=5) = 0.15 for a true rate of 0.7). Not proven either way from one run. A repeat quality window (w6) was queued but stayed behind other agents' windows for over 2 h and was cancelled, so there is no second sample; recommend one more `gate_quality.py` run (or list300 x 30 on old vs 1207 MTP) before treating this as a regression.

## 2. tool-eval-bench 3.2.0 hardmode, seed 42, temperature 0, `--parallel 1` (109 scenarios)

| run | score | points | safety warnings | wall | total tokens | earlier (12-07 B) |
|---|---:|---:|---|---:|---:|---|
| no-think | **87** (Good) | 189/218 | TC-48, TC-62, TC-74, TC-85 | 439 s | 610,090 | 87, 189/218, 508 s, 610,090 |
| think | **95** (Excellent) | 207/218 | TC-62 | 600 s | 660,795 | 95, 207/218, 691 s, 660,795 |

Compared scenario by scenario (status and points of all 109, both modes) against `docs/combined_bench/out/teb-B-*-p1.json`: **0 differences**, and the token totals are identical to the digit (610,090 / 660,795), i.e. the greedy outputs are bitwise unchanged by the 1207 MTP (greedy never touches it), PLD1 (703 PLD cycles fired in these windows) and the later work. Wall time is 14 % (no-think) and 13 % (think) shorter than 12-07 B (PLD1). All 698 requests ran on DFlash. No server errors.

## 3. Speed (output tok/s; today = single run of each script, quiet GPU window)

| test | 12-06 (c57a9) | 12-07 B (dflash, old MTP) | 12-08 PLD2 doc (same build class) | **today** | recipe v1.6.0 |
|---|---:|---:|---:|---:|---:|
| agent turns `bench_realistic` (8 reps) median / mean | 75.1 | 84.4 / 82.5 | 101.5 / 98.6 | **98.9 / 97.4** (tools 32/32, 0 degenerate) | 103.3 |
| prose t0 | 70.1 | 72.9 | 83.8 | **83.7** | 91.6 |
| code t0 | 84.8 | 99.8 | 117.7 | **117.4** | 109.1 |
| image t0 | 76.4 | 80.5 | 95.2 | **94.9** | 101.8 |
| prose sampled T=1 | 56.5 | 65.2 | 72.6 | **72.1** | 84.7 |
| code sampled T=1 | 67.1 | 74.2 | 80.2 | **79.8** | 100.3 |
| image sampled T=1 | 69.1 | 75.3 | 87.2 | **86.7** (sd 5.0) | 98.8 |
| real 3.9K / 32K / 100K (matrix, sampled) | 77.4 / 70.6 / 64.1 | 77.8 / 76.2 / 67.4 | n/a | **101.2 / 84.5 / 75.0** | 140.1 / 115.3 / 101.2 |
| 4 concurrent, total | 111.0 | 142.1 | n/a | **148.9** (per request 38.3) | 212.5 |
| 8 concurrent, total (4 slots) | 110.5 | 137.5 | n/a | **145.0** (per request 37.6) | 288.4 |
| prefill 3.9K / 32K / 100K | 5,365 (32K) / 4,959 (100K) | 5,157 / 5,357 / 4,946 | n/a | **5,220 / 5,391 / 5,004** | not published |
| long agent turns, 23-77K, sampled, thinking (`q4m_agent_long.py`, 10 prompts, 1 rep) median / mean | n/a | n/a | 82.8 / 83.0 (PLD2 on, 2 reps, includes cold) | **88.5 / 85.1** | n/a |
| edit-heavy sampled set (`pld_edit_tasks.py`, 40 trajectories, pooled decode) | n/a | n/a | 114.1 (PLD2 on; 104.9 off) | **113.9** (thinking off 125.2, on 103.1; edit tasks 106.5, write tasks 117.9; 154 ok edits, 2 bad, 40/40 status 200) | n/a |

Notes: the quick rows reproduce the PLD2 documentation to within 1 % in every cell, realistic median is 2.6 % under the PLD2 figure (mean 1.2 %; sd 8.7, within noise). The matrix texts are repetitive log haystacks (favour speculation), the matrix requests are sampled so they run on MTP + PLD2 (this is why they are far above 12-07 B: 100K 75.0 vs 67.4). Concurrency is unchanged in kind (c4 +5 % over 12-07, c8 +5 %) and remains far under the recipe's 212 / 288. The agent-long rep is a single pass (first prompt cold).

## 4. Vision

A 256x256 PNG data URL (four coloured quadrants), temperature 0, thinking off: "Top-left: Red, Top-right: Green, Bottom-left: Blue, Bottom-right: Yellow" (117 prompt tokens, correct; `docs/release_check_1208/w4/image.json`). The `bench_quick` image rows (greedy and sampled) and the vision warm-up also ran.

## 5. Server stats

* Screening head, printed at server stop of each window: `scr_fallbacks=0`, `scr_violations=0`, `scr_nonfinite_rows=0` in all four windows (launches 45,611 in w2, 29,794 in w4, 3,586 in w5, 30,724 in teb; check mode 0).
* Errors: 0 lines with Traceback / staged-row / fatal / CUDA error in any server log. All requests status 200. /dgxi/cache: ngram `shadow_*` counters 0, `err_flagged` 0.
* Drafter per request (server log `drafter=`): temperature 0 requests (tool-eval, 698) all `dflash`; sampled requests all `mtp` (w2 realistic + quick t1 + quality list300: 93 mtp; w4 agent and edit: 191 mtp; w5 matrix: 27 mtp). The few `dflash` entries in the sampled windows are the greedy requests (quality chain/math/code/tools/needles, quick t0 rows, image, warm-up).
* PLD (greedy DFlash, tool-eval windows): 705 live PLD cycles, 2,964 drafts accepted, 383 PLD to MTP-style transitions, 0 batched cycles. PLD2 (sampled MTP): w2 472 PLD cycles (1,298 accepted), w4 4,964 (24,637 accepted, 2,014 transitions, mean MTP K 1.954, no batched cycles), w5 (matrix) 10 PLD cycles (7,467 of 8,186 cycles batched: PLD is not used in batched cycles). Edit-set PLD counters and K histogram match PLD2.5 (5,123 PLD cycles in its 80 trajectories; mean K 1.967).

## Anomaly and box state

Only the list300 result (5/10) in section 1. Everything else equals or reproduces the previous numbers; tool-eval is bit-identical. Box state: all my containers stopped (`q4mconc-run-*` of this check exited at window end), dgxi :8000 not started, other agents' containers untouched; my helper scripts `~/rc_host.sh`, `~/rc_host2.sh`, `~/rc_image.py` and results `~/rc1208/` remain on the box.
