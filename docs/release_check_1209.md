# Release check 1209: main caab8ff, deployment configuration (compose.q4m.yml layout)

Date 2026-12-09. Build `~/src/dgx-infer-q4m-main/build/main` (main caab8ff exported with `git archive` and rsync'ed with `--checksum`, built with `tools/q4m_ref/build.sh`, `import ok`), measurement only, no code changes. Raw outputs: `docs/release_check_1209/` (box: `~/rc1209/`, tool-eval on the Mac: `~/rc1209-out/`). Not committed.

## Configuration served (own container `q4mconc-run-<pid>`, :8001, `tools/q4m_cuda/run_gpu_conc.sh` + `tools/q4m_dflash/s4_srv_w.sh`, flock `/tmp/q4m-gpu.lock`)

Model dir `~/models/qwen4-35b-a3b-nvfp4-lil-mtp1207` (grafted MTP), `--drafter dflash --dflash-dir` (qwen4-dflash2), `--max-seq 524288`, bf16 KV, PLE sidecar (`--ngram-table disk`), `--image-max-pixels 2457600`, 4 slots, arena_mib 1024. DOCKER_OPTS env passed: `DGXI_DF_SAMPLED=0 DGXI_PLD=1 DGXI_PLD_MTP=1 DGXI_MTP_EXP_FP4=1 DGXI_MTP_DENSE_FP8=1 DGXI_MTP_HEAD_FP8=1 DGXI_QSA_ONEPASS=1`. Confirmed in every server log: `dgxi: DQ drafter compression: mtp dense fp8=1 experts fp4=1 mtp head fp8=1 dflash head fp8=0`, `[screen-head] INT8 screening copy ready`, warm-up lines for adaptive DFlash graphs, PLD graphs, PLD2 graphs. The server prints no startup line for QSA one-pass (the env var is passed; the engine does not log it). Three windows (teb, w2, w4), each about 1 minute to ready; all servers stopped after their window. Recipe scripts unchanged (`gate_quality.py`, `bench_quick.py`, `bench_realistic.py --reps 8`, `bench_matrix.py --contexts 1652 14283 44954 116000 --concurrencies 4 8 --salt 1209`) from a throwaway `dgxi:q4m` container. list300 x30 is `~/rc1209/list300.py` (the gate's own prompt, grader and sampling, seeds 900..929, which the gate does not use).

## 1. Quality

`gate_quality.py` once (38 runs): 60-step chain 10/10, math 5/5, code 4/4, tools 6/6, needles 3/3, loops 0, **list300 6/10 (score 0.416)**, ok total 34/38.

list300 x30 (own seeds 900-929, sampled T=1 top_p 0.95 top_k 20, thinking off): **25/30 pass (83 %), mean score 0.417, 1 loop** (seed 908: 310 distinct items, 6,883 tokens, finish stop). The 4 other failures have 286, 292, 293, 293 distinct items (dropped or changed items), the same failure signature as before. Distinct counts of all 30: 286 292 293 293 295 295 295 296 296 296 296 297 297 297 297 298 298 298 299 299 299 299 300 x5 309 310 310.

| list300 pass rate | runs | pass |
|---|---|---|
| 12-06 | 10 | 7/10 |
| 12-07 combined (A / C) | 10 | 7/10 (0.28 / 0.42) |
| recipe v1.6.0 | 10 | 8/10 (0.48) |
| 12-08 release check | 10 | 5/10 (0.43) |
| today, gate run | 10 | 6/10 (0.416) |
| today, x30 | 30 | 25/30 (0.417) |
| today pooled | 40 | 31/40 = 77.5 % |
| earlier four runs pooled (7, 7, 8, 5) | 40 | 27/40 = 67.5 % |

Reading: the 12-08 5/10 was noise. Today pooled is not below the earlier runs (77.5 % vs 67.5 %; mean score 0.417 against 0.43 / 0.42 / 0.28), so there is no sign that the 1207 MTP, DQ or PLD2 lowered copy quality. The task is a coin-flip-ish 70-80 % test at 10 samples (+-14 points); the 35/38 bar of the recipe is met in expectation, not in every 10-sample run. One loop in 40 sampled list300 runs (the x30 run; the gate run had 0 loops) is new information, not seen before in 10-sample runs (0 loops each); a single event that also fails the grading, noted as an anomaly below.

## 2. tool-eval-bench 3.2.0 hardmode, seed 42, temperature 0, `--parallel 1` (109 scenarios)

| run | score | points | safety warnings | wall | total tokens | 12-08 release check |
|---|---:|---:|---|---:|---:|---|
| no-think | **87** (Good) | 189/218 | TC-48, TC-62, TC-74, TC-85 | 442 s | 610,090 | 87, 189/218, 439 s, 610,090 |
| think | **95** (Excellent) | 207/218 | TC-62 | 604 s | 660,795 | 95, 207/218, 600 s, 660,795 |

Compared with `docs/combined_bench/out/teb-B-*-p1.json` (the 12-07 B / 12-08 reference), status and points of all 109 scenarios in both modes: **0 differences**, token totals identical to the digit. Greedy output is bitwise unchanged by DQ, QS and everything since 12-08. 698 requests, all `drafter=dflash`, 705 live PLD cycles / 2,964 drafts accepted / 383 transitions (identical to 12-08). The 4 requests answered 400 and 6 answered 404 in the teb log are tool-eval's own probes (and the same on 12-08); no server errors.

## 3. Speed (output tok/s, single run of each script, quiet GPU window)

| test | 12-06 (c57a9) | 12-08 release check | **today (caab8ff)** | recipe engine (published) |
|---|---:|---:|---:|---:|
| agent turns `bench_realistic` (8 reps) median / mean | 75.1 | 98.9 / 97.4 | **104.4 / 104.1** (tools 32/32, 0 degenerate, sd 8.3) | 103.3 |
| prose t0 | 70.1 | 83.7 | **83.5** | 91.6 |
| code t0 | 84.8 | 117.4 | **117.1** | 109.1 |
| image t0 | 76.4 | 94.9 | **94.8** | 101.8 |
| prose sampled T=1 | 56.5 | 72.1 | **77.4** | 84.7 |
| code sampled T=1 | 67.1 | 79.8 | **87.8** (sd 4.3) | 100.3 |
| image sampled T=1 | 69.1 | 86.7 | **93.1** (sd 7.5) | 98.8 |
| real 3.9K / 32K / 100K (matrix, sampled) | 77.4 / 70.6 / 64.1 | 101.2 / 84.5 / 75.0 | **115.8 / 108.4 / 88.4** | 140.1 / 115.3 / 101.2 |
| real 261K (matrix 116000 target, ~249K requested) | n/a | n/a | **86.2** (prefill 4,156 tok/s, TTFT 62.8 s, needle ok) | n/a |
| 4 concurrent, total (per request) | 111.0 | 148.9 (38.3) | **152.6 (39.8)** | 212.5 |
| 8 concurrent, total (4 slots; per request) | 110.5 | 145.0 (37.6) | **150.4 (38.9)** | 288.4 |
| prefill 3.9K / 32K / 100K / 261K | n/a (5,365 at 32K, 4,959 at 100K) | 5,220 / 5,391 / 5,004 | **5,275 / 5,358 / 4,990 / 4,156** | not published |
| long agent turns (`q4m_agent_long.py`, 10 prompts, 23-69K, 1 rep) | n/a | 88.5 / 85.1 (median / mean of 10) | **89.3 / 100.4 over 8 rows with decode, 83.4 / 80.3 over all 10** | n/a |
| edit-heavy sampled set (`pld_edit_tasks.py`, 40 trajectories, pooled decode) | n/a | 114.1 (thinking off 125.5, on 103.3; edit 106.9, write 118.0) | **120.3** (off 125.6, on 113.8; edit 115.4, write 123.3; 157 ok edits, 1 bad, 40/40 status 200) | n/a |

(12-08 pooled figures recomputed here with the same script from `docs/release_check_1208/w4/edit_results.json`; the 12-08 doc printed 125.2 / 103.1 / 106.5 / 117.9 with a slightly different pooling.) Agent-long: two of today's ten rows (p5, p8, 41 and 57 completion tokens, tiny tool calls) report decode 0.0 tok/s, and p0 reports 220 tok/s on 143 tokens (PLD copy), so the 8-row mean is inflated by the outlier; the median is the usable number (89.3 vs 88.5). Greedy rows are unchanged to within 1 %. Sampled rows gain +5-10 % (prose +7 %, code +10 %, image +7 %) and the matrix rows +14 % / +28 % / +18 % over 12-08: this is DQ (MTP drafter weights compressed) plus QS (one-pass select, grows with context), as designed. Concurrency +2-4 %, still far under the recipe engine's 212 / 288. The matrix texts are repetitive log haystacks (favour speculation).

## 4. Vision

256x256 PNG data URL (four coloured quadrants), temperature 0, thinking off: "Top-left: Red, Top-right: Green, Bottom-left: Blue, Bottom-right: Yellow" (117 prompt tokens, 47 completion, correct; `docs/release_check_1209/w2/image.json`). The `bench_quick` image rows ran too.

## 5. Server counters

* Screening head (printed at server stop): `scr_fallbacks=0`, `scr_violations=0`, `scr_nonfinite_rows=0`, `scr_checked=0` (check mode 0) in all three windows (launches teb 30,714; w2 46,460; w4 68,146).
* Errors: 0 lines with Traceback / staged-row / fatal / CUDA error in any server log. Every POST answered 200 except the 4 tool-eval 400 probes; the 503 lines are `/health` polls during warm-up. /dgxi/cache ngram: `err_flagged` 0, `shadow_*` 0, store `err_io/short/crc/timeout` 0.
* Drafter per request (server log `drafter=`): teb 698 `dflash` (all temperature 0); w2 121 `mtp` (sampled) + 31 `dflash` (greedy gate / quick / image / warm-up); w4 209 `mtp` + 1 `dflash` (warm-up). Sampled traffic never on DFlash (DGXI_DF_SAMPLED=0).
* PLD (live cycles / drafts accepted / transitions): teb 705 / 2,964 / 383 (identical to 12-08); w2 (gate, quick, realistic, matrix; PLD2 sampled) 491 / 1,438 / 323; w4 (list300 x30, agent long, edit set) 4,948 / 23,969 / 1,955 (the list300 copy task triggers PLD heavily).

## Anomaly and box state

1. One list300 loop (seed 908, 310 distinct, 6,883 tokens) in 40 sampled runs; nothing in the gate run. Not reproducible evidence of a regression (the stream is sampled), but worth a look if loops ever show up in Claude Code traffic. The content of that run was not stored (my loop script keeps only counts).
2. Agent-long rows with 0.0 decode (short completions) make that row's mean unreliable; use the median.
Everything else equals or improves 12-08; tool-eval bit-identical.

Box state: all containers of this check (`q4mconc-run-*`, bench containers) exited at window end; `docker ps` shows nothing running; dgxi :8000 not started; recipe-bench, p8cpu-build (exited, not mine) untouched. Work left on the box: `~/rc1209/` (host.sh, list300.py, results), `~/src/dgx-infer-q4m-main` now at caab8ff with `build/main`.
