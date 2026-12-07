# Sampled requests: DFlash2 (config C) vs MTP (config A), repeated measurement

Date 2026-12-07. Qwen4-35B-A3B server, merged-main build `build/main` (code of commit 9e8e717), port 8001, recipe frozen bench `~/q4m-recipe-bench/bench` unchanged (container `dgxi:q4m`, `--network host`). Measurement only, no engine or server change.

- A = `--drafter mtp`. C = `--drafter dflash` with `DGXI_DF_SAMPLED=1`.
- 3 independent repetitions each, interleaved A1 C1 A2 C2 A3 C3, each a fresh server window under `/tmp/q4m-gpu.lock`, each running `bench_realistic` (default 2 reps = 8 trajectories), `bench_matrix --contexts 1652 14283 44954 --concurrencies 4 --salt N` (salts 101..106, a different salt per window; real prompts 3.75K / 31.7K / 99.6K tokens in every window) and `bench_quick` (t0 and sampled rows).
- Extra windows A4, C4, A5 (C5 was queued behind other users of the GPU lock and cancelled): `bench_realistic --reps 8` = 32 trajectories with 8 different seeds, see "Why the 8-trajectory agent result misleads".
- Statistics: paired by repetition, d = C - A, n = 3, 95% CI = mean(d) +/- 4.303 * sd(d)/sqrt(3) (t, df = 2), p from a paired t-test. With n = 3 the CI is wide; "significant" means the CI excludes 0.
- Raw per-window outputs (bench JSON/logs, `server.log` with the per-request `drafter=` / `acc_pos=` / `tok/cycle=` fields): `docs/combined_bench/sampled/{A1,C1,A2,C2,A3,C3,r8_A4,r8_C4,r8_A5}/`. Scripts: `analyze.py`, `analyze8.py`, `sampled_host.sh`, `sampled8_host.sh`, `chain_s.sh`, `chain8.sh`, and `chain_s.log` / `chain8.log`. `old_A1_failed_salt/` is a first A1 attempt that was discarded (my driver passed a non-integer salt; matrix did not run).

## Results: C - A over 3 interleaved repetitions (tok/s)

| metric | A mean (sd) | C mean (sd) | C - A | sd of diff | 95% CI of C - A | p (paired t, df=2) | significant |
|---|---:|---:|---:|---:|---|---:|---|
| agent trajectories: median weighted tok/s | 84.5 (0.53) | 79.8 (0.20) | -4.7 | 0.67 | [-6.3, -3.0] | 0.007 | yes |
| agent trajectories: mean weighted tok/s | 82.5 (0.40) | 80.6 (0.19) | -1.9 | 0.54 | [-3.3, -0.6] | 0.025 | yes |
| agent turn1 mean tok/s | 90.5 (0.31) | 82.5 (0.09) | -7.9 | 0.37 | [-8.8, -7.0] | 0.001 | yes |
| agent turn2 mean tok/s | 80.4 (0.40) | 79.4 (0.22) | -1.0 | 0.59 | [-2.5, +0.4] | 0.091 | no |
| agent turn2 median tok/s (summary) | 81.8 (0.63) | 78.6 (0.28) | -3.2 | 0.84 | [-5.2, -1.1] | 0.022 | yes |
| agent token-weighted tok/s (sum tok / sum time) | 81.4 (0.35) | 80.9 (0.16) | -0.5 | 0.48 | [-1.7, +0.7] | 0.201 | no |
| matrix sampled 4K decode tok/s | 83.3 (4.39) | 106.3 (9.54) | +23.0 | 8.03 | [+3.1, +43.0] | 0.038 | yes |
| matrix sampled 32K decode tok/s | 77.1 (4.64) | 101.7 (6.64) | +24.7 | 2.19 | [+19.2, +30.1] | 0.003 | yes |
| matrix sampled 100K decode tok/s | 69.3 (0.98) | 78.8 (4.53) | +9.5 | 5.41 | [-3.9, +22.9] | 0.093 | no |
| matrix c4 aggregate tok/s | 143.7 (1.27) | 142.8 (0.54) | -0.9 | 1.71 | [-5.2, +3.3] | 0.440 | no |
| quick sampled prose mean tok/s | 65.0 (0.07) | 65.6 (0.15) | +0.6 | 0.21 | [+0.1, +1.1] | 0.041 | yes |
| quick sampled code mean tok/s | 76.5 (0.14) | 87.5 (0.16) | +10.9 | 0.26 | [+10.3, +11.6] | 0.000 | yes |
| quick sampled image mean tok/s | 74.6 (0.05) | 75.4 (0.14) | +0.8 | 0.19 | [+0.3, +1.3] | 0.018 | yes |
| quick t0 prose mean tok/s | 68.9 (0.16) | 71.8 (0.15) | +2.8 | 0.30 | [+2.1, +3.6] | 0.004 | yes |
| quick t0 code mean tok/s | 83.6 (0.13) | 98.9 (0.17) | +15.3 | 0.29 | [+14.6, +16.0] | 0.000 | yes |
| quick t0 image mean tok/s | 75.2 (0.16) | 79.6 (0.06) | +4.3 | 0.22 | [+3.8, +4.9] | 0.001 | yes |

Tools called 8/8 and 0 degenerated trajectories in all six windows.

Reading the table:

- Important caveat for everything produced by `bench_realistic` and `bench_quick`: those benches use fixed seeds, so the three repetitions of a config produce byte-identical token streams (A: 1604 tokens in every window, C: 2806 in every window; the A and C streams differ from each other because acceptance changes the sampled path). The tiny sd (0.1-0.5 tok/s) therefore measures timing noise only, not variation over sampled content. The CI is a CI of the timing noise for those particular streams. Content variance is only sampled by the matrix (different salt per window) and by the 8-seed run below.
- Matrix: C wins at 4K (+23, CI +3..+43) and 32K (+25, CI +19..+30); at 100K the gain is +9.5 (CI -3.9..+22.9, not significant, but C is above A in all 3 pairs). Concurrency 4 aggregate: no difference (-0.9, CI -5.2..+3.3).
- Quick, sampled: code +10.9 tok/s (+14%), prose +0.6 and image +0.8 (statistically significant but about 1%, practically nil).
- Agent turns, 8 trajectories (default reps): A looks better (median 84.5 vs 79.8; "significant" in timing noise), but this is an artefact of which 8 streams were sampled, see the next section.

## Why the 8-trajectory agent result misleads (32 trajectories, 8 seeds)

With the frozen seeds, the 8 default trajectories happened to give C two long outputs (632 and 979 tokens) and A none; the per-trajectory `weighted_decode_tok_s` is a plain mean over trajectories, so it weights a 40-token tool-call turn like a 900-token one. Re-running with `--reps 8` (32 trajectories, 8 distinct seeds, 4 scenarios; A in two windows A4/A5, C in C4; the A4/A5 streams are identical, 12,542 tokens, and agree within 0.2 tok/s, so one window per config is used for the independent comparison). Bootstrap 95% CI over trajectories, C - A:

| metric (32 trajectories) | A | C | C - A | 95% CI |
|---|---:|---:|---:|---|
| mean per-trajectory tok/s | 81.5 | 82.0 | +0.4 | [-2.3, +3.2] (n.s.) |
| median per-trajectory tok/s | 82.5 | 81.4 | -1.1 | [-4.5, +1.5] (n.s.) |
| turn 1 mean tok/s (about 60-token tool-call turns) | 90.8 | 87.8 | -3.0 | [-7.0, +1.4] (n.s.) |
| turn 2 mean tok/s (about 340 tokens) | 79.3 | 80.1 | +0.8 | [-2.2, +4.1] (n.s.) |
| token-weighted tok/s (all tokens / all decode time) | 76.0 | 83.5 | +7.5 (+10%) | [+2.4, +11.2] (significant) |

So on agent turns C is the same as A per trajectory and ahead by about 10% on the time to produce a token across the whole workload (token-weighted, which is what a user waits for), because the longer turn-2 outputs (code/analysis text) are where DFlash accepts more. The earlier single run (84.4 vs 80.1 median) and the 8-trajectory table above are not evidence that A is faster on agent turns. Residual risk: C ran in one window for the 8-seed comparison.

Turn 2 of `bench_realistic` is not a restored/cached request here: in the server log every agent request is `cached=0(cold)` (prompt 624-943 tokens, no ring), and all 48 agent requests of C (C1-C3, 16 each) log `drafter=dflash`. So the S4 "restored with ring uses DFlash" path was not exercised by this bench; DFlash ran as a normal cold request.

## Why: acceptance and cycle time from the server request log

Pooled over the three windows per config (`drafter=`, `acc_pos=`, `tok/cycle=`; cycle ms = 1000 * tok/cycle / decode tok/s; `acc_pos` is the conditional acceptance of draft position 1/2/3; MTP drafts 2 positions, DFlash 3). tok/s here is token-weighted over the requests of the class.

| class | cfg | n | drafter(s) | tok/cycle | cycle ms | tok/s (token-weighted) | acc pos1/pos2/pos3 |
|---|---|---:|---|---:|---:|---:|---|
| agent_turn1 | A | 24 | {'mtp': 24} | 2.34 | 28.1 | 83.1 | 0.89/0.59 |
| agent_turn1 | C | 24 | {'dflash': 24} | 2.44 | 30.3 | 80.4 | 0.64/0.75/0.76 |
| agent_turn2 | A | 24 | {'mtp': 24} | 2.16 | 28.0 | 77.1 | 0.78/0.57 |
| agent_turn2 | C | 24 | {'dflash': 24} | 2.44 | 30.5 | 80.0 | 0.67/0.67/0.63 |
| agent | A | 48 | {'mtp': 48} | 2.20 | 28.1 | 78.5 | 0.83/0.58 |
| agent | C | 48 | {'dflash': 48} | 2.44 | 30.4 | 80.1 | 0.66/0.71/0.69 |
| quick_prose_t1 | A | 9 | {'mtp': 9} | 1.66 | 25.6 | 65.0 | 0.59/0.40 |
| quick_prose_t1 | C | 9 | {'dflash': 9} | 1.97 | 30.1 | 65.5 | 0.56/0.47/0.52 |
| quick_code_t1 | A | 9 | {'mtp': 9} | 2.13 | 27.9 | 76.2 | 0.74/0.53 |
| quick_code_t1 | C | 9 | {'dflash': 9} | 2.62 | 30.2 | 86.7 | 0.75/0.69/0.69 |
| quick_image_t1 | A | 9 | {'mtp': 9} | 2.08 | 27.8 | 74.9 | 0.70/0.54 |
| quick_image_t1 | C | 9 | {'dflash': 9} | 2.27 | 30.1 | 75.4 | 0.66/0.61/0.52 |
| quick_prose_t0 | A | 9 | {'mtp': 9} | 1.89 | 27.4 | 68.9 | 0.64/0.40 |
| quick_prose_t0 | C | 9 | {'dflash': 9} | 2.08 | 29.0 | 71.7 | 0.58/0.53/0.61 |
| quick_code_t0 | A | 9 | {'mtp': 9} | 2.30 | 27.5 | 83.6 | 0.82/0.59 |
| quick_code_t0 | C | 9 | {'dflash': 9} | 2.87 | 29.0 | 98.9 | 0.85/0.73/0.67 |
| quick_image_t0 | A | 9 | {'mtp': 9} | 2.08 | 27.6 | 75.3 | 0.72/0.51 |
| quick_image_t0 | C | 9 | {'dflash': 9} | 2.32 | 29.2 | 79.6 | 0.67/0.63/0.55 |
| ctx4K | A | 3 | {'mtp': 3} | 2.40 | 28.9 | 83.1 | 0.90/0.56 |
| ctx4K | C | 3 | {'dflash': 3} | 3.26 | 30.8 | 105.8 | 0.88/0.87/0.80 |
| ctx32K | A | 3 | {'mtp': 3} | 2.30 | 29.9 | 76.9 | 0.84/0.56 |
| ctx32K | C | 3 | {'dflash': 3} | 3.19 | 31.4 | 101.5 | 0.86/0.84/0.85 |
| ctx100K | A | 3 | {'mtp': 3} | 2.18 | 31.4 | 69.3 | 0.76/0.55 |
| ctx100K | C | 3 | {'dflash': 3} | 2.66 | 33.9 | 78.7 | 0.76/0.70/0.71 |
| c4 | A | 24 | {'mtp': 24} | 1.69 | 45.1 | 37.4 | 0.69/0.65 |
| c4 | C | 24 | {'dflash->mtp': 18, 'mtp': 6} | 1.72 | 45.9 | 37.6 | 0.73/0.55 |

Observations:

1. Cycle time: DFlash cycles are 6-8% longer than MTP cycles on agent text (30.4 vs 28.1 ms) and at 4K/32K/100K (30.8/31.4/33.9 vs 28.9/29.9/31.4 ms), and about 8-18% longer on quick prose/code/image sampled (they are cheap, MTP cycles are 25.6-27.9 ms). DFlash therefore needs at least 7-8% more tokens per cycle to break even.
2. Tokens per cycle: DFlash gives +36%/+39%/+22% at 4K/32K/100K (3.26/3.19/2.66 vs 2.40/2.30/2.18), because acceptance at positions 2 and 3 stays high (0.87/0.80 at 4K) where MTP's second draft token accepts only 0.56. On repetitive long-context text DFlash wins clearly: +27% / +32% / +14% tok/s (server-log token-weighted).
3. Agent text (short prompts, 600-900 tokens): DFlash accepts position 1 less than MTP (0.66 vs 0.83 pooled; 0.64 vs 0.89 on turn 1 tool-call turns) but positions 2-3 more (0.71/0.69 conditional), net tok/cycle +11% (2.44 vs 2.20) against +8% cycle time: about +2% (80.1 vs 78.5), and +4% on turn 2 (80.0 vs 77.1), -3% on turn 1 (80.4 vs 83.1; 59-token outputs where position-1 acceptance dominates).
4. Quick sampled prose/image: tokens per cycle +19% / +9% but cycle +18% / +8%, so the speed is equal (+1%). Code: +23% tokens per cycle for +8% cycle, +14% speed.
5. Concurrency 4: DFlash does not draft; the log shows `drafter=dflash->mtp` (18 of 24 requests) or `mtp` (6), i.e. C falls back to MTP under concurrency, hence identical aggregate throughput (143.7 vs 142.8 tok/s).

## Recommendation

Make DFlash the sampled default for single-stream decoding (config C, `DGXI_DF_SAMPLED=1` on, `--drafter dflash`); no context-length or content rule is warranted.

- It wins significantly on the matrix at 4K and 32K (+23, +25 tok/s), is positive but not significant at 100K (+9.5), wins code sampled by +14%, and wins token-weighted agent output by +10% over 32 trajectories.
- Its only measured loss is on very short tool-call turns (about 60 tokens): -3 tok/s (-3%), CI -7..+1.4, not significant. Output length is not known when a request is admitted, so a rule is not implementable by content; and a prompt-length rule would not select those turns either (their prompts are 600-900 tokens, the same as turn 2, where C wins). If a rule on max output tokens were wanted, its best case gain is about 3 tok/s on a minority of tokens, which does not justify the complexity.
- At concurrency it falls back to MTP automatically, so there is no throughput risk at c4.
- Caveats: the long-context matrix text is a repetitive log haystack with a needle and favours DFlash more than natural prose does (natural prose/image sampled is at parity, +1%); the 8-seed agent comparison used a single C window; quality was not re-run here (previous gate_quality showed no change, see docs/combined_bench.md).
