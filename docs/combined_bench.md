# Combined benchmark: MTP vs DFlash vs DFlash+sampled, Qwen4 server on merged main 9e8e717

Date 2026-12-07. Server: Qwen4-35B-A3B, `build/main`, port 8001, one window per configuration (flock /tmp/q4m-gpu.lock). Recipe scripts unchanged (same `bench_*.py` / `gate_quality.py` as docs/recipe_bench.md). Matrix run with calibrated contexts 1652 / 14283 / 44954 (real prompts about 3.9K / 32.7K / 102.8K tokens) and concurrency 4/8.

| config | server |
|---|---|
| A | MTP only |
| B | `--drafter dflash` (greedy requests use DFlash, sampled requests fall back to MTP) |
| C | `--drafter dflash` + `DGXI_DF_SAMPLED=1` (sampled requests also use DFlash) |

Raw logs: `docs/combined_bench/data/recipe/{A,B,C}/`; tool-eval-bench outputs: `docs/combined_bench/out/`. Box-side: `~/q4m-recipe-bench/out_cb_{A,B,C}`.

## Speed (output tok/s)

| test | yesterday (c57a9) | A: MTP | B: dflash | C: dflash + sampled | recipe v1.6.0 |
|---|---:|---:|---:|---:|---:|
| agent turns (`bench_realistic`), median / mean | 75.1 | 84.4 / 82.5 | 84.4 / 82.5 | 80.1 / 80.8 | 103.3 |
| prose t0 | 70.1 | 69.4 | 72.9 | 73.3 | 91.6 |
| code t0 | 84.8 | 84.0 | 99.8 | 101.2 | 109.1 |
| image t0 | 76.4 | 75.7 | 80.5 | 81.3 | 101.8 |
| prose sampled T=1 | 56.5 | 65.0 | 65.2 | 65.9 | 84.7 |
| code sampled T=1 | 67.1 | 74.1 | 74.2 | 82.6 (sd 10.0) | 100.3 |
| image sampled T=1 | 69.1 | 75.3 | 75.3 | 75.6 | 98.8 |
| real 4K (3.9K) | 77.4 | 89.5 | 77.8 | 102.1 | 140.1 |
| real 32K | 70.6 | 78.9 | 76.2 | 96.1 | 115.3 |
| real 100K | 64.1 | 67.3 | 67.4 | 80.6 | 101.2 |
| 4 requests, total | 111.0 | 143.7 | 142.1 | 141.7 | 212.5 |
| 8 requests, total | 110.5 | 141.9 | 137.5 | 143.9 | 288.4 |
| prefill 4K / 32K / 100K | 5,365 (32K) / 4,959 (100K) | 5,173 / 5,373 / 4,971 | 5,157 / 5,357 / 4,946 | 5,109 / 5,343 / 4,967 | not published |

Notes:
- The "agent turns" baseline of 75.1 is the yesterday figure as published; the recipe reports one number, and we show median and mean of the 8 runs (tools 8/8, 0 degenerate in all three configs).
- Realistic runs are sampled with thinking, so token counts differ between C and A/B (different draft acceptance changes the random stream); C's median is lower than A/B here (80.1 vs 84.4) while its mean is within noise (80.8 vs 82.5, sd about 5-6). This is not a clear win or loss.
- Concurrency (c4/c8) is the same within noise in all three configs (about 142 tok/s, up from 111 yesterday); the gap to the recipe's 212/288 remains.
- Single sampled matrix runs are noisy: A and B differ at 4K (89.5 vs 77.8) although both use MTP for sampled requests (the matrix requests are sampled), so differences of about 10 tok/s on one run are not significant. C's matrix gain (102/96/81) is larger than that noise (+13 to +24 over A/B at 4K and 32K, +13 at 100K) and consistent across all three contexts, but is still single runs.

## Tool-eval-bench (109 scenarios, temperature 0, seed 42; A and B only)

| run | score | points | responsiveness | deployability | wall |
|---|---:|---:|---:|---:|---:|
| A no-think, p1 | 87 (Good) | 189/218 | 79 | 85 | 542 s |
| B no-think, p1 | 87 (Good) | 189/218 | 80 | 85 | 508 s |
| A think, p1 | 95 (Excellent) | 207/218 | 71 | 88 | 740 s |
| B think, p1 | 95 (Excellent) | 207/218 | 72 | 88 | 691 s |
| B think, p4 | 95 (Excellent) | 207/218 | 42 | 79 | 427 s |

A and B verdicts are identical scenario by scenario and total tokens are identical (610,090 / 660,795, as found by the previous run), so DFlash at temperature 0 is output-exact versus MTP on this suite and only changes wall time (B is 6-7% faster: 508 vs 542 s, 691 vs 740 s). Safety warnings (same in A and B): no-think TC-48, TC-62, TC-74, TC-85; think TC-62 only. C was not run: temperature 0 requests do not use the sampled path, so C is identical to B there.

## Quality (`gate_quality.py`, 38 runs)

| test | A | C | yesterday | recipe v1.6.0 |
|---|---|---|---|---|
| chain / math / code / tools / needles | 10/10, 5/5, 4/4, 6/6, 3/3 | 10/10, 5/5, 4/4, 6/6, 3/3 | same | same (code 3/4) |
| list300 copy (sampled) | 7/10, score 0.28 | 7/10, score 0.42 | 7/10, 0.28 | 8/10, 0.48 |
| loops | 0 | 0 | 0 | 0 |
| ok total | 36/38 | 36/38 | 36/38 | 35/38 |

Quality gate was run on A and C only (B's quality was not run; greedy output equals A per the tool-eval result). list300 scores are high-variance sampled runs (10 samples); 0.28 vs 0.42 is not a meaningful difference. DFlash sampled does not degrade quality on this gate.

## Recommendation

- Temperature 0 / greedy (code, tools, agents): default drafter `dflash`. Output-exact with MTP, +4% prose, +19% code, +6% image, and about 7% faster on tool-eval wall time. No downside seen.
- Sampled (T>0): `dflash` with `DGXI_DF_SAMPLED=1` looks beneficial at long context (matrix 102/96/81 vs 78-90/76-79/67) and equal elsewhere in the quick bench (code T=1 82.6 vs 74.1, prose/image unchanged), with quality gates unchanged. The only negative signal is the agent-turns median (80.1 vs 84.4), within run-to-run noise. Recommend enabling it, but confirm with repeated matrix runs (at least 3) before making it the default; until then keep `DGXI_DF_SAMPLED` opt-in and `dflash` as default drafter for greedy.
- MTP-only (A) remains the safe fallback; it is not faster in any measured class.
- Concurrency (c4/c8) is drafter-independent here; closing the gap to the recipe requires batching work, not drafter choice.
