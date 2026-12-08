# PLD shadow measurement on Qwen4's own outputs (step 0 of `docs/qwen4_pld_study.md`)

Date 2026-12-07/08. Author: Claude Sonnet 5.5 (implementation agent). Branch `worktree-agent-a5f0143dade1f4943` (from main `d2a7d67`). Not merged, not reviewed.

Question: the study estimated PLD gains on Claude-written streams with two assumptions about DFlash (indep / corr). This run measures, on Qwen4's own generations in our server (deployment layout, `--drafter dflash`, `DGXI_DF_SAMPLED=1`, adaptive width, screening on), what a PLD lookup would have proposed and accepted in every real cycle, next to the real DFlash acceptance in the same cycles. **Log only, zero behaviour change.**

## 1. What was built (all default OFF, `DGXI_PLD_SHADOW=1` turns it on)

* `csrc/engine_q4m/pld_shadow.hpp` (new, host only, no CUDA): per request the token history (prompt + emitted) and, for n = 3..6, a hash map n-gram -> end of its most recent earlier occurrence (whole context, O(1) per token; rebuilt from the request's prompt tokens, so a prefix-cache restore gives the same index). Before each speculative cycle it computes the study's lookup (longest n first, most recent occurrence, up to 7 tokens, total match L = n + backward extension, cap 64) and resolves, as later tokens are emitted, the accepted count a = longest common prefix of the proposal with the emitted tokens (also beyond the cycle that was actually run, "shadow outcome known after later commits").
* Hooks in `csrc/engine_q4m/session_conc.cpp` (init after prefill, after each cycle in `after_cycle`, summary in `finish_act`), one field in `session.hpp`, `bindings.cpp` and `server/gen.py` (the aggregates appear in the request log line as `pld[...]` and as `[pld] req=N ...` on stderr). Per cycle it records drafter (DFlash / MTP / batched), rows of the real cycle, tokens emitted, n, L, m, a, class, distance. When the variable is unset no `PldShadow` object is created: no extra work. When on, the host cost is a few hash lookups per token plus one `spec_stats()` map per solo cycle (microseconds, after the cycle's sync; no new sync, no device access).
* Per-request binary dump (`DGXI_PLD_DUMP=dir`, tokens + cycle records; kept out of git on the box under `~/pld-dumps/`), `tools/q4m_dflash/pld_analyze.py` (offline: classes, rules, speed model), `pld_edit_tasks.py` (edit-heavy agent set), `pld_exact.py`, `pld_http_host.sh` (window script).
* Output classes from the chat template markers (ids 248068/248069 think, 248058/248059 tool call) plus the tool name inside `<function=NAME>`: thinking, prose, prose code block, Edit/Write arguments (including the tool-call tags), Bash arguments, other tool calls.

## 2. Exactness and validation

* **Shadow on == off, greedy**: 6 requests over HTTP (edit task with Edit calls, Write task, session_conc.cpp edit, Write with thinking, 2 chat prompts with thinking off / on; 149 .. 600 tokens), generated token ids identical (`ALL IDENTICAL`). Windows `pldoff` and `pld1`. The shadow never reads or writes engine/device state, so sampled outputs are likewise unchanged for a given seed; only greedy was compared.
* **Implementation check**: the engine's per-cycle (n, L, m, a) was compared to an independent vectorised recomputation from the dumped token streams (hash arrays + stable sort): 48,531 cycles of the edit set, 17,640 of the first edit set and 6,297 of bench_realistic, **0 mismatches** (and a CPU unit run of the header: 380 / 380).

## 3. Traffic and what was NOT measured

| set | requests | output tokens | notes |
|---|---|---|---|
| edit-heavy agent set (v2) | 172 greedy + 172 sampled requests in 80 trajectories (20 tasks x greedy/sampled x think on/off) | 175k | public code (Python stdlib `textwrap, heapq, fractions, statistics, configparser, difflib, argparse, sched, netrc, glob, copy, fnmatch, string`) and files of this repo (`convert.py, template_q4m.py, session_conc.cpp, dflash_q4m.cpp, spec.cpp, toolparse_q4m.py, launch_q4m.py`), 2K - 29K tokens. Multi-turn agent loop (Read result in the prompt, the harness executes Edit/Write and answers, up to 14 turns): 12 "rename identifier at every occurrence with one Edit per occurrence" tasks, 8 "write the complete file back" tasks. 303 Edit/Write calls applied, 4 failed (non-unique old_string). Sampled = T 1.0, top_p 0.95, top_k 20. |
| `bench_realistic --reps 8` | 64 requests (32 trajectories, thinking on, sampled) | 16k | 32/32 tool calls |
| edit set v1 (single turn, with a Bash tool) | 80 | 66k | supplementary: the model often answered with `sed` via Bash; replaced by v2 above (Bash tool removed, agent loop). Tables in the appendix. |
| **tool-eval-bench 3.2.0 hardmode (think off / on)** | **not measured** | | the Mac-side driver died, the window sat idle for 44 min and was stopped by the watchdog (`pldteb`, 00:38). Not re-run (coordinator decision, shared GPU). Hardmode traffic is short tool calls; bench_realistic below is the closest measured proxy (small gain, no loss). |

No private transcripts were used.

## 4. Results

Terms. A "cycle start" is the start of a real DFlash cycle (position where the next cycle's drafts are produced); the lookup at that position is what PLD would have proposed. Rules: **any** = any n >= 3 hit; **L8 / L12 / L16** = total match length L >= 8 / 12 / 16 (the study's recommendation is L12). False positive = a PLD proposal whose first draft is not what was emitted (a = 0). "would-accept" = a.

**Sampled acceptance is measured, not assumed.** For a sampled request the emitted token X_i ~ p_i, so P(X_i == d_i) = p_i(d_i) = the acceptance probability of the one-hot rule, and the prefix match with the emitted sample is an unbiased draw of the one-hot acceptance count (same law, the realisations are coupled differently). So sampled "would-accept" below is the real sampled acceptance distribution, no beta needed. (p(d) per draft was not logged; not needed for this argument.)

### 4.1 Edit-heavy set, pooled over thinking on/off (class = the output class at the cycle start)

Greedy (171 requests, 91k tokens):

| class | tokens | DFlash tok/cycle (rows) | hit any | L8 | L12 | L16 | false pos. any / L8 / L12 / L16 | mean a, L12 | all m accepted, L12 |
|---|---|---|---|---|---|---|---|---|---|
| Edit/Write args | 60,241 | 3.80 (5.02) | 87.5% | 57.1% | 44.2% | 37.4% | 11% / 5% / 3% / 2% | 6.06 | 78% |
| thinking | 14,167 | 3.28 (4.15) | 33.5% | 8.2% | 3.9% | 2.3% | 38% / 21% / 17% / 11% | 4.07 | 39% |
| prose | 15,561 | 3.71 (4.73) | 40.4% | 14.0% | 5.8% | 3.5% | 32% / 22% / 19% / 20% | 3.79 | 35% |
| other tool calls | 943 | 2.29 (4.29) | 87.3% | 57.9% | 30.9% | 17.8% | 9% / 6% / 3% / 5% | 5.63 | 65% |
| all | 90,912 | 3.67 (4.81) | 70.1% | 41.3% | 30.4% | 25.2% | 15% / 6% / 4% / 2% | 5.93 | 76% |

Sampled (172 requests, 83k tokens): edit class hit rates 84.8 / 49.6 / 34.4 / 26.7% (any / L8 / L12 / L16), false positives 13 / 6 / 5 / 3%, mean a at L12 5.61, all accepted 69%; thinking L12 hit 1.7%, false positives 25%; prose L12 hit 4.7%, false positives 20%; all L12 hit 22.5%, false positives 6%.

The would-accept distribution is bimodal as in the study: at L12 in the edit class 78% (greedy) / 69% (sampled) of hits accept every proposed draft, 3% / 5% accept none (histogram `a_hist` in `analysis.json`; appendix has the means).

**DFlash in the same cycles (replaces indep / corr).** At cycle starts where the edit class has an L >= 12 hit, DFlash emitted 3.53 tokens per cycle (4.9 verify rows) greedy and 3.31 (5.1 rows) sampled; at cycle starts with no hit 4.02 / 3.86. So DFlash is *not* better inside copy spans on Qwen4's own edits (the study's pessimistic scenario assumed 5.1 tokens per cycle there), while PLD at L12 would emit a + 1 = 7.1 tokens (greedy) per cycle there.

### 4.2 Estimated speed gain (token-weighted) against DFlash-only

Model: the study's cost model (21.77 ms T=4 verify, 1.6 ms per extra row, 0.95 ms host / drafter context / commit, 4.24 ms DFlash query pass, +0.8 ms sampled; `skip` = a PLD cycle that accepts all its drafts skips the next query and pays query + 0.35 ms if the next cycle is DFlash). The DFlash side of the walk is **resampled from the measured cycles of the same request within +-48 tokens of the position** (tokens and verify rows paired), PLD replaces the cycle where the rule fires and emits a + 1 tokens (a measured by lookup at every position of the real output). 6 seeds. Time and tokens are attributed to the class at the start of each cycle. The DFlash-only walk under the same model gives 130 tok/s greedy and 120 tok/s sampled on this set (model numbers, not measured speed).

| edit-heavy set, pooled | all | Edit/Write | thinking | prose | other tool | PLD cycles / token share |
|---|---|---|---|---|---|---|
| greedy `skip_L12` | **+13.0%** | +20.6% | +0.7% | +0.3% | +26% | 18% / 28% |
| greedy `keep_L12` | +11.3% | +17.7% | +0.6% | +0.1% | +25% | |
| greedy `skip_L8` | +14.5% | +23.2% | +0.3% | -1.0% | +65% | 28% / 37% |
| greedy `skip_L16` | +12.0% | +18.9% | +0.8% | +0.7% | +14% | 14% / 24% |
| greedy any hit, keep | +1.9% | +12.2% | -13.7% | -16.2% | +88% | 58% / 63% |
| sampled `skip_L12` | **+8.3%** | +13.8% | -0.1% | +0.1% | +33% | 13% / 20% |
| sampled `keep_L12` | +7.4% | +12.2% | -0.1% | 0.0% | +31% | |
| sampled `skip_L8` | +9.8% | +16.5% | -0.7% | -0.5% | +70% | 22% / 30% |
| sampled `skip_L16` | +7.2% | +12.0% | 0.0% | +0.2% | +17% | 9% / 15% |
| sampled any hit, keep | -0.7% | +8.3% | -13.3% | -14.3% | +106% | 54% / 58% |

By thinking mode (`skip_L12`, all classes): greedy think off +16.3%, on +10.6%; sampled think off +11.4%, on +4.9% (edit class +8.5%). The study's range for edit-heavy mixes was greedy +6..+16.5 %, sampled 0..+11 %: the measured values sit in the upper half, because DFlash does not copy better than elsewhere.

`bench_realistic` (thinking on, sampled, short tool-call arguments): 5,000 of 6,297 cycles are thinking, DFlash 2.53 tokens/cycle; L12 hit rate 1.8% (false positives 12%); `skip_L12` **+0.7%** overall (other tool calls +3.4%, thinking 0.0%, prose +0.4%), `skip_L8` +1.3%, any-hit rule -1.5%. No class below -1% for L >= 12.

### 4.3 Gate for step 1

Gate: estimated token-weighted gain >= +5% on the edit-heavy set and no class below -1%.

* Edit-heavy set, rule L >= 12 (+ query skip): **greedy +13.0% (>= +5%), sampled +8.3% (>= +5%)**: met. The weakest subgroup (sampled, thinking on) is +4.9% pooled (edit class +8.5%), just under +5% on its own; the pooled sampled number is the gate number.
* No class below -1% under L >= 12 (greedy and sampled, each class pooled and per thinking mode: smallest are thinking -0.3% and -0.1%, sampled). Under L >= 8 prose is -1.4% (greedy, thinking on), under any-hit prose -16% and thinking -14%: the L12 gate is needed.
* **Decision: PASS. Proceed to step 1 (greedy PLD with the L >= 12 gate and the query skip), sampled PLD behind the study's distribution gates.** Expect about +13% on edit-heavy greedy traffic and +8% sampled, about +1% on thinking-dominated tool-call traffic (bench_realistic), 0 on prose and thinking.

### 4.4 Caveats

* The speed numbers are a cost-model walk, not a measured server speed: the T = 8 rows at kq 5 PLD graphs do not exist yet (T = 7, 8 verify cost was taken as the linear 1.6 ms per row of the study, A2 gave 1.3 - 1.4, profile2 1.9; the study found at most 1.5 points of change). Shadow ON itself was not benchmarked for speed.
* The DFlash side is a local resampling of measured cycles (+-48 tokens), not a re-run: inside a PLD span the real DFlash would have been in a different state. The measured DFlash acceptance in the L12-hit spans (3.5 tokens per cycle) is lower than at non-hit positions, so the resampling does not favour PLD there.
* The edit set is synthetic (rename tasks: very copy-heavy by construction; 74 of 80 trajectories ended with the identifier fully renamed). Real coding sessions copy less than rename tasks; bench_realistic is the other end. The study's mix weighting (42% Edit/Write tokens) applies on top of the per-class numbers here.
* `a` is truncated by the end of the request (max_tokens or stop); thinking tokens are included in the thinking class. p(d) of copied drafts under sampling was not logged (see 4. why it is not needed for acceptance; it would be needed for the next-draft gate if it used q_1).
* Tool-eval-bench was not measured (3).
* Requests ran one at a time (no batched cycles: every cycle is a solo DFlash cycle). First `edit v1` run is in the appendix only.

## 5. Reproduction

Box dir `~/src/dgx-infer-q4m-pld` (copy of the A3 tree, build `build/main`, built with `BUILD=build/main tools/q4m_ref/build.sh test`). Windows through `tools/q4m_cuda/run_gpu_conc.sh`: `PLD=0 ... tools/q4m_dflash/pld_http_host.sh pldoff exact`, `PLD=1 ... pld_http_host.sh pld1 exact realistic edit` (edit v1), `PLD=1 BUDGET_S=2100 ... pld_http_host.sh pldedit edit` (v2). Dumps in `~/pld-dumps/` (not in git), analysis `docker run ... dgxi:q4m tools/q4m_dflash/pld_analyze.py --model /model --out analysis.json real=... edit=... v1=...`. Box state: no container of mine is running, `dgxi` :8000 untouched (down); `~/pld-dumps/` (34 MB) and the tree stay for review.

## Appendix: full tables (generated from `analysis.json`)

### edit greedy_nothink: 108 requests, 42121 output tokens, real DFlash model tok/s 132.8
| class | cycles | tokens | DF tok/cyc | DF rows/cyc | hit any | hit L8 | hit L12 | hit L16 | a=0 (FP) any/L8/L12/L16 | mean a L12 | P(a=m) L12 | DF tok/cyc at L12 hit (rows) | DF tok/cyc no hit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| prose | 2647 | 10117 | 3.82 | 4.79 | 43.6% | 15.4% | 7.5% | 4.8% | 30%/16%/16%/16% | 3.98 | 39% | 4.12 (5.1), n=199 | 3.80 |
| edit | 8202 | 31292 | 3.82 | 5.01 | 87.7% | 58.0% | 45.4% | 39.1% | 11%/4%/3%/2% | 6.10 | 79% | 3.55 (4.9), n=3721 | 4.04 |
| toolother | 270 | 604 | 2.24 | 4.20 | 84.1% | 53.3% | 29.3% | 17.0% | 9%/7%/4%/7% | 5.77 | 66% | 2.23 (4.3), n=79 | 2.24 |
| all | 11119 | 42013 | 3.78 | 4.94 | 77.1% | 47.8% | 36.0% | 30.4% | 13%/5%/3%/2% | 5.99 | 77% | 3.55 (4.9), n=3999 | 3.91 |

gain vs DFlash-only (token-weighted; per class)
| policy | all | prose | edit | toolother | PLD cycles | PLD token share |
|---|---|---|---|---|---|---|
| keep_L8 | +15.3% | -0.3% | +20.5% | +53.8% | 32.8% | 42.7% |
| skip_L8 | +18.2% | +0.1% | +24.5% | +58.5% | 32.8% | 42.7% |
| keep_L12 | +14.1% | +0.7% | +18.9% | +22.8% | 22.2% | 32.7% |
| skip_L12 | +16.3% | +1.0% | +22.1% | +23.8% | 22.2% | 32.7% |
| keep_L16 | +13.2% | +0.7% | +17.8% | +13.4% | 17.6% | 28.0% |
| skip_L16 | +15.2% | +0.9% | +20.7% | +13.7% | 17.6% | 28.0% |
| keep_any | +5.3% | -15.9% | +13.0% | +75.8% | 64.1% | 68.4% |
base tok/s 132.8

### edit greedy_think: 63 requests, 48962 output tokens, real DFlash model tok/s 127.7
| class | cycles | tokens | DF tok/cyc | DF rows/cyc | hit any | hit L8 | hit L12 | hit L16 | a=0 (FP) any/L8/L12/L16 | mean a L12 | P(a=m) L12 | DF tok/cyc at L12 hit (rows) | DF tok/cyc no hit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| think | 4320 | 14167 | 3.28 | 4.15 | 33.5% | 8.2% | 3.9% | 2.3% | 38%/21%/17%/11% | 4.07 | 39% | 4.12 (4.9), n=169 | 3.25 |
| prose | 1544 | 5444 | 3.53 | 4.62 | 34.8% | 11.6% | 2.8% | 1.3% | 38%/35%/32%/45% | 2.93 | 18% | 3.34 (5.1), n=44 | 3.53 |
| edit | 7631 | 28949 | 3.79 | 5.04 | 87.3% | 56.1% | 42.9% | 35.6% | 12%/5%/3%/2% | 6.00 | 77% | 3.50 (5.0), n=3274 | 4.01 |
| toolother | 141 | 339 | 2.40 | 4.45 | 93.6% | 66.7% | 34.0% | 19.1% | 8%/5%/2%/4% | 5.40 | 62% | 2.71 (4.6), n=48 | 2.25 |
| all | 13636 | 48899 | 3.59 | 4.70 | 64.4% | 36.0% | 25.9% | 21.0% | 18%/7%/4%/3% | 5.87 | 75% | 3.52 (4.9), n=3535 | 3.61 |

gain vs DFlash-only (token-weighted; per class)
| policy | all | think | prose | edit | toolother | PLD cycles | PLD token share |
|---|---|---|---|---|---|---|---|
| keep_L8 | +9.9% | +0.1% | -1.4% | +18.1% | +67.7% | 23.6% | 32.9% |
| skip_L8 | +11.7% | +0.3% | -1.2% | +21.6% | +74.6% | 23.6% | 32.9% |
| keep_L12 | +9.2% | +0.6% | +0.0% | +16.4% | +30.5% | 15.3% | 24.1% |
| skip_L12 | +10.6% | +0.7% | +0.1% | +19.1% | +32.2% | 15.3% | 24.1% |
| keep_L16 | +8.5% | +0.7% | +0.4% | +15.1% | +14.3% | 11.7% | 19.9% |
| skip_L16 | +9.8% | +0.8% | +0.5% | +17.5% | +14.8% | 11.7% | 19.9% |
| keep_any | -0.6% | -13.7% | -15.3% | +11.1% | +105.7% | 53.7% | 58.4% |
base tok/s 127.7

### edit greedy_all: 171 requests, 91083 output tokens, real DFlash model tok/s 130.0
| class | cycles | tokens | DF tok/cyc | DF rows/cyc | hit any | hit L8 | hit L12 | hit L16 | a=0 (FP) any/L8/L12/L16 | mean a L12 | P(a=m) L12 | DF tok/cyc at L12 hit (rows) | DF tok/cyc no hit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| think | 4320 | 14167 | 3.28 | 4.15 | 33.5% | 8.2% | 3.9% | 2.3% | 38%/21%/17%/11% | 4.07 | 39% | 4.12 (4.9), n=169 | 3.25 |
| prose | 4191 | 15561 | 3.71 | 4.73 | 40.4% | 14.0% | 5.8% | 3.5% | 32%/22%/19%/20% | 3.79 | 35% | 3.98 (5.1), n=243 | 3.70 |
| edit | 15833 | 60241 | 3.80 | 5.02 | 87.5% | 57.1% | 44.2% | 37.4% | 11%/5%/3%/2% | 6.06 | 78% | 3.53 (4.9), n=6995 | 4.02 |
| toolother | 411 | 943 | 2.29 | 4.29 | 87.3% | 57.9% | 30.9% | 17.8% | 9%/6%/3%/5% | 5.63 | 65% | 2.41 (4.4), n=127 | 2.24 |
| all | 24755 | 90912 | 3.67 | 4.81 | 70.1% | 41.3% | 30.4% | 25.2% | 15%/6%/4%/2% | 5.93 | 76% | 3.54 (4.9), n=7534 | 3.73 |

gain vs DFlash-only (token-weighted; per class)
| policy | all | think | prose | edit | toolother | PLD cycles | PLD token share |
|---|---|---|---|---|---|---|---|
| keep_L8 | +12.2% | +0.1% | -1.4% | +19.5% | +59.4% | 27.6% | 37.4% |
| skip_L8 | +14.5% | +0.3% | -1.0% | +23.2% | +64.9% | 27.6% | 37.4% |
| keep_L12 | +11.3% | +0.6% | +0.1% | +17.7% | +25.1% | 18.3% | 28.1% |
| skip_L12 | +13.0% | +0.7% | +0.3% | +20.6% | +26.2% | 18.3% | 28.1% |
| keep_L16 | +10.5% | +0.7% | +0.6% | +16.3% | +13.8% | 14.3% | 23.7% |
| skip_L16 | +12.0% | +0.8% | +0.7% | +18.9% | +14.2% | 14.3% | 23.7% |
| keep_any | +1.9% | -13.7% | -16.2% | +12.2% | +88.0% | 58.2% | 63.1% |
base tok/s 130.0

### edit sampled_nothink: 126 requests, 47506 output tokens, real DFlash model tok/s 121.7
| class | cycles | tokens | DF tok/cyc | DF rows/cyc | hit any | hit L8 | hit L12 | hit L16 | a=0 (FP) any/L8/L12/L16 | mean a L12 | P(a=m) L12 | DF tok/cyc at L12 hit (rows) | DF tok/cyc no hit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| prose | 4605 | 15601 | 3.39 | 4.58 | 39.7% | 12.0% | 5.3% | 2.9% | 35%/21%/19%/20% | 3.68 | 35% | 3.91 (5.1), n=242 | 3.36 |
| edit | 8376 | 31080 | 3.71 | 5.13 | 85.4% | 52.7% | 38.4% | 31.7% | 13%/6%/4%/3% | 5.78 | 73% | 3.46 (5.1), n=3215 | 3.87 |
| toolother | 328 | 673 | 2.05 | 4.40 | 86.6% | 56.7% | 31.1% | 16.8% | 8%/4%/4%/7% | 5.44 | 57% | 2.09 (4.7), n=102 | 2.04 |
| all | 13314 | 47380 | 3.56 | 4.92 | 69.6% | 38.7% | 26.7% | 21.3% | 17%/7%/5%/4% | 5.62 | 70% | 3.45 (5.1), n=3561 | 3.60 |

gain vs DFlash-only (token-weighted; per class)
| policy | all | prose | edit | toolother | PLD cycles | PLD token share |
|---|---|---|---|---|---|---|
| keep_L8 | +11.0% | -0.9% | +17.3% | +61.4% | 25.3% | 34.3% |
| skip_L8 | +12.7% | -0.6% | +20.1% | +66.5% | 25.3% | 34.3% |
| keep_L12 | +10.2% | +0.1% | +15.9% | +27.1% | 15.7% | 24.5% |
| skip_L12 | +11.4% | +0.2% | +18.0% | +28.1% | 15.7% | 24.5% |
| keep_L16 | +8.9% | +0.2% | +14.1% | +12.4% | 11.7% | 19.9% |
| skip_L16 | +10.0% | +0.3% | +15.9% | +12.8% | 11.7% | 19.9% |
| keep_any | +1.0% | -14.6% | +9.8% | +103.5% | 58.0% | 62.4% |
base tok/s 121.5

### edit sampled_think: 46 requests, 35989 output tokens, real DFlash model tok/s 118.3
| class | cycles | tokens | DF tok/cyc | DF rows/cyc | hit any | hit L8 | hit L12 | hit L16 | a=0 (FP) any/L8/L12/L16 | mean a L12 | P(a=m) L12 | DF tok/cyc at L12 hit (rows) | DF tok/cyc no hit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| think | 3196 | 9705 | 3.04 | 4.09 | 24.6% | 4.3% | 1.7% | 0.6% | 43%/22%/25%/16% | 2.89 | 19% | 3.70 (4.8), n=53 | 3.03 |
| prose | 1483 | 5504 | 3.71 | 4.92 | 32.4% | 10.2% | 2.9% | 1.0% | 37%/27%/21%/20% | 3.51 | 28% | 4.26 (5.3), n=43 | 3.70 |
| edit | 5679 | 20528 | 3.61 | 5.18 | 83.8% | 44.9% | 28.5% | 19.4% | 14%/7%/5%/3% | 5.27 | 61% | 3.01 (5.1), n=1621 | 3.86 |
| toolother | 104 | 206 | 1.98 | 4.23 | 89.4% | 69.2% | 58.7% | 48.1% | 8%/6%/5%/4% | 5.70 | 70% | 1.70 (4.0), n=61 | 2.37 |
| all | 10462 | 35943 | 3.44 | 4.80 | 58.5% | 27.8% | 17.0% | 11.3% | 19%/8%/6%/4% | 5.17 | 59% | 3.01 (5.1), n=1778 | 3.52 |

gain vs DFlash-only (token-weighted; per class)
| policy | all | think | prose | edit | toolother | PLD cycles | PLD token share |
|---|---|---|---|---|---|---|---|
| keep_L8 | +5.7% | -0.5% | +0.2% | +10.1% | +77.2% | 17.4% | 23.0% |
| skip_L8 | +6.5% | -0.5% | +0.4% | +11.6% | +81.9% | 17.4% | 23.0% |
| keep_L12 | +4.4% | -0.3% | +0.6% | +7.6% | +50.1% | 9.3% | 13.4% |
| skip_L12 | +4.9% | -0.3% | +0.7% | +8.5% | +51.8% | 9.3% | 13.4% |
| keep_L16 | +3.6% | +0.2% | +0.1% | +6.0% | +37.2% | 5.5% | 8.7% |
| skip_L16 | +3.9% | +0.2% | +0.2% | +6.6% | +38.3% | 5.5% | 8.7% |
| keep_any | -3.1% | -13.4% | -14.7% | +6.5% | +104.7% | 48.5% | 51.2% |
base tok/s 118.2

### edit sampled_all: 172 requests, 83495 output tokens, real DFlash model tok/s 120.2
| class | cycles | tokens | DF tok/cyc | DF rows/cyc | hit any | hit L8 | hit L12 | hit L16 | a=0 (FP) any/L8/L12/L16 | mean a L12 | P(a=m) L12 | DF tok/cyc at L12 hit (rows) | DF tok/cyc no hit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| think | 3196 | 9705 | 3.04 | 4.09 | 24.6% | 4.3% | 1.7% | 0.6% | 43%/22%/25%/16% | 2.89 | 19% | 3.70 (4.8), n=53 | 3.03 |
| prose | 6088 | 21105 | 3.47 | 4.66 | 37.9% | 11.6% | 4.7% | 2.4% | 36%/22%/20%/20% | 3.66 | 34% | 3.96 (5.1), n=285 | 3.44 |
| edit | 14055 | 51608 | 3.67 | 5.15 | 84.8% | 49.6% | 34.4% | 26.7% | 13%/6%/5%/3% | 5.61 | 69% | 3.31 (5.1), n=4836 | 3.86 |
| toolother | 432 | 879 | 2.03 | 4.36 | 87.3% | 59.7% | 37.7% | 24.3% | 8%/5%/4%/6% | 5.54 | 62% | 1.94 (4.4), n=163 | 2.09 |
| all | 23776 | 83323 | 3.50 | 4.87 | 64.7% | 33.9% | 22.5% | 16.9% | 18%/8%/6%/4% | 5.47 | 66% | 3.30 (5.1), n=5339 | 3.56 |

gain vs DFlash-only (token-weighted; per class)
| policy | all | think | prose | edit | toolother | PLD cycles | PLD token share |
|---|---|---|---|---|---|---|---|
| keep_L8 | +8.5% | -0.8% | -0.7% | +14.3% | +64.6% | 21.7% | 29.5% |
| skip_L8 | +9.8% | -0.7% | -0.5% | +16.5% | +69.5% | 21.7% | 29.5% |
| keep_L12 | +7.4% | -0.1% | +0.0% | +12.2% | +31.4% | 12.8% | 19.7% |
| skip_L12 | +8.3% | -0.1% | +0.1% | +13.8% | +32.5% | 12.8% | 19.7% |
| keep_L16 | +6.4% | +0.0% | +0.1% | +10.7% | +16.8% | 8.9% | 15.1% |
| skip_L16 | +7.2% | +0.0% | +0.2% | +12.0% | +17.3% | 8.9% | 15.1% |
| keep_any | -0.7% | -13.3% | -14.3% | +8.3% | +105.6% | 53.7% | 57.5% |
base tok/s 120.3

### real sampled_think: 64 requests, 16022 output tokens, real DFlash model tok/s 91.6
| class | cycles | tokens | DF tok/cyc | DF rows/cyc | hit any | hit L8 | hit L12 | hit L16 | a=0 (FP) any/L8/L12/L16 | mean a L12 | P(a=m) L12 | DF tok/cyc at L12 hit (rows) | DF tok/cyc no hit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| think | 5000 | 12777 | 2.56 | 3.62 | 8.3% | 0.8% | 0.2% | 0.1% | 49%/42%/55%/0% | 1.27 | 0% | 4.00 (5.4), n=11 | 2.55 |
| prose | 132 | 197 | 1.49 | 4.67 | 59.1% | 56.1% | 0.0% | 0.0% | 76%/78%/-/- | - | - | - | 1.49 |
| toolother | 1165 | 2984 | 2.56 | 5.22 | 48.1% | 14.8% | 8.8% | 4.2% | 25%/5%/8%/0% | 4.93 | 47% | 2.35 (5.4), n=102 | 2.58 |
| all | 6297 | 15958 | 2.53 | 3.94 | 16.7% | 4.6% | 1.8% | 0.8% | 38%/29%/12%/0% | 4.58 | 42% | 2.51 (5.4), n=113 | 2.53 |

gain vs DFlash-only (token-weighted; per class)
| policy | all | think | prose | toolother | PLD cycles | PLD token share |
|---|---|---|---|---|---|---|
| keep_L8 | +1.2% | -0.1% | +2.5% | +6.2% | 2.7% | 3.7% |
| skip_L8 | +1.3% | -0.0% | +2.7% | +6.4% | 2.7% | 3.7% |
| keep_L12 | +0.6% | +0.0% | +0.4% | +3.3% | 0.7% | 1.3% |
| skip_L12 | +0.7% | +0.0% | +0.4% | +3.4% | 0.7% | 1.3% |
| keep_L16 | +0.4% | +0.0% | +0.1% | +1.8% | 0.4% | 0.7% |
| skip_L16 | +0.4% | +0.0% | +0.1% | +1.9% | 0.4% | 0.7% |
| keep_any | -1.5% | -6.2% | +16.4% | +20.4% | 15.7% | 17.0% |
base tok/s 90.8

### v1 greedy_nothink: 20 requests, 14680 output tokens, real DFlash model tok/s 142.7
| class | cycles | tokens | DF tok/cyc | DF rows/cyc | hit any | hit L8 | hit L12 | hit L16 | a=0 (FP) any/L8/L12/L16 | mean a L12 | P(a=m) L12 | DF tok/cyc at L12 hit (rows) | DF tok/cyc no hit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| prose | 433 | 1528 | 3.53 | 4.81 | 33.9% | 9.2% | 2.5% | 0.9% | 30%/8%/9%/25% | 3.55 | 18% | 3.64 (5.7), n=11 | 3.53 |
| edit | 3061 | 12968 | 4.24 | 5.27 | 78.1% | 33.9% | 18.1% | 10.0% | 17%/9%/7%/5% | 4.51 | 44% | 3.64 (5.1), n=553 | 4.37 |
| toolother | 64 | 164 | 2.56 | 4.00 | 43.8% | 15.6% | 4.7% | 3.1% | 14%/10%/0%/0% | 4.33 | 0% | 4.33 (5.7), n=3 | 2.48 |
| all | 3558 | 14660 | 4.12 | 5.19 | 72.1% | 30.6% | 15.9% | 8.8% | 18%/9%/7%/5% | 4.49 | 43% | 3.65 (5.1), n=567 | 4.21 |

gain vs DFlash-only (token-weighted; per class)
| policy | all | prose | edit | toolother | PLD cycles | PLD token share |
|---|---|---|---|---|---|---|
| keep_L8 | +0.7% | -1.6% | +0.8% | +19.2% | 21.5% | 23.4% |
| skip_L8 | +1.5% | -1.5% | +1.6% | +20.4% | 21.5% | 23.4% |
| keep_L12 | +1.0% | -0.4% | +1.1% | +7.0% | 10.5% | 11.8% |
| skip_L12 | +1.4% | -0.4% | +1.6% | +7.3% | 10.5% | 11.8% |
| keep_L16 | +0.4% | -0.9% | +0.6% | +2.9% | 5.5% | 6.5% |
| skip_L16 | +0.7% | -0.9% | +0.9% | +3.1% | 5.5% | 6.5% |
| keep_any | -12.7% | -14.1% | -13.0% | +17.5% | 59.8% | 57.6% |
base tok/s 143.2

### v1 greedy_think: 20 requests, 20932 output tokens, real DFlash model tok/s 130.7
| class | cycles | tokens | DF tok/cyc | DF rows/cyc | hit any | hit L8 | hit L12 | hit L16 | a=0 (FP) any/L8/L12/L16 | mean a L12 | P(a=m) L12 | DF tok/cyc at L12 hit (rows) | DF tok/cyc no hit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| think | 1353 | 4745 | 3.51 | 4.41 | 30.2% | 8.1% | 3.3% | 1.7% | 38%/18%/14%/4% | 4.27 | 39% | 4.98 (5.6), n=44 | 3.46 |
| prose | 131 | 310 | 2.37 | 4.31 | 43.5% | 30.5% | 6.1% | 1.5% | 37%/35%/25%/0% | 3.75 | 50% | 1.62 (4.6), n=8 | 2.41 |
| edit | 4040 | 15611 | 3.86 | 5.17 | 82.0% | 42.2% | 25.9% | 16.9% | 16%/8%/7%/4% | 5.15 | 59% | 3.04 (5.0), n=1046 | 4.15 |
| toolother | 93 | 246 | 2.65 | 4.00 | 32.3% | 10.8% | 2.2% | 0.0% | 3%/10%/0%/- | 3.50 | 0% | 3.50 (5.5), n=2 | 2.63 |
| all | 5617 | 20912 | 3.72 | 4.95 | 67.8% | 33.2% | 19.6% | 12.6% | 18%/9%/7%/4% | 5.10 | 58% | 3.11 (5.0), n=1100 | 3.87 |

gain vs DFlash-only (token-weighted; per class)
| policy | all | think | prose | edit | toolother | PLD cycles | PLD token share |
|---|---|---|---|---|---|---|---|
| keep_L8 | +5.6% | +0.9% | +8.6% | +7.0% | +9.1% | 21.4% | 25.8% |
| skip_L8 | +6.6% | +1.2% | +9.2% | +8.3% | +9.7% | 21.4% | 25.8% |
| keep_L12 | +4.4% | +0.7% | +2.8% | +5.8% | +1.8% | 11.0% | 14.6% |
| skip_L12 | +5.0% | +0.8% | +2.9% | +6.6% | +1.8% | 11.0% | 14.6% |
| keep_L16 | +3.8% | +0.6% | +3.2% | +5.0% | -0.1% | 6.4% | 9.2% |
| skip_L16 | +4.2% | +0.7% | +3.2% | +5.5% | -0.1% | 6.4% | 9.2% |
| keep_any | -5.2% | -14.5% | -5.3% | -2.1% | +11.7% | 56.3% | 56.9% |
base tok/s 130.4

### v1 greedy_all: 40 requests, 35612 output tokens, real DFlash model tok/s 135.4
| class | cycles | tokens | DF tok/cyc | DF rows/cyc | hit any | hit L8 | hit L12 | hit L16 | a=0 (FP) any/L8/L12/L16 | mean a L12 | P(a=m) L12 | DF tok/cyc at L12 hit (rows) | DF tok/cyc no hit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| think | 1353 | 4745 | 3.51 | 4.41 | 30.2% | 8.1% | 3.3% | 1.7% | 38%/18%/14%/4% | 4.27 | 39% | 4.98 (5.6), n=44 | 3.46 |
| prose | 564 | 1838 | 3.26 | 4.69 | 36.2% | 14.2% | 3.4% | 1.1% | 32%/21%/16%/17% | 3.63 | 32% | 2.79 (5.3), n=19 | 3.28 |
| edit | 7101 | 28579 | 4.02 | 5.22 | 80.3% | 38.6% | 22.5% | 14.0% | 16%/8%/7%/4% | 4.93 | 53% | 3.25 (5.0), n=1599 | 4.25 |
| toolother | 157 | 410 | 2.61 | 4.00 | 36.9% | 12.7% | 3.2% | 1.3% | 9%/10%/0%/0% | 4.00 | 0% | 4.00 (5.6), n=5 | 2.57 |
| all | 9175 | 35572 | 3.88 | 5.04 | 69.5% | 32.2% | 18.2% | 11.1% | 18%/9%/7%/4% | 4.90 | 53% | 3.29 (5.1), n=1667 | 4.01 |

gain vs DFlash-only (token-weighted; per class)
| policy | all | think | prose | edit | toolother | PLD cycles | PLD token share |
|---|---|---|---|---|---|---|---|
| keep_L8 | +3.4% | -1.0% | +0.9% | +4.3% | +10.3% | 21.3% | 24.7% |
| skip_L8 | +4.3% | -0.8% | +1.1% | +5.4% | +11.0% | 21.3% | 24.7% |
| keep_L12 | +2.9% | -0.5% | +0.6% | +3.7% | +2.9% | 10.8% | 13.3% |
| skip_L12 | +3.4% | -0.3% | +0.6% | +4.3% | +3.0% | 10.8% | 13.3% |
| keep_L16 | +2.3% | +0.2% | -0.9% | +3.0% | +1.2% | 6.0% | 8.1% |
| skip_L16 | +2.6% | +0.2% | -0.9% | +3.4% | +1.2% | 6.0% | 8.1% |
| keep_any | -8.3% | -14.7% | -13.0% | -7.0% | +14.1% | 57.6% | 57.2% |
base tok/s 135.4

### v1 sampled_nothink: 20 requests, 10828 output tokens, real DFlash model tok/s 130.0
| class | cycles | tokens | DF tok/cyc | DF rows/cyc | hit any | hit L8 | hit L12 | hit L16 | a=0 (FP) any/L8/L12/L16 | mean a L12 | P(a=m) L12 | DF tok/cyc at L12 hit (rows) | DF tok/cyc no hit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| prose | 339 | 1181 | 3.48 | 4.94 | 30.4% | 6.5% | 1.8% | 0.9% | 47%/9%/17%/33% | 3.00 | 33% | 2.17 (4.8), n=6 | 3.51 |
| edit | 2349 | 9342 | 3.98 | 5.27 | 80.2% | 37.0% | 21.9% | 13.5% | 17%/8%/6%/4% | 4.89 | 51% | 3.27 (5.0), n=514 | 4.17 |
| toolother | 115 | 285 | 2.48 | 4.18 | 40.9% | 13.9% | 3.5% | 1.7% | 19%/6%/0%/0% | 4.50 | 50% | 3.75 (5.8), n=4 | 2.43 |
| all | 2803 | 10808 | 3.86 | 5.19 | 72.6% | 32.4% | 18.7% | 11.5% | 19%/8%/6%/4% | 4.86 | 51% | 3.27 (5.0), n=524 | 3.99 |

gain vs DFlash-only (token-weighted; per class)
| policy | all | prose | edit | toolother | PLD cycles | PLD token share |
|---|---|---|---|---|---|---|
| keep_L8 | +4.5% | +0.7% | +4.8% | +11.5% | 21.6% | 25.2% |
| skip_L8 | +5.4% | +0.8% | +5.9% | +11.9% | 21.6% | 25.2% |
| keep_L12 | +4.4% | -0.1% | +5.1% | +4.9% | 10.8% | 13.7% |
| skip_L12 | +4.9% | -0.1% | +5.7% | +5.1% | 10.8% | 13.7% |
| keep_L16 | +3.1% | -0.1% | +3.6% | +2.2% | 6.4% | 8.5% |
| skip_L16 | +3.4% | -0.1% | +4.1% | +2.3% | 6.4% | 8.5% |
| keep_any | -6.6% | -13.7% | -6.2% | +14.3% | 58.3% | 58.1% |
base tok/s 129.4

### v1 sampled_think: 20 requests, 19409 output tokens, real DFlash model tok/s 117.4
| class | cycles | tokens | DF tok/cyc | DF rows/cyc | hit any | hit L8 | hit L12 | hit L16 | a=0 (FP) any/L8/L12/L16 | mean a L12 | P(a=m) L12 | DF tok/cyc at L12 hit (rows) | DF tok/cyc no hit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| think | 1650 | 5209 | 3.16 | 4.27 | 27.0% | 5.2% | 2.4% | 1.1% | 45%/26%/38%/17% | 3.08 | 32% | 3.92 (5.1), n=40 | 3.14 |
| prose | 135 | 310 | 2.30 | 4.40 | 49.6% | 37.8% | 5.2% | 3.0% | 24%/25%/43%/25% | 3.43 | 43% | 2.14 (4.6), n=7 | 2.30 |
| edit | 3791 | 13658 | 3.60 | 5.18 | 83.5% | 45.0% | 28.5% | 19.4% | 15%/7%/6%/4% | 5.23 | 61% | 2.85 (5.1), n=1082 | 3.90 |
| toolother | 86 | 212 | 2.47 | 4.26 | 36.0% | 10.5% | 3.5% | 0.0% | 23%/0%/0%/- | 3.33 | 0% | 2.33 (5.0), n=3 | 2.47 |
| all | 5662 | 19389 | 3.42 | 4.88 | 65.5% | 32.7% | 20.0% | 13.4% | 19%/8%/8%/4% | 5.13 | 59% | 2.88 (5.1), n=1132 | 3.56 |

gain vs DFlash-only (token-weighted; per class)
| policy | all | think | prose | edit | toolother | PLD cycles | PLD token share |
|---|---|---|---|---|---|---|---|
| keep_L8 | +7.1% | +0.6% | +7.8% | +10.0% | +6.0% | 19.5% | 25.4% |
| skip_L8 | +8.0% | +0.7% | +8.5% | +11.4% | +6.3% | 19.5% | 25.4% |
| keep_L12 | +5.2% | +0.3% | +2.6% | +7.6% | +0.7% | 10.2% | 14.6% |
| skip_L12 | +5.8% | +0.4% | +2.8% | +8.4% | +0.7% | 10.2% | 14.6% |
| keep_L16 | +4.4% | +0.6% | -1.0% | +6.3% | -0.7% | 6.2% | 9.5% |
| skip_L16 | +4.8% | +0.7% | -0.9% | +6.9% | -0.7% | 6.2% | 9.5% |
| keep_any | -1.4% | -15.0% | +3.3% | +5.2% | +5.0% | 53.0% | 55.8% |
base tok/s 117.6

### v1 sampled_all: 40 requests, 30237 output tokens, real DFlash model tok/s 121.6
| class | cycles | tokens | DF tok/cyc | DF rows/cyc | hit any | hit L8 | hit L12 | hit L16 | a=0 (FP) any/L8/L12/L16 | mean a L12 | P(a=m) L12 | DF tok/cyc at L12 hit (rows) | DF tok/cyc no hit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| think | 1650 | 5209 | 3.16 | 4.27 | 27.0% | 5.2% | 2.4% | 1.1% | 45%/26%/38%/17% | 3.08 | 32% | 3.92 (5.1), n=40 | 3.14 |
| prose | 474 | 1491 | 3.15 | 4.79 | 35.9% | 15.4% | 2.7% | 1.5% | 38%/21%/31%/29% | 3.23 | 38% | 2.15 (4.7), n=13 | 3.17 |
| edit | 6140 | 23000 | 3.75 | 5.22 | 82.2% | 41.9% | 26.0% | 17.1% | 16%/7%/6%/4% | 5.12 | 58% | 2.98 (5.1), n=1596 | 4.01 |
| toolother | 201 | 497 | 2.47 | 4.21 | 38.8% | 12.4% | 3.5% | 1.0% | 21%/4%/0%/0% | 4.00 | 29% | 3.14 (5.4), n=7 | 2.45 |
| all | 8465 | 30197 | 3.57 | 4.98 | 67.8% | 32.6% | 19.6% | 12.8% | 19%/8%/7%/4% | 5.05 | 57% | 3.00 (5.1), n=1656 | 3.70 |

gain vs DFlash-only (token-weighted; per class)
| policy | all | think | prose | edit | toolother | PLD cycles | PLD token share |
|---|---|---|---|---|---|---|---|
| keep_L8 | +6.5% | +0.6% | +2.2% | +8.4% | +10.0% | 20.2% | 25.4% |
| skip_L8 | +7.4% | +0.7% | +2.4% | +9.7% | +10.4% | 20.2% | 25.4% |
| keep_L12 | +5.1% | +0.0% | +0.5% | +7.0% | +3.0% | 10.5% | 14.4% |
| skip_L12 | +5.6% | +0.1% | +0.6% | +7.7% | +3.2% | 10.5% | 14.4% |
| keep_L16 | +3.9% | +0.5% | +0.5% | +5.2% | +1.2% | 6.3% | 9.2% |
| skip_L16 | +4.3% | +0.5% | +0.5% | +5.8% | +1.3% | 6.3% | 9.2% |
| keep_any | -2.7% | -13.9% | -9.6% | +0.9% | +12.2% | 54.8% | 56.5% |
base tok/s 121.1
