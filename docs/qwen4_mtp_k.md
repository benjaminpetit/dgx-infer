# MTP draft length with Qwen's updated MTP weights (1207), and the sampled default drafter

Date 2026-12-08. Base: main 3fa58a3 (compose uses the grafted model dir `~/models/qwen4-35b-a3b-nvfp4-lil-mtp1207`, docs/qwen4_mtp1207.md). Build on the box: `~/src/dgx-infer-q4m-k/build/main` (this branch). Scripts: `tools/q4m_cuda/{q4m_mtpk_bench.py,q4m_mtpk_w.sh,q4m_mtpk_fit.py,q4m_mtpk_cmp.py,q4m_mtpk_srv_host.sh,q4m_agent_long.py,q4m_agent_cmp.py}`. All GPU windows under `run_gpu_conc.sh` (flock `/tmp/q4m-gpu.lock`, each < 45 min); dgxi on :8000 untouched, servers on :8001 only.

## Verdict

1. **K = 2 is the optimum for the new MTP** (fixed K = 3, the vLLM recipe value, is -0.1 % greedy / -3.0 % sampled against K = 2 over 14 prompts; K = 4 -1.7 % / -4.6 %; K = 1 -10.5 % / -8.6 %). Auto-K already runs K = 2 almost everywhere; **no auto-K variant beat it by more than the noise** (pooled over 13 prompts, greedy and sampled, paired against the old constants: -0.3 % to +0.1 %, one variant +1.4 % sampled / +0.1 % greedy, not adopted).
2. **The cost constants were not very stale** (measured step 3.7 ms per extra K against the old 3.97; base 17.7 - 18.8 against 18.8). They are recalibrated and a sampled term is added; **the priors are deliberately left at the Q5 values** (0.82 / 0.55 / 0.45 / 0.40): priors at the measured acceptance of the new MTP make the policy try K = 3 on prompts where it loses 3 - 7 %. Net effect of the constants: none on tok/s (the policy takes the same decisions), which is the expected result.
3. **Batched K: not implemented** (not a contained change, and at 4 sequences there is no room), section 4.
4. **Sampled default drafter: the choice splits by request type, not by prompt length.** Agent-style requests (tools in the request, thinking) are faster with MTP (+6 % at 23K - 77K tokens of real source context, +13 % on the recipe's agent turns); everything else the recipe measures (no tools: prose, code, image, log-haystack long context) is faster or much faster with DFlash, except at 100K where they tie. Rule in section 5.

## 1. Cycle cost per K (fit)

`q4m_mtpk_bench.py` with fixed K = 1..5, MTP drafter only, draft vocabulary 32768, 256 new tokens, 3 reps, `ms_per_cycle` from `spec_stats` (the engine's own cycle timer, host launch to sync), greedy and sampled (T 1.0, top_p 0.95, top_k 20). Prompts: strata128 (P 168), strata8k (P 8040), l32k (P 31931, stdlib code slice). `fit1_fit.json`.

| prompt | mode | cycle(K) = a + b K (ms) | ms at K = 1 / 2 / 3 / 4 / 5 |
|---|---|---|---|
| strata128 | greedy | 17.71 + 3.48 K | 20.96 / 24.79 / 28.44 / 31.51 / 34.99 |
| strata128 | sampled | 17.90 + 3.44 K | 21.20 / 24.80 / 28.53 / 31.51 / 35.05 |
| strata8k | greedy | 18.18 + 3.69 K | 21.78 / 25.57 / 29.52 / 32.83 / 36.61 |
| strata8k | sampled | 18.36 + 3.67 K | 21.89 / 25.63 / 29.75 / 33.07 / 36.52 |
| l32k | greedy | 18.84 + 3.94 K | 22.71 / 26.62 / 30.98 / 34.48 / 38.48 |
| l32k | sampled | 19.08 + 3.87 K | 22.89 / 26.70 / 31.07 / 34.35 / 38.40 |

Pooled: greedy a = 18.24, b = 3.70; sampled a = 18.45, b = 3.66. With lm = 4.35 * 32768 / 248320 = 0.574 ms: **base = 17.7 (greedy) / 17.9 (sampled), row + chain = 3.13 ms** (the A2 / profile2 extra verify row of 1.3 - 2.0 ms plus a chain step of about 0.8 and the per-row tail). The sampler costs **about 0.2 ms per cycle** (sampled minus greedy at equal K, 0.1 - 0.25 ms; the per-K slope is the same). Context dependence: a grows 0.035 ms per 1K of context and b 0.015 ms per 1K (128 -> 32K: +1.1 ms and +0.46 ms); not modelled, it scales both sides of the K comparison alike.

New constants (`csrc/engine_q4m/spec.cpp`, `kAutoKNew`, documented in the code): base 17.6, row 2.3, chain 0.83, sampled +0.2 (old: 18.2 / 2.6 / 0.8 / none). Greedy and sampled share one set plus the sampled term (the fitted greedy / sampled slopes differ by 0.04 ms, below what matters). `DGXI_AUTOK_CONSTS=old` selects the old constants for A/B runs.

### Acceptance priors against the measured acceptance

Conditional acceptance per draft position at K = 5 (acc_i / acc_{i-1}), the six (prompt, mode) cells of the fit: alpha1 .71 - .77 (mean .74), alpha2 .58 - .75 (.69), alpha3 .53 - .74 (.64), alpha4 .51 - .88 (.72, noisy), alpha5 .47 - .78 (.63). The priors in the code are .82 / .55 / .45 / .40 / .40: alpha1 is too high by .08 (it is learned within a few cycles, weight 6), alpha2 - alpha5 too low by .1 - .25. Raising them was tested (section 2, "measured-level priors" = .76 / .68 / .62 / .60 / .58, and a variant "ext" with prior_k = 0.88 * estimate_{k-1}): both make the policy try K = 3 and lose or gain depending on the text with no net gain over 13 prompts (table below). **Kept: priors unchanged.** Reason: at the measured alpha2 / alpha3 the model's own break-even between K = 2 and K = 3 is within 1 %, K = 3 gains only +2.7 % (greedy, 5 of 13 prompts) and loses -3 to -10 % elsewhere, and the cumulative estimate cannot learn alpha3 from K = 2 cycles (position 3 is never tried at K = 2).

## 2. Engine bench: fixed K and auto-K (paired, median of 5 reps; 3 for l32k)

`q4m_mtpk_bench.py`: per prompt and mode the configurations run interleaved rep by rep (order rotating, same seeds 100 + r per rep), MTP drafter, dv 32768, bf16 KV, graph + PDL, 256 new tokens, build main + this branch. Tables give median tok/s and, in brackets, the median over reps of the per-rep change against the reference; last number tok per cycle. Greedy is deterministic, so its 5 reps are the same text (the spread is timing only); sampled reps use 5 seeds. **Single prompts differ by +-6 % between policies because the accepted prefix, and with it the cycle alignment, differs; read the pooled rows.**

Raw JSON: `docs/qwen4_mtpk_data/`. Configurations: k1..k4 fixed; `auto_old` = old constants and priors (DGXI_AUTOK_CONSTS=old); `auto_new` in the first four tables = new constants **and** priors at the measured level (.76 / .68 / .62 / .60 / .58), a candidate that was dropped; `cost` = the adopted default (new constants, old priors); `ext` = prior_k = 0.88 * estimate_{k-1} (dropped).

Pooled over 14 prompts (strata128, chat1, code2, strata8k, bench128, l8k, p0, p1, p2, p3, p4, agent, l14k, l32k), mean of the per-prompt paired change **against K = 2**:

| | k1 | k2 | k3 | k4 | auto_old | auto, measured-level priors |
|---|---:|---:|---:|---:|---:|---:|
| greedy | -10.5 % | 0 | -0.1 % | -1.7 % | -0.0 % | -0.5 % |
| sampled T 1.0 | -8.6 % | 0 | -3.0 % | -4.6 % | +0.0 % | +0.2 % |

Pooled over the 13 prompts (all but l32k) of the variants window (`vfour`, `va1a`, `va1b`: k2, auto_old, auto with measured-level priors, ext, cost in one process), against `auto_old`:

| | k2 | auto_old | auto, measured-level priors | ext | **cost (adopted)** |
|---|---:|---:|---:|---:|---:|
| greedy | -0.05 % | 0 | -0.27 % | +0.13 % | **-0.04 %** |
| sampled | -0.08 % | 0 | +0.12 % | +1.41 % | **-0.07 %** |

Per prompt (first window set; tok/s, paired change vs auto_old):

greedy

| prompt | P | k1 | k2 | k3 | k4 | auto_old | auto, meas. priors |
|---|---:|---:|---:|---:|---:|---:|---:|
| strata128 | 168 | 84.3 | 91.1 | 89.0 | 85.7 | 90.8 | 91.1 |
| chat1 | 43 | 84.3 | 89.7 | 93.0 (+3.7 %) | 87.4 | 89.7 | 89.6 |
| code2 | 46 | 87.1 | 97.7 | 97.0 | 98.2 | 97.7 | 97.7 |
| strata8k | 8040 | 81.0 | 94.9 | 88.7 (-6.8 %) | 92.0 | 95.1 | 89.4 (-6.0 %) |
| bench128 | 169 | 84.4 | 101.4 | 99.8 | 98.7 | 101.6 | 104.9 (+3.3 %) |
| l8k | 7930 | 82.8 | 94.0 | 98.6 (+4.9 %) | 95.9 | 94.0 | 94.0 |
| p0 | 23 | 89.3 | 99.0 | 106.0 (+6.8 %) | 110.5 (+11.2 %) | 99.3 | 98.9 |
| p1 | 75 | 87.2 | 98.6 | 102.5 (+3.5 %) | 97.7 | 98.8 | 98.4 |
| p2 | 272 | 82.1 | 92.0 | 91.9 | 89.7 | 91.9 | 91.8 |
| p3 | 1499 | 78.2 | 84.1 | 81.2 | 77.3 | 84.2 | 81.0 (-3.7 %) |
| p4 | 4500 | 77.3 | 82.0 | 78.2 | 75.8 | 82.1 | 82.2 |
| agent | 143 | 84.3 | 94.6 | 95.9 | 94.9 | 94.4 | 96.0 (+1.7 %) |
| l14k | 13931 | 77.9 | 85.8 | 86.4 | 86.0 | 85.9 | 86.2 |
| l32k | 31931 | 78.7 | 91.4 | 87.7 (-3.9 %) | 87.1 | 91.3 | 88.9 (-2.8 %) |

sampled

| prompt | P | k1 | k2 | k3 | k4 | auto_old | auto, meas. priors |
|---|---:|---:|---:|---:|---:|---:|---:|
| strata128 | 168 | 79.8 | 88.7 | 85.8 | 79.1 | 88.2 | 88.6 |
| chat1 | 43 | 79.6 | 85.6 | 87.3 | 81.9 | 86.3 | 85.5 |
| code2 | 46 | 88.0 | 97.2 | 99.9 | 105.1 (+10.7 %) | 97.6 | 97.1 |
| strata8k | 8040 | 77.8 | 84.4 | 81.5 | 76.3 | 83.1 | 83.5 |
| bench128 | 169 | 80.6 | 84.5 | 87.6 | 80.0 | 83.9 | 84.3 |
| l8k | 7930 | 80.9 | 99.7 | 84.3 (-7.6 %) | 92.3 | 100.0 | 102.2 (+2.3 %) |
| p0 | 23 | 83.1 | 95.4 | 98.0 | 104.8 (+6.0 %) | 96.0 | 95.9 |
| p1 | 75 | 85.3 | 94.1 | 97.5 (+10.2 %) | 100.8 | 94.2 | 94.4 |
| p2 | 272 | 77.2 | 81.7 | 71.7 (-10.3 %) | 73.9 | 81.4 | 81.7 |
| p3 | 1499 | 74.9 | 77.9 | 74.6 | 69.0 | 78.0 | 77.9 |
| p4 | 4500 | 73.3 | 74.9 | 70.7 | 70.1 | 74.2 | 74.9 |
| agent | 143 | 74.6 | 82.3 | 76.5 (-7.1 %) | 77.2 | 82.4 | 82.1 |
| l14k | 13931 | 76.0 | 77.7 | 76.8 | 70.6 | 78.0 | 79.5 |
| l32k | 31931 | 76.2 | 93.7 | 80.9 (-13.4 %) | 80.3 | 93.4 | 93.9 |

Reading: tokens per cycle rise with K (K2 -> K3 about +0.3 on average) but a cycle gets 3.5 - 3.9 ms longer, so K = 3 pays only where the third proposal is accepted more than about two thirds of the time (code, p0, p1, chat1, l8k). The best fixed K differs per prompt (greedy: K = 2 on 7 of 14 prompts, K = 3 on 5, K = 4 on 2; sampled: 9 / 2 / 3), the adaptive policy cannot see the third position from K = 2 cycles, and none of the variants tried captured the +3 % that an oracle would. The recalibration does not change decisions; the vLLM recipe value K = 3 is not better for this engine.

Server (deployment layout, port 8001, `--drafter mtp`, build with the new constants vs `DGXI_AUTOK_CONSTS=old` in one server environment; recipe `bench_quick`, `bench_realistic --reps 8`, `bench_matrix --contexts 1652 14283 44954`; one window each, salt 201):

| | new constants (default) | old constants |
|---|---:|---:|
| agent turns (`bench_realistic`, 32 trajectories) median / mean tok/s | 99.85 / 98.24 | 99.17 / 97.42 |
| matrix single request, real 3.8K / 31.7K / 99.6K prompt, sampled | 105.6 / 87.6 / 86.9 | 104.9 / 87.2 / 86.5 |
| quick (new only) prose / code / image t0 | 79.8 / 95.0 / 84.6 | - |
| quick (new only) prose / code / image T = 1 | 71.8 / 79.8 / 85.1 | - |

Equal within 1 % (below the +-2 % window spread; the policy is the same). The agent-turn median of the previous document (99.7) is reproduced.

## 3. Exactness

The constants only choose K (how many drafts a cycle verifies), never what is verified. Gates on the final build (`build/main`, grafted model): **Q5 G3 105 / 105** (generate_spec == generate_fast bitwise, p0..p4, K = 1..7 and auto, eager and graph, draft vocabularies 65536 and full, 160 tokens) and `q4m_spec_samp.py --mode seed,accept` **20 / 20** (window `gates`, `q4m_mtpk_w.sh g3 seed`). The distribution gates (e2e, extra) test the acceptance rule, which is untouched.

## 4. Batched cycles with K = 2 / 3: not implemented

Looked at `spec_batch.cpp` / `spec.cpp`; it is not a contained change, and the case that matters has no room for it:

* **Rows.** A batched cycle verifies `n` sequences x T rows in one graph with `TMAX = 8` rows (`spec.hpp`: every row buffer, the GDN / conv scratch `TMAX * 8192`, the screening head's `[TMAX][V]` buffers). K = 1 means T = 2 per sequence, so 4 sequences fill all 8 rows: **at 4 concurrent requests (the bench_matrix concurrency 4 and 8 cases, 8 queue on 4 slots) there is no spare row; K = 2 (T = 3) fits only for 2 sequences (6 rows), and for 3 sequences only one of them could take a third row.** Raising TMAX touches every row kernel's limits and the buffers: not contained.
* **Drafts.** The second and third draft of a sequence come from the chain graph (`spec_launch_chain`: one row, state `S.dev` of the *bound* slot, `mctl1`). A batched cycle has no bound slot (it parks it); it takes its single draft from the MTP rows inside the verify graph (`first-draft pick`). K >= 2 needs a batched chain (per-slot state, per-sequence gate, per-sequence T in the graph key `mask | smask | ...`, which today assumes T = 2 for every member, plus `accept` / `commit` with a per-sequence draft count). That is a new batched kernel path, not a flag.
* **Expected gain even if built.** Only 2 or 3 concurrent sequences have rows to use it, and the single-stream fits say what a K = 2 cycle costs (+3.7 ms for +0.45 token per sequence on prose, alpha1 x alpha2); in a shared cycle that cost is paid once for all sequences while the tokens add up per sequence, so the gain at 2 sequences would be of the order of single-stream K = 1 -> K = 2 (+8 %) minus the batched chain overhead, and zero at 4. Not measured.

So `DGXI_BATCH_K` was not added, the conc 4 / 8 aggregate numbers are those of docs/qwen4_mtp1207.md (no code on that path changed: -0 to -4 % aggregate with the new MTP, K = 1 per sequence), and no conc gate was re-run (nothing changed there). Follow-up if wanted: a TMAX = 12 / 16 build of the verify graph (rows) plus a batched chain kernel; gain only at 2 - 3 sequences.

## 5. Sampled default drafter: DFlash (adaptive, current) vs MTP (K = 2, auto)

Servers as in the deployment layout (`docker/compose.q4m.yml` flags, :8001): DFlash = `--drafter dflash` + `DGXI_DF_SAMPLED=1`; MTP = `--drafter mtp` (auto-K = K = 2 in practice), both the grafted model.

### Recipe benches (same windows as section 2; sampled T = 1.0 unless noted)

| test | DFlash | MTP | DFlash / MTP |
|---|---:|---:|---:|
| agent turns, `bench_realistic` (tools + thinking, short prompts), median tok/s | 88.2 | 99.9 | **-12 %** |
| quick prose t0 (greedy) | 82.8 | 79.8 | +4 % |
| quick code t0 (greedy) | 117.4 | 95.0 | +24 % |
| quick image t0 (greedy) | 95.0 | 84.6 | +12 % |
| quick prose T = 1 | 72.8 | 71.8 | +1 % |
| quick code T = 1 | 99.4 | 79.8 | **+25 %** |
| quick image T = 1 | 81.5 | 85.1 | -4 % |
| matrix 3.8K (log haystack + summary, thinking) | 139.5 | 105.6 | **+32 %** |
| matrix 31.7K | 121.9 | 87.6 | **+39 %** |
| matrix 99.6K | 86.1 | 86.9 | -1 % |

### Long-context agent turns (`q4m_agent_long.py`)

Ten prompts of **22.9K - 77.4K real tokens** (the character targets of 20 - 60K came out at 23 - 77K tokens: the code/markdown mix tokenises at about 2.8 chars per token): a Claude-Code-like system prompt (4.8K characters), 14 tool definitions written for this bench (Bash, Read, Edit, Write, Glob, Grep, TodoWrite, Task, WebFetch, WebSearch, NotebookEdit, BashOutput, KillShell, ExitPlanMode; 12K characters of JSON), a user task about this engine, and 4 - 18 Read / Grep tool calls with the real source files and docs of this repository as results (`cat -n` style), then the request for an agent turn (thinking on, `reasoning_effort high`, tools offered, T 1.0, top_p 0.95, top_k 20, max 700 tokens, seeds fixed per (prompt, rep)). No private data. Decode tok/s as the recipe measures it ((completion - 1) / (t_last - t_first)); requests with fewer than 150 completion tokens (a tool call straight away) are dropped from both sides of a pair. Windows ABBA: DFlash, MTP, DFlash, MTP (salt 301 then 302), 3 reps per window (first rep cold prefill, later reps prefix-cache hits; decode speed is unaffected).

Three window pairs (ABBA salts 301 / 302 with 3 reps, plus a third pair with 5 reps, salt 401), 75 valid pairs; MTP column first:

75 pairs; mtp vs dfl
| prompt | prompt tokens | n | mtp median tok/s | dfl median tok/s | mtp / dfl |
|---:|---:|---:|---:|---:|---:|
| 0 | 22899 | 5 | 93.9 | 70.8 | +32.6% |
| 1 | 27930 | 9 | 80.4 | 73.0 | +10.1% |
| 2 | 31439 | 5 | 74.1 | 73.7 | +0.6% |
| 3 | 36514 | 8 | 83.4 | 72.2 | +15.5% |
| 4 | 42777 | 8 | 80.1 | 76.7 | +4.3% |
| 5 | 46561 | 9 | 79.8 | 67.0 | +19.3% |
| 6 | 57361 | 9 | 76.5 | 76.5 | +0.0% |
| 7 | 62711 | 10 | 80.5 | 71.8 | +12.2% |
| 8 | 63384 | 5 | 80.2 | 72.1 | +11.2% |
| 9 | 77356 | 7 | 77.6 | 71.8 | +7.9% |
prompt tokens [0, 1000000000): n 75  mtp median 80.0  dfl median 72.9  paired change median +9.0% mean +10.3%  (mtp faster in 56/75)
prompt tokens [0, 32000): n 19  mtp median 80.9  dfl median 72.4  paired change median +17.5% mean +15.0%  (mtp faster in 15/19)
prompt tokens [32000, 1000000000): n 56  mtp median 78.9  dfl median 72.9  paired change median +8.6% mean +8.6%  (mtp faster in 41/56)

Window-to-window spread is large (single prompts +0 % to +33 %), the sign is stable: MTP faster in 56 of 75 pairs, **+9 % median, +10 % mean (+17 % below 32K tokens, +8.6 % above)**, MTP about 80 tok/s and DFlash about 73 tok/s. (The first ABBA pair alone: +6 %.) Prompt length does not split the result inside 23K - 77K.

### Tools or no tools

The same ten prompts sent without the `tools` parameter (tool calls and results flattened into assistant / user text; `--notools`; one DFlash / MTP window pair, 5 reps, 49 valid pairs; DFlash column first):

49 pairs; dfl vs mtp
| prompt | prompt tokens | n | dfl median tok/s | mtp median tok/s | dfl / mtp |
|---:|---:|---:|---:|---:|---:|
| 0 | 21945 | 5 | 78.3 | 81.0 | -3.3% |
| 1 | 24360 | 5 | 84.7 | 84.9 | -0.3% |
| 2 | 28557 | 5 | 74.6 | 80.2 | -7.0% |
| 3 | 33546 | 5 | 86.0 | 85.1 | +1.1% |
| 4 | 40141 | 4 | 80.2 | 85.9 | -6.7% |
| 5 | 43550 | 5 | 86.8 | 82.5 | +5.2% |
| 6 | 49915 | 5 | 85.8 | 82.8 | +3.7% |
| 7 | 53736 | 5 | 83.0 | 80.4 | +3.2% |
| 8 | 67811 | 5 | 72.4 | 75.4 | -3.9% |
| 9 | 74854 | 5 | 80.3 | 80.5 | -0.3% |
prompt tokens [0, 1000000000): n 49  dfl median 81.5  mtp median 82.2  paired change median -0.5% mean -0.1%  (dfl faster in 22/49)
prompt tokens [0, 32000): n 15  dfl median 79.0  mtp median 82.2  paired change median -1.0% mean -3.6%  (dfl faster in 4/15)
prompt tokens [32000, 1000000000): n 34  dfl median 81.7  mtp median 81.9  paired change median +1.1% mean +1.5%  (dfl faster in 18/34)

Without tools the difference disappears (**DFlash -0.5 % median, MTP 82.2 vs DFlash 81.5 tok/s, DFlash faster in 22 of 49**), with the tools the same content is +11 % for MTP (the 5-rep window of the pair: DFlash faster in 4 of 34 pairs). So at 23K - 77K tokens of real code context the tool-calling turn is what DFlash is slower on, not the length or the content. (The tools themselves are 3.5K tokens of the prompt, identical in every request; the effect is in the generated text: tool calls are JSON / XML with tool names, paths and quoted source, thinking about which tool to use.)

### Rule

Measured single-request, sampled T = 1.0 traffic, same model, same windows:

| request type | winner | size |
|---|---|---|
| tools in the request (agent turns), short prompts (recipe `bench_realistic`) | **MTP** | +13 % (99.9 vs 88.2) |
| tools in the request, 23K - 77K tokens of source context | **MTP** | +9 % median (+17 % below 32K, +9 % above) |
| no tools: prose / image, short | tie | +1 % / -4 % |
| no tools: code, short | **DFlash** | +25 % (T 1.0), +24 % (greedy) |
| no tools: log-haystack long context 4K / 32K (recipe matrix) | **DFlash** | +32 % / +39 % |
| no tools: agent-style source context 23K - 77K | tie | -0.5 % |
| no tools: 100K log haystack | tie | -1 % |
| greedy (any) | DFlash (already the default, bitwise the same output) | +4 to +24 % |

**Rule (a function of the request, hence of the prompt only, exact either way since both drafters are distribution-exact):** sampled requests that carry a `tools` parameter (the agent harness traffic: Claude Code, tool-eval) are drafted by MTP; every other sampled request stays on DFlash. Length is not the splitting variable (the tools effect is the same at 23K and 77K; the no-tools gap closes at 100K and for source-code context), so no length threshold is needed; if only a length rule were possible, "DFlash below 8K, MTP above" would be wrong for both agent turns (MTP wins from 3K) and 4K - 32K code / logs (DFlash wins by 25 - 39 %).

Expected effect on the owner's mix: agent turns +9 - 13 % (the +9 % of docs/qwen4_mtp1207.md was already measured on MTP vs DFlash at parity; with the 1207 weights MTP now leads DFlash by that margin), everything else unchanged. **Not implemented**: the engine switches drafter per sequence already (DFlash -> MTP at a batched cycle, `x.df`), but the server option `--drafter` is global; a per-request choice in `server/gen.py` (drafter = mtp when `tools` is present and the request is sampled) is a small change that the owner should confirm first, because the default deployment (`--drafter dflash`, `DGXI_DF_SAMPLED=1`) would then run MTP for tool requests and a request-dependent drafter makes the cache snapshots (DFlash ring state restored from the prefix cache) depend on the drafter that wrote them. Until then: the default stays DFlash (agent turns 88 tok/s) or `DGXI_DF_SAMPLED=0` (sampled requests on MTP: agent turns +13 %, but sampled code -20 %, sampled 4K - 32K -25 %).

Caveats: 3 window pairs of 10 prompts (one prompt set, seeds fixed per slot), the sampled outputs of the two drafters differ in content, so a pair compares two samples; the long-context tools claim rests on 75 pairs, the no-tools claim on one window pair (49 pairs); max 700 new tokens per turn.

## 6. Box state

Work tree `~/src/dgx-infer-q4m-k` (builds `build/main`, `build/dev`; ~15 GB), result directories `~/q4m-recipe-bench/out_k_*`, `build/q4m/mtpk/*.json`. No container of mine is running; dgxi :8000 untouched; no model file changed.
