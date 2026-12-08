# Hybrid prompt-lookup drafting (PLD) for the Qwen4 engine: CPU feasibility study

Date 2026-12-07. Author: Claude Opus 5.5 (study agent). CPU only: no GPU window, no box container, no engine or server code changed. Repo `main` at 13630a7.

The question: when the last n tokens (n = 3..6) of the sequence occur earlier in the context, propose the up to 7 tokens that followed as drafts, instead of or together with the DFlash2 drafts. The target verifies them. How often would this help on real agent work, how much faster would it be with our measured cycle costs, does it stay exact for sampled requests, and how would it fit the engine?

Background: `docs/ferrite_study.md` 3.1 (a third-party engine's PLD rule, used as the starting point), `docs/qwen4_adaptive_plan.md` section 4 (C1 - C3), `docs/qwen4_results.md` A2 / SH2 / A3, `docs/qwen4_profile2.md`, `docs/combined_bench_sampled.md`.

**Data notice.** The token streams are approximate reconstructions of the owner's local Claude Code transcripts, used with the owner's explicit approval. They were read locally only, nothing was sent anywhere, and the reconstructed streams were deleted after the run. This document contains aggregate numbers only. **The outputs were written by Claude, not by Qwen4.** So this measures the copy structure of agent work: edits that re-emit file content, repeated paths, identifiers and commands. That structure is what PLD exploits. It does not measure Qwen4's own acceptance of a copied draft (section 6).

## 0. Summary

1. **The copy structure is strong.** In edit-heavy agent sessions, a PLD-only walk accepts **55 % of all output tokens as drafts** when it looks up over the whole context (n >= 3, longest n first):
   * Edit / Write arguments 52 %, Bash commands 59 %, other tool arguments 49 %, prose 23 %, thinking 19 % (small sample).
   * With an 8,192-token window it is 44 %. Edits copy from file reads made far back in the context: the median distance of a useful 4-gram match is about 1,000 tokens, and the 90th percentile about 36,000.
   * Once a lookup hits, the accepted run is bimodal: 39 % of hits accept 0 drafts and 25 % accept all 7.
2. **A naive rule loses.** "Use PLD whenever a 3- or 4-gram matches" proposes too often: 26 - 34 % of PLD rounds accept nothing. Each such round costs a T = 8 verify (about 33 ms) for one token. The third-party rule (n >= 4, window 8,192, continuation >= 4) gives +10.6 % greedy when DFlash and PLD successes are independent, and -1.3 % in the pessimistic scenario. For sampled requests it gives -7 to +6 %.
3. **The fix is a stricter, exactness-safe gate.** Require a total match length L >= 12 tokens: the n-gram plus its backward extension, a function of the history only. That cuts the false-positive share of PLD rounds to 8 % (greedy) and keeps 42 % of the hits, which have a mean accepted run of 4.5 - 6.6.
   * Add a device-side query skip: when a PLD round accepts all of its drafts, the next cycle is very likely PLD again, so the DFlash query pass (4.2 ms) is skipped. If the guess is wrong, it is paid back.
4. **Estimated gain, recommended rule (`skip_n3_L12`), token-weighted over the 40-session sample.** The sample is 42 % Edit / Write and 45 % Bash tokens. Each range runs from the pessimistic scenario (DFlash copies as well as on a repetitive prompt) to the optimistic one (independent):

   | | greedy | sampled (beta 0.9) |
   |---|---|---|
   | overall | **+6 % .. +16.5 %** (central about +11 %) | **+0.4 % .. +11 %** (central about +5 %) |
   | Edit / Write | +6 .. +15 % | +0 .. +7 % |
   | Bash | +7 .. +20 % | +0.5 .. +15 % |
   | prose | -0.4 .. +1.7 % | -1 .. +1 % |
   | thinking | +0.7 .. +1.4 % | 0 .. +0.6 % |
   | assumed thinking-heavy mix (30 % thinking, 15 % prose) | +3 .. +9 % | 0 .. +6 % |

   Beta is the assumed per-draft acceptance of a correctly copied token under sampling. At beta 0.8 the sampled gain is +2.8 %; at 1.0 it is +20 %. Per-row cost 1.3 or 1.9 ms instead of 1.6 changes every number by at most 1.5 points.
5. **Exactness.**
   * Greedy is exact by construction.
   * Sampled is exact under C1 - C3 if the choice PLD / DFlash, the PLD width and the gate state are functions of the committed history only (the lookup, L, and the PLD hit / miss record). They may additionally use the request parameters and, at most, the walk's first-row distribution q_1 as a whole.
   * The PLD rows must be verified with the one-hot rule: q = δ(d), accept with probability p(d), residual p without d. This is the Q5 deterministic-draft path of `spec_sample.cu`.
   * The selection must **not** look at the DFlash drafts d_1, d_2, ... or at conf_2.. (for example "use PLD if it agrees with DFlash"). That would bias the DFlash branch, exactly as in counterexample (i) of plan 4.3.
6. **Recommendation:** build it in two steps.
   * Step 0 is zero-risk host-side shadow instrumentation in the server. Per cycle it logs the lookup outcome and the accepted count the PLD proposal would have had, next to DFlash's real accepted count. That settles the two unknowns this study cannot: Qwen4's own acceptance in copy spans, and how much DFlash already captures there.
   * Then build greedy PLD with the L >= 12 gate and the query skip (effort M), and sampled PLD behind the S3 / A3 distribution gates plus a negative control.

## 1. Method

### 1.1 Sample

* 40 transcripts, chosen for Edit / Write use (every chosen file has 10 - 72 Edit / Write calls) from the last 6 weeks. 35 are subagent transcripts and 5 are main sessions, from 6 project folders. Main sessions in this account delegate most file edits to subagents, so subagent transcripts carry the editing work.
* Thinking text is redacted in almost every transcript, so the thinking class is small: 38K tokens from a handful of sessions.
* Visible prose is also small in subagent transcripts (120K tokens). Their final report is a tool argument, counted under "other".
* Reconstructed streams: 9.3 M tokens in total (36K to 709K per session); 3.30 M are output tokens.

| output class | tokens | share |
|---|---:|---:|
| Edit / Write / MultiEdit / NotebookEdit arguments (incl. the tool-call tags) | 1.40 M | 42.3 % |
| Bash arguments (commands, often heredocs) | 1.50 M | 45.3 % |
| other tool arguments (Read / Grep / agent prompts / reports ...) | 0.18 M | 5.5 % |
| prose (visible assistant text) | 0.12 M | 3.6 % |
| thinking | 0.04 M | 1.2 % |
| template control tokens of the turn (`<think>`, `</tool_call>`, `<|im_end|>` ...) | 0.07 M | 2.1 % |

### 1.2 Reconstruction (approximate Qwen4 template, `server/template_q4m.py` layout)

* The conversation is rebuilt in file order with no system prompt. A user turn is `<|im_start|>user ... <|im_end|>`. Tool results go into `<tool_response>` blocks, so file reads keep the Read tool's line-number prefixes, as the model would see them.
* An assistant turn is `<|im_start|>assistant\n<think>\n...\n</think>\n\n` + text + `<tool_call>\n<function=NAME>\n<parameter=K>\nVALUE\n</parameter>\n...</function>\n</tool_call><|im_end|>`. Parameter values are raw strings, not JSON-escaped, as in our template.
* Streamed duplicate blocks are deduplicated.
* Tokenized with the Qwen4 tokenizer (`tokenizer-compat/tokenizer.json` from the box, `tokenizers` package), segment by segment.
* Context = every earlier token of the session; output = every assistant-turn token after `<|im_start|>assistant\n`.
* No compaction is modelled: some streams are longer than a real context would be. Old thinking is kept in the context (it is nearly empty here).

### 1.3 Lookup

For each output position t (the sequence up to t - 1 is known), and for each n in 3..6:
* the most recent earlier occurrence e of the last n tokens;
* the proposal: the up to 7 tokens that follow e, limited to tokens already known (m = min(7, t - e));
* the accepted count a = longest common prefix of the proposal and the recorded output, stopping at the end of the assistant turn;
* the backward match length L: n plus the extension of the match further back, capped at 64.

Two matching modes are measured:
* **"longest"**: n = 6, 5, 4, ... down to n_min; take the first n that hits.
* **"recent"**: the most recent occurrence of the n_min-gram.

Windows: 2,048 / 8,192 / 32,768 / 131,072 / whole context.

### 1.4 Speed model (ms; post-SH2, adaptive DFlash kq 5)

Cycle(T, query) = 21.77 + r (T - 4) + 0.17 (drafter context step) + 0.46 (accept / replay / commit) + 0.32 (host gap) + [query pass 3.46 + 0.39 (kq - 3) = 4.24 at kq 5] + [0.8 if sampled].
* 21.77 is the T = 4 verify after SH2: 26.18 ms k = 3 cycle (SH2) minus the other phases (profile2).
* r = 1.6 ms per extra verify row is the central value: A2's regression gave 1.3 - 1.4, profile2's T 4 -> 8 gave 1.9. 1.3 and 1.9 were also run.
* The query costs are from profile2 (kq 3: 3.46 ms, kq 7: 5.01). The sampled surcharge is from A3 against SH2 (27.0 against 26.2 ms at k = 3).

DFlash baseline per class: tokens per cycle and verify rows per cycle from the engine benches, run through the same cost model.

| class | greedy (A2 adaptive) | sampled (A3 adaptive, merged build) |
|---|---|---|
| Edit / Write (code2) | 3.19 tok / cycle, 4.40 rows -> **115.6 tok/s** (measured 107.7 pre-SH2, about 117 with SH2) | 3.23, 4.87 -> **110.8** |
| Bash, other, control (agent prompt) | 3.00, 3.65 -> 113.6 | 2.48, 3.51 -> 91.9 |
| prose (chat1) | 2.55, 3.60 -> 96.9 | 2.32, 3.69 -> 85.1 |
| thinking (strata128) | 2.66, 3.74 -> 99.9 | 2.67, 4.10 -> 95.5 |

* A DFlash cycle draws its token count from a truncated geometric distribution with the class mean. The width is a mix of floor and ceil of rows - 1.
* A PLD cycle verifies T = 1 + min(m, 7) rows and commits min(a + 1, the rest of the turn) tokens.
* Monte Carlo walk over every session, 2 seeds; tok/s = tokens / simulated time.

**Two scenarios for how DFlash itself behaves in copy spans.** This is the largest uncertainty, because we have no DFlash drafts on these streams.
* **indep** (optimistic for PLD): DFlash accepts at the class average everywhere.
* **corr** (pessimistic): at every position where the PLD lookup would accept 4 or more, DFlash accepts like the repetitive prompt p0. That is 5.12 tokens per cycle at 6 rows (greedy) and 4.70 (sampled). This raises the DFlash baseline on the sample by 17 - 18 %.
* The truth lies between the two. DFlash is context-conditioned and copies well, but not every edit span is as easy as p0.

**Sampled PLD acceptance.** The recorded token stands in for the target's draw. A matching copied draft is accepted with probability beta (0.9 central; 0.8 and 1.0 also run), sequentially, and the first rejection ends the run.

## 2. How much would a PLD lookup propose correctly

### 2.1 Coverage: share of output tokens accepted as drafts in a PLD-only walk (advance a + 1 on a hit, 1 otherwise)

| lookup | all | edit | bash | prose | think | other | hits / round | P(a = 0 \| hit) | mean a \| hit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| longest, n >= 3, whole | **0.546** | 0.523 | 0.593 | 0.234 | 0.186 | 0.487 | 0.458 | 0.385 | 2.62 |
| longest, n >= 4, whole | 0.504 | 0.477 | 0.553 | 0.182 | 0.139 | 0.439 | 0.318 | 0.300 | 3.19 |
| longest, n >= 5, whole | 0.467 | 0.436 | 0.517 | 0.147 | 0.108 | 0.398 | 0.238 | 0.240 | 3.66 |
| longest, n >= 6, whole | 0.436 | 0.403 | 0.488 | 0.122 | 0.088 | 0.367 | 0.190 | 0.196 | 4.05 |
| recent, n >= 3, whole | 0.535 | 0.509 | 0.581 | 0.233 | 0.182 | 0.476 | 0.472 | 0.405 | 2.43 |
| recent, n >= 4, whole | 0.498 | 0.471 | 0.547 | 0.181 | 0.138 | 0.434 | 0.325 | 0.315 | 3.05 |
| longest, n >= 3, 8,192 | 0.437 | 0.402 | 0.479 | 0.173 | 0.133 | 0.415 | 0.281 | 0.357 | 2.75 |
| longest, n >= 4, 8,192 | 0.394 | 0.355 | 0.439 | 0.134 | 0.096 | 0.371 | 0.190 | 0.259 | 3.42 |
| longest, n >= 6, 8,192 | 0.335 | 0.289 | 0.382 | 0.093 | 0.059 | 0.312 | 0.117 | 0.164 | 4.30 |

* Window (longest, n >= 3): 2,048 0.340 · 8,192 0.437 · 32,768 0.490 · 131,072 0.537 · whole 0.546. **The window matters more than any other knob. Use the whole context**: a hash map per request, memory O(context).
* Longest-first beats most-recent by about 1 point of coverage and has fewer zero-accept hits (P(a = 0 | hit) 0.385 against 0.405).
* Spread over sessions (longest, n >= 3, whole): coverage 0.33 / 0.55 / 0.68 (minimum / median / maximum).

### 2.2 Accepted run length per lookup round (hits only, PLD-only walk, longest, whole, cap 7)

| a = | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all, n >= 3 | 0.385 | 0.145 | 0.082 | 0.056 | 0.035 | 0.030 | 0.020 | **0.248** |
| all, n >= 4 | 0.300 | 0.140 | 0.085 | 0.061 | 0.039 | 0.035 | 0.024 | **0.317** |
| edit, n >= 4 | 0.331 | 0.147 | 0.087 | 0.059 | 0.040 | 0.030 | 0.024 | 0.282 |
| bash, n >= 4 | 0.257 | 0.132 | 0.081 | 0.065 | 0.040 | 0.039 | 0.026 | 0.360 |
| prose, n >= 4 | 0.559 | 0.164 | 0.077 | 0.046 | 0.027 | 0.022 | 0.014 | 0.090 |
| think, n >= 4 | 0.542 | 0.183 | 0.085 | 0.047 | 0.026 | 0.019 | 0.019 | 0.079 |
| all, total match L >= 12 (per position) | 0.063 | 0.053 | 0.046 | 0.039 | 0.035 | 0.031 | 0.028 | **0.704** |

* The mass at a = 7 means the cap binds often: a long copy span would accept more than 7 drafts.
* A T = 9 .. 16 verify (k up to 15) would raise the in-span rate further. It needs new multi-row kernels and gates (ferrite study 3.1), so it is not part of this proposal.

### 2.3 Precision against total match length L (per output position, longest, n >= 3, whole)

| L (tokens) | share of hits | P(a = 0) | mean a | P(a = 7) | P(a = 0) edit / bash / prose |
|---|---:|---:|---:|---:|---|
| 3 | 0.123 | 0.524 | 1.48 | 0.09 | 0.54 / 0.49 / 0.65 |
| 4 | 0.090 | 0.427 | 1.95 | 0.14 | 0.45 / 0.38 / 0.60 |
| 5 | 0.067 | 0.362 | 2.39 | 0.18 | 0.37 / 0.33 / 0.49 |
| 6 - 7 | 0.149 | 0.265 | 3.05 | 0.24 | 0.30 / 0.23 / 0.35 |
| 8 - 11 | 0.148 | 0.169 | 3.83 | 0.36 | 0.20 / 0.17 / 0.27 |
| 12 - 15 | 0.079 | 0.130 | 4.50 | 0.48 | 0.13 / 0.14 / 0.37 |
| 16 - 23 | 0.088 | 0.081 | 5.34 | 0.63 | 0.09 / 0.07 / 0.17 |
| 24 - 63 | 0.146 | 0.052 | 5.79 | 0.72 | 0.05 / 0.05 / 0.09 |
| >= 64 | 0.110 | 0.017 | 6.57 | 0.90 | 0.01 / 0.02 / 0.06 |

**L is the gate.** It can be computed on the host from the history (no sync), and it separates useless hits from useful ones much better than n alone.

## 3. Simulated speed (r = 1.6 ms per row; tok/s and gain against DFlash adaptive only)

Policy names:
* `keep`: PLD replaces the DFlash drafts on a hit, and the DFlash query (kq 5) still runs in every cycle.
* `skip`: a PLD round that accepts all its drafts sets a device flag that skips the next query. If the next cycle then needs DFlash, it pays the query plus 0.35 ms of extra launch first.
* `nN`: minimum n-gram (longest first).
* `Lx`: minimum total match length x.
* `fp2`: after 2 consecutive zero-accept PLD rounds, require L >= 24.
* `w8k_c4`: window 8,192, continuation >= 4 (the third-party rule).
* `ev`: an expected-value switch: predicted PLD tokens per ms against the DFlash class rate, from a calibration table (class, L, m, last lookup ok). It is cross-fitted: each half of the sessions is scored with a table fitted on the other half.
* `union`: an idealised two-branch verify (both proposals, rows 1 + m + n_df, the longer accepted run is kept). It is infeasible in a 30-layer GDN hybrid without per-branch recurrent state and a tree mask, and is shown only as a bound.

### 3.1 Greedy (sample mix)

| policy | all, indep | edit | bash | prose | think | all, corr | edit | bash | PLD rounds with a = 0 | tokens / PLD round | per-session gain min / median (indep) |
|---|---|---|---|---|---|---|---|---|---:|---:|---|
| DFlash only | 113.3 | 115.6 | 113.6 | 96.9 | 99.9 | 132.3 | 132.6 | 136.0 | | | |
| keep_n3 | +3.1 % | -1.9 % | +9.4 % | -14.9 % | -13.0 % | -11.8 % | -14.5 % | -8.6 % | 33.8 % | 3.96 | -4.9 / +2.2 |
| keep_n4 | +10.6 % | +6.1 % | +15.8 % | -5.6 % | -4.7 % | -4.7 % | -6.9 % | -2.6 % | 26.0 % | 4.51 | +3.1 / +9.3 |
| keep_n6 | +16.3 % | +12.8 % | +20.3 % | +1.6 % | +0.2 % | +1.6 % | +0.4 % | +2.7 % | 17.1 % | 5.27 | +8.1 / +15.8 |
| keep_n4_w8k_c4 (third-party rule) | +10.6 % | +5.5 % | +15.2 % | 0.0 % | -2.1 % | -1.4 % | -3.9 % | +0.7 % | 21.8 % | 4.80 | +3.7 / +8.6 |
| keep_n3_L8 | +16.9 % | +14.3 % | +20.2 % | +1.9 % | +0.9 % | +3.9 % | +3.3 % | +4.8 % | 11.9 % | 5.77 | +8.2 / +16.7 |
| keep_n3_L12 | +14.8 % | +13.2 % | +17.8 % | +1.5 % | +1.3 % | +4.6 % | +4.3 % | +5.1 % | 8.3 % | 6.37 | +7.0 / +14.7 |
| skip_n3_L8 | **+19.3 %** | +16.4 % | +23.2 % | +2.2 % | +1.0 % | +6.1 % | +5.2 % | +7.4 % | 11.9 % | 5.77 | +9.3 / +19.2 |
| **skip_n3_L12 (recommended)** | **+16.5 %** | **+14.8 %** | **+19.9 %** | **+1.7 %** | **+1.4 %** | **+6.1 %** | **+5.8 %** | **+7.0 %** | **8.3 %** | **6.37** | **+7.8 / +16.5** |
| skip_n4_L12_fp2 | +16.1 % | +14.5 % | +19.3 % | +1.9 % | +1.3 % | +6.1 % | +5.8 % | +7.0 % | 7.9 % | 6.43 | +7.4 / +15.9 |
| skip_n3_L16 | +14.2 % | +12.8 % | +17.8 % | +1.7 % | +1.0 % | +5.7 % | +5.3 % | +7.1 % | 6.3 % | 6.68 | +7.0 / +14.0 |
| skip_n4_L8_w8k | +15.0 % | +11.4 % | +18.6 % | +2.5 % | +1.1 % | +5.3 % | +3.9 % | +6.7 % | 10.0 % | 5.92 | +7.4 / +13.8 |
| ev_n3 (cross-fitted) | +14.7 % | +11.5 % | +18.0 % | +1.9 % | -0.4 % | +0.3 % | -0.1 % | +0.2 % | 19.7 % | 5.11 | +6.3 / +14.1 |
| union_n3 (infeasible bound) | +12.1 % | +9.5 % | +16.0 % | -4.5 % | -4.5 % | -4.1 % | -4.6 % | -3.1 % | 29.7 % | 5.07 | +4.5 / +11.8 |

* Under corr the recommended rule has a per-session minimum of +2.3 % and a median of +6.1 %.
* The query skip is worth about +1.5 - 2.5 points over `keep` at the same gate.
* The EV switch is not better than the plain L gate: its calibration (mean a per bucket) does not carry over to the corr scenario. A static L threshold is simpler and more robust.

### 3.2 Sampled (sample mix; A3 baseline; one-hot verify of PLD rows)

| policy | beta 0.9, indep | edit | bash | prose | think | beta 0.9, corr | beta 1.0, indep | beta 0.8, indep | PLD rounds with a = 0 (beta 0.9) |
|---|---|---|---|---|---|---|---|---|---:|
| DFlash only | 98.6 | 110.8 | 91.9 | 85.1 | 95.5 | 116.9 | 98.6 | 98.6 | |
| keep_n4 | +4.4 % | -4.7 % | +12.1 % | -6.2 % | -7.6 % | -11.3 % | +18.2 % | -8.2 % | 31.5 % |
| keep_n4_w8k_c4 | +5.7 % | -2.5 % | +11.9 % | -0.9 % | -4.1 % | -7.0 % | +16.1 % | -4.4 % | 28.2 % |
| keep_n3_L12 | +10.4 % | +6.5 % | +14.4 % | +0.9 % | +0.5 % | -0.4 % | +18.3 % | +2.3 % | 17.1 % |
| skip_n3_L8 | +12.4 % | +6.6 % | +17.3 % | +1.3 % | -0.6 % | -1.1 % | +24.2 % | +1.3 % | 20.3 % |
| **skip_n3_L12** | **+11.3 %** | **+7.3 %** | **+15.4 %** | **+1.0 %** | **+0.6 %** | **+0.4 %** | **+19.8 %** | **+2.8 %** | **17.1 %** |
| skip_n4_L12_fp2 | +10.7 % | +7.2 % | +14.5 % | +1.0 % | +0.5 % | +0.7 % | +19.2 % | +2.8 % | 16.5 % |
| skip_n3_L16 | +10.0 % | +6.8 % | +14.0 % | +1.3 % | +0.4 % | +0.9 % | +16.7 % | +3.0 % | 15.4 % |

* Under corr the recommended rule has a per-session minimum / median of -1.1 / +0.3 %, and under beta 0.8 of 0.0 / +2.3 %.
* Sampled gains less than greedy, for two reasons. The sampled DFlash code baseline is strong (3.23 tokens per cycle). And every copied draft also has to survive p(d), which ends a 7-token run early.
* If the owner's sampled agent traffic shows beta near 1 on edit spans (copied file content is near-deterministic for a good model), the sampled gain approaches the greedy one.

### 3.3 Row-cost sensitivity (recommended rule, all classes)

| r (ms / row) | greedy indep / corr | sampled beta 0.9 indep / corr | beta 0.8 indep | beta 1.0 indep |
|---|---|---|---|---|
| 1.3 | +17.5 / +6.6 % | +12.3 / +0.9 % | +3.9 % | +20.7 % |
| 1.6 | +16.5 / +6.1 % | +11.3 / +0.4 % | +2.8 % | +19.8 % |
| 1.9 | +15.6 / +5.7 % | +10.3 / -0.1 % | +1.7 % | +18.9 % |

### 3.4 Other session mixes

The sample is edit-heavy by selection, and its thinking is redacted. In an assumed Qwen4 agent mix with thinking on (25 % edit, 20 % bash, 15 % prose, 30 % thinking, 7 % other, 3 % control; reweighting the per-class rates above), the recommended rule gives:
* greedy: **+9.2 % (indep) / +3.3 % (corr)**;
* sampled beta 0.9: **+6.4 % / +0.1 %**.

## 4. False positives and an exactness-safe rule against them

* **Cost of a false positive.** A PLD round that accepts 0 drafts is nearly always a T = 8 verify: about 33.4 ms (32.6 with the skip) for 1 token. A DFlash cycle gives about 3 tokens in 26 - 28 ms. So each false positive costs about 24 ms, about 3 tokens' worth of DFlash time.
* Ungated n >= 3 has 34 % false positives among its PLD rounds. That is why `keep_n3` loses on every class except Bash, and why the third-party rule is only break-even under corr.
* **Rule (recommended):**
  * hash lookup of the most recent occurrence, n = 6 -> 3 longest first, over the whole context;
  * accept the hit only if the total match L >= 12 (the n-gram plus its backward extension, capped at 64) and the continuation m >= 1;
  * T = 1 + min(m, 7).
  * Optional: after 2 consecutive zero-accept PLD rounds, require L >= 24 until a PLD round accepts. This is `fp2`: neutral here, kept as a safety valve for adversarial text such as repeated log lines with varying numbers.
* With the rule: false-positive share 8 % (greedy), mean 6.4 tokens per PLD round. PLD runs in about 19 % of the cycles and produces about a third of the output tokens (greedy, indep). No per-session loss under greedy in either scenario. The worst sampled session is -1.1 %, under corr.
* **Why the rule is exactness-safe for sampled requests.**
  * L, m, n and the fp2 counter are functions of the committed tokens only.
  * The PLD proposal is fixed by the history before the cycle, so its accepted count a = LCP(proposal, emitted tokens) is itself a function of the emitted history.
  * The rule uses no draft uniform, no DFlash draft and no verify-row probability.
  * So it satisfies C1 (the inclusion of PLD row i depends only on the history, because the whole proposal does) and C2 (the state is a function of the emitted history).

## 5. Exactness of choosing PLD or DFlash per cycle (plan section 4)

**Greedy.** Exact for any rule: the emitted tokens are the argmax prefix of verify rows that are bitwise the T = 1 step (Q5 G1), whatever the drafts are.

**Sampled.** A PLD round is speculative sampling with a deterministic proposal q_i = δ(d_i):
* accept d_i iff V_i < p_i(d_i);
* at the first rejection j, emit from norm(max(p_j - δ_{d_j}, 0)), which is p_j without d_j, renormalised;
* if every draft is accepted, emit the bonus from p_{n+1}.

This is the Q5 / M1-off "deterministic draft" rule in `spec_sample.cu` (accept probability p(draft), residual p without the draft). Lemma 1 of plan 4.3 holds with q = δ: the emitted law at step i is p_i(d) + (1 - p_i(d)) · p_i(v) / (1 - p_i(d)) on v ≠ d, which is p_i.

Conditions, checked for the hybrid:
* **C1.** The event "this cycle is PLD, with width m" must be a function of (x, S) only, where x is the committed prefix and S the state.
  * Inside a PLD cycle, {n ≥ i} = {m ≥ i} is fixed before any uniform is read.
  * Inside a DFlash cycle, A3's rule is unchanged. But the event "DFlash was chosen" must itself not depend on d_1.., because otherwise d_1, conditioned on being verified, is no longer distributed as q_1.
  * Allowed inputs to the choice: the lookup and L, the request's parameters, C2 state, and at most q_1 as a whole (max q_1 = conf_1 is a function of x).
  * **Not allowed:** agreement between PLD and DFlash drafts, conf_2.. (they depend on d_1), or the DFlash width n.
  * So the A2 / A3 width rule must not be used to choose between the two proposals. Compare PLD against a static per-class or per-request expectation, as the L gate does.
* **C2.** The gate state (the fp2 counter, any PLD hit-rate EMA, the "query skipped" flag) is a function of the emitted tokens and of the PLD proposals, which are themselves history functions.
  * Allowed: the PLD accepted count, even for rows of a PLD proposal that were never verified ("shadow" outcomes known after later commits), since both the proposal and the emitted tokens are history.
  * Not allowed, as before: DFlash n or T beyond the stop row, measured cycle times, unverified DFlash drafts.
* **C3.** The verifier must be told q = δ for a PLD round. It must not read the walk's `qtok` rows, which belong to the discarded DFlash drafts. That is one graph-key bit (PLD / one-hot verify), the same accept kernel family as MTP with M1 off.
* **Lemma 2 (fresh uniforms).**
  * A PLD round draws no draft uniforms. Its verifier uniforms V, W, B are keyed by position exactly as in a DFlash round.
  * The DFlash walk of the discarded block has already used U at positions P + 1.. . Those draws influence nothing in G_{P'}, because the choice did not look at them (C1 above).
  * So the next cycle's uniforms are fresh, as in the A3 argument.
  * The query skip is also safe. Whether the query runs in this graph or as a separate launch, the walk's draws are the same function of (seed, position).
* **Penalties.** Row i's penalty counts include d_<i, as in M1 `sample_rows`. For PLD rows the d_<i are the copied tokens, which the deterministic path already handles (Q5 sampled gates with penalties).
* **Seeds.** Same seed + same policy gives the same output (the policy is deterministic). Turning PLD on or off gives a different, equally distributed stream, as changing k does today.

**Verdict: choosing PLD or DFlash per cycle from the token history keeps sampling exact,** provided that (a) the choice and the PLD width use only the history, request parameters, C2-type state and at most q_1 as a whole, and (b) PLD rows are verified with the one-hot rule. Gate it with the A3 synthetic seam: production verify, with the selection rule simulated as a history function. Add an end-to-end chi-square set on a copy-heavy prompt, plus a negative control: "choose PLD iff pld_1 == d_1" must be detected.

## 6. What this study cannot see

1. **Qwen4's own acceptance of copied drafts.** These are Claude's outputs. A copy span accepted here is accepted by Qwen4 only if Qwen4 would have emitted the same tokens. For re-emitted file content in Edit `old_string` / `new_string` this is likely, because copying is what the task is. For Bash and prose it is less certain. Sampled beta is a free parameter (0.8 - 1.0).
2. **DFlash's own acceptance in copy spans** (indep against corr). The gain range above is mostly this uncertainty. The p0 prompt (repetitive, 5.1 tokens per cycle) is the pessimistic anchor. Recipe code (3.2) is the optimistic one.
3. **Context length and compaction.** No compaction is modelled. A real agent context is capped (and compacted), which would shorten the far matches (the 131K window still keeps 0.537 of the 0.546 coverage).
4. **Mix.** The sample was chosen for edits. Thinking was redacted in the source, so thinking-heavy Qwen4 traffic gains less (section 3.4).
5. **T > 8.** It is not modelled. 70 % of the L >= 12 hits reach the cap of 7.

## 7. Recommendation and estimated gain

* **Build it, gated by measurement on the box first.**
* Central estimates for edit-heavy agent sessions, token-weighted (midpoint of the indep and corr scenarios):
  * **greedy about +11 %** (edit +10 %, bash +13 %, prose +1 %, thinking +1 %);
  * **sampled about +5 %** at beta 0.9 (edit +4 %, bash +8 %, prose 0 %, thinking 0 %).
* For a thinking-heavy mix: greedy about +6 %, sampled about +3 %.
* Ranges: greedy +6 .. +16.5 %, sampled 0 .. +11 % (+20 % at beta 1).
* The third-party rule (n >= 4, window 8,192) would leave about half of the gain unused and can lose under sampling. Use the whole context and the L >= 12 gate.

Steps:
1. **P0, shadow statistics (0.5 d, zero risk).**
   * Host lookup in the server's request loop, logging only.
   * Per cycle: hit, L, m, the shadow accepted count (computed after the next commits), DFlash's real accepted count, the class (inside a tool-call parameter or not).
   * Run on `bench_realistic` and on a copy-heavy editing set of our own.
   * This replaces the indep / corr assumption with a measurement and gives the real beta.
   * Kill criterion: in-span PLD tokens per round no more than DFlash's own tokens per cycle in the same spans + 1.5, or projected gain < +3 % greedy on the editing set.
2. **P1, greedy PLD (about 2 d).** Lookup, H2D drafts, the T = 7 / 8 graphs at kq 5, the L gate, the query-skip flag. Gates: `a2_gates.py exact` with PLD forced on / off, `s2_gates.py exact`, Q5 G3, S4 serve (restored == cold, with the lookup index rebuilt from the restored prompt), 4-slot.
3. **P2, sampled PLD (about 2 d).**
   * The one-hot verify key and the selection rule as above.
   * A3 seam extension: a deterministic proposal plus the history rule.
   * Negative control: agreement-based selection, which must be detected.
   * e2e chi-square on a copy-heavy prompt, seeds.

## 8. Implementation sketch for `csrc/engine_q4m`

* **Host lookup, per slot** (new header, for example `pld_lookup.hpp`, host only):
  * A hash map from the 4-gram to its most recent end position, plus 5- and 6-gram maps, or a single map with a rolling hash and verification against the token array. O(1) per committed token.
  * The lookup itself: hash of the last 6 / 5 / 4 / 3 tokens, then a backward compare up to 64 tokens for L.
  * It runs after the cycle's one `cudaStreamSynchronize`, in the same host gap where `df_policy_n` already runs. Cost: microseconds. **No new sync.**
  * Memory about 16 - 24 B per context token per map. At 524K context with 4 slots, that is tens of MB on the host.
  * The index covers prompt + output, built incrementally during prefill chunks (prompt tokens are known up front, so it is built on the host while the GPU runs prefill).
* **Draft source.**
  * On a PLD cycle, the host writes up to 7 tokens into a pinned buffer.
  * One `cudaMemcpyAsync` H2D into the device draft slots (the rows the verify reads as drafts), enqueued on the engine stream before the graph launch. It is ordered by the stream, with no host wait.
  * The DFlash drafts the previous graph left there are overwritten. The verify / accept / commit kernels are unchanged.
* **Graph keys.**
  * Today: `4096 + T + (kq != T - 1 ? 16 kq : 0) + vb + 2048 sampled + 65536 skip` (`dflash_q4m.cpp:785`).
  * PLD needs (T = 2..8, kq 5) with T - 1 > kq allowed, so T = 7, 8 at kq 5 are new keys; plus a PLD bit (sampled: one-hot verify, `qtok` not read); plus the query-skip variant (the existing `D.skip` bit or a new one).
  * Warm-up captures T = 2..8 x {PLD, DFlash} x {query, skip} x {greedy, sampled} x {screened, unscreened} per slot, about 4x A2 + A3's count. Check the start-up time (A3 was ready in 49 s).
* **Adaptive width.**
  * On a DFlash cycle, A2 / A3 are unchanged.
  * On a PLD cycle, T = 1 + min(m, 7), with no confidence product (it does not exist for PLD rows).
  * After a PLD cycle, the next DFlash width comes, as always, from the walk of the block queried at the end of the PLD cycle, a function of the next block only (A3 C2: no state). If the query was skipped, the fallback query launch produces that block.
* **Drafter state.**
  * The DFlash context step absorbs the committed rows' taps exactly as after a DFlash round (the taps are from verify rows of the actually emitted tokens).
  * **Check the invariant "kq >= T_prev - 1"** (`dflash_q4m.cpp:763`, plan 7.1 note) for T_prev = 8 with kq 5. Either prove that `df_attn_part` never reads context-step rows of rejected PLD drafts beyond `pos0 + rows - 1`, or run the query at kq = T_prev - 1 after a PLD round.
* **Screening head (SH2).** PLD rows are ordinary verify rows: screened under the same routing (greedy / top_k / min_p). The screened and unscreened key bits apply unchanged.
* **Sampled verification.** PLD cycles use the one-hot accept path, the M1-off deterministic rule. DFlash cycles keep `qtok`. Penalty counts over d_<i work as in M1.
* **Prefix cache (S4).**
  * The ring holds committed rows only, and the lookup index is host data derived from tokens. A restored request rebuilds the index from its prompt tokens during the restore (or keeps a per-entry copy). Output is unchanged either way, because the index is a function of the tokens.
  * S4's "cycle counts cached == cold" still holds: the PLD decisions are history functions.
* **Concurrency.** DFlash and PLD run single-stream, as today. A batched MTP cycle could also take PLD drafts per slot later, but that is not part of this proposal.
* **Host launch-ahead** (P2 fix 4, +0.9 %) still conflicts: it needs the drafts on the device without a host step. As in the ferrite study, PLD is worth far more.

## 9. Reproduction (CPU)

The scripts were throwaway, in the session scratchpad, not in the repo:
* selection by Edit / Write count;
* reconstruction + tokenization;
* the per-position lookup (n 3..6, most recent occurrence, m, a, L, distance);
* the coverage walk;
* the Monte Carlo policy simulator with the cost model of 1.4;
* the cross-fitted EV calibration.

The token streams and per-position lookup files were deleted after the run. Only the aggregate tables above were kept.
