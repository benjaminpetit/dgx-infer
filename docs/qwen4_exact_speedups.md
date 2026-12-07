# Qwen4-35B-A3B: exact speed-ups for the DFlash cycle (desk study, CPU only)

Date 2026-12-06. Author: Claude Opus 5.5 (research agent). No code changed, no GPU used. Repo `main` at d9d99f5.

**Owner rule applied to every idea.** Greedy output must stay bitwise equal to non-speculative decode of the reference numerics. Sampled output must keep the exact distribution. The reference numerics are: MXFP8 W8A8 GDN and attention projections, BF16 HC, shared expert, router, indexer and lm_head, NVFP4 W4A4 routed experts, bf16 KV. Allowed changes:
* anything that only changes proposals;
* scheduling, overlap and host work;
* kernels whose per-row arithmetic is unchanged (bitwise, as in Q10 and SH);
* prefill and the prefix cache.

Excluded, because they change target outputs: FP8 verifier head (recipe T34/T47), NVFP4 or FP8 GDN, shared-expert or QSA weights (T55b/T62b), Marlin W4A16 experts (T65b; BF16 activations instead of the reference's A4 quantiser), FP8 KV.

**Where each number comes from:**
* **[P1]** `docs/qwen4_profile.md`. It is older than Q10, SH and S2. Its bytes are still valid, because the kernels read the same weights. Its times are stale for MoE down, top-k, out_proj, o_proj and QSA rows.
* **[Q10]** `docs/qwen4_results.md` Q10.4/Q10.5, the per-kernel nsys times after the multi-row kernel work.
* **[SH]** the speed hunt.
* **[S2]** the DFlash cycle breakdown, S2.4/S2.8.
* **[est]** my own arithmetic.

`docs/qwen4_profile2.md` (running now) should replace every [P1] time; section 6 lists what to read from it.

## 1. Baseline (the numbers everything below is measured against)

* DFlash k = 3, FP8 W8A16 drafter, ordered 65,536-row draft head, solo greedy [S2.8]:
  * speed: strata128 / strata8k **88.2 / 84.1 tok/s** (mean 86.2);
  * cycle: **29.7 / 30.6 ms**, mean C0 = 30.15 ms;
  * tokens per round: Strata mean **2.586** (2.62 strata128); p-set 2.84.
* Cycle split from the skip masks, strata128 [S2.4]:
  * 29.62 ms in total;
  * everything but the drafter skipped: **26.47 ms** for verify + accept + replay + commit + sync + launch.
  * The skip run has garbage drafts, so every cycle is a full reject with maximum replay. That biases the 26.47 up by 0.3 - 0.5 ms. So the real non-drafter part is **about 26.0 - 26.2 ms**, and the drafter is **about 3.4 - 3.6 ms** (the doc's 3.2 is a lower bound).
* The verify phase alone at T = 4 (nsys, graph + PDL, 128 context) is **25.37 ms** [Q10.5]. That leaves about 0.7 - 0.8 ms for accept / replay / commit (0.68 at T = 4 with a partial accept [P1]) plus the host sync and relaunch (about 0.3 - 0.35 ms [P1 section 5]).
* **Conversion used in every gain below:** saving Δ ms per cycle gives tok/s = 86.2 x 30.15 / (30.15 - Δ). So 0.3 ms is +0.9 tok/s (+1.0 %), 0.5 ms is +1.4 (+1.7 %) and 1.0 ms is +2.9 (+3.4 %). An acceptance change of Δa tokens per round gives 86.2 x Δa / 2.586 (+0.1 tok/round is +3.3 tok/s, +3.9 %).

## 2. Roofline: bytes per verify cycle at T = 4 against bandwidth

Bytes come from ncu cold-L2 fills [P1 2.3 / 2.4]. No kernel reads more than its weight bytes, within 1 - 5 %, so every remaining gap is time efficiency, not extra traffic. Union = 21.2 distinct experts per layer at T = 4. B = 238.4 GB/s is our measured practical GEMV bandwidth (`lm_head` gets 229 - 231). The recipe's 250 GB/s is a copy figure; at 250 every floor below shrinks by 4.6 %.

| class (T = 4, 128 ctx) | MB per verify | floor ms @238.4 | measured ms (source) | gap ms |
|---|---|---|---|---|
| lm_head (1, shared by the rows) | 1,018 | 4.27 | 4.45 [P1] | 0.18 |
| GDN in-proj qkv/z/b/a (30) | 792 (+45 written) | 3.51 | 3.69 [P1] | 0.18 |
| GDN out_proj + `rgnorm_rows` (30) | 273 | 1.14 | (53.1 + 8.6) x 30 = 1.85 [Q10] | **0.71** |
| GDN conv + recurrence (30; state 2.2 MB read + 2.1 MB written) | 129 | 0.54 | 0.72 [P1] | 0.18 |
| HC down + up/mix (81 pairs, 1.38 waves) | 705 | 2.96 | (14.3 + 28.7) x 81 = 3.48 [Q10] | **0.52** |
| router + shared gate (40) | 48 | 0.20 | 0.16 [P1] | ~0 |
| MoE gate/up, shared + union (40) | 1,160 | 4.88 | 134.6 x 40 = 5.38 [Q10] | **0.50** |
| MoE down + combine (40) | 580 | 2.44 | 84.3 x 40 = 3.37 [Q10] | **0.93** |
| MoE top-k + union (40; no bytes) | 0 | ~0.05 | 6.7 x 40 = 0.27 [Q10] | 0.22 |
| QSA in-proj (10) | 222 | 0.93 | 1.05 [P1] | 0.12 |
| QSA o_proj + `rquant_rows` (10) | 89 | 0.37 | (54.9 + 8.6) x 10 = 0.64 [Q10] | 0.26 |
| QSA rows: prep / select / split / combine (lanes, SH.5) | ~2 at 128; ~45 at 8K | ~0 / 0.19 | ~0.3 at 128 [est from P1 + SH.5]; about +0.9 at 8K [S2: 30.6 - 29.7] | 0.3 / ~0.9 |
| PLE GEMV, embed, control | 42 | 0.18 | ~0.35 [P1] | ~0.15 |
| **verify sum** | **~5,290** | **22.2** | 25.7 summed (25.37 real, PDL overlap) | **~3.2** |

Outside the verify:

| item | bytes | floor | measured | gap |
|---|---|---|---|---|
| accept + GDN replay + commit (replay 30 x 21.7 us after a partial accept; 65.6 % of k = 3 cycles are partial, since P(all 3 accepted) = 0.344 [S2.3]) | 129 MB per partial cycle | 0 if the replay is folded into the next verify (idea 4); 0.54 ms as a separate pass | ~0.68 [P1] | ~0.5 - 0.7 |
| host: D2H `SpecDev` copy + stream sync + C++ runner + next graph launch | - | 0 (launch-ahead) | ~0.31 - 0.35 [P1 section 5, MTP era] | ~0.3 |
| drafter: FP8 layers 235 MB + context step 26 MB + head 268 MB (BF16, 65,536 rows) + ring 10.5 MB + tap HC recompute 43 MB | **583 MB** | **2.45** | 3.4 - 3.6 [S2, bias corrected] | **~1.0** (drafter kernels were never profiled) |

**Floor of the whole cycle with today's formats:**
* 22.2 (verify) + 0 (replay folded) + 0 (sync hidden) + 2.45 (drafter) = **24.65 ms**, against 29.6 - 30.15 measured. **We are at 82 % of the roofline; the gap is about 5 - 5.5 ms per cycle.**
* About 3.2 ms of the gap is verify kernel efficiency (MoE 1.65, GDN / QSA output projections 0.97, HC 0.52, rest about 0.6).
* About 1.0 ms is the drafter (efficiency, not bytes).
* About 0.7 ms is replay and the host.

With proposal-only drafter byte cuts the drafter floor drops:
* FP8 head: 583 - 134 = 449 MB, 1.88 ms;
* also an NVFP4 drafter MLP and fc: about 350 MB, 1.47 ms.

The cycle floor is then **24.1 / 23.7 ms** (23.0 / 22.6 at 250 GB/s).

Per-row marginal cost (relevant for k): measured 2.0 ms per extra verify row (T 2 -> 4: 21.29 -> 25.37; T 4 -> 8: 1.96 ms per row [Q10]). The byte floor per extra row is only **about 0.9 - 1.0 ms**:
* the union grows by about 3 experts per layer per row, 3 x 1.76 MB x 40 = 211 MB = 0.89 ms;
* plus the attention row and GDN rows.

So half of every extra row's cost is multi-row kernel inefficiency. That is why k = 3 is the optimum today and why ideas 2, 3 and 7 also make ideas 1 and 11 pay more.

## 3. Ranked top 10

Gains use C0 = 30.15 ms and 86.2 tok/s from section 1. All verify-kernel ideas follow the Q10 contract: per (expert, row) and per output, the same products in the same order with the same reduction tree. They are gated by Q5 G1/G2 (rows T = 2..8 bitwise == T = 1, 336 cases), Q5 G3 (spec == fast, 105 cases) and `s2_gates.py exact` (117 cases) with `DGXI_SPEC_DRAFTER=dflash`. Ideas that change proposals only are gated by G3 plus `s2_gates.py acc` (tokens per round must not fall).

| # | idea | Δ ms / cycle | tok/s (Strata greedy, solo) | effort | risk |
|---|---|---|---|---|---|
| 1 | Adaptive verify width per cycle from the drafter's own confidence (drop weak trailing rows, extend to k = 4 - 5 when confident) | -0.2 net, plus about +0.09 tok/round | **+2 - 6 %** (about 88 - 91) | S - M | medium (calibration) |
| 2 | Multi-row MoE down + gate/up + top-k/union to about 90 % of their floor | -1.0 to -1.2 | +3.4 - 4.1 % (89 - 89.7) | M - L | medium (Q10 already took the easy part) |
| 3 | Fold `rgnorm_rows` / `rquant_rows` into the producers; fix `rgemv<4096,T>` | -0.6 | +2.0 % (87.9) | M | low - medium |
| 4 | Lazy GDN replay folded into the next verify's recurrence | -0.4 | +1.3 % (87.3) | M | medium (state bookkeeping) |
| 5 | FP8 copy of the DFlash draft head (65,536 rows, or 98,304 for more acceptance) | -0.55 (65K); or -0.27 plus about +0.02 - 0.05 tok/round (98K) | +1.9 % (87.8); 98K +1.5 - 2.5 % | S | low (proposals only) |
| 6 | Drafter kernel efficiency (profile first) + NVFP4 W4A16 drafter MLP / fc | -0.5 (efficiency) -0.4 (bytes) | +1.7 % / +1.3 %, about +3 % together | M | low for exactness, medium for acceptance |
| 7 | HC rows: remove the 1.38-wave tail by a grid change (not register caps) | -0.3 | +1.0 % | M | medium (Q10's attempt spilled) |
| 8 | Host launch-ahead: enqueue cycle N + 1 before reading cycle N | -0.3 | +1.0 % | M | medium (PLE disk staging, stop handling) |
| 9 | Long-context QSA: lanes for the long-select variant and prep lanes across rows | 128 ctx 0; 8K about -0.3; 100K about -6 [est] | 100K: about +15 - 18 %; 8K +1 % | S - M | low |
| 10 | Tap hook instead of the recompute (zero-touch duplicate HC) | -0.2 | +0.7 % | S | low (owner rule only) |

Below the cut-off:
* idea 11: larger k after ideas 2, 3 and 7;
* idea 12: a better draft-order corpus;
* idea 13: prefill HC fusion (TTFT only);
* idea 14: tree verify (L effort, GDN state branching makes it costly).

Ideas 2 - 10 are largely additive: about -4.3 ms in total. Section 5 has the combined arithmetic.

### Idea 1: adaptive verify width (plan S6 item 3)

**What.** The DFlash drafter has already produced all k drafts and their scores before the host sync, so the next T can be chosen from the drafts' confidence at no extra cost. Drop row 3 (or rows 2 - 3) when the product of draft probabilities is low; run k = 4 - 5 (graph keys 4096 + T already exist per T, and k up to 7 fits solo) when it is high.

**Why exact.**
* The emitted greedy tokens do not depend on T (G3 tests every K).
* Sampled: the number of proposals is a function of drafter state only, never of the target's draws, so the speculative-sampling proof holds per cycle. The block verifier of S3 must take a per-cycle k (check this in S3).

**Arithmetic [est].**
* A verify row costs 2.0 ms [Q10]. The average cost per token is 30.15 / 2.586 = 11.7 ms. A row is worth keeping when its conditional acceptance is above 2.0 / 11.7 = 0.17.
* Position 3 averages P(acc ≥ 3) = 0.344 [S2.3]. Assume a bottom-40 % confidence bucket at about 0.12: dropping it saves 0.4 x 2.0 = 0.8 ms and loses 0.4 x 0.12 = 0.05 tokens.
* Assume a top-30 % bucket with P(acc 4 | high) about 0.45: extending it adds 0.3 x 2.0 = 0.6 ms and 0.135 tokens.
* Net: 2.67 tokens / 29.95 ms = 89.2 tok/s by the 2.586 / 30.15 scale, against 86.2 (+3.5 %). The range is 2 - 6 % depending on how sharp the calibration is.
* For contrast, MTP's confidence gate only tied because a skipped chain step still cost 0.5 - 0.8 ms (SH.4/SH.6). Here a dropped row costs nothing.

**Gate.**
* G3 and `s2_gates.py exact` with the adaptive policy on.
* Acceptance and tok/s on Strata, the p-set and the recipe `quick` set.
* First an offline check (CPU, no GPU): the S2 dumps (`docs/s2/`, `cand_val` / `scores` per round) give conditional acceptance per confidence bucket and per position. That decides the thresholds before any engine work.

**Effort / risk.** S - M. The thresholds need recalibrating after ideas 2, 3 and 7, because they lower the row cost and so the 0.17 break-even.

### Idea 2: multi-row MoE to its floor

**What.** Close the gaps of three kernels:
* `rmoe_down_nv_kernel<TT>`: 84.3 us against a 61 us floor at T = 4, 0.93 ms per verify;
* `rmoe_gate_up<0,4>`: 134.6 against 122 us, 0.50 ms;
* fused top-k + union: 6.7 us x 40 = 0.27 ms of pure latency.

Q10.6's untried list:
* three weight buffers in flight;
* the expert groups of one output row split over two warps, reduced with the same butterfly order;
* gate and up of the union read in one pass over all T columns;
* top-k + union overlapped with the gate/up prologue under PDL (the union is needed only for the expert loop, not for the weight prefetch of the shared expert).

**Why exact.** Each (expert, row) dot product keeps its products and its 4-step butterfly. The shared-expert / combine order is unchanged. That is the Q10 contract, checked by G1/G2.

**Arithmetic.** Gap 1.70 ms (section 2). Reaching 90 % of B on both kernels and halving the top-k latency gives about 1.0 - 1.2 ms, so 86.2 x 30.15 / 29.0 = 89.6 (+4 %). The marginal row cost also falls by about 0.4 ms, which makes idea 1 pay more. At N = 4 the batched cycle (MoE 42 % of 42 ms [SH.6]) gains about 3 ms.

**Gate.** G1/G2, G3, `s2_gates.py exact`, plus `q4m_conc_engine.py greedy` because the batched cycle shares the kernels. Effort M - L.

### Idea 3: GDN out_proj / QSA o_proj rows

**What.**
* Move the gated RMSNorm + MXFP8 activation qdq into the producer kernels: the GDN recurrence epilogue (per value head) and the attention combine.
* Remove the 40 extra launches (+8.6 us each).
* Retune `rgemv<4096,4>`, which sits at 53 - 55 us against a 37 - 38 us floor [Q10].

**Why exact.** The same expressions, with the norm's fp32 reduction tree copied exactly from `rgnorm_rows` / `rquant_rows`. Bitwise, gated by G1/G2. Effort M.

**Arithmetic.** Gap 0.71 + 0.26 = 0.97 ms. Realistic 0.6 ms: 86.2 x 30.15 / 29.55 = 87.95 (+2 %).

### Idea 4: lazy GDN replay

**What.**
* Today: after a partial accept, 30 `rgdn_rec` launches re-run the c committed rows from the old state Sa (`spec.cpp:550-577`, `dflash_q4m.cpp` same). That is 2.2 MB read + 2.1 MB written per layer, 129 MB and about 0.65 ms; a full accept still costs 30 no-op launches of 3.5 us.
* Proposal: keep the committed rows' conv outputs and `ba` (double-buffer `S.g_conv` / `S.g_ba` across cycles) and let the next verify's recurrence start from Sa, run the c carried rows, then its own T rows.
* The state is in registers either way, so the carried rows add only latency (about 3 us per row), not bytes. The conv history commit stays as it is.

**Why exact.** The same per-row fp32 update in the same order from the same starting state; only the kernel boundary moves.

**Arithmetic.** 0.656 x 0.65 ms saved, minus about 0.2 ms of extra serial rows, plus about 0.1 ms of no-op launches on full accepts: **about 0.35 - 0.45 ms**, +1.2 - 1.5 %.

**Gate.** G1/G2 (partial accepts at every T), G3, conc greedy, and the snapshot / restore gates of Q8b. The pending replay must be flushed before any snapshot, slot swap, batched cycle or sequence end. The flush is a one-off `rgdn_rec` call, exactly today's kernel.

**Risk.** Medium: the bookkeeping across `slots.cpp` swaps and the prefix cache.

### Idea 5: FP8 draft head

**What.** The DFlash head is 268 MB in BF16 at 65,536 rows, the largest drafter item [S2.4]. Quantise a copy at load to e4m3 with ue8m0 scales per 32, as already done for the other drafter matrices (`df_quant_kernel`, `df_gemv` W8A16).

**Why exact.** Proposals only.

**Arithmetic.**
* 134 MB saved at B is 0.56 ms: 86.2 x 30.15 / 29.6 = 87.8 (+1.9 %).
* Variant: 98,304 FP8 rows (201 MB) saves 0.28 ms. It should also gain acceptance: the recipe measured -1.8 pp per proposal at 65K against 98K (T51b); ours measured +0.013 (Strata) and +0.066 (p-set) tokens per round for the full head against 65K [S2.3].
* Both are worth measuring. S2 showed FP8 drafter weights left acceptance unchanged (2.586 against 2.593).

**Gate.** `s2_gates.py acc`: tokens per round ≥ the BF16-head value minus 1 SE; G3. Effort S.

### Idea 6: drafter kernels and drafter bytes

**What.** The drafter runs in 3.4 - 3.6 ms for 583 MB, so it reaches about 70 % of B. Its kernels were never profiled. Candidates:
* the 5 query layers measured 1.5 ms for 235 MB, i.e. 66 % of B [S2.4];
* the 17-chunk attention + combine;
* the two-stage top-16;
* the one-block selector walk;
* the about 70 launches.

Separately, NVFP4 W4A16 for the drafter MLP and `fc` (about 190 MB FP8 down to about 95 MB; recipe T46 / T47 did the same) is a proposals-only byte cut.

**Why exact.** Proposals only. Even approximate drafter kernels are allowed; only acceptance moves.

**Arithmetic.** Efficiency to about 85 % gives about -0.5 ms (+1.7 %). NVFP4 MLP / fc gives -0.4 ms (+1.3 %) if acceptance holds within 1 pp.

**Gate.** `s2_gates.py acc` and `cmp` (agreement against the CPU reference as a report), G3. Effort M.

### Idea 7: HC wave tail

**What.** `rhc_down` uses 132 CTAs and `rhc_up_mix` 128, at 107 / 125 registers, so 2 CTAs fit per SM on 48 SMs: 1.38 waves. The tail is still there: the code is unchanged (`spec_hc.cu:12,69`, `__launch_bounds__(256)`) and Q10's `(256,3)` variant spilled and was reverted. Change the grid instead: about 96 CTAs, each covering more output columns (8 to 11 warps' worth), or split the T rows over `blockIdx.z` with weights re-read from L2. Do not change the register cap.

**Why exact.** Each output's dot product and its warp reduction stay as they are; only the CTA-to-column mapping changes.

**Arithmetic.** Gap 0.52 ms (43.0 against 36.6 us x 81). Realistic 0.3 ms, +1 %; at T = 8 (batched N = 4) about +1 ms.

**Gate.** G1/G2. Effort M.

### Idea 8: host launch-ahead

**What.** Today `df_cycle` launches the graph, copies `SpecDev` back and calls `cudaStreamSynchronize` every cycle (`dflash_q4m.cpp:631-636`). With DFlash the next verify needs nothing from the host: the drafts and the position live on the device, k is fixed, and `conf_tau` is a constant 0, so its per-cycle H2D copy can go. Enqueue cycle N + 1 right after N and read N's double-buffered result while N + 1 runs.

Three complications:
1. **PLE disk mode** stages the n-gram rows of the verify tokens from the host after launch (`ple_spec_stage`, `ple_early_issue`). Either stage cycle N + 1's rows from a device-side gather (pinned host row cache), or keep this for resident PLE only.
2. **Short / long select graph choice** by position: use the host bound pos + 2T.
3. **Stop at EOS / max_tokens:** cycle N + 1 must not leave visible state. The request ends anyway; only a prefix-cache snapshot of the final state must use the pre-N+1 state. Take snapshots before the extra cycle or discard it; it costs one wasted cycle per request, about 0.4 % of a 256-token answer.

**Why exact.** Scheduling only.

**Arithmetic.** The measured gap was 0.31 ms median [P1 section 5, MTP-era server]: +1.0 %. Graph upload / launch time of the larger DFlash graph is unmeasured.

**Gate.** G3, the serve gates G1 - G4 (`q4m_conc_serve.py`) with stops and cancels, and the Q8b restore == cold gate. Effort M.

### Idea 9: long-context QSA rows

**What.** SH.5 lanes only cover the short-select graph variant (sequences under 65,512 rows: `spec.cpp:325`, `!sel_needs_long()`), and prep stays one launch per row. "QSA rows in one launch" (profile fix 2) is therefore only partly done.

At 100K the long-select kernel runs per row, about 2.5 ms per row at T = 4, so about +10 ms per cycle [dflash plan 4.5, est]. Needed:
* a score workspace per lane for the long select;
* prep lanes across the rows of one sequence (compressed key in a second pass).

**Why exact.** The SH.5 argument: a row reads only cache rows at or below its position.

**Arithmetic.** At 100K the cycle goes from about 40 to about 34 ms: 2.9 tokens / 34 ms = 85 against 72 tok/s [est]. That matters for the owner's Claude Code workload with 30 - 100K contexts. At 8K about -0.3 ms (+1 %).

**Gate.** G1/G2, G6 (short == long graphs), needles. Effort S - M.

### Idea 10: tap hook

**What.** `df_launch_verify` runs a duplicate `rhc_down` + `rhc_up_mix` for 5 layers to get the tap rows (43 MB of HC weights, 10 launches). A copy of `B.bi` at those layers (plan S6 item 4) removes it.

**Why exact.** It copies the same values.

**Arithmetic.** About 0.2 ms, +0.7 %. The S2 skip run measured "within noise", so the floor of the saving is 0.

**Gate.** `s2_gates.py exact`. Owner decision: it touches the duplicated verify launcher, which is allowed, not the shared path. Effort S.

### Below the cut-off

* **11. Larger k once rows are cheap.** After ideas 2, 3 and 7 the marginal row is about 1.2 - 1.4 ms instead of 2.0, so a fixed k = 4 may beat k = 3: position 4 needs P(acc ≥ 4) > 1.3 / 11.7 = 0.11. Re-measure; it merges with idea 1.
* **12. Draft-order corpus.** 100x larger and mixed (SH.9 item 7) for the 65,536-row DFlash head. Proposals only, data only.
* **13. Prefill HC rms fusion.** 5 - 12 % of prefill [P1 section 4]. TTFT only.
* **14. Tree verify.** Top-2 at position 1 inside T = 4. Exact, but the GDN state has to branch. L effort.
* **15. Cleanup.** Remove the per-cycle `conf_tau` H2D copy (part of idea 8).

### Already planned (not ranked, but they dominate the recipe comparison)

* **S3, sampled DFlash with block verification.** Distribution-exact. Today sampled requests use MTP: 56 / 67 against 71 / 98 tok/s greedy on prose / code [S2.6]. The recipe's agent bench (103.3) is sampled, so S3 is worth more on that bench than all of section 3 together.
* **S5, DFlash per slot / batched.**

## 4. What section 3 adds up to

Ideas 2 - 10 (verify efficiency, replay, host, drafter) at realistic values:
* verify 25.37 -> about 23.6 ms (-1.1 MoE, -0.6 o-proj, -0.3 HC; about 94 % of the 22.2 floor);
* replay -0.4, host -0.3;
* drafter 3.5 -> about 2.4 (FP8 head -0.55, efficiency -0.5);
* tap hook -0.2.

That is about **-4.5 ms**: cycle 30.15 -> about 25.6 ms (128 / 8K mean), **86.2 -> about 101 tok/s** Strata greedy solo. Adaptive width (idea 1, +2 - 6 %) on top gives **about 103 - 107 tok/s**.

## 5. Reachable single-stream tok/s, exactly

| scenario | cycle ms | tokens / round | tok/s |
|---|---|---|---|
| today (DFlash k = 3, FP8 drafter, head 65K) | 29.7 - 30.6 | 2.586 (Strata) | 86.2 measured |
| roofline, today's drafter formats, 238.4 GB/s | 24.65 | 2.586 | 104.9 |
| roofline, FP8 head + NVFP4 drafter MLP, 238.4 / 250 GB/s | 23.7 / 22.6 | 2.586 | 109 / 114 |
| realistic: kernels at about 94 % (section 4), no adaptive k | about 25.6 | 2.586 | about 101 |
| realistic + adaptive width | about 25.4 | about 2.65 - 2.68 | about 104 - 106 |
| agent turns (sampled), after S3, at vLLM's 2.65 tokens / round | about 25.6 | 2.65 | about 103 |

The recipe gets 103.3 on agent turns from 2.65 tokens per round / 25.65 ms. Its cycle is that short because it changed the target model (FP8 verifier head, NVFP4 GDN and shared expert, FP8 QSA, W4A16 experts). Our exact verify floor at T = 4 alone is 22.2 ms, against their whole round of 25.65. **An exact engine can match the recipe only by running at about 94 % of the roofline and landing S3 with vLLM-level acceptance.** My odds:
* about 1 in 3 for ≥ 103 on agent turns;
* about 3 in 4 for ≥ 95 Strata greedy.

The headroom above that is acceptance (adaptive k, bigger head, better taps), not bandwidth: at 2.586 tokens per round even a perfect exact engine is capped at about 105 - 114 tok/s.

## 6. What to read from the new profile (`docs/qwen4_profile2.md`) for each idea

| idea | measurement that confirms or kills it |
|---|---|
| all | Per-class table of section 2 re-measured on the DFlash T = 4 cycle (nsys critical path + ncu cold bytes) at 128 / 8K / 32K. Confirm the 5.29 GB verify bytes and the 22.2 ms floor, and replace every [P1] time. Kill a verify idea if its class gap is below 0.2 ms. |
| 1 | Marginal verify cost per row T = 3 / 4 / 5 / 6 on today's kernels; drafter confidence against acceptance (offline from `docs/s2` dumps, no GPU) |
| 2 | `rmoe_down_nv<4>` and `rmoe_gate_up<0,4>` us, % of B, achieved occupancy and stall mix; fused top-k / union us; union size per layer on DFlash drafts (it may differ from MTP's 21.2) |
| 3 | `rgnorm_rows` / `rquant_rows` us per launch and `rgemv<4096,4>` us against 38 us; whether PDL already hides the quant launches |
| 4 | accept + replay + commit ms per cycle, split by committed count c; replay kernel us; share of partial cycles under DFlash |
| 5, 6 | **Drafter per-kernel breakdown** (never measured): `df_gemv` per layer, attention chunks + combine, top-16 stages, selector, head, context step, tap copies; bytes and % of B; launch count. Kill idea 6's efficiency part if the drafter is already above 85 % of B. |
| 7 | `rhc_down` / `rhc_up_mix` us at T = 4, waves, registers; the tail share |
| 8 | Engine and server gap from graph end to next graph start under DFlash; host time of `ple_spec_stage`; DFlash graph launch time |
| 9 | QSA select / split per row at 32K (lanes) and 100K (long select, per row); prep per row |
| 10 | The duplicate `rhc` launches' time in the DFlash graph |

## 7. Status of the known open items (checked against the code)

* **HC 1.38-wave tail:** still open. `spec_hc.cu` is unchanged since the Q10 revert.
* **QSA rows in one launch:** partly done. SH.5 lanes give T prep launches + one select / split / combine launch, short-select variant only. Not done: prep across the rows of one sequence, the long-select variant (> 65,512 rows), and DFlash at long context.
* **Host launch-ahead (profile fix 9):** not done. `df_cycle` syncs every cycle.
* **Drafter kernels:** never profiled; only the S2 skip-mask breakdown exists.
