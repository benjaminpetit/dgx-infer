# Row-invariant tensor-core verify kernels: prototype and microbenchmark (step 3 of `docs/qwen4_batched_guesses.md`)

Date 2026-12-10. Base: main 67ad530. Standalone microbenchmark only; **no engine code changed**. Code: `tools/q4m_cuda/tc_rows_bench.cu` (prototypes + harness; the production `spec_moe.cu` / `spec_gemv.cu` / `spec_hc.cu` are linked unchanged as the baseline), `tools/q4m_cuda/tc_rows_extract.py` (real weights). Raw logs and the step model: `docs/qwen4_tc_rows_data/`.

## 0. Verdict

* **GO on the 1.3x criterion.** With the tensor-core (TC) prototypes, a 12-row step costs **1.13x** an 8-row step (model, section 5; 16 rows 1.23x). Per kernel, TC time at 12 rows over 8 rows: MoE 1.18 (the expert union grows 1.22x in bytes), GDN in_proj 1.01, attention in_proj 1.01, out_proj / o_proj 1.09-1.11, HC pair 1.14, lm_head 1.02. Today's kernels are 1.54x (they stop at 8 rows, so 12 rows means two launches).
* **The TC kernels are also faster at 8 rows** and as fast at T = 1. Summed kernel time per step: 33.2 ms against 38.4 ms at 8 rows (-14 %); 18.8 against 19.0 ms at T = 1. They run at 82-92 % of the byte floor at every row count. Today's kernels drop to 44-74 % at 8 rows.
* **Exactness: they can be bit-stable across row counts. Measured: 0 differing rows in every test.**
  * Instruction level: a column's MMA output is bitwise the same at all 8 column positions, with random neighbour columns. Tested for all three formats used here (`mxf4nvf4` m16n8k64 ue4m3, `mxf8f6f4` m16n8k32 ue8m0, bf16 m16n8k16), 400 trials x 16 rows each.
  * Kernel level: every row run alone (T = 1) is bitwise equal to the same row inside a batch of 2-16 rows. This holds for MoE h and Xout (42 rows), the 4 MXFP8 GEMVs (16 rows each), HC (16 rows) and lm_head.
* **The TC result differs from today's CUDA-core result**, at the last-bit level: the accumulation order and the tensor core's internal adder differ. The new numerics would need the band gate (section 4). With the recommended "RN" accumulation:
  * MoE h: 99.996 % bitwise equal.
  * MoE layer output Xout: 99.98 % equal, mean relative difference 4.6e-7.
  * MXFP8 GEMVs: 99.99-100 % equal, at most a few bf16 ulp.
  * HC output: 100.00 % equal (max 1 ulp).
  * lm_head logits: 99.98 % equal.
* **Distance from exact arithmetic is the same as today's.** Against an fp64 reference of the same quantised operands, TC and current agree with the correctly rounded value equally often:
  * routed gate/up h: 100 % for both;
  * MXFP8 GEMVs: 99.99-100 % for both;
  * lm_head: 99.98 % TC (RN) against 99.99 % current.
* **Same formats, same weights, same activation quantisers.** The MMA consumes exactly the NVFP4 codes and e4m3 block scales that `nvfp4_quant_group_codes` produces with the expert's static input scale, and exactly the MXFP8 codes and ue8m0 scales of `mxfp8_quant_lane`. Every product is exact, as it is in today's kernels; only the summation differs.
* **Caveat: the bf16 MMA's internal accumulation truncates.** The probe shows a bias of -5.8 fp32 ulp over K = 512 with the accumulator chained through the MMAs. The fix (RN mode) is to start every MMA from C = 0 and add its partial into the fp32 accumulator with an IEEE add. It costs no measurable time and removes the bias, so **RN is the recommended mode for all three formats**.
* **Recommendation:** proceed to integration (`docs/qwen4_batched_guesses.md` plan step 3 then TMAX 16), with T = 1 on the same kernels and a new band gate.
  * Effort: about 15-22 days including gates (section 6).
  * Expected c4 aggregate (model): about +13 % at 8 rows from the faster kernels alone, about +30 % with K = 2 at 12 rows.

## 1. What was built

Each prototype computes D[out_feature][row] = W[out_feature][k] · X[row][k]^T with `mma.sync`. The weights are the A operand (m16), the activation rows are the N columns (n8, up to two n8 tiles = 16 rows). Weights are repacked once at load into fragment order: a pure byte permutation, one 16-byte coalesced load per lane per k step. Per output element the k order is fixed: k steps in order, a fixed split-K with partials summed in warp order, the same code for every T. A row's output therefore depends only on its own column, never on T or on the other rows. T = 1 runs the same kernel (the other 7 columns are padding).

| prototype | format / MMA | mapping | epilogue / prologue (production arithmetic kept) |
|---|---|---|---|
| `tgu_kernel` MoE gate/up | NVFP4 W4A4, `mxf4nvf4.block_scale.scale_vec::4X` m16n8k64 | CTA = (union expert, 64 intermediate rows); warp = gate tile + up tile, 32 k64 steps; columns = rows that chose the expert | activations quantised in the CTA with the expert's gate input scale (`nvfp4_quant_group_codes`, the T = 1 quantiser); g / u = bf16(acc x alpha1), h = bf16(silu(g) x u); h requantised to NVFP4 with the down input scale in the epilogue (same function and values as `build_hs`). Shared expert: bf16 MMA, 4 fixed K quarters |
| `tdn_kernel` MoE down + combine | NVFP4 W4A4 m16n8k64; shared expert bf16 m16n8k16 | CTA = 16 output rows; warps take union experts round-robin | y = bf16(acc x alpha2), then the unchanged combine: ascending-slot weighted sum, shared expert, shared gate, HC combine into Xout |
| `tg_kernel<0>` dense W8A8 | MXFP8, `mxf8f6f4.block_scale.scale_vec::1X` m16n8k32 (byte-id selects the k step's ue8m0) | K = 2048: warp = 16 rows, all K. K = 4096 (out_proj / o_proj): fixed split-K 4 | activation codes from `mxfp8_quant_lane` (as `rquant_rows` / `rgnorm_rows`); bf16 store |
| `tg_kernel<1>` lm_head | BF16 m16n8k16 | as above | bf16 store (no argmax in the bench, either side) |
| `thc_down_kernel`, `thc_up_kernel` HC | BF16 m16n8k16 | down: CTA = (2 row tiles, stream) x 4 K quarters; up: CTA = 16 h, warp = stream group | the production RMS-norm prologue (`block_sum<256>`, same expressions: rr is bitwise equal), the production low-rank / sigmoid / 4-stream mix epilogue |

* Harness: real weights of layer 20 (256 routed NVFP4 experts, shared expert, GDN in_proj qkv + z, out_proj, attention HC) and layer 3 (attention q + k + v, o_proj). lm_head uses synthetic N(0, 0.02) weights of the real shape [248320][2048].
* Timing: random bf16 activations; 256 MiB L2 flush before every launch; CUDA events; median of 30.
* Every number includes about 3-4 us of launch and event overhead (an empty kernel measures 3.9 us), which a graph with PDL partly hides.
* Byte floor: B = 234 GB/s (profile2). The harness streams 256-262 GB/s, which is why a few cells read above 100 %.
* MoE: 6 random unions per configuration. Per-sequence expert reuse was calibrated to the measured decode unions of `docs/qwen4_batched_guesses.md` section 3:

  | rows | 1 x 1 | 1 x 2 | 1 x 4 | 4 x 2 | 4 x 3 | 4 x 4 |
  |---|---|---|---|---|---|---|
  | union, measured (study) | 8 | 12.5 | 19.6 | 43.6 | 54.8 | 63.3 |
  | union, this bench | 8 | 11.7 | 17.3 | 45.3 | 55.2 | 62.8 |

  Today's MoE kernels at 12 / 16 rows run as two launches (8 + 4, 8 + 8 rows), each with its own top-k and union.
* Box: GX10 (GB10, sm_121a). Image `vllm/vllm-openai:v0.34.0-aarch64`, nvcc `-O3 -gencode arch=compute_121a,code=sm_121a` (the engine's flags: no fast-math, fmad on).
* GPU windows ran through `tools/q4m_cuda/run_gpu_conc.sh` (flock), about 4 min of GPU time in total. The production server was not touched (it was down); no container other than my own was started or stopped.

## 2. Exactness

### 2.1 Instruction level (`probe` section)

One column of B is moved to each of the 8 n positions, with fresh random data in the other 7 columns; 400 trials. The output elements are compared bitwise with the column-0 run. Accuracy columns are measured against fp64, in fp32 ulp of the result:

| MMA | K | mismatching elements | MMA error vs fp64, max / mean / signed mean (fp32 ulp) | sequential fp32 fma (today's kernels), max / mean |
|---|---|---|---|---|
| nvf4 m16n8k64 (ue4m3 x4) | 2048 | **0 / 6400** | 4.0 / 0.13 / -0.02 | 4.0 / 0.13 |
| mxf8 m16n8k32 (ue8m0 x1) | 1024 | **0 / 6400** | 64.6 / 7.4 / +0.08 | 47.3 / 4.0 |
| bf16 m16n8k16 | 512 | **0 / 6400** | 691 / 13.3 / **-5.8** | 227 / 5.5 |

What this establishes:
* An output element depends only on its A row, its B column, their scales and its own C input. No cross-column interaction was observed on sm_121a, for any of the three kinds.
* Combined with a fixed per-element k order, the result is row-invariant by construction.
* NVFP4 products are tiny integers times scales, so the nvf4 MMA is as exact as the CUDA-core fma chain.
* For mxf8 and bf16, the tensor core's accumulation is coarser than sequential fma when C is chained through the MMAs. For bf16 it is biased towards zero, consistent with truncating alignment.

### 2.2 Kernel level

| check (raw lines in `run_rn.log`, RN mode) | result |
|---|---|
| MoE: every row alone (T = 1, its own 8-expert union, column 0 of every tile) vs the same row in batches 1x2 / 1x4 / 4x2 / 4x3 / 4x4; h of all 9 slots + Xout | **0 / 42 rows differ** (today's kernels: 0 / 42, as designed) |
| Dense MXFP8 (4 matrices): each of 16 rows alone vs T = 16 | **0 / 16** each |
| HC down + up: part (fp32) + bi, each of 16 rows alone vs T = 16 | **0 / 16** |
| lm_head: 4 rows alone vs T = 16 | **0 / 4** |

So spec == non-spec stays bitwise if T = 1 decoding uses the same kernels. Different row counts in the same launch use different template instantiations (one n tile or two); the tests above cover that case too (T = 1 runs the one-tile instantiation, T = 16 the two-tile one).

### 2.3 Difference to today's kernels and to fp64 (same quantised operands)

bf16 outputs. "equal" = fraction bitwise equal. ulp = bf16 ulp; very large ulp maxima are values that cross zero.

| quantity | TC vs current, HW accumulation | TC vs current, **RN** | current vs fp64-rounded | TC (RN) vs fp64-rounded |
|---|---|---|---|---|
| MoE h, 1.19 M values (routed + shared) | 0.9999, max 4 ulp | **0.99996**, max 18, mean rel 1.9e-8 | routed: 1.0000 | routed: **1.0000** |
| MoE layer output Xout (2.1 M) | 0.9995, mean rel 1.3e-6 | **0.9998**, mean rel 4.6e-7 | | |
| GDN in_proj qkv + z | 1.0000, max 4 | 1.0000, max 4 | 0.9999, max 1 | 0.9999 |
| attention in_proj q + k + v | 0.9999, max 36 | 1.0000, max 32 | 1.0000, max 1 | 1.0000, max 1 |
| GDN out_proj / attention o_proj | 0.9999 / 1.0000 | 0.9999 / 0.9999 | 0.9999 / 1.0000 | 0.9999 / 0.9999 |
| HC bi (after down + up + mix) | 0.9970, max 14 | **1.0000**, max 1 | | |
| HC part (fp32, before rounding) | 3.7 % bitwise; mean 18.3 fp32 ulp, signed -2.9 | 20.9 % bitwise; 7.4 ulp, signed -0.85 | 4.5 ulp, signed -0.17 | 7.4 ulp |
| lm_head logits (synthetic weights) | 0.9989, max 460 | **0.9998**, max 64 | 0.9999, max 2 | 0.9998, max 4 |

How to read it:
* The TC kernels change some last bits. With RN accumulation the changes are about 1e-4 of bf16 outputs, and the TC results sit as close to the exact value as today's.
* Neither result is "the reference": vLLM's own kernels (CUTLASS block-scaled GEMMs) sum in yet another order. The relevant test is the band gate of section 4, not bitwise equality with today's engine.
* A second run with RN on bf16 / nvf4 and HW accumulation on mxf8 (`run_rnbf.log`) matches the RN numbers for MoE / HC. Its mxf8 rows match the HW run.

## 3. Speed per kernel (us per launch, RN mode, median of 30; % of the byte floor at 234 GB/s)

MoE (one layer, gate/up + down, columns = union of the rows' experts; `run_rn.log`, per-part in `run_hw.log`):

| rows (seq x rows) | union | MB | current us (% B) | TC us (% B) | TC / current |
|---|---|---|---|---|---|
| 1 (1x1) | 8 | 20.5 | 111.1 (79) | 105.6 (83) | 0.95 |
| 2 (1x2) | 11.7 | 26.9 | 160.9 (72) | 139.3 (83) | 0.87 |
| 4 (1x4) | 17.3 | 37.0 | 234.5 (67) | 190.8 (83) | 0.81 |
| 8 (4x2) | 45.3 | 86.5 | 505.6 (73) | 439.2 (84) | 0.87 |
| 12 (4x3) | 55.2 | 103.9 | 742.0 (60) | 517.3 (86) | 0.70 |
| 16 (4x4) | 62.8 | 117.5 | 749.5 (67) | 576.2 (87) | 0.77 |

Split at 8 rows (HW run): gate/up 340 -> 296 us (72 -> 83 % B), down 162 -> 140 us (76 -> 88 %). The TC down kernel reaches 87-92 % of B at 12-16 rows: no per-(expert, row) fma chains are left.

Dense MXFP8 W8A8 (`run_rn.log`). Bytes are independent of the row count. Each cell is current / TC us:

| matrix | MB | T = 1 | 2 | 4 | 8 | 12 | 16 | TC % B at 8 / 16 |
|---|---|---|---|---|---|---|---|---|
| GDN in_proj qkv + z (12288 x 2048) | 25.9 | 116.5 / 119.6 | 119.6 / 119.7 | 122.7 / 120.6 | 124.7 / 119.6 | 252.7 / 120.6 | 244.7 / 121.7 | 93 / 91 |
| attention in_proj q + k + v (9216 x 2048) | 19.5 | 88.7 / 89.9 | 90.9 / 89.9 | 94.0 / 89.9 | 98.1 / 89.9 | 197.4 / 90.9 | 190.3 / 90.9 | 93 / 92 |
| GDN out_proj (2048 x 4096) | 8.7 | 42.8 / 45.0 | 44.9 / 44.9 | 48.0 / 44.9 | 59.2 / 44.9 | 125.8 / 50.0 | 114.6 / 50.0 | 82 / 74 |
| attention o_proj (2048 x 4096) | 8.7 | 42.8 / 45.9 | 44.9 / 45.9 | 49.0 / 45.8 | 60.2 / 45.9 | 126.8 / 50.0 | 114.5 / 50.1 | 81 / 74 |

HC pair (down + inject, then up + mix; 8.45 MB; `run_hc_rn.log`):

| T | 1 | 2 | 4 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|
| current us (% B) | 48.8 (74) | 52.9 (68) | 63.2 (57) | 81.6 (44) | 101.1 (36) | 121.4 (30) |
| TC us (% B) | 48.8 (74) | 50.9 (71) | 54.0 (67) | 61.0 (59) | 69.3 (52) | 75.5 (48) |

HC is the weakest TC kernel. Its growth with T is no longer the weight stream; it is the per-row prologue and epilogue:
* down: every CTA normalises all T rows of its stream with a block reduction (production arithmetic);
* up: per-row low-rank activation, and the 4-stream mix that reads X again.

Integration should compute rr / xn once per row (one small kernel, or fused into the previous epilogue, keeping the reduction order) instead of in all 36 CTAs; that is about -10 us per pair at 16 rows (estimate). Two attempts in this prototype (a one-pass reduction of all rows, and a 256-thread up kernel) did not help.

lm_head BF16 (1017 MB; `run_rn.log`): current 4464 / 4434 / 4466 / 8821 / 9020 us at T = 1 / 4 / 8 / 12 / 16 (two launches above 8 rows); TC 4357 / 4361 / 4370 / 4438 / 4404 us (98-100 % of B at every T).

## 4. Numerics: what must be re-validated

Changing to these kernels changes the numerics of every row, including T = 1 (non-speculative) decoding. It does not change the formats, the weights, the activation quantisers or any epilogue. Validation as at the start of the project:

1. **Band gate against vLLM** (`tools/eval/noise_band`, `docs/qwen4_results.md` Q1 / Q2 / Q5): greedy and top-logprob agreement of the new T = 1 path against vLLM must stay inside the noise band measured between vLLM's own configurations. The same Q1 / Q2 prompt sets and thresholds apply, plus long-context goldens.
   * Expected outcome: inside the band. The per-element changes are 1e-4-level last-bit flips, smaller than the order differences already present between vLLM's CUTLASS path and our CUDA-core path. Not yet measured.
2. **Re-baselined self-consistency goldens** (greedy token dumps, logits checksums) for every T = 1 test that compares against stored engine outputs.
3. **Row-invariance gates** (Q5 G1 and Q10.2 extended): verify row t == T = 1 bitwise for T = 2..16, batched and solo, MTP and DFlash rows; plus the bench's own T = 1 vs batch tests as unit tests.
4. **Accept / sampling gates unchanged** (greedy spec == non-spec, sampled distribution e2e); re-run Q9 G1-G5 because the bits of every logit change.
5. **Accumulation mode is part of the numerics.** Choose RN for all formats (recommended) before the band gate, and freeze it. HW accumulation on bf16 is measurably biased (section 2.1).

## 5. Step model and the go criterion

Covered kernels per verify step: 40 x MoE (gate/up + down), 30 x (GDN in_proj + out_proj), 10 x (attention in_proj + o_proj), 81 x HC pair, 1 x lm_head. Times are the sum of the microbenchmark medians (cold L2, including about 4 us of launch overhead each, so the absolute sums overstate an in-graph cycle; the ratios are what matter):

| rows | current covered ms | TC covered ms | TC / current |
|---|---|---|---|
| 1 | 18.95 | 18.83 | 0.99 |
| 8 (4x2) | 38.40 | 33.17 | 0.86 |
| 12 (4x3) | 61.29 (two launches) | 37.27 | 0.61 |
| 16 (4x4) | 62.66 (two launches) | 40.13 | 0.64 |

TC split at 8 -> 12 rows: MoE 17.6 -> 20.7, dense 6.3 -> 6.5, HC 4.9 -> 5.6, lm_head 4.4 -> 4.4 ms.

The rest of the step is not benchmarked here: attention / QSA lanes, GDN recurrence and conv, norms, router and top-k, PLE, accept / commit, and the MTP chain step. The model charges it 6-8 ms at 8 rows, plus 0.15-0.25 ms per added row and 0.5 ms per added batched chain step (`docs/qwen4_batched_guesses.md` section 2, profile2). `docs/qwen4_tc_rows_data/step_model.py` holds the calculation.

| | 12-row / 8-row step | 16-row / 8-row step |
|---|---|---|
| TC kernels | **1.13 - 1.14** | 1.23 - 1.24 |
| today's kernels (two launches) | 1.53 - 1.54 | |

Per kernel, TC 12 / 8: MoE 1.18, GDN in_proj 1.01, attention in_proj 1.01, out_proj 1.11, o_proj 1.09, HC 1.14, lm_head 1.02.

**Criterion (12 rows <= 1.3x 8 rows): met, GO.**

What it buys (model from `docs/qwen4_batched_guesses.md` sections 2 and 5b, c4 at short context):
* The 4x2 cycle (40.7 ms measured) scales by 39.2 / 44.4 to about 36 ms: c4 greedy 7.27 tok / 36 ms = about 202 tok/s (+13 %) with no width change. The same factor applies to every batched and solo verify with 4+ rows (solo k = 3: about -2 ms per cycle).
* c4 K = 2 at 12 rows: about 40.7 ms for 9.67 tokens greedy, i.e. about 238 tok/s (+33 % over 178.6); sampled about 223 (+32 % over 168.5).

These match the earlier estimate (+28-35 %). They are model numbers, not engine measurements.

## 6. Integration effort (estimate)

| work | days |
|---|---|
| Load-time fragment repack of w13 / w2 / shared / dense MXFP8 / HC / lm_head. It is a byte permutation of every main-model matrix used in decode: +0 bytes if the original layout is dropped, but prefill GEMMs (`pf_q4m_*`, which read the original layout) then need the repacked layout or a second copy, about 1.5 GB of the non-expert weights; the routed experts are about 18 GB, so a second copy is impossible and the prefill MoE must read the fragment order (its ldmatrix tiles can be adapted). Device repack at load, about 1-2 s | 2-3 |
| Productionise the kernels: TMAX 16 (two n tiles), segment tables, EPI_GDNCONV / EPI_COMBINE / ARGMAX epilogues in `tg_kernel`, `rgnorm` / `rquant` emitting codes, PDL, the drafter (MTP) users of `rgemv` / `rmoe` (they can keep their own numerics) | 4-6 |
| MoE: top-k / union for 16 rows (128 entries, `u_slot[128][16]`), fusing the h requant into gate/up (done here), graph keys | 2 |
| HC: hoist the per-row norm, then tune (target 70 % B at 16 rows) | 1-2 |
| T = 1 path (`fast_*.cu` decode) switched to the same kernels; delete or keep the CUDA-core kernels for A/B | 1-2 |
| TMAX 16 widening of the rest: buffers, `ATTN_LANES`, PLE rows, screening head R, graph keys (section 5b of the batched-guesses doc) | 3-5 |
| Gates: band gate vs vLLM, goldens re-baseline, row-invariance T = 1..16, Q9 serve gates, soak | 3-4 |
| **total** | **about 16-24 days** (TC kernels at TMAX 8 alone, with the band gate: about 10-12) |

Suggested order:
1. TC kernels at the current TMAX 8, with T = 1 on the same kernels, then the band gate. This alone is worth about +13 % at c4 and also speeds solo verify.
2. Then TMAX 16 and K = 2 at c4 (option b of the batched-guesses plan).

## 7. Limits

* Microbenchmark, not the engine:
  * cold L2 before every launch;
  * events instead of graph + PDL;
  * random activations;
  * one MoE / GDN / HC layer and one attention layer;
  * synthetic lm_head weights;
  * the dense in_proj omits the tiny BF16 b / a / indexer segments;
  * the GDN conv epilogue is a plain store on both sides.
* "Current" at 12 / 16 rows is two launches of today's 8-row kernels. A real TMAX 16 widening of today's kernels (two-pass row tiling inside the CTA) would read weights once and land between the 8-row time and the two-launch time. Even its ideal (8-row time) gives 1.0x per kernel, but the per-row FMA cost stays: today's 8-row MoE is already at 60-73 % of B.
* The step model's "other" share is an estimate (6-8 ms at 8 rows); the ratio moves by under 0.01 across that range.
* Numerics were compared against today's kernels and fp64 only; **the vLLM band gate has not been run** (it needs the integrated T = 1 path).
* The probe covers the three MMA kinds at one K each. Column independence is a property of the instruction, and the kernel-level tests cover the production shapes.

## 8. Reproduce

```
# box, work dir ~/src/dgx-infer-q4m-tc (copy of this branch)
python3 tools/q4m_cuda/tc_rows_extract.py ~/models/qwen4-35b-a3b-nvfp4-lil build/w        # CPU only, about 1 min, 520 MB
docker run --rm -u $(id -u):$(id -g) -v $PWD:/src -w /src --entrypoint bash vllm/vllm-openai:v0.34.0-aarch64 -c \
  "nvcc -O3 -std=c++20 -gencode arch=compute_121a,code=sm_121a -I csrc tools/q4m_cuda/tc_rows_bench.cu \
   csrc/engine_q4m/spec_moe.cu csrc/engine_q4m/spec_gemv.cu csrc/engine_q4m/spec_hc.cu -o build/tc_rows_bench"
tools/q4m_cuda/run_gpu_conc.sh tc build/tc_rows_bench build/w probe,moe,dense,hc,head 6 30 1 1   # args: sections, MoE trials, reps, RN bf16/nvf4, RN mxf8
```

Logs:
* `run_hw.log`: HW accumulation, with the probe.
* `run_rn.log`: RN accumulation.
* `run_rnbf.log`: RN bf16 / nvf4, HW mxf8.
* `run_hc_rn.log`: final HC kernels, RN.
* `smoke.log`: the first run, 1 trial, before the union calibration.

Box state: `~/src/dgx-infer-q4m-tc` (sources, `build/w` 520 MB of extracted weights, `build/tc_rows_bench`, logs). Nothing else was changed.
