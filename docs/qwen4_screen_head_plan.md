# Certified screening lm_head for the Qwen4 engine (`csrc/engine_q4m`): stage 0 design and feasibility

Status: stage 0 (design, proof, offline measurement). It changes no engine behaviour: the only code change is an env-gated dump hook, which does nothing when unset. Not merged; for owner review.
Branch: `worktree-agent-a483ac663ae973043` (based on main `7627d9a`). Box work dir: `~/src/dgx-infer-q4m-screen`. Data and logs: `build/screen/`. Full tables: `docs/screen/summary.md`.

Owner decision (2026-12-07): a lower-precision screening copy of the lm_head is acceptable only if the output is provably identical to the result of the
reference BF16 lm_head. Every logit that can influence the output must be the exact value of the BF16 path, with the same per-row arithmetic and the same summation order as today.

## Summary

* **Format: a block-scaled INT8 copy, not FP8 e4m3.** A worst-case bound adds up sum |h_k| |err_k|. The relative error of e4m3 (up to |w| / 16) is largest exactly on the large weights that dominate that sum.
  A uniform INT8 grid with one scale per 32 weights has an absolute error of at most amax_b / 254, and lm_head blocks have amax / mean|w| of about 3.
  Measured median bound E: **INT8 0.62 logits, e4m3 2.31 logits** (best e4m3 variant), with the same 0.5 GB. The INT8 bound costs a 64-term dot per row, with no extra per-element work.
* **The bound is rigorous** (section 2) and is stated against the exact float the kernel produces: ref_v = bf16_rn(the fp32 sum in the kernel's lane / `fmaf` / butterfly order).
  * My emulation of that order reproduces the kernel's own logits **bit for bit: 48 rows x 248,320 logits, 0 mismatches**.
  * The bound held on **every logit of all 6,847 real rows: 0 violations**, about 1.7 G logits per variant, 8 variants.
  * Every policy check passed:
    * the recomputed argmax equals the kernel's token;
    * the candidate set contains the exact top-20;
    * the candidate set contains every entry with a non-zero top_p weight.
  * The largest observed |ref - Q| / E is 0.22 for INT8, so the bound is about 4.5x loose but never violated.
* **Candidate sets on real data** (INT8, power-of-two scales; 4,912 decode rows (agent, thinking, code, chat, 30K context) plus 1,935 teacher-forced prompt rows). Values are median / p99 / max:

  | policy | candidate set |
  |---|---|
  | greedy | **1 / 11 / 29** |
  | top_k = 20 (the recipe: T 1.0, top_p 0.95, top_k 20) | **59 / 341 / 555** |
  | min_p 0.05 alone | 2 / 208 / 9,109 (0.03 % of rows over the cap) |
  | top_p without top_k | **no gain**: all 248,320 in 50 - 97 % of rows |
  | untruncated | **no gain**: all 248,320 in every row |

* **Estimated lm_head time** (model in section 4.3, not yet measured on hardware): **2.32 / 2.39 / 2.63 ms at T = 1 / 4 / 8, against 4.44 ms today.** This holds for greedy and for top_k sampling, with no fallback launch in the data.
  * MTP / DFlash cycle: -2.0 ms, **about +7 % greedy (strata128 89 -> about 96 tok/s) and +8 % sampled with top_k (75.7 -> about 81.7)**.
  * T = 1 decode: -2.1 ms (+12 %).
  * Memory: **+0.52 GB**.
* **Recommendation: build it, for greedy requests, sampled requests with top_k > 0 (the server default via `generation_config.json`: top_k 20) and min_p-only requests.**
  * Requests with top_p but no top_k, untruncated sampling, logprobs, and the full-logit test seams keep the BF16 head. That choice is made per request, so these requests pay nothing.
  * Untruncated sampling cannot gain without a change to the sampler (section 3.2 (d)).

## 1. What the reference computes (the float we must reproduce)

The main-model lm_head is called in four places. All use `EPI_ARGMAX` on a BF16 matrix of [V = 248,320][K = 2048], 1,017.7 MB:

| path | file | rows |
|---|---|---|
| T = 1 fast decode step | `decode_fast.cpp` `fast_launch_step` (`gemv`, `fast_gemv.cu`) | 1 |
| MTP verify | `spec.cpp:520` (`rgemv`, `spec_gemv.cu`) | T = 1 + k |
| DFlash verify | `dflash_q4m.cpp:614` (`rgemv`) | T = 1 + k |
| batched (concurrent slots) verify | `spec_batch.cpp:398` (`rgemv`) | sum of the slots' T |

Out of scope, unchanged:
* the drafters' heads (`EPI_STORE` into `mlogits` / `dflog`);
* the first token after prefill (`Engine::logits` -> `gemm_bf16`);
* the logprobs host path (`session.cpp`).

The kernel arithmetic for output row v and activation row t (`rdot_bf16` + `warp_sum`) is identical in `fast_gemv.cu` and `spec_gemv.cu`. Q5 G1 already proves that each row is bitwise the T = 1 result.

* h is the final-mixer output in bf16, staged in shared memory unchanged. W_v is the bf16 weight row.
* Lane l (0..31) owns k = 256 i + 8 l + j, with i = 0..7 as the outer loop and j = 0..7 as the inner loop. It runs `acc = fmaf(h_k, W_vk, acc)` from acc = 0, in that order, over 64 terms.
* `warp_sum` is an xor butterfly, `v += shfl_xor(v, o)` for o = 16, 8, 4, 2, 1.
* The fp32 result S_v becomes **ref_v = bf16_rn(S_v)**, which is stored. The argmax epilogue compares the **bf16-rounded** values.
  It uses strict `>` in ascending v, then reductions on (value descending, index ascending). **The greedy token is the lowest index among the maxima of the bf16 values.**

Consequences:
* Exact ties at the top occur, because ref is a bf16 with 8 significant bits. **1.34 % of the measured rows have 2 - 3 tokens tied at the maximum.** The proof must cover ties.
* The products h_k W_vk are exact in fp32 (8 x 8 significant bits). Every product passes through at most 64 + 5 = 69 roundings.

**Verified on hardware data.** A torch emulation of exactly this order (`emulate_ref` in `tools/q4m_cuda/q4m_screen_analyze.py`) was compared with the kernel's own bf16 logits, dumped from `fast_step`. Result: **48 rows x 248,320 = 11.9 M logits, 0 mismatches**.

## 2. The rigorous bound

### 2.1 Screening copy (chosen: INT8, one scale per 32 k)

W8 is stored as int8 codes q_vk in [-127, 127] with one scale s_vb per block of 32 k (64 blocks per row).
* The scale is s = 2^ceil(log2(amax_b / 127)), a ue8m0 byte in the same layout as our MXFP8 scale tensors.
* q = clamp(RN(W / s)). The division is exact because s is a power of two.
* The dequantised weight q s is exact in fp32, and so is the product h q s (8 x 8 significant bits times a power of two).
* Size: 508.6 MB + 15.9 MB = **524.5 MB**. The BF16 head stays resident.

A bf16 scale (amax / 127 rounded up) gives a bound 30 % tighter (`i8` in the tables). It costs 31.8 MB of scales instead of 15.9 MB. Both are exact.
The power-of-two variant (`i8p2`) is the choice: its candidate sets are already tiny, and it saves 0.06 ms per launch.

FP8 e4m3 (MXFP8, the format the study first proposed) was measured with four bound variants (section 4.1). Its sets are 3 - 10x larger and it fails the cap on 3 % of top_k rows at T = 4. It is rejected.

### 2.2 Notation

| symbol | meaning |
|---|---|
| D_v = sum_k h_k W_vk | the exact real dot product with the BF16 weights |
| D8_v = sum_k h_k W8_vk | the exact real dot product with the screening copy |
| Q_v | the screen kernel's fp32 value of D8_v (same lane structure, depth 69) |
| u | 2^-24 |
| gamma | 69 u / (1 - 69 u) = 4.11e-6 |
| eta | 2^-130 (covers fp32 underflow of products); the implementation adds 2^-120 to E (more conservative: covers 2 eta and the round-up arithmetic) |
| \|h_b\|_1 | the L1 norm of block b of h |

### 2.3 Lemmas and theorem

**L1 (reference accumulation).** |S_v - D_v| <= gamma sum_k |h_k W_vk| + eta.
* This is the standard recursive-summation bound (Higham, *Accuracy and Stability of Numerical Algorithms*, Lemma 3.1 / eq. 3.5). It holds for any summation tree in which every term is rounded at most 69 times.
* The products are exact.

**L2 (quantisation).** |W_vk - q_vk s_vb| <= s_vb / 2.
* Proof: RN to the integer grid. No saturation can occur, because amax / s <= 127.
* The load step checks |W - q s| <= s / 2 for every element and refuses the screen if any element fails. So the proof does not depend on how the quantiser is implemented.
* Checked offline on the real lm_head: the maximum is exactly 0.5000 s.

Hence **R_v := sum_b (s_vb / 2) |h_b|_1 >= |D_v - D8_v|**.

**L3 (screen accumulation).** |Q_v - D8_v| <= gamma A_v + eta, with A_v = sum_k |h_k| |q_vk| s_vb.

**Theorem 1.** |S_v - Q_v| <= E_v := R_v + gamma (2 A_v + R_v) + 2 eta.
* Proof: the triangle inequality, plus sum |h||W| <= A + R.
* Because |q| <= 127, A_v <= 254 R_v. So gamma (2 A + R) <= 509 gamma R = 2.1e-3 R, and the A term never has to be computed.
* The kernel computes R̂ in fp32. Its relative error is below 2^-17, and every operation runs in round-up mode (`__fmaf_ru`, `__fadd_ru`). That gives the computable bound **Ê_v = R̂_v (1 + 2^-8) + 2^-120 >= E_v**.
* Cost: one 64-term dot per output row and activation row. The 64 scales are already in registers, and the per-block |h_b|_1 are computed once per activation row into shared memory.

**Interval of the reference logit.** S_v lies in [Q_v - Ê_v, Q_v + Ê_v], and bf16_rn is monotone. So:
* **lo_v = bf16_rd(Q_v -rd Ê_v) <= ref_v <= hi_v = bf16_ru(Q_v +ru Ê_v)**, using directed fp32 operations and `__float2bfloat16_rd` / `_ru`.
* lo and hi are bf16 values.

**Non-finite inputs.** A row is flagged and takes today's full BF16 GEMV, bit for bit, if any of these holds:
* some h_k is non-finite;
* some Q_v or Ê_v is non-finite;
* |Q_v| + Ê_v > 2^126.

Otherwise every partial sum of S_v is bounded by (A + R)(1 + gamma), which is finite, so ref_v is finite. W is checked finite at load. Rows with NaN or inf therefore run exactly today's code.

### 2.4 Bound variants measured

All variants are rigorous. Results are in section 4.

| variant | screen | R | median E (logits) | kernel cost |
|---|---|---|---|---|
| `i8` | INT8, bf16 scale / 32 | sum_b (s_b / 2) \|h_b\|_1 | **0.62** | 64 FMAs per row; 31.8 MB scales |
| `i8p2` (chosen) | INT8, ue8m0 scale / 32 | same | **0.89** | 64 FMAs per row |
| `i8ideal` | INT8 | sum \|h\| \|W - W8\| exactly (not implementable) | 0.32 | floor of any worst-case INT8 bound |
| `elem` | e4m3, ue8m0 / 32 | sum \|h_k\| hu(q_k) s_b, with hu = 2^(max(E, 1) - 11) from the exponent field E of the byte | 2.31 | +1 FMA per weight per row |
| `a16` | e4m3 | A / 16 + 2^-10 sum_b s_b \|h_b\|_1 | 3.09 | +1 FMA per weight per row |
| `blkmax` | e4m3 | sum_b e_b \|h_b\|_1, e_b = the block's maximum error rounded to 2^n | 5.93 | 64 FMAs per row; +15.9 MB table |
| `rowmax` | e4m3 | \|h\|_1 max_k \|dW_k\| | 8.79 | free |
| `ideal` | e4m3 | sum \|h\| \|W - W8\| exactly | 1.12 | floor for e4m3 |

The INT8 bound, which has no per-element bookkeeping, is tighter than even the unimplementable ideal e4m3 bound.

## 3. Which logits must be recomputed exactly (per policy)

The screen gives lo_v <= ref_v <= hi_v for every v. Let H be the set of rows recomputed exactly with **today's per-row code**:
* gather the BF16 rows of H, one warp per row;
* use the lane mapping, `fmaf` order and butterfly of section 1;
* round with bf16_rn.

For v in H the value is ref_v bit for bit, because the per-row arithmetic does not depend on which other rows the launch computes. That is the property Q5 G1 relies on.

### 3.1 Greedy (argmax, ties to the lowest index)

Let M = max_v lo_v and **C_g = {v : hi_v >= M}** (note >=).

**Theorem 2.** Let v* be the reference token, the lowest index among the maxima of ref. Then:
1. every u with ref_u = ref_v* is in C_g;
2. every u outside C_g has ref_u < ref_v*.

So the lowest-index argmax of the exact values over C_g is v*.

Proof:
* Let w = argmax lo. Then ref_v* >= ref_w >= lo_w = M.
* If ref_u = ref_v*, then hi_u >= ref_u >= M, so u is in C_g.
* If u is outside C_g, then ref_u <= hi_u < M <= ref_v*.

So ties are always inside C_g, and the recompute's (value descending, index ascending) reduction picks v*.

**Greedy with penalties** (temperature 0 with repetition / presence / frequency penalties, `SAMP_F_GREEDY_PEN`):
* The sampler's per-entry expression f_v is fixed for the row: it depends on the counts, the prompt bitmap and the drafts before the row.
* f_v is built from RN divisions and multiplications by positive constants and RN subtractions, so it is monotone non-decreasing.
* Apply Theorem 2 to [f_v(lo_v), f_v(hi_v)], computed with the sampler's own expressions on the counts.

### 3.2 Feeding the unchanged sampler

The K2 sampler reads a dense bf16 row. The screen writes **-inf (bf16 0xFF80) for v outside H and the exact ref_v for v in H**. Every sampler stage handles -inf without changing anything else:
* every transform maps -inf to -inf (rep: -inf x rep; freq / pres: -inf - c; temperature: -inf / T);
* the radix histograms skip it;
* the chunk sums add expf(-inf) = +0, and s + 0 = s bit for bit.

So for each policy the only question is: **is every v outside H an entry that the reference sampler masks to -inf anyway?**

Notation:
* x_v is the processed logit (after penalties and temperature);
* [x^lo_v, x^hi_v] = [f_v(lo_v), f_v(hi_v)];
* mx = max x, which is exact because C_g is inside H;
* X = max_v x^lo_v, so mx >= X.

**(a) top_k = K > 0, with or without top_p and min_p: exact, no sampler change.**

Let L_K be the K-th largest x^lo. **H must contain C_K = {v : x^hi_v >= L_K}**, which contains C_g.

Why entries outside C_K never matter:
* The exact K-th largest value satisfies x_(K) >= L_K, because the K entries with the largest x^lo all have x >= L_K.
* So v outside C_K has x_v < x_(K): it is strictly below the K-th largest.

Consequences, one per sampler stage:
1. The top_k radix select returns the same threshold key. Such entries only add counts to bins at or below the bin of x_(K), at every pass, and the resolve (from the top) never reaches them.
2. The reference masks them with top_k.
3. The top_p mass that follows covers only the top_k survivors (`ks_p0`), and all of those are in H and exact.

Ties at x_(K) are inside C_K because of the >=. With min_p > 0, H also includes the min_p survivor set from (c). That keeps the survivor sets identical without assuming that `expf` is monotone.

**(b) top_p < 1 without top_k: exact only with a huge H, so no gain.**
* tot = sum of w_v = `__float2ull_rn(expf(x_v - mx) * 2^40)` over all survivors.
* An entry has **w_v = 0 exactly** iff expf(d_v) <= 2^-41.
* Exact exclusion rule: exclude v iff fl(x^hi_v - X) <= ln(2^-41) - 10^-3 = -28.4197. The 10^-3 slack covers the 2-ulp `expf` error.
* With that rule, tot and the mass histograms are identical. The threshold key belongs to an entry with expf(d) > 2^-41, which lies strictly above every excluded entry. So every excluded entry is masked in the reference as well.

This is exact with the unchanged sampler, but in raw logits it keeps everything within 28.4 T of the maximum. The **oracle** (exact values, no screening error) already needs:
* a median of 214,132 entries at T = 1;
* a median of 1,264 entries at T = 0.7, with p90 247,376.

So the zero-weight criterion cannot help, with any screen.

A different scheme would be needed. It would recompute a nucleus-sized H, bound tot by an interval from the screen's weight intervals, and certify that the threshold key is the same at both ends of that interval. That needs the sampler to accept an external, certified threshold (a sampler change). Its fallback rate is not measured here. Section 7 lists it as a possible follow-up for T <= 0.7 only.

**(c) min_p only: exact.**
* Keep H = {v : fl(x^hi_v - X) >= ln(min_p) - 10^-3}.
* Every excluded v has expf(d_v) < min_p, so the reference masks it.

**(d) No truncation (top_k = 0, top_p = 1, min_p = 0): no gain.**
* Z and the CDF are fp32 chunk sums of expf(x_v - mx) over all v.
* Any entry with expf(d_v) > 0 changes them: a chunk partial sum starts at 0, so even a tiny e changes it.
* The only exact exclusion is expf(d_v) == 0 in fp32. For a safe threshold d <= -104.5, an exhaustive device test of `expf` would have to confirm the 0. The documented 2-ulp bound does not prove 0 for subnormal outputs.
* **Measured: no row has any entry 104.5 below its maximum at T = 1 or T = 0.7.** So H = V in 100 % of rows, and untruncated sampling gains nothing.
* Some tail of the reference always reaches Z, so only a different algorithm, not this screen, could change this.

**(e) Logprobs, `fast_step(logits=True)`, and the full-logit gate seams** need every logit, so they use the full BF16 head.

### 3.3 Assumptions, made explicit

* The penalty and temperature expressions are monotone non-decreasing. They are RN of monotone real functions with positive constants.
* (a) - (c) do **not** assume that `expf` is monotone. Every exclusion is argued from its 2-ulp error bound (CUDA math API; we build without `--use_fast_math`). Implementation note (SH2): the exhaustive device check was not added. The min_p exclusion needs only the documented 2-ulp bound against its 1e-3 margin (expf(d) <= exp(d)(1 + 2^-22) < min_p for d < ln(min_p) - 1e-3), and the top_k exclusion does not use expf at all; the code is also more conservative than the text in the non-finite rule: a row is flagged to the full GEMV when |Q| >= 2^100 or E >= 2^100 (the plan said |Q| + E > 2^126).
* RN subtraction is monotone, which is used for d_v <= fl(x^hi_v - X).

## 4. Measurement on real data

### 4.1 Data and method

**Hook.** `DGXI_HEAD_DUMP=<file>` in `Engine::fast_step` (`decode_fast.cpp`) appends, after the step's synchronisation, the lm_head input `f.bi` and the step's bf16 logits. When the variable is unset, nothing happens.

**Driver** (`tools/q4m_cuda/q4m_screen_dump.py`, one GPU window of 2.5 min). 20 generations, T = 1 fast decode, steps sampled on the host:

| class | prompts | context | decode modes |
|---|---|---|---|
| agent | Claude-Code-style system prompt with tools, a failing-test fix, thinking on | 293 | greedy and T 1 / k 20 / p 0.95 |
| think | 4 reasoning prompts | ~50 | greedy, T1/k20/p.95 x 2, T 0.7 / p 0.9 |
| code | Rust, C++, TypeScript, Python | ~50 | mixed |
| chat | 4 prompts | ~40 | mixed |
| long | 30K tokens of Python stdlib source plus a question | 30,051 | greedy and sampled |

* 320 steps per generation (256 for long), 4,912 decode rows in total. Generations match the expected text: the agent run reasons about the failing assert; the long run names `get_platform_osx`.
* Teacher-forced rows: the last 400 prompt positions of each prompt, from the prefill kernels, 1,935 rows in total. These represent prompt-text rows. Their reference is bf16(fp32 GEMM) rather than the kernel's float, which is irrelevant for set sizes and still covered by the bound.

**Analysis** (`tools/q4m_cuda/q4m_screen_analyze.py`, CPU torch, 12 min inside my own GPU-lock window so that it could not disturb other agents' measurements):
* quantises the real lm_head;
* computes Q, E, lo and hi for every row and every v;
* checks lo <= ref <= hi;
* builds every policy's set and checks it against the exact reference.

The analysis computes Q with a BLAS GEMM (an unknown summation order), so it uses gamma_2048 = 1.2e-4 instead of 4.1e-6. That is a looser bound and is still rigorous.

Tables come from `tools/q4m_cuda/q4m_screen_summary.py`, saved in `docs/screen/summary.md`.

### 4.2 Results

**Validation:**
* Emulation of the kernel order against the kernel: 48 rows, **0 mismatching logits**.
* Bound violations: **0** for every variant, over 6,847 rows x 248,320 logits.
* Policy checks failed: **0** for every variant. The checks were: the recomputed argmax equals the kernel token, the top-20 is inside the set, and every non-zero top_p weight is inside the set.
* Largest observed |ref - Q| / E: i8 0.22, i8p2 0.17, elem 0.25, ideal (e4m3) 0.45.

**Candidate-set size |H| per row.** Values are median / p90 / p99 / max over all 6,847 rows, followed by the share of rows above the 4,096 cap:

| policy | `i8p2` (chosen) | `i8` (bf16 scale) | `elem` (best e4m3) | `a16` (e4m3, 1 accumulator) | oracle (exact values) |
|---|---|---|---|---|---|
| greedy | **1 / 4 / 11 / 29**, 0 % | 1 / 3 / 7 / 17, 0 % | 2 / 19 / 288 / 2,449, 0 % | 4 / 53 / 2,330 / 17,983, 0.48 % | ties: 1 / 1 / 2 / 3 |
| T 1, top_k 20 (+ top_p 0.95) | **59 / 100 / 341 / 555**, 0 % | 43 / 65 / 158 / 249, 0 % | 392 / 1,406 / 14,170 / 25,671, 3.9 % | 1,236 / 7,207 / 64,751 / 93,884, 15.5 % | 20 + ties |
| T 0.7, top_p 0.9 (no top_k) | 5,647 / 248,297 / all / all, 52.5 % | 3,625 / 248,245 / all / all, 49.1 % | 65,543 / all, 75.7 % | 87 % | w > 0: 1,264 / 247,376 / all |
| T 1, top_p 0.95 (no top_k) | 245,653 / all, 97.4 % | 96.5 % | 99.7 % | 99.8 % | w > 0: 214,132 / all |
| T 1, min_p 0.05 only | 2 / 15 / 208 / 9,109, 0.03 % | 2 / 11 / 106 / 4,804, 0.03 % | 5 / 110 / 5,653 / 133,684, 1.5 % | 3.9 % | |
| untruncated (T 1 or 0.7) | all, 100 % | all, 100 % | all, 100 % | all, 100 % | all |

**Per class** (`i8p2`, decode rows; median / p99 / max):

| class | greedy | top_k 20 |
|---|---|---|
| agent | 1 / 8 / 9 | 48 / 94 / 109 |
| think | 1 / 10 / 17 | 54 / 116 / 238 |
| code | 1 / 4 / 6 | 55 / 118 / 222 |
| chat | 1 / 6 / 10 | 59 / 148 / 280 |
| long (30K) | 1 / 10 / 12 | 56 / 110 / 170 |
| teacher-forced prompt rows (flattest distributions) | 1 / 19 / 29 | 76 / 490 / 555 |

Nucleus sizes, for reference (how large H would be under the sampler-change scheme in 3.2 (b)): T 1, p 0.95: median 1, p90 1,661, p99 147,033. T 0.7, p 0.9: median 1, p99 345.

### 4.3 Estimated lm_head time (model; today 4.41 - 4.48 ms at every T, profile2)

Model inputs:
* screen read 524.5 MB at 231 GB/s (what the lm_head achieves today), scaled by an MXFP8-like multi-row efficiency of 1.0 / 0.97 / 0.88 at T = 1 / 4 / 8 (profile2: T = 4 MXFP8 GEMVs 90 - 95 %, T = 8 81 - 90 %);
* +0.045 ms for the select / compaction kernel and 3 extra PDL launches;
* gather of 4 KB per candidate row at 150 GB/s (estimate);
* plus 4.44 ms whenever any row of the launch exceeds the 4,096 cap (the fallback full GEMV).

Groups are T consecutive decode rows of one prompt, standing in for verify rows.

| screen | policy | T = 1 | T = 4 | T = 8 | launches with fallback |
|---|---|---|---|---|---|
| `i8p2` | greedy | **2.32** | **2.39** | **2.63** | 0 / 0 / 0 % |
| `i8p2` | top_k 20 | **2.32** | **2.39** | **2.64** | 0 / 0 / 0 % |
| `i8p2` | T 0.7, top_p 0.9 (no top_k) | 3.90 | 5.16 | 5.89 | 35 / 62 / 73 % |
| `elem` (e4m3) | top_k 20 | 2.36 | 2.57 | 2.94 | 0.8 / 3.0 / 5.0 % |
| `a16` (e4m3) | top_k 20 | 2.76 | 3.52 | 4.41 | 9 / 23 / 37 % |

How the saving turns into throughput (tokens per cycle unchanged; cycle times from profile2, the ferrite study and K2):

| path | cycle today | cycle with the screen | throughput |
|---|---|---|---|
| greedy DFlash, k = 3 (T = 4) | 29.16 ms | 27.14 ms | **89.3 -> about 95.9 tok/s (+7.4 %)** on strata128 |
| sampled MTP with top_k 20, K2 sampler | 27.1 ms | 25.1 ms | **75.7 -> about 81.7 (+8 %)** |
| T = 1 decode | 19.18 ms | 17.06 ms | +12 % |
| T = 8 verify | | -1.9 ms | |

Effect on concurrency: the batched verify reads the lm_head once for all slots. The screen saves the same 2 ms per batched cycle **only if every slot in the batch is eligible**. When any slot needs the full head, the full GEMV runs alone for all rows: running the screen plus the full head would be slower than the full head.

Requests that are not eligible (top_p without top_k, untruncated, logprobs) are routed to the full head when admitted. They therefore cost 0 instead of the 6.8 ms that "screen, then fall back" would cost.

## 5. Kernel design (fits the verify graph; per row; deterministic)

Three new launches plus one conditional launch replace the single `rgemv(EPI_ARGMAX)` at the four call sites. All four are graph-capturable and use PDL. Their shape does not depend on the data; only device flags change what they do.

**K-S: screen GEMV** (`rgemv` variant `GFMT_I8S`, K = 2048).
* The warp-per-row, grid-stride structure of `rgemv_kernel`, with T activation rows in shared memory as bf16 (exactly as now).
* Each lane loads 16 B of int8 (half a block) and its ue8m0 byte. It decodes with `__byte_perm` plus the magic-number int-to-float trick, multiplies by the scale (exact), then runs T `fmaf` chains (the order is free: L3 only needs depth <= 69).
* After `warp_sum`: lane 0 computes R̂ = sum_b (s_b / 2) |h_tb|_1. The 64 |h_tb|_1 per row t are computed once by the CTA in its prologue; the 64-term dot is split across lanes and butterflied.
* It then computes Ê, lo and hi (directed rounding) and writes lo and hi as bf16 to `scr_lh[t][v]`, 4 B per (v, t), 1 MB per row.
* Per-CTA partials: max lo per row t. For eligible sampled rows, also a per-CTA 64-bin coarse histogram of lo over the top window, for the K-th largest.
* Non-finite checks set `flag[t]`.
* Cost: 524.5 MB read, plus 1 - 8 MB written.

**K-C: select / compact** (one CTA per row t, or 48 CTAs per row).
* Computes M_t = max lo. For top_k rows it computes L_K exactly, as the K-th largest bf16 key over the top window found from the coarse histogram (exact because the keys are bf16).
* For penalties and temperature, it applies the sampler's expressions to lo and hi using the slot's counts, prompt bitmap and earlier drafts. That is the same code as `ks_pen`, factored into a device function.
* Compaction of H_t = C_g ∪ C_K ∪ C_minp in **ascending v order**: per-CTA counts, a CTA prefix, then an ordered write. The list is deterministic.
* If |H_t| > CAP = 4096: set `flag[t]`.
* For sampled rows it writes -inf (0xFF80) to the whole logits row `S.logits[t][*]` (0.5 MB per row). The write can be fused into K-S, which already visits every v.

**K-R: exact recompute.**
* One warp per (t, candidate), over a fixed grid of T x CAP warps; warps beyond |H_t| exit at once.
* It reads the BF16 row (4 KB) and runs **the existing `load_row` + `rdot_bf16` + `warp_sum` code path**: a shared device function, not a copy, so the arithmetic cannot drift. It writes bf16_rn(S) to `S.logits[t][v]`.
* It emits the `am_val` / `am_idx` partials with the existing (value descending, index ascending) rule, so `argmax_rows` and `spec_accept` stay unchanged.

**K-F: fallback.**
* Today's `rgemv(EPI_ARGMAX)` over all T rows, launched every cycle with `p.active` = "any flag set". This early-exit mechanism already exists for the chain skip; a conditional graph node (as in 6e.2) is the alternative.
* When it runs, it overwrites every logit and partial, so the whole launch is bit for bit today's.
* When it does not run, its cost is one row's weight prefetch plus the launch, about 5 us.

Sampler interaction. The K2 chain is unchanged; it reads `S.logits` exactly as today (section 3.2 is the proof).
* Eligibility is decided per row on the device from `SampDev`: greedy, or top_k > 0, or min_p > 0 with top_p = 1. It is decided per request on the host, so a launch is screened only if all its rows are eligible; otherwise only K-F runs, with `active` = 1.
* Greedy rows skip the -inf fill. Only `am_tok` is consumed, and the logits buffer is not read on the greedy path.

Memory. Resident:
* +524.5 MB (`q4m.lm_head_i8`, built at load from the BF16 head, with the |W - q s| <= s / 2 check);
* +T_max x V x 4 B = 8 MB `scr_lh`;
* +T_max x CAP x 4 B candidate lists.

Check against the server's 256K / FP8-KV budget before enabling it. The worst case is giving back 0.5 GB of the prefix-cache budget.

Determinism. Every value is computed by one warp in a fixed order. The compaction is ordered. The reductions are (value, index) total orders. Thresholds come from exact bf16 keys. Graph and eager runs, PDL on or off, and runs repeated on the same inputs all give identical results.

## 6. Stage plan and gates

Every gate is fixed before its first run and never relaxed. "Identical" means byte-identical tokens, plus the logits where the gate already compares logits.

| stage | content | gate |
|---|---|---|
| 1 | INT8 copy at load, with the L2 check; K-S, K-C, K-R, K-F as an **opt-in** (`DGXI_SCREEN_HEAD=1`), T = 1 path only. Exhaustive device test of `expf` (error bound on [-200, 0]). Unit seam: screen plus recompute on dumped rows vs `fast_step` | (a) lo <= ref <= hi on all 4,912 dumped rows x V; (b) screened argmax == kernel token on 100 % of rows; (c) adversarial near-ties (below); (d) T = 1 `fast_generate` tokens identical, screen on vs off, on p0 - p4 and 8K / 32K; (e) speed: T = 1 lm_head <= 2.6 ms |
| 2 | Verify paths (MTP, DFlash, batched) and sampled rows (-inf fill, C_K, penalties, min_p) | the existing gates with the screen on vs off: G3 `generate_spec` == `generate_fast` (105 / 65 cases); **`q4m_m1_gates.py --mode sampdump` 90 / 90**, M1 on 90 / 90, sampled DFlash 90 / 90, `q4m_conc_engine.py sampbatch` 32 / 32; greedy-penalties spec == non-spec; `k2_samp_test.cu` with masked rows built by the screen; Q5 G6 chi-square unchanged (identity makes it trivial, run as a smoke test) |
| 3 | Server routing: eligibility per request; batches that mix eligible and non-eligible requests use the full head | HTTP gates (`q4m_http_gates.py`) identical with the screen on vs off; logprobs requests bitwise unchanged (they take the full head) |
| 4 | Speed and memory | strata128 / strata8k greedy and sampled +5 % or more (target +7 / +8 %); T = 4 lm_head time <= 2.6 ms; memory within the 256K budget; then default on |

**Adversarial near-tie stress test** (stage 1, also rerun in stage 2). Synthetic h rows that make the top logits tie or sit 1 bf16 ulp apart. There are four constructions:
1. **Ties:** take a real dumped row, solve for a small perturbation of h along W_a - W_b so that S_a and S_b round to the same bf16, and check that the lowest index wins.
2. **Near-boundary hi = M:** drive hi of a token exactly onto M.
3. **Many-way ties at the K-th value for top_k:** set K + 5 rows of a synthetic W subset equal.
4. **Maximum-error rows:** rows whose quantisation error is aligned with h. Use the row with the largest sum |h| |dW|, set h_k = sign(dW_k) |h_k|, and confirm that the bound still holds and that the argmax and top-k match.

Plus rows with NaN, inf and 3e37-magnitude values (the K2 sweep's classes) to exercise the flag path. Pass condition: the screened result equals the full head on 100 % of rows, and every flagged row runs K-F.

## 7. Recommendation

**Build it**, with INT8 (power-of-two scale per 32) as the screening copy. It applies to:
* **greedy requests** (DFlash and MTP verify, T = 1 decode, batched verify when every slot is eligible);
* **sampled requests with top_k > 0** (every request that does not override the `generation_config.json` default top_k = 20, which covers the recipe settings);
* min_p-only requests.

Expected: about -2.0 ms per cycle, **+7 % greedy and +8 % sampled (top_k)**, +12 % at T = 1, for +0.52 GB. Effort M (3 kernels plus a shared device function, load-time quantisation, routing). The risk is low because the existing token gates verify every stage bit for bit and the proof is short.

**Do not** screen:
* **top_p without top_k:** the exact zero-weight criterion needs nearly the whole vocabulary even for the oracle;
* **untruncated sampling:** no exact exclusion exists in practice;
* **logprobs and the full-logit seams.**

These keep the BF16 head, chosen at admission, at no cost. A sampler change that accepts a certified top_p threshold (an interval on tot) could later cover T <= 0.7 top_p-only requests. Its fallback rate needs its own offline study, and that is not part of this plan.

Not recommended: FP8 e4m3 (the ferrite-style screen). It is 3 - 4x looser for the same bytes, with 3 % fallback at T = 4 for top_k sampling. NVFP4 would be far looser again; the INT8 result makes it moot.

## Appendix: files

| file | what |
|---|---|
| `csrc/engine_q4m/decode_fast.cpp` | `DGXI_HEAD_DUMP` hook (env-gated, read only, after the step's synchronisation; unset = no change) |
| `tools/q4m_cuda/q4m_screen_dump.py` | GPU data collection (decode rows with the kernel's logits, teacher-forced rows) |
| `tools/q4m_cuda/q4m_screen_analyze.py` | quantisers, bounds, emulation of the kernel order, policy sets and checks (CPU) |
| `tools/q4m_cuda/q4m_screen_summary.py` | tables and timing model |
| `docs/screen/summary.md`, `docs/screen/dump.log` | full output |

GPU windows (box clock UTC+1, `build/q4m_status_conc.txt`):
* `screen_dump`: 10:29 - 10:31, rc 0;
* `screen_an2`: 11:09 - 11:21 (CPU analysis inside the lock), rc 0.

No container other than my own was touched. `dgxi` stayed down.
