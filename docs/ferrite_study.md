# Study: ferrite-qwen4 (third-party Rust + CUDA engine for Qwen4-35B-A3B + DFlash2 on GB10), what is exact for us

Date 2026-12-07. Author: Claude Opus 5.5 (research agent). This is a desk study: I read the code and ran nothing. Nothing of theirs was built or executed, and no GPU was used.

Source: `github.com/deathbyorderfill/Qwen4_SD_RUST_Engine` at commit `8c8eba4`, cloned to the scratchpad and read as untrusted data. File references below such as `engine.rs:268` mean `src/engine.rs` line 268 of that clone. `kernels/*.cu` are cited by file name and line. Our references are `docs/...` and `csrc/engine_q4m/...` in this repo.

**The owner rule applied to every item.** We must stay as close as possible to `local-inference-lab/Qwen4-35B-A3B-NVFP4` ("LIL"). The reference numerics (docs/qwen4_plan.md 1.3) are:
- GDN and attention projections: MXFP8 W8A8 (activations quantised dynamically);
- shared expert, `in_proj_a/b`, indexer, router, HC, embed and lm_head: BF16;
- routed experts: NVFP4 W4A4 with a static `input_scale`;
- KV: bf16.

A speed-up must be exact: greedy output bitwise equal to non-speculative decode, and sampling exact in distribution. Approximations on the drafter side are allowed. Concurrency matters only up to 4 slots.

Ferrite serves **RadixArk's** quantisation ("Radix"), not LIL. In Radix, GDN, attention, shared expert, indexer, HC and lm_head are all BF16, and only the routed experts are NVFP4. So a re-quantisation that is lossy for Radix can coincide with LIL's native format, and the opposite case also occurs. Every format item below is judged against LIL.

## 0. Summary

1. **Ferrite is fast mainly because it reads fewer bytes than the checkpoint asks for, and those savings are lossy for us.** By default it runs these as MXFP8:
   - lm_head: 1,018 MB in BF16, 509 MB in MXFP8;
   - HC down and up: 705 MB per verify in BF16, about 360 MB in MXFP8.

   It also runs NVFP4 for GDN `out_proj`, GDN `z`, the attention `o_proj` and the shared expert, FP8 for the QSA pooled keys and query, and the routed experts as W4A16 at decode and as W4A4 without `input_scale` at prefill.

   Against our T = 4 verify, these cuts are worth about 5.5 ms of our 25.6 ms. That is roughly a 20 % cheaper pass that we must not copy.
2. **The best exact idea to import is their hybrid prompt-lookup decoding (PLD), `engine.rs:181-199, 506-519`.** When the last 4 to 6 tokens appear earlier in the last 8,192 tokens of the sequence with at least 4 continuation tokens, the round verifies up to 8 copied tokens instead of DFlash drafts.
   - It is exact for greedy by construction.
   - It can be made exact for sampled requests with the one-hot draft rule we already have from Q5.
   - For our Claude Code edit and Write traffic, a fraction f of output tokens in copy spans gives about +10 / +24 / +41 % at f = 0.2 / 0.4 / 0.6 (section 3.1).
   - Effort M.
   - Before any engine work, an offline replay over real agent token streams on the CPU decides whether it is worth building.
3. **Second, a new exact idea derived from their heuristic "margin-checked" lm_head (`engine.rs:331-348`, `model.rs:1275-1302`).** It is a certified screening head:
   - an FP8 copy of lm_head computes logits together with a rigorous per-logit error bound;
   - every token whose upper bound reaches the screened maximum (or the k-th value) is recomputed from the BF16 rows with our existing per-row arithmetic.

   The result is provably the BF16 argmax, or the BF16 top-k values for sampling with top_k > 0. It saves about 1.8 ms per cycle at T = 4 (+6 %) and about 1.8 ms per T = 1 step (+10 %). Effort M - L. An offline study of the candidate-set size comes first (section 3.2). Their own version uses a fixed 1.2-logit margin, which is a heuristic and not exact.
4. **QSA at long context: their fixed-grid scorer (`fwdb.cu:977-1045`) scores the compressed keys for all verify rows of a slot in one pass over 48 CTAs, and a parallel radix top-512 (`fwdb.cu:771-856`) follows.** That structure, kept on our bf16 keys and fp32 scores with an exact 32-bit radix and our tie rule, is exact.
   - Gain: −0.8 ms at 32K (+3 %) and −3 to −6 ms at 100K (+8 - 17 %).
   - It does not use their FP8 pooled keys, FP8 query or FP16 score keys, which are lossy.
5. **Drafter-side bytes:** Ferrite runs the whole DFlash2 drafter (layers, fc, full-vocabulary head) in NVFP4. For us, an NVFP4 drafter plus an NVFP4 65K- or 98K-row draft head gives about −1.1 ms per cycle (+3.8 %), provided acceptance holds. It is proposal-only, so it is always exact.
6. **Their `acc_ema` adaptive width** (`engine.rs:268-279, 350-353`; k ∈ {3, 5, 7} from an EMA of past accepted counts, decided before the drafts exist) satisfies our C1 and C2 and is exact for sampling. It is coarser than our planned confidence rule (docs/qwen4_adaptive_plan.md). The one thing worth taking is the EMA as a C2-compliant prior or fallback.
7. **Things we already do as well or better:**
   - prefill: ours runs at 5,372 tok/s at 131K engine-only and 4,971 at 100K in the server, against their 4,015 at 128K. The "ours 3,069 - 3,340" figure in the brief is out of date;
   - cold boot: our engine load is 14 s (docs/s4/chain4_v10.log:264) against their 13.1 s;
   - the drafter KV/tap ring, the tap choice, PDL, CUDA graphs, GPU sampling, the prefix cache (ours is multi-entry, theirs one per slot) and fused GDN commit-style state handling.
8. **Their benchmark claims are not comparable to ours one-to-one.**
   - Their runs are greedy, thinking off, 512 tokens, one run per cell, on a fixed code-writing prompt and an editing prompt designed for PLD.
   - The README's 4-stream 290 and 8-stream 415 tok/s are not in their raw data: `bench/ferrite_v6_base_128k_262k.json` has **196.5 / 237.5**.
   - The 290 / 415 harness sends the same coding prompt to every stream with only a `Task #i:` prefix changed.
   - The engine's numerics depend on batch composition: split-K and the kernel family switch at M ≥ 32.

## 1. What I read

| part | lines | what it is |
|---|---|---|
| `src/engine.rs` | 546 | scheduler: continuous batching of every slot's decode rows plus prompt chunks in one forward per step, PLD / DFlash / MTP selection, greedy and sampled verify, adaptive width, prefix cache per slot |
| `src/dflash.rs`, `kernels/dflash.cu` | 520 + 442 | DFlash2 drafter (5 layers, NVFP4 by default, 4,096-row KV ring per slot, top-16 candidates + selector walk, CUDA graph per (batch, block)) |
| `src/model.rs` | 1,901 | weights and load-time requantisation flags, the batched forward `forward_v`, GDN commit, QSA dispatch, head margin and exact fallback, MTP |
| `src/tc.rs`, `kernels/tcg.cu` | 648 + 1,552 | tensor-core dense / multi / MoE GEMMs (BF16, NVFP4, MXFP8), split-K planner, load-time `requant4` / `requant8` |
| `kernels/fwdb.cu` | 2,227 | elementwise, HC, GDN (head, scan, chunked WY prefill, commit), attention (split / pipelined), QSA (pool, score, radix top-512), PLE, argmax / top-64 |
| `README.md`, `scripts/deploy.sh`, `bench/*` | | claims, deployed flags, raw results, harness |

Deployed configuration (`scripts/deploy.sh:16-41`):
- DFlash2 with `FERRITE_DF_BLOCK=8`, adaptive on, PLD on;
- `DENSE_MX8=1`, `FP4_OUT=1`, `FP4_Z=1`, `SHARED_FP4=1`, `HC_MX8=1`, `HEAD_MX8=1`;
- 8 slots × 264,192 positions, `MMAX` 4,096, `SPEC_ROWS` 48, prefix cache on.

## 2. Technique by technique

"Exact?" is judged against LIL and the owner rule.

### 2.1 Speculation

| technique (where) | what it does | exact for us? | do we have it? | gain for us | effort / risk |
|---|---|---|---|---|---|
| **Hybrid PLD + DFlash** (`engine.rs:181-199` `lookup_strict`, `:506-519` selection, `:206-211` knobs) | After each step, greedy requests only: search the last 8,192 tokens of prompt + output for the most recent earlier occurrence of the last g tokens (g = 6, 5, 4, longest first, `FERRITE_PLD_N` = 4). The continuation must have at least 4 tokens and stop before the suffix itself. If found, the next round verifies up to `min(8, 48 / live − 1, room)` copied tokens **instead of** running the DFlash query; else DFlash. No expected-value comparison. The drafter context still absorbs every emitted token (`:399-404, :440`), so DFlash resumes in sync. PLD rounds do not update `acc_ema` (`:350, :382`) | **Yes.** Greedy: any proposal is verified by argmax. Sampled (they do not do it): a deterministic draft is speculative sampling with q = δ(d) (accept with prob p(d), else sample the residual p without d), which is our Q5 one-hot rule. The choice depends on history only, so C1 / C2 hold | no | copy spans: about 190 tok/s against 100 (section 3.1); mixed workloads +10 - 41 % for copy fraction 0.2 - 0.6 | M; low exactness risk, medium payoff risk (precision of the lookup on real traffic) |
| **DFlash block 8 (7 drafts) always, adaptive trim** (`engine.rs:211, 268-279, 501-503`) | The drafter always produces 7 drafts (`npred = bsz − 1`). Verify takes `eff_k`: solo, from `acc_ema` (< 2.2: 3, < 3.4: 5, else 7); with ≥ 2 live sequences, block 6, k ≤ 5 | yes (proposal width only) | planned: adaptive plan A2 (query kq = 7 decoupled from T) | ours, plan: +5 - 9 % greedy (adaptive plan section 0) | already planned |
| **`acc_ema` width** (`engine.rs:351-352, 383-384`) | `ema = 0.65 ema + 0.35 obs`, obs = accepted count, + 1.5 bonus when all drafts were accepted and k < cap; start 4.5 | yes: obs is a function of emitted history and reached rows (C2), and width is fixed before the drafts are drawn (C1). Their draft uniforms are fresh per cycle (`engine.rs:522`), so even a looser C2 would hold for them; ours are keyed by position, so C2 matters | our plan uses the drafter's own confidence, which is stronger | small as a prior on top of the plan (section 3.5) | S |
| **Causal DFlash block** (`dflash.cu:201-236` `df_attn`, grouped conv causal) | Block rows attend by position (end = rpos + 1), so drafts 1..3 do not depend on whether the block is 4 or 8 rows. "Running at the trained block size 8" therefore changes cost, not the earlier drafts | n/a | ours is causal too (`dflash_q4m.hpp:64`); the block-size question is cost only (K1: query kq = 3 / 7 costs 2.97 / 3.92 ms) | none | none |
| **4,096-row KV ring per slot for the drafter** (`dflash.rs:109, 227-234`) | Drafter window 2,048; ring 4,096, so 160 MiB for 8 slots | yes (drafter only, bit-exact to an unbounded cache for a 2,048 window) | yes: tap ring [2048][10240] per sequence, part of the prefix snapshot (S4.1, 71.6 MiB) | none | none |
| **NVFP4 drafter layers + fc + NVFP4 full-vocabulary draft head** (`dflash.rs:196-225`, `tc::requant4`) | Load-time NVFP4 (amax / (6 × 448) global scale, E4M3 block scales) of every drafter linear and of a copy of the target lm_head used only by the drafter | yes (proposals only) | partly: FP8 W8A16 drafter, BF16 65,536-row ordered head (profile2: head 1.07 ms, layers about 1.2 ms of drafter time) | section 3.4: about −1.1 ms per cycle, +3.8 % if acceptance holds | S - M; acceptance risk (gate `s2_gates.py acc`) |
| **Draft vocabulary: full 248,320 rows** (FP4, 286 MB) | no truncation | yes | ours: 65,536 ordered rows (better on bytes); FP4 98K rows = 113 MB would buy back acceptance (S2.3: +0.013 - 0.066 tok / round for the full head) | folded into 3.4 | S |
| **Sampled DFlash verify** (`engine.rs:140-160` `spec_reject_step`, `:354-385`; `dflash.cu:386-442` walk) | Draft drawn from the softmax over the 16 candidate scores (temperature-scaled); the verifier uses those 16 q values (C3 holds). Target distribution from GPU top-64 (`model.rs:1315`) when `top_k ≤ 64`. **`top_k = 0` also takes this path (`engine.rs:357`), so with no top-k the target is silently truncated to 64 tokens: not exact.** Their default is top_k = 20 (`server.rs:147`), where it is exact | algorithm exact except for top_k = 0; numerics are their MXFP8 head | yes (S3 / K2, device-side, full processed distribution) | none | none |
| **Native MTP + optional NVFP4 MTP experts** (`model.rs:399-430` `FERRITE_MTP_FP4`, chain gated at conf 0.6) | MTP routed experts (BF16 in the checkpoint) requantised to NVFP4 for the drafter only | yes (drafter side) | MTP yes, BF16 experts in the drafter; tau gating tried (SH.4) | NVFP4 MTP experts: MoE bytes per chain step 50 → 14 MB, about −0.15 ms per chain step, +1 - 2 % on the sampled MTP path | S |
| "HSM" MTP checkpoints (README:87-123) | claim: retrained `mtp.*` weights raise MTP acceptance | drafter weights only, so it would be exact for us | no | unknown; the arXiv id cited cannot be checked here | n/a |

### 2.2 Numerics and formats ("Selective Mixed Precision" and friends)

| technique (where) | Radix format | LIL format (ours) | Ferrite default | exact for us? |
|---|---|---|---|---|
| `DENSE_MX8` (`model.rs:250, 262-273`, `tc.rs:51` `requant8`): GDN qkv / z / out, attention q / k / v / o, shared expert to MXFP8 | BF16 | GDN / attention **already MXFP8** (ours runs the checkpoint's own codes); shared expert BF16 | on | GDN / attention: no gain for us (we read the native MXFP8). **Shared expert to MXFP8: lossy** (BF16 in LIL) |
| `FP4_OUT`, `FP4_Z` (`model.rs:255-256`): GDN out_proj, attention o_proj, GDN z to NVFP4 | BF16 | MXFP8 | on (deploy.sh:25-26) | **lossy** (MXFP8 → NVFP4) |
| `SHARED_FP4` (`model.rs:254, 334-339`) | BF16 | BF16 | on | **lossy** |
| `HC_MX8` (`model.rs:260, 432-470`): HC down / up to MXFP8 | BF16 | BF16 | on | **lossy** |
| `HEAD_MX8` (`model.rs:251, 472`): lm_head to MXFP8, used for greedy and sampling (`ensure_exact_logits` means "exact MXFP8") | BF16 | BF16 | on | **lossy** |
| `HEAD_FP4` + margin 1.2 (`model.rs:252-253, 473`, `engine.rs:331-348`, `fwdb.cu:678-707` argmax with top-2 margin): NVFP4 head, recompute with the MXFP8 head when top-1 − top-2 < 1.2 | | | off (opt-in) | **lossy**: a fixed margin is not an error bound. The idea is turned into an exact one in section 3.2 |
| QSA pooled keys in FP8 (`fwdb.cu:727-741`, stored as `__nv_fp8_e4m3`), query quantised to FP8 in the scorer (`:892-975, 977-1045`), scores rounded to FP16 order keys (`:742-746`) | | bf16 KV, bf16 pooled keys, fp32 scores | on | **lossy** (changes which 512 blocks are selected) |
| Routed experts at decode M < 32: `tc_moe4` decodes NVFP4 to bf16 and multiplies **bf16 activations** (W4A16) (`tcg.cu:745-789`, `tc.rs:463-480`) | NVFP4 W4A4 | NVFP4 W4A4 | on | **lossy** relative to the reference A4 quantiser (the same exclusion as Marlin W4A16, docs/qwen4_exact_speedups.md) |
| Routed experts at M ≥ 32: `quant16_bf16_to_nvf4` per 16 values from amax / 6, **no global `input_scale`** (`tcg.cu:1135-1163, 1444-1537`) | | static `input_scale` + block scale | on | **lossy** (different activation scales from the reference) |
| MXFP8 dense at M < 32: weights decoded to bf16, **bf16 activations** (W8A16) (`tcg.cu:57-160`, `tc.rs:262, 287-290`); at M ≥ 32: dynamic MXFP8 activations (W8A8, `tcg.cu:1165-1253`) | | W8A8 | on | M < 32: **lossy** (A16 instead of the checkpoint's A8). M ≥ 32: same format; bits depend on the rounding rule |
| Split-K count depends on M (`tc.rs:238-256`), kernel family switches at M = 32 (`tc.rs:227, 230`) | | | on | **not M-invariant**: a row's bits depend on the batch, so spec ≠ non-spec bitwise and outputs depend on load |
| Direct BF16 epilogues (`tc.rs:14-18`, `BF16_OUT`) | | | on | exact (the same RN rounding of the same fp32 value). We already fuse comparable epilogues |

Rough byte effect of the lossy set on a T = 4 verify, priced at our B = 234 GB/s:

| item | change | time |
|---|---|---|
| lm_head | 1,018 → 525 MB | −2.1 ms |
| HC | 705 → about 360 MB | −1.5 ms |
| shared expert | 40 × 6.3 MB BF16 → about 1.8 MB NVFP4 per layer | −0.8 ms |
| GDN out_proj, z and attention o_proj, MXFP8 → NVFP4 | | about −1.1 ms |
| **total** | | **about −5.5 ms of a 25.6 ms verify** |

That is what an exact engine has to make up elsewhere.

### 2.3 Decode / verify kernels

| technique (where) | what it does | exact for us? | do we have it? | gain / effort |
|---|---|---|---|---|
| Tensor-core small-M GEMM (`tcg.cu:57-275`; `tc_dense` / `tc_multi` / `tc_multi_mix`, CT = 1/2/4/8 row tiles, split-K to ≥ 192 CTAs) | **Not W4A4 at decode.** For M < 32 every format is decoded in registers to bf16 fragments and multiplied with `mma.m16n8k16` bf16 × bf16. The tensor core is a GEMV with free FLOPs, so the per-row cost grows slowly with M. Block-scaled `mxf8f6f4` / `mxf4nvf4` MMAs are used only for M ≥ 32 | Format: no as they run it (A16). Structure: an MMA-based multi-row kernel with **fixed split-K and the reference activation quantiser** is M-invariant per element (an MMA output element depends only on its row and column). Adopting it needs the T = 1 path to use the same kernel (new numerics, gated by the noise band) | no: our verify uses CUDA-core GEMVs (spec_gemv / spec_moe / spec_hc) that are bitwise equal to T = 1. MMA only in prefill (`mma_sm121.cuh`) | Our T = 8 verify is 33.25 ms against a 25.5 floor (profile2 section 3; MoE gate/up 81 %, down 70 %, out_proj 57 %, HC up 55 % of B). Recovering 4 - 6 ms at T = 8 roughly halves the marginal row cost (2.0 → 1.0 - 1.3 ms). That multiplies the value of adaptive kq = 7 and of PLD at T = 8 - 9. Effort L, risk medium (all row gates, new band gate) |
| Grouped MoE (`tc.rs:428-445` `moe_group2`; `tcg.cu:710-745`): one launch groups the M × 8 (row, k) pairs by expert; expert tiles of 128 rows × 32 tokens at large M | our union MoE (`spec_moe.cu`) does the same at T ≤ 8 | equal in effect; ours is exact | yes | none |
| HC up rows permuted 4d + s (`tcg.cu:646-650`, `tc.rs:405-425` `upmix`), so the up GEMM epilogue does sigmoid × normed and the mean over 4 streams in registers | | exact (pure re-layout) | yes: `rhc_up_mix` is fused | none |
| Fused all-layer GDN commit from stored per-row (g, k, δ) (`fwdb.cu:463-474, 1676-1726`; verify never writes the state, `fwdb.cu:460`) | One launch updates the 30 layers' states for the committed rows with `fmaf(k, δ, S·g)`, which is the same expression as the recurrence (`fwdb.cu:444-447`), so it is bitwise. It runs every cycle, also on a full accept | yes (bitwise, given our recurrence uses the same S·g then fma order) | no: we replay 30 `rgdn_rec` launches after a partial accept (0.45 ms, 66 % of cycles; 0.065 ms on full accept) | Bytes per cycle are similar to ours (they always read and write S once more). The gain is launches and latency, about 0.1 - 0.25 ms. Our idea 4 (lazy replay folded into the next verify, −0.4 ms) is better; a single fused replay launch is the cheap first step. S - M |
| Argmax with margin (`fwdb.cu:678-707`) | top-2 per row | n/a | ours: ARGMAX epilogue in the lm_head GEMV | n/a |

### 2.4 Long context (QSA)

| technique (where) | what it does | exact for us? | do we have it? | gain / effort |
|---|---|---|---|---|
| `qsa_score_graph_b` (`fwdb.cu:976-1045`, dispatch `model.rs:1160-1166` for one slot and m ≤ 16) | Fixed grid of 48 CTAs × 128 threads, graph-capturable. The query rows of all (≤ 16) verify rows of the slot are staged once in shared memory; each CTA strides over 32-block chunks of the pooled keys, so **the keys are read once for all rows**, then a radix select per row (`qsa_topk512_b`). README: verify M = 6 at 250K **40.3 → 22.3 ms** per pass | **The structure is exact** if the per-(row, block) score keeps our arithmetic (bf16 keys, our fp32 dot and ReLU-sum order) and the select is an exact top-512 on order-preserving 32-bit fp32 keys with our tie rule. Their FP8 keys / FP8 query (MMA e4m3) and FP16 keys are **lossy** | partly: SH.5 lanes make select / split one launch for all rows, but `qsa_select` is one CTA of 1,024 threads per row, shared-memory bound (mio_throttle 60 - 68 %), 31 / 105 us per layer at 8K / 32K (profile2 2.3). The long-select variant (> 65,512 rows) is still per row (exact_speedups idea 9) | 32K: select 105 → about 25 us × 10 layers, −0.8 ms, +2.7 %. 100K: −3 ms (short-select) up to −6 ms (with the per-row long select gone), so the cycle goes from about 40 to 34 - 37 ms, **+8 - 17 %** on our 100K numbers (80.6 sampled DFlash). M, low-medium risk |
| Radix top-512 (`fwdb.cu:771-856`): two passes of 256 bins over 16-bit keys, warp aggregation with `__match_any_sync`, 4 histogram banks | | exact as an algorithm (on 16-bit keys it inherits the FP16 rounding; on 32-bit keys it needs 4 × 8-bit or 2 × 16-bit passes, still exact) | our select uses a different shared-memory method | part of the item above |
| `qsa_score_tc_b` 128-row FP8 MMA scorer for prefill (`fwdb.cu:892-975`) | | lossy (FP8) | our prefill select is on chip (Q4.3: 2.61 s of 24.4 s at 128K) | an exact bf16-MMA version could trim prefill select; low priority, our prefill already leads |
| Attention: `attn_tc_b` split + combine for M < 32, `attn_tc_direct_b` pipelined cp.async + ldmatrix for M ≥ 32 (`fwdb.cu:1146-1415`) | | exact-format (bf16 KV) | ours: `attn_split` 13 - 57 us per layer at 47 - 53 % of B (profile2 2.3) | `attn_split` → about 30 us is already our P2 fix 5 (−0.25 ms at 32K). S - M |

### 2.5 Prefill

| technique (where) | exact for us? | do we have it? | gain |
|---|---|---|---|
| Chunked WY GDN prefill with a 5-barrier FP32 Schur-complement inversion of (I + L)⁻¹, 16 → 32 → 64 (`fwdb.cu:1834-2057`), 6-chunk waves to stay in L2 (`model.rs:966-1000`) | exact-format; prefill bits change, which is allowed under the band gates since spec and non-spec share the prefill. Their K / Q are cast to bf16 for the MMA (`fwdb.cu:1856-1860`); ours keeps `gdn_prec 1` | we have a chunked GDN prefill (Q4); GDN core is 157 ms of 1.27 s at 8K, 2.5 s of 24.4 s at 128K | at most a few % of prefill |
| Fused MoE / branch writeback + next HC norm + next HC inject (`fwdb.cu:297-368` `hc_wb_norm_b`) removes the re-read of `normed` (64 MiB per 4,096-row chunk) | exact-format (inject dot order changes) | HC is our largest prefill scope: 308 of 1,268 ms at 8K, 4.95 of 24.4 s at 128K | maybe 3 - 5 % prefill; low priority |
| **Their prefill speed: 4,015 tok/s at 128K, 4,160 at 5.2K (HTTP TTFT)** | | **ours: 5,372 tok/s at 131K, 6,458 at 8K engine-only (Q4.3); 4,971 at 100K and 5,173 at 4K over HTTP (combined_bench)** | nothing to import for speed |

### 2.6 Serving, concurrency, boot

| technique | notes | for us |
|---|---|---|
| Continuous batching with a unified row budget (`engine.rs:257-319`): every live slot's decode rows plus prompt chunks in one forward, at most 64 rows when decoding (`vcap`), 4,096 otherwise | mixing prompt rows with decode rows changes decode-row bits under their M-dependent kernels | Not bit-exact for us (Q9b.4: a decode row must use the T = 1 arithmetic; mixing with GEMM prefill rows would also make prompt numerics depend on load). Do not import |
| 4 / 8-stream speed | 4 live slots × 6 rows (B = 6, k ≤ 5) = 24 rows per pass, PLD per slot, cheaper (lossy) bytes, TC kernels with a flat per-row cost | see section 3.6 |
| Prefix cache, one snapshot per slot (`engine.rs:233-247, 489-497`, `model.rs:667-681`) | | ours is multi-entry (Q8b) and bitwise; nothing to import |
| Cold boot 13.1 s (`weights.rs:1-195`: 8 threads of 32 MiB `pread` + double-buffered pinned async H2D, load-time requant) | graphs are captured lazily on first use (`model.rs:1020-1026`), so the first requests pay capture | ours: engine loaded in 14 s (`docs/s4/chain4_v10.log:264`, PLE resident). Nothing to import |

## 3. Deep dives

### 3.1 Hybrid PLD for code / file editing

**Their rule, precisely (`engine.rs:181-199, 506-519`):**
- Applies to greedy requests only, when the per-slot row budget `48 / live − 1` is at least 4.
- For g = 6, 5, 4, the longest first: search backwards from the most recent position for an earlier occurrence of the last g tokens, within the last 8,192 tokens.
- Accept the first match whose continuation (stopping before the suffix itself) has at least 4 tokens, and take up to `min(8, budget, room)` of them.
- If a match is found, it **replaces** DFlash for the round. The drafter is not run, but its context still absorbs the emitted tokens (`engine.rs:399-404, 440`).
- `acc_ema` is not updated after PLD rounds.

Their measured effect, on one 736-token editing prompt with 512 output tokens, greedy, thinking off: 174.3 tok/s against 158.2 on code writing. At 128K it is 169.0 against 152.9, and at 261K 158.5 against 135.9.

**Exactness for us:**
- Greedy: trivially exact, because the verify emits the argmax chain whatever the drafts are.
- Sampled: a PLD draft is a deterministic proposal, i.e. q = δ(d). Speculative sampling with q = δ accepts d with probability p(d) and otherwise samples from p with d removed and renormalised. That is the Q5 "deterministic argmax drafts" rule already in `spec_sample.cu`.
- The decision to use PLD and its length depend only on the emitted history, which satisfies C1 and C2. C3 holds if the verifier is told q = δ for that round.
- One caution: our draft uniforms are keyed by position. A PLD round draws no draft uniforms, and the verifier's uniforms are consumed exactly as in a DFlash round. Gate it with the S3 chi-square set plus a negative control.

**How it fits our cycle:**
- Today the DFlash query for cycle N + 1 runs inside cycle N's graph, and the host sees the emitted tokens at the one sync.
- Stage 1 (no graph change beyond a draft-source flag):
  - the host keeps an incremental hash of 4-grams over the sequence (O(1) per emitted token, well inside the 0.32 ms host gap);
  - on a hit it writes the PLD tokens into the device draft slots with one small pinned H2D before the next launch and picks the T graph;
  - the DFlash drafts of that cycle are discarded.
- Stage 2: a device flag that skips the query (like the chain-skip of SH.6) when the host predicts the copy span continues, which saves 2.97 ms per PLD round.
- T = 9 (k = 8) needs a ninth row in the multi-row kernels and new G1/G2 gates, so cap at k = 7 first.
- This conflicts with host launch-ahead, which needs the drafts on the device without a host step. Pick PLD first; launch-ahead is worth only +1 %.

**Arithmetic (K1 numbers):**
- Cycle T = 4: 29.16 ms. T = 8: 37.73 ms, of which query 3.92 and verify plus accept about 33.8.
- A PLD round at k = 7 with the kq = 3 query kept is about 33.8 + 2.97 ≈ 36.8 ms; with the query skipped, about 33.8 ms.
- Inside a copy span, assume 6 of 7 drafts accepted on average: 7 tokens per 36.8 ms = **190 tok/s** (207 with the skip), against about 100 tok/s for DFlash on code t0.
- Overall rate is 1 / ((1 − f) / 100 + f / 190):

| copy fraction f | tok/s | gain |
|---|---|---|
| 0.2 | 110 | +10 % |
| 0.4 | 124 | +24 % |
| 0.6 | 141 | +41 % |

- The recipe's agent-turns bench (sampled, thinking high) probably has small f, so +2 - 6 %.
- **Downside:** a false hit costs one T = 8 round (36.8 ms) for about 1 - 2 tokens, against about 3 tokens per 29.2 ms for DFlash. That is why their rule is strict (n-gram ≥ 4, continuation ≥ 4).
- **First step (CPU only, about 0.5 d):** replay `lookup_strict` over token streams of real Claude Code sessions (prompt + output). Measure hit rate, the accepted-prefix length of each hit (exact under greedy if we have the model's own continuations; under sampling as a proxy) and f. Tune g, the minimum continuation and the cap from that.
- A further C1-compliant refinement: choose k_pld from the length of the matched n-gram and from the slot's running PLD acceptance (C2), instead of always the maximum.

### 3.2 Certified screening lm_head (exact; derived from their margin fallback)

**What they do.** Greedy rows may use an NVFP4 head. When top-1 − top-2 < 1.2, the row is recomputed with the MXFP8 head (`engine.rs:331-348`, `model.rs:1275-1302`). The 1.2 is a tuned constant, not a bound, so it is not exact. Their "exact" head is MXFP8 anyway.

**Exact version for us:**
- **Screening pass.** Keep the BF16 lm_head (1,018 MB) and add a screening copy Q: MXFP8 e4m3 with ue8m0 per 32, 509 + 16 MB.
- **Error bound.** For every vocabulary row v, the screening GEMV computes L_q(v) = x·q_v and a rigorous bound E_v ≥ |L_bf(v) − L_q(v)|, where L_bf is what our BF16 GEMV computes:
  - E_v = c₁ Σ_i |x_i||q_iv| + c₂ Σ_blocks s_blk ‖x_blk‖₁ + c₃ Σ_i |x_i||w_iv|_bound;
  - the first term is the relative e4m3 rounding, c₁ = 2⁻⁴ / (1 − 2⁻⁴);
  - the second term is the subnormal absolute error, half the smallest subnormal times the block scale;
  - the third term is the fp32 accumulation error of both GEMVs, γ_K ≈ K · 2⁻²⁴, about 1.2e-4 relative.
  - The first term costs one extra accumulator in the same pass; the second is per-block ‖x‖₁ per row, which is cheap.
- **Candidates.** Let M = max_v L_q(v) and v̂ its argmax. If v* is the argmax of L_bf, then L_bf(v*) ≥ L_bf(v̂), hence L_q(v*) + E_v* ≥ L_q(v̂) − E_v̂. So v* lies in C = {v : L_q(v) + E_v ≥ M − E_v̂}.
- **Exact recompute.** Recompute L_bf(v) for v ∈ C with **our existing BF16 per-row dot product** (gather the rows) and take the argmax with our tie rule. The result is bitwise the current greedy token for every row and T.
- **Sampling with top_k = K > 0:** use the K-th largest lower bound L_q − E as the threshold. Recompute every candidate whose upper bound reaches it to get the exact top-K set and values; then temperature, min_p and top_p act on exact numbers. With top_k = 0, or with penalties that are not monotone, fall back to the full BF16 head.
- **Graph capture.** Use a fixed candidate cap (for example 4,096 per row); above it a device flag runs the full BF16 GEMV for that row.

**Cost at T = 4:**

| step | time |
|---|---|
| screening read: 525 MB | 2.24 ms at floor, about 2.5 ms realistic with the second accumulator |
| threshold + compaction over 4 × 248K logits | about 0.03 ms |
| recompute: 4 KB per candidate, ~1,000 candidates per row × 4 rows = 16 MB | 0.07 ms |
| **total** | **about 2.6 ms, against 4.41 ms today** |

- Saving about 1.8 ms per cycle: 89.3 × 29.16 / 27.36 ≈ **95 tok/s (+6.6 %)** on strata128.
- The T = 1 step (18.5 ms) saves about the same: **+10 %**.
- With MTP verify, every verify path gains.
- Memory: +0.53 GB.

**Unknown that decides it.** The candidate-set size depends on how loose E is. Σ|x||w| for an lm_head row is probably tens of logits, so E is 1 - 4 logits. On flat (prose) distributions C could hold hundreds to thousands of rows, which is still cheap up to about 10K. An NVFP4 screen (290 MB, a further −1 ms) has E about 4× larger. **First step:** dump about 10K final hidden states (CPU reference or engine) and compute |C| exactly in numpy for the FP8 and FP4 screens. Kill the idea if p99 |C| > 10K for FP8.

**Owner question.** The screening copy never reaches an output (proved above), so it does not violate "no lossy changes", but confirm the interpretation.

### 3.3 QSA long context

Their win is structural: one pass over the compressed keys for every verify row of a slot, 48 CTAs in a fixed graph-capturable grid, and a parallel radix select. An exact version for us:
- stage the T query rows (bf16, 4 heads × 128) in shared memory;
- each CTA walks a strided set of 32-block tiles of our bf16 pooled keys and computes each (row, block) score with exactly the current dot-product order and ReLU sum;
- write fp32 scores as order-preserving u32 keys;
- run an exact 4-pass (8-bit) or 2-pass (16-bit) radix top-512 per row with ties resolved like the current select (lowest index, or whatever `qsa_select` does: copy the rule).

Bytes at 100K: 25,000 blocks × 256 B = 6.4 MB per layer, about 27 us, plus about 10 - 20 us of select; against about 330 us per layer extrapolated from 105 us at 32K, before the per-row long-select variant. Gains as in 2.4. Gates: G1/G2 rows, G6 short == long graphs, needles, plus an equality test of the selected index sets against the current kernel on random and adversarial (tied) scores.

### 3.4 Drafter bytes in NVFP4

Current drafter per cycle: head 268.6 MB BF16 (65,536 rows, 1.07 ms) and about 269 MB of FP8 layers + fc. In NVFP4:

| item | bytes | time |
|---|---|---|
| head 65K rows | 75.5 MB | 0.32 ms (−0.75 ms) |
| head 98K rows | 113 MB | −0.6 ms, more acceptance |
| layers + fc | about 151 MB | about −0.4 ms at today's efficiency |

Total about −1.1 ms: 89.3 × 29.16 / 28.06 ≈ **92.8 tok/s (+3.9 %)**, minus any acceptance loss.

S2 showed FP8 layers left acceptance unchanged (2.586 against 2.593). Ferrite runs everything in NVFP4, which is weak evidence that FP4 is tolerable, but they never report acceptance. Proposal-only, so always exact. Gate: `s2_gates.py acc`.

### 3.5 Adaptive width: their `acc_ema` against our C1 - C3

- **C1:** their width `eff_k` is fixed before the drafts are seen and is a function of `acc_ema` only. It does not depend on d_i or q_i(d_i).
- **C2:** `acc_ema` is updated from accepted counts of reached rows (`engine.rs:351, 383`), a function of the emitted history.
- **C3:** the sampled verifier uses the walk's own 16-candidate q (`dflash.cu:420-434`).

So the rule is distribution-exact under our proof (adaptive plan 4.3). It is coarser than our plan's prefix-confidence rule: per-cycle information is ignored, and the simulator showed per-cycle τ ≈ 0.3 is worth +8.8 - 9 % at kq = 7.

What to take:
- the EMA as a C2-compliant **prior** in sampled mode, where the plan only allows static τ (for example, cap n at 3 / 5 / 7 by EMA band and apply τ inside);
- the observation that a "full accept bonus" (+1.5) is needed to climb out of a low band.

Effort S on top of A2 / A3.

### 3.6 What makes their 4-stream fast

1. **DFlash for every slot in one batched pass:** B = 6 when ≥ 2 live (`engine.rs:502`), so 24 rows at 4 slots, plus PLD per slot. In our server a batched cycle uses MTP: 55.4 ms for 7.15 tokens at N = 4 (Q9b.4), and DFlash serves one sequence at a time.
2. **Lossy byte cuts** (2.2) and kernels whose per-row cost is flat in M.
3. **Bench artefact:** the 290 / 415 harness sends one coding prompt to all streams, with only `Task #i:` prepended (`bench/bench_vs_sglang.py:76-86`), greedy, 256 tokens. Their raw JSON at 512 tokens per stream is 196.5 / 237.5.

**Exact lever for us within 4 slots:** batched DFlash (S5), row-invariant under the Q10 contract.
- At 4 × T = 4 (16 rows) the MoE union grows from about 21 to about 102 experts per layer. 102 × 1.76 MB × 40 ≈ 7.2 GB for the experts, plus about 15 ms for the rest and 4.4 ms for lm_head: a cycle of about 50 - 58 ms for about 10.4 tokens.
- That is **180 - 210 tok/s against our 142**. Estimate only; it is S5 in the plan.
- PLD per slot and the certified head add to it.

## 4. Benchmark comparability

| aspect | ferrite | ours |
|---|---|---|
| decode metric | completion tokens / (total − TTFT), streaming, one run per cell (`bench/ferrite_v6_base_128k_262k.json`) | recipe: first to last streamed chunk (comparable definition); several runs for some rows |
| sampling | greedy (PLD is greedy-only and editing shows the PLD gain; the generating script is not in the repo) | t0 rows greedy; agent turns, matrix and the 4 / 8-request rows sampled |
| thinking | off everywhere | agent turns: thinking high |
| output length | 512 (README table), 256 (`bench_vs_sglang.py`) | recipe defaults |
| prompts | "coding": write an LRU TTL cache module (188 prompt tokens), so every context length generates the same code; "editing": 736-token prompt with code to modify (PLD-friendly); "prose": an essay | recipe prose / code / image; log-haystack long prompts calibrated to 3.9K / 32.7K / 102.8K |
| long context | 130K / 261K = filler + the same coding task | sampled matrix 4K / 32K / 100K |
| concurrency | README 290 / 415 from near-identical prompts; raw JSON 196.5 / 237.5 | 142 / 144 (recipe 4 / 8 requests), 112 at N = 4 on 64 distinct prompts (Q9b) |
| numerics | lossy against the checkpoint (2.2); batch-dependent bits; GSM8K-150 148 / 150 and a token-parity "oracle" against SGLang are not exactness | bitwise spec == non-spec; band gates against vLLM |
| prefill | TTFT over HTTP incl. DFlash absorb | engine (Q4.3) and HTTP (combined_bench) |

**Fair reading.** Their 158 tok/s "1k coding" against our code t0 100 is greedy code in both. The gap comes from:
- about 20 % cheaper bytes per pass (lossy);
- a wider and adaptive DFlash block (k up to 7, which we plan);
- cheaper rows at T = 8 (TC kernels);
- on "editing", PLD.

Their long-context decode loses 14 % at 261K against 1K; ours loses 21 % at 100K against 4K, which QSA (3.3) addresses.

## 5. Ranked top 10 exact ideas to import

Gains are against K1 (strata128 DFlash k = 3, 29.16 ms, 89.3 tok/s) unless noted. tok/s = 89.3 × 29.16 / (29.16 − Δ).

| # | idea | ferrite source | Δ / gain | effort | risk | first step |
|---|---|---|---|---|---|---|
| 1 | **Hybrid PLD + DFlash** (greedy now, sampled with the one-hot rule; k_pld ≤ 7, later a query-skip flag) | `engine.rs:181-199, 506-519` | copy spans 100 → about 190 tok/s; workloads with f = 0.2 - 0.6: **+10 - 41 %**; agent turns +2 - 6 % | M (host lookup, H2D draft source, graph key; stage 2 skip flag S - M) | exactness low; payoff depends on traffic | CPU replay over real Claude Code token streams (hit rate, accepted length, f) |
| 2 | **Certified screening lm_head** (FP8 screen + rigorous bound + exact BF16 recompute of candidates) | idea from `engine.rs:331-348`, `model.rs:1275-1302` (theirs is heuristic) | −1.8 ms per cycle: **+6.6 %** spec, **+10 %** T = 1; every path including MTP | M - L | medium (proof + implementation; fuzz against the BF16 head) | offline candidate-set sizes from about 10K dumped hidden states (FP8 and FP4 screens) |
| 3 | **QSA one-pass fixed-grid scorer for all rows + exact parallel radix top-512** | `fwdb.cu:976-1045, 771-856` | 32K −0.8 ms (+2.7 %); 100K −3 to −6 ms (**+8 - 17 %**) | M | low - medium | port the structure keeping our score arithmetic; set-equality test |
| 4 | **NVFP4 drafter layers + NVFP4 draft head (65K or 98K rows)** | `dflash.rs:196-225` | −1.1 ms: **+3.9 %** if acceptance holds | S - M | acceptance | `s2_gates.py acc` with FP4 head / layers separately |
| 5 | **Row-invariant tensor-core multi-row verify kernels** (fixed split-K, reference activation quantiser, block-scaled MMA; T = 1 uses the same kernels) | `tcg.cu:57-275, 1165-1253, 1444-1537` (their structure, not their formats) | T = 8 verify −4 to −6 ms; halves the per-row marginal cost; raises the value of #1 and adaptive kq = 7 (plan gain +8.8 % could grow to about +12 - 15 %, estimate) | L | medium (all gates + new band gate) | prototype MoE gate/up and down at T = 8 against the 81 % / 70 % of B baseline |
| 6 | **PLD query skip** (device flag skipping the DFlash query when the host predicts PLD continues) | `engine.rs:506-519` (they skip it by construction) | −2.97 ms per PLD round (+8 % inside copy spans) | S - M | low | after #1 |
| 7 | **`acc_ema` as a C2-compliant prior / cap for the adaptive width** (sampled mode) | `engine.rs:268-279, 350-353, 382-385` | small on top of plan A3 (+0 - 2 %) | S | low | add to the A1 simulator |
| 8 | **Single fused GDN commit / replay launch** (stored g, k, δ; one launch for 30 layers; bitwise) | `fwdb.cu:463-474, 1676-1726` | −0.1 to −0.25 ms (+0.5 %); our lazy-replay idea 4 (−0.4) supersedes it | S - M | low | |
| 9 | **NVFP4 MTP routed experts** (drafter side; sampled default path) | `model.rs:399-430` | about −0.15 ms per chain step, +1 - 2 % MTP-sampled | S | acceptance (low) | `q4m_spec_bench` acceptance A/B |
| 10 | **Prefill: fused HC writeback + norm + next inject; bf16-MMA QSA prefill scorer** | `fwdb.cu:297-368, 892-975` | TTFT −3 - 6 % (prefill already 34 % faster than theirs) | M | low | only if TTFT matters |

Already planned and confirmed by ferrite: adaptive kq = 7 decoupled from T (plan A2), batched DFlash across ≤ 4 slots (S5, section 3.6: 142 → about 180 - 210 tok/s estimate). These outrank everything above except #1 and #2.

## 6. Lossy ideas we must not import

| ferrite technique | why it is lossy for LIL |
|---|---|
| MXFP8 lm_head (`HEAD_MX8`, default) | LIL lm_head is BF16; argmax and sampling logits change |
| NVFP4 lm_head with a 1.2-logit margin fallback (`HEAD_FP4`) | the margin is a constant, not a bound (and the fallback is MXFP8 anyway). Only the certified version (section 3.2) is acceptable |
| MXFP8 HC down / up (`HC_MX8`) | HC is BF16 in LIL |
| NVFP4 shared expert (`SHARED_FP4`), MXFP8 shared expert (`DENSE_MX8`) | shared expert is BF16 in LIL |
| NVFP4 GDN out_proj, z, attention o_proj (`FP4_OUT`, `FP4_Z`) | LIL has MXFP8 there (requantising MXFP8 to NVFP4 loses precision) |
| `FP4_QKV`, `FP4_ATTN`, `DENSE_FP4` (opt-in) | same |
| FP8 pooled indexer keys, FP8 query in the scorer, FP16 score keys | change the selected 512 blocks (LIL: bf16 keys, fp32 scores) |
| W4A16 routed experts at decode (M < 32) | the reference quantises activations to NVFP4 with `input_scale` (W4A4) |
| W4A4 at prefill without the global `input_scale` | different activation scales from the reference |
| W8A16 MXFP8 dense at M < 32 | the reference quantises activations to MXFP8 (W8A8) |
| M-dependent split-K and the kernel switch at M = 32; prefill rows mixed into decode passes | a row's bits depend on the batch, which breaks spec == non-spec bitwise and makes outputs load-dependent |
| GPU top-64 target distribution when `top_k = 0` | silently truncates the full softmax |
| "Exact" logits (`ensure_exact_logits`, `topk64_of`) | means exact MXFP8, not BF16 |

Note on `DENSE_MX8` for GDN and attention: lossy for Radix, but **equal in format to LIL's native MXFP8**, which we already read directly. There is nothing to gain there.

## 7. Things we already have (no import needed)

| item | ours |
|---|---|
| DFlash2 drafter with block_input taps | S1 tap A/B: same family as their layer 20/24/28/32/36 HC-mix taps |
| Drafter window ring | 2,048 rows; part of the prefix snapshot |
| Causal draft block | yes |
| 16-candidate selector walk, sampled DFlash with exact rejection | S3 / K2, fully on device |
| CUDA graphs per T + PDL | 706 launches per cycle, one sync |
| Union MoE at T ≤ 8 | |
| Fused HC up + mix | |
| Tap copy instead of recompute | K1 fix 5 |
| Drafter SwiGLU hoist | K1 fix 1 |
| GPU PLE gather | |
| Prefix cache | multi-entry and bitwise, better than one snapshot per slot |
| Prefill | 5,372 tok/s at 131K engine-only, 4,971 at 100K over HTTP, against their 4,015 at 128K |
| Engine load | 14 s, against 13.1 s |
| MTP with confidence gating | SH.4, tried |

## 8. Suggested order

1. **CPU-only:**
   - PLD replay on real agent token streams (#1);
   - candidate-set sizes for the certified head (#2);
   - EMA prior in the A1 simulator (#7).

   About 1.5 d, no GPU.
2. **#4** (FP4 drafter, one acceptance window) and **#3** (QSA), in parallel with plan A2.
3. **#1 stage 1, then #2,** each with the full gate set: G1/G2, G3, `s2_gates.py exact`, S3 seed / synth, conc greedy.
4. **#5** only if adaptive kq = 7 and PLD show the per-row cost as the limiter.
