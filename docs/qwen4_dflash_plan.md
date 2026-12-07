# Plan: DFlash2 block drafter for Qwen4-35B-A3B (`csrc/engine_q4m`, `_dgxi_q4m`)

Status: desk plan, 2026-12-06. **S0 done, S1 done (K1 passed), S2 done (merged; engine drafter, solo greedy cycle, K2 passed with FP8 drafter weights), S3 merged (sampled DFlash, opt-in `DGXI_DF_SAMPLED=1`), S4 done on a branch (server option `--drafter`, restored requests draft with DFlash through a drafter ring in the prefix-cache snapshot): results in `docs/qwen4_results.md` sections "S0" - "S4"); section 1 below was corrected against the code, every change is marked "[S0 correction]".** (S0 changed no engine code; S2 added `dflash_q4m.*`.) Facts are labelled **[ckpt]** (read from the drafter checkpoint on the box), **[vllm]** (read from the source in `vllm/vllm-openai:qwen4-arm64-cu132`), **[recipe]** (their ledger / changelog, untrusted, not re-measured), **[ours]** (our measured numbers in `docs/qwen4_results.md`, `docs/qwen4_profile.md`, `docs/recipe_bench.md`), **[est]** (my arithmetic).

## 0. Summary

* **What DFlash2 is.** A separate 395M-parameter drafter (5 small dense transformer layers) that reads hidden states from 5 layers of our model and guesses the next k tokens **in one pass**, instead of one token per pass as our MTP chain does. It then picks the k tokens with a small "which token follows which" scorer (the CandidateSelector) over the 16 best candidates per position.
* **Why it beats MTP in vLLM.** Our MTP is good at the first guess and weak after it (accepted 0.82 / 0.40 / 0.12 at positions 1 / 2 / 3 [ours, Q5.4]). DFlash2 is weaker at position 1 but much better at 2 and 3: 0.73 / 0.51 / 0.35 in vLLM [recipe T51b]. Its drafting cost does not grow with k.
* **Projection for our engine (section 4).** With today's verify cost, DFlash2 at k = 3 gives about **88 - 91 tok/s on agent turns** (we do 75 today) at the acceptance vLLM measured. That is below their 103. To pass 103 we also need a cheaper 4-row verify (today 25.4 ms, byte floor 22.2 ms) **and** a bit more acceptance than vLLM got. **Odds of beating 103 on agent turns: about 1 in 4. Odds of beating today's 75 / 80: about 3 in 4.**
* **Exactness.** Block verification (their `rejection_sample_method=block`) is distribution-exact when the draft distribution it uses is the one the drafts were really drawn from. vLLM's walk satisfies that, so we can keep our policy: greedy output bit-identical to non-speculative decoding, sampled output distribution-exact (section 3.4). We implement it ourselves and test it like the Q5 sampler.
* **A cheaper idea that does not need DFlash.** Our sampled speed is about 0.80x our greedy speed. The recipe's is about 0.92x. Most of that gap is drafting: we always propose the drafter's top token, and they sample their proposals. Doing the same in our MTP is exact and cheap (section 7, item M1). We should do it first, because the DFlash sampled path needs the same acceptance kernel anyway.

Stages (section 5): **S0** CPU reference port and checkpoint facts. **S1** goldens from vLLM, tap choice, acceptance A/B (first kill point). **S2** engine drafter plus solo greedy cycle (speed kill point). **S3** sampled drafting plus exact block verification. **S4** server: prefill taps, prefix cache, auto-K, quality gates. **S5** 4-slot concurrency. **S6** closing the gap to 103 (verify kernels, drafter quantisation, per-cycle verify width).

## 1. The drafter as it really is

### 1.1 Checkpoint (`RadixArk/Qwen4-35B-A3B-Dflash2` @ `cb9d9b21`, now at `~/models/qwen4-dflash2` on the box) [ckpt]

`config.json`: `architectures: DFlash2DraftModel`, `model_type: qwen3`, hidden 2048, **5 layers**, 16 query heads, **2 KV heads**, head_dim 128, MLP intermediate 6144 (SiLU, gate / up / down), RMSNorm eps 1e-6, `is_causal: true`, every layer `sliding_attention` with **window 2048**, RoPE neox, theta 1e7, full rotary, `max_position_embeddings` 1,048,576, vocab 248,320, `has_embed_tokens: false`, no `lm_head` tensor. `dflash_config`: `block_size 8`, **`target_layer_ids [19, 23, 27, 31, 35]`**, `mask_token_id 248077` (`<|MASK|>`), `conv_kernel_size 2`, `conv_group_size 16`, `selector_rank 256`, `selector_top_k 16`, `output_multiplier 1.0`, no softcap, no attention sink, no value scale. Trained and evaluated in SGLang with block verification at block 8 (README).

`model.safetensors`: one file, 790,326,352 B, sha256 `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d`, **81 tensors, all BF16, 790.3 MB**:

| tensor | shape | MB | per |
|---|---|---|---|
| `fc.weight` | [2048, 10240] (5 taps x 2048 in) | 41.9 | once |
| `hidden_norm.weight`, `norm.weight` | [2048] | 0 | once |
| `layers.i.self_attn.{q,o}_proj` | [2048, 2048] each | 16.8 (both) | layer |
| `layers.i.self_attn.{k,v}_proj` | [256, 2048] each | 2.1 (both) | layer |
| `layers.i.self_attn.{q,k}_norm` | [128] | 0 | layer |
| `layers.i.mlp.{gate,up}_proj` / `down_proj` | [6144, 2048] / [2048, 6144] | 75.5 | layer |
| `layers.i.{attention,mlp}_conv.kernel_projection` | [512, 2048] each | 4.2 (both) | layer |
| `layers.i.{attention,mlp}_conv.base_kernel` | [2, 2, 2048] each = [side][tap][channel] | 0.03 (both) | layer |
| `layers.i.{input,post_attention}_layernorm` | [2048] | 0 | layer |
| `candidate_selector.hidden_projection` | [256, 2048] | 1.0 | once |
| `candidate_selector.{predecessor,successor}_codebook` | [248320, 256] each | 254.3 (both) | once (only 16 rows per position are read) |

[S0 correction] The MB column of the rows marked "(both)" is the sum of the two tensors named in the row (each is half); the table now says so. S0 re-added the checkpoint: 81 tensors, all BF16, tensor bytes 790,317,568 + 8,784 B header = the 790,326,352 B file, sha256 as above (re-computed on the Mac copy).

Per layer 98.6 MB, 5 layers 493 MB. Embedding table and output head are the main model's (shared). The README states 5,120 B of draft KV per token in BF16 (5 layers x 2 KV heads x 128 x K+V x 2 B), and that acceptance was only evaluated at 40,960 context.

### 1.2 Forward pass, from vLLM's `qwen3_dflash.py` / `qwen3_dflash2.py` / `spec_decode/dflash{,2}/speculator.py` [vllm]

Source copies (from the image, for reading only) are saved under `third_party/ref_qwen4/vllm_image/dflash2/` (README there); the CPU port is `tools/q4m_dflash/ref_dflash2.py` and was checked against vLLM's own CPU code paths in S0-a.

1. **Taps.** vLLM converts `target_layer_ids` with `+1` (`get_eagle3_aux_layers_from_config`: "Add 1 to convert DFlash's aux layer id semantics") to **layers 20, 24, 28, 32, 36** (0-based layer indices, the entry of layer 20 = the state after layer 19). **[S0 correction] The image's Qwen4 model has no capture of its own:** `Qwen4ExpForCausalLM` does not implement the Eagle3 / aux-hidden-state interface (`SupportsEagle3` is absent from its bases, `vllm_image/models_qwen4_exp/nvidia/model.py:805-815`, and no `aux_hidden_state` / capture code exists in the Qwen4 model files), and `set_eagle3_aux_hidden_state_layers` raises `RuntimeError("Model does not support EAGLE3 interface")` for such a model (`eagle/eagle3_utils.py:22-23`). So stock vLLM cannot feed DFlash on this model; the `+1` conversion exists, the capture exists only in the recipe's patch (`tools/apply_dflash2_taps.py`, not in this repo, untrusted; which of "layer 20 entry" or "layer 20 output" it taps is therefore still unverified, S1). That patch captures `block_input` of those layers: the single-stream output of the attention-side HC mix that feeds the GDN / QSA mixer (vLLM `attn_hc.combine_and_mix` / `mix`). In our engine that is `B.bi` right after `rhc_up_mix(hc)` in `spec_launch_layer_rows` (`spec.cpp:219-220`) and after `pf_hc(lw.attn_hc, ...)` in `pf_layer` (`pf_q4m_driver.cpp:599`), **plus the T = 1 decode path `f.bi` after `hc_up_mix(hc)` (`decode_fast.cpp:221`), which the plan had not listed; all three are overwritten by the same layer's MLP-side HC a few launches later (S0-b in `docs/qwen4_results.md`)**. The recipe tried the mean of the 4 HC streams instead and lost a third of the acceptance (20.6 % against 29.9 % per proposal at k = 7, T41b / T41a). **The tap SGLang used in training is not public** (upstream SGLang `qwen4_exp.py` at the drafter's commit `c19e9c7` passes `captured_last_layer_outputs` to the layers but nothing consumes it; the README names a private build `radixark/sglang-day0-qwen4@e5465283`). This is risk R1.
2. **Context step** (for every target row that was committed): `context = fc(concat of the 5 tap rows)` (10240 -> 2048), `hidden_norm` (RMSNorm), then for each of the 5 layers only `k_proj`, `v_proj`, per-head `k_norm`, RoPE at the row's position, written into the drafter's KV cache. vLLM fuses the 5 layers' K/V rows into one GEMM. The context rows never run through the layers.
3. **Query block** ("fill-in" layout, `sample_from_anchor` false): `num_query_tokens = k + 1` rows at positions `p+1 .. p+k+1`, where `p` is the last committed position. Row 0 is the anchor, i.e. the bonus token just sampled by the verifier (its target features do not exist yet). Rows 1..k are `<|MASK|>` (id 248077). Inputs are the main model's embeddings (scale 1.0). [S0 correction / fact] The embedding table and `lm_head` are the target's (`eagle/utils.py` `maybe_share_target_embed`, `share_target_lm_head`); the repo ships no `mask_embedding.pt` (the loader would use one, `qwen3_dflash.py:1049`), so the mask row is the target's embedding row 248077, the plain table row before PLE / HC expansion. Query positions are `last_valid_pos + 1 + row` (`dflash/speculator.py:895`).
4. **Each of the 5 layers** (DFlash2 layer): `h, res = input_layernorm(h, res)` (fused add + RMSNorm; in layer 0 `res` is None: `res = h = embeddings`, `h = norm(h)`) -> `attention_conv.prepare(h)`: `coef = kernel_projection(h)` reshaped `[2 sides][2 taps][128 groups]`, `h = conv(h, coef side 0, base side 0)` -> attention: `qkv`, per-head `q_norm` / `k_norm`, RoPE, GQA 16 / 2, **causal inside the block, sliding window 2048 over the cache** ([S0 correction, exact rule] key j is visible to query i iff `q_pos - 2048 < k_pos <= q_pos`, i.e. 2048 keys including the key itself: flash-attn window `(W-1, 0)`; the 8 query rows of a k = 7 block need positions `p-2046 .. p+8` = 2055 keys, so the 2048 + 8 ring of section 2.2 is enough; query K/V are written into the cache at the query positions) -> `o_proj` -> `attention_conv.finish(h, coef side 1)` -> `h, res = post_attention_layernorm(h, res)` -> `mlp_conv.prepare` -> SwiGLU MLP -> `mlp_conv.finish`. Grouped conv: `out[r, c] = (base[0][c] + delta[r][0][c/16]) x[r, c] + (base[1][c] + delta[r][1][c/16]) x[r-1, c]` if the row is not the first of its block (`position = r % block_size`, `block_size = num_query_tokens`), fp32 accumulation. The conv only looks at the previous row of the same block, so a k = 3 block (4 rows) sees exactly what the first 4 rows of the trained 8-row block saw.
5. **Head**: final `norm(h, res)`, then the main model's `lm_head` on rows 1..k, **top-16 per row** -> candidate ids and their logits ("unary"). [S0 fact] The top-16 is over the target's full head (`min(target vocab, 248320)` entries, `output_multiplier` 1.0, no softcap), returned sorted by descending logit (`torch.topk` / flashinfer `sorted=True`), so candidate index 0 is the head argmax and the walk's `previous` index is a rank. Our ordered 32768-row head changes this set (R5).
6. **CandidateSelector**: `g = hidden_projection(h)` (rank 256) per row; edge score `S[s][a][b] = unary[s][b] + sum_r pred[prev_a][r] g[s][r] succ[cand_s_b][r]`, where `prev_a` is the anchor token for step 0 and candidate a of step s-1 otherwise. **Walk** (`_selector_walk_kernel`): step 0 uses row 0 (all rows equal), then each step uses the row of the previously chosen candidate; the choice is a Gumbel-argmax at the request's temperature (greedy: plain argmax). The realised row `S[s][prev]` over the 16 candidates is cached as the draft distribution `q_s` (fp32, `-inf` outside the candidates). [S0 correction] What is cached is the raw score row **before** the temperature (`_cache_draft_logits_kernel` stores `scores`; `gumbel.py` documents that consumers divide by the same temperature on load), so `q_s = softmax(row / T)` over the 16 candidates, as section 3.3 already says. Draft noise: `spec_step_seed(seed, step)` = `seed ^ (step << 32)`, position `P - 1 + salt` (`IS_DRAFTING`), keyed by token id (murmur3); we use our own Philox stream, so a sampled draft cannot be bit-compared with vLLM's, only its distribution.
7. **Draft KV after verification**: the next context step overwrites the query rows' K/V at the positions that were committed; rejected positions are covered by the next query block. Same "rows past the commit are harmless" contract as our MTP catch-up.

### 1.3 vLLM's verification [vllm]

`rejection_sampler_utils.py`, `USE_BLOCK_VERIFICATION` (Sun et al. 2024, arXiv 2403.10444): with `p_i = min(p_{i-1} x P_i(d_i) / q_i(d_i), 1)` (`p_0 = 1`), for each draft i compute `h_i = R_{i+1} / (R_{i+1} + 1 - p_i)` with `R_{i+1} = sum_x max(p_i P_{i+1}(x) - q_{i+1}(x), 0)` (`h = p_i` for the last draft), draw `u_i` (own stream per step), **accept the longest prefix whose own coin succeeded** (not the first failure), then draw the next token from `max(p_tau P_tau - q_tau, 0)` normalised, or the bonus from `P_k` when every draft is accepted. Greedy: accept while the draft equals the target argmax. `P` is the processed target distribution (temperature, top-k, top-p, penalties).

## 2. How it plugs into our engine

### 2.1 What stays exactly as it is

* The verify rows: `spec_launch_layer_rows` for the 40 layers, final HC, `lm_head` (ARGMAX epilogue), `argmax_rows`, `spec_accept` (greedy), the GDN replay `rgdn_rec` after a partial accept, `spec_commit`. A DFlash cycle is a verify of T = k + 1 rows `[pending, d_1 .. d_k]`, the same as an MTP cycle with K = k. Q5 G1 / G2 (rows bitwise equal to the T = 1 step, every partial accept) therefore already cover it. Greedy spec == non-spec holds by construction, whatever the drafter proposes.
* Target KV of rejected rows: overwritten later (positions come from the committed position). GDN state: ping-pong parity + replay. PLE history, conv states: commit kernel. Nothing new.
* T <= 8 rows per launch (32-bit union bitmap, `TMAX 8`). k = 1..7 fits solo.

### 2.2 What is new (owner rule: new code is duplicated and specialised; the existing engine is not refactored)

| piece | where | notes |
|---|---|---|
| weights + loader | `dflash_q4m_w.{hpp,cpp}` (new) | 81 tensors, BF16 first; optional MXFP8 / NVFP4 re-quantisation at load (drafter numerics affect acceptance only) |
| tap capture | new driver | **Zero-touch option (S2):** before `spec_launch_layer_rows(T, L, cur, ...)` for L in {20, 24, 28, 32, 36}, run a duplicate `rhc_down` + `rhc_up_mix` of `lw.attn_hc` on `cur` into the drafter's own buffers (`cur` is the layer's input, still intact). Cost 5 x about 43 us = 0.22 ms per cycle at T = 4. **Hook option (S6, owner's call):** a null-by-default `tap[L]` pointer in `SpecCtx` and a row copy after `rhc_up_mix` (saves the 0.22 ms; bitwise-neutral, re-gated with G1 / G3). Prefill: same choice in a duplicated chunk layer loop (`pf_chunk_layers` calls `pf_layer` per layer, so a new loop can insert `pf_hc` copies for those 5 layers), only for the last 2048 prompt rows |
| context step | `dflash_q4m.cu` | `fc` GEMV over the T verify rows (K = 10240, new `rgemv` instantiation), `hidden_norm`, one fused K/V GEMV for the 5 layers (2560 rows), `k_norm`, RoPE, ring write. Runs on all T rows before the accept is known (rows past the commit are overwritten by the query block) |
| ring KV | `dflash_q4m.cu` | per slot `[5][2][2048 + 8][2][128]` bf16 = **10.5 MB**, position mod ring size. The window makes it independent of context length |
| query pass | `dflash_q4m.cu` | 5 layers on k + 1 rows: multi-row BF16 GEMVs (`rgemv` at K = 2048 exists; new K = 6144 for `down_proj`), grouped conv prepare / finish kernels, a small causal sliding-window GQA attention kernel (head_dim 128, 16 / 2 heads, up to 2056 keys; our QSA kernels are head_dim 256 with sparse selection and are not reused) |
| head | `dflash_q4m.cu` | `lm_head` over the ordered draft vocabulary (existing gathered copy `dv_w_`, 32768 rows by default) for rows 1..k, new top-16 epilogue (per-block top-16 + merge), id map `dv_map` |
| selector | `dflash_q4m.cu` | `hidden_projection` (1 MB), codebook gathers (16 rows x 2 x k), 16 x 16 edge scores, walk (argmax or Philox-Gumbel), q rows saved for the verifier |
| cycle driver + graphs | `dflash_q4m.cpp` | a duplicate of the verify part of `spec_launch_verify` (embed .. commit) followed by the drafter; one CUDA graph per T; PDL everywhere; one host sync per cycle (`SpecDev` copy also returns the next block's drafts and q values) |
| block verification (sampled) | `spec_block.cu` (new) | section 3.4 |
| Python / server | `bindings.cpp` (one section), `server/engine_q4m.py` | drafter choice `drafter: "dflash" | "mtp"`, default decided by the S4 gates |

### 2.3 Prefix cache, long context, prefill

* **Long context up to 512K / 1M**: the drafter only ever attends to the last 2048 positions, so its cost per cycle is flat in context length (about 10.5 MB of ring reads). RoPE positions up to 1,048,576 are within its configured range. Its acceptance beyond 40,960 context is untested by its authors (risk R2, gated in S4).
* **Prefill**: the drafter needs the taps of the last min(P, 2048) prompt rows: `fc` + K/V over at most 2048 rows (about 86 + 11 GFLOP, under 2 ms), independent of prompt length. Then one query pass for the first block. The MTP drafter prefill (0.7 - 0.9 % of the main prefill, Q8.3) goes away when DFlash replaces MTP.
* **Prefix cache** (Q8b): the light snapshot gains the ring (10.5 MB, 61.5 -> 72 MiB per snapshot). After a restore plus x new prompt rows, the new rows' taps refill the ring. The gate "restore == cold" is extended to the ring digest, so even the proposals match a cold run.
* **Memory**: +0.79 GB weights (the two 127 MB codebooks are indexed by token id and stay resident even though a round reads only a few KB of them) + 10.5 MB per slot. If DFlash replaces MTP everywhere, the MTP layer (1.7 GB) and its per-row KV (2,304 + 64 B of the 26,688 B per row, Q9.5) can be dropped later; until then both are loaded.

### 2.4 Four-slot concurrency

The batched cycle (`spec_batch.cpp`) is K = 1 per sequence, 8 rows for 4 sequences, and N = 4 is at 129.6 tok/s against vLLM's 118.8. Two options, decided by measurement in S5:

* **A: DFlash everywhere.** Batched cycle with k = 1 per sequence (8 rows), one drafter pass for all sequences (8 query rows share every weight read; attention per sequence on its own ring, lanes as in SH.5). Simple, but DFlash's position-1 acceptance is lower than MTP's (0.73 against 0.82 - 0.85), about -5 % tokens per batched cycle unless S1 finds better taps. With `TMAX 16` (SH.9 item 1) 4 x k = 3 becomes possible.
* **B: MTP for N >= 2, DFlash solo.** Then both drafters' states must stay usable across switches: the batched cycle also runs the DFlash context step per sequence (cheap: `fc` + K/V read once for all), and a solo DFlash cycle does not update the MTP KV. Stale MTP KV only lowers MTP acceptance (never the output), so on a solo -> batched switch the MTP layer is replayed over a per-slot ring of saved pre-mixer rows (16 KB per row, e.g. the last 4096 rows = 64 MB per slot) with the Q8 fast drafter prefill; older rows stay stale.

## 3. Exactness

### 3.1 Greedy

Unchanged policy and proof: verify rows are bitwise the T = 1 step (Q5 G1), accept is the argmax prefix, commit is the existing kernel. The drafter, its numerics, the taps, the vocabulary cut and k only change what is proposed. Gate G3d below is the same `generate_* == generate_fast` test as Q5 G3.

### 3.2 Why vLLM's DFlash runs were not greedy-exact, and why ours will be

The recipe could not get DFlash greedy output equal to no-spec output in vLLM (4/8 payloads, T14 - T22): even with zero accepted drafts the multi-row verify changed target ranks (T17, T22), because vLLM's GDN / MoE kernels are not batch-invariant (T42: `VLLM_BATCH_INVARIANT` is unsupported for GDN). Our verify rows are bitwise the T = 1 step by construction, so this class of drift does not exist for us.

### 3.3 Draft distribution

The walk draws `d_s` from `q_s = softmax(S[s][prev] / T)` over the 16 candidates of position s (zero elsewhere). `q_s` depends on the context (fixed for the block) and on `d_{s-1}` only, so it is a proper autoregressive proposal `q(d_s | d_<s)`, which is all that rejection sampling needs. The draft draws use their own Philox stream (keyed by position and step, separate from the verifier's uniforms; vLLM uses `IS_DRAFTING` for the same reason). Correlated draft and verify randomness would break exactness, and the tests in 3.5 would catch it.

### 3.4 Block verification is exact; we implement it ourselves

Sun et al. prove that block verification outputs exactly the target distribution for drafts drawn from `q`, and that it accepts at least as many tokens in expectation as token-by-token verification. In vLLM it bought +8 pp per proposal over standard rejection with the same drafts (55.3 % against 47.3 %, T43a / T44). So it is not a quality trade-off and it fits our policy. Two conditions, both checked by tests:

1. The `q` used in the residuals is the `q` the drafts were drawn from (same temperature, same 16 candidates, fp32).
2. `P_i` is the processed target distribution **given the drafted prefix**, including penalties: row i's repetition / presence / frequency counts must include `d_1 .. d_{i-1}`. Our MTP sampler already does this for its rows (Q5 G5 `greedy-pen`, G6); the new kernel reuses `sample_rows`.

Open point, to prove or avoid: choosing the verify width T per cycle from the drafts' own `q` values (S6 item) is known to be exact for token-by-token rejection. I have not seen a proof for block verification with a data-dependent block length. Until it is proven, sampled requests use a fixed width per request (auto-K at request level only), greedy requests may vary it freely.

### 3.5 Tests (written before the first measurement, limits as in Q5)

* `accept_dist_block`: synthetic `P` / `q` over a 6-token vocabulary, k = 1..4, 1e6 trials, chi-square of the joint distribution of the k + 1 emitted tokens against the exact target joint, p > 1e-3 for every case; plus the same with q equal to P (acceptance must be 1), q disjoint from P (acceptance 0).
* Q5 G5 suite through adapters (sampler, draws, seed, masked vocabulary, greedy with penalties), unchanged limits.
* Q5 G6 end-to-end: first 5 tokens of 4000 sampled generations, DFlash k = 3 against non-speculative `samp_token`, chi-square p > 1e-3, chat and code prompts, plus the all-parameters prompt.

## 4. Byte and time budget per round, and projected tok/s

### 4.1 Verify cost (ours, measured)

Verify phase, graph + PDL, 128 context, after Q10 [ours, Q10.5]: **T = 2: 21.29 ms, T = 4: 25.37 ms, T = 8: 33.22 ms**; T = 3 interpolated 23.3 [est]. Accept + GDN replay + commit 0.12 - 0.70 ms (0.68 at T = 4 with partial accepts, profile 2.2). Host sync about 0.35 ms, HTTP path about 0.3 ms per cycle (profile 0, section 5). T = 1 step 19.2 ms; T = 4 byte floor 22.2 ms (profile 2.2). Today's MTP cycle: 23.1 ms at K = 1, 27.0 ms at K = 2 (SH.7), of which the drafter (catch-up + chain) is about 3.3 ms at K = 2.

### 4.2 Drafter bytes per round (k = 3: 4 context rows, 4 query rows, 3 head rows) [est]

| part | BF16 as shipped | MXFP8 W8A8 (our `rgemv` format) | NVFP4 MLP + fc, rest MXFP8 (like the recipe) |
|---|---|---|---|
| `fc` (context step) | 41.9 MB | 21.6 | 11.8 |
| K/V of 5 layers (context step) | 10.5 | 5.4 | 5.4 |
| 5 layers (q, k, v, o, MLP, 2 conv projections) | 493.0 | 254.0 | 171.7 |
| selector projection + codebook rows | 1.1 | 1.1 | 1.1 |
| draft head: ordered 32768 rows BF16 (today's MTP default) | 134.2 | 134.2 | 134.2 |
| ring reads (5 layers x 2048 keys) | 10.5 | 10.5 | 10.5 |
| **total** | **691 MB** | **427 MB** | **335 MB** |
| at B = 238.4 GB/s / at 85 % of B | 2.90 / 3.41 ms | 1.79 / 2.11 | 1.40 / 1.65 |
| + tap HC recompute (0.22) + about 40 small launches | **about 3.6 ms** | **about 2.4 ms** | **about 2.0 ms** |

(Head alternatives: full vocabulary BF16 1017 MB = 4.3 ms, which rules it out; 65536 ordered rows 268 MB = +0.6 ms; FP8 copy of 49152 rows 100 MB = -0.15 ms against today's.) For comparison, the MTP drafter at K = 2 costs about 3.3 ms per cycle, so the DFlash drafter is not cheaper per cycle; its gain is that every extra proposal costs only a verify row (about 2 ms), not a verify row plus a chain step.

### 4.3 Cycle time [est]

| configuration | verify | accept / replay / commit | drafter | sync + HTTP | **cycle** |
|---|---|---|---|---|---|
| MTP K = 2 today (measured cycle 27.0) | 23.3 | 0.4 | 3.3 | 0.65 | 27.7 |
| DFlash k = 2, MXFP8 drafter | 23.3 | 0.45 | 2.3 | 0.65 | **26.7** |
| DFlash k = 3, BF16 drafter | 25.4 | 0.6 | 3.6 | 0.65 | **30.25** |
| DFlash k = 3, MXFP8 drafter | 25.4 | 0.6 | 2.4 | 0.65 | **29.05** |
| DFlash k = 3, MXFP8 drafter, verify T = 4 at 23.0 (S6) | 23.0 | 0.6 | 2.4 | 0.65 | **26.65** |
| DFlash k = 4, MXFP8 drafter | 27.4 | 0.65 | 2.45 | 0.65 | 31.15 |
| DFlash k = 7, MXFP8 drafter | 33.2 | 0.7 | 2.7 | 0.65 | 37.25 |

### 4.4 Tokens per round

Measured anchors only:
* vLLM DFlash2, k = 3, block verification, sampled agent turns: **2.65 tokens / round** (55.1 % per proposal, T51a; per position 0.731 / 0.508 / 0.352 at the 65536-row head, T51b). k = 2: 1 + 0.731 + 0.508 = **2.24**. k = 7: **2.71** (67.4 / 42.5 / 26.8 / 15.1 / 9.4 / 6.1 / 3.5 %, T58).
* Ours, MTP greedy Strata prompts: 1.81 - 1.85 at K = 1, 2.18 - 2.20 at K = 2 (SH.2 / SH.10).
* SGLang README (block 8, its own taps, GB300): accepted length 3.0 greedy on MT-Bench, 4.8 - 4.9 on HumanEval / MBPP, 5.4 - 5.8 on math. These are far above vLLM's 2.71 at k = 7 on the agent bench. Different prompts explain part of it; a tap mismatch in vLLM may explain the rest (R1). Not used for the base projection.

Inferred (assumption: the recipe's round time is about the same 25.65 ms on every short-context test, which is what the agent test gives: 2.65 / 103.3 tok/s): prose / code / image greedy 2.35 / 2.80 / 2.61, sampled 2.17 / 2.57 / 2.53 tokens per round.

### 4.5 Projected tok/s = tokens per round / cycle (MXFP8 drafter, k = 3, cycle 29.05 ms including sync and HTTP; with the BF16 drafter multiply by 0.96) [est]

| test | ours today | DFlash k = 3, today's verify | + verify at 23.0 ms (S6) | recipe |
|---|---|---|---|---|
| agent turns (sampled) | 75.1 | **91** (2.65 / 29.05) | 99 | 103.3 |
| prose / code / image greedy | 70.1 / 84.8 / 76.4 | 81 / 96 / 90 | 88 / 105 / 98 | 91.6 / 109.1 / 101.8 |
| prose / code / image sampled | 56.5 / 67.1 / 69.1 | 75 / 88 / 87 | 81 / 96 / 95 | 84.7 / 100.3 / 98.8 |
| Strata greedy mean (our bench) | 80.1 | about 88 - 91 if greedy acceptance >= agent's | | |
| 4K / 32K / 100K | 77.4 / 70.6 / 64.1 | about 115 / 100 / 75 - 90 | | 140.1 / 115.3 / 101.2 |

Long context [est]: the drafter is flat in context, but our target verify rows are not. At 4K the select adds about 0.3 ms per cycle with lanes; at 32K (below 65,512 rows, lanes apply) about 1.5 ms; at 100K the long-select variant still runs one row at a time, about +2.5 ms per row, i.e. +10 ms at T = 4 (39 ms cycle, about 75 tok/s at 2.9 tokens). Long-select lanes (SH.9 item 5) cut that to about +4 ms (about 88 tok/s). The recipe's 140 at 4K means about 3.6 tokens per round on that test (the answers repeat the haystack); our MTP cannot exploit that (position 3 at 0.12), DFlash can.

**What 103 needs** (agent turns, 2.65 tokens per round): a cycle of 25.7 ms. With today's verify the cycle is 29.05 ms, so we would need 3.0 tokens per round (+13 % over vLLM's acceptance). With verify at 23.0 ms (0.8 ms above its byte floor) the cycle is 26.65 ms and 2.75 tokens are enough (+4 %). Per-cycle verify width (S6) and better taps (S1) are the two ways to that +4 %.

### 4.6 Odds (my judgement, from the arithmetic above)

* DFlash k = 3 solo greedy beats our MTP auto-K by >= 5 % on the Strata bench (>= 84 tok/s): **about 70 %**. The main risk is acceptance below vLLM's (taps, draft vocabulary cut).
* Agent turns >= 90 tok/s (+20 %): **about 50 %**. Needs S3 (sampled drafting + block verification) on top.
* **Agent turns above 103.3: about 25 %.** Needs both S6 verify work landing within 1 ms of the floor and acceptance at least 4 % above vLLM's.
* Every row of the recipe table: about 10 %. Their 4K / 32K numbers need near-4-token rounds at long context.

## 5. Stages and gates

Every GPU window as before: `flock /tmp/q4m-gpu.lock`, MemAvailable floor 60 GiB, watchdog, the owner's `dgxi` down only in agreed windows, never another container touched. Limits are written into the gate scripts before the first measurement and never changed.

### S0: CPU reference and facts (no GPU, about 1 day)

* `tools/q4m_dflash/ref_dflash2.py`: numpy / torch-CPU port of section 1.2 (context step, query block, conv, sliding-window attention, head top-16, selector, walk), loading `~/models/qwen4-dflash2`. Save the vLLM sources read for this plan under `third_party/ref_qwen4/vllm_image/dflash2/`.
* Gate S0-a: port vs vLLM's own CPU code paths (`_grouped_conv` CPU branch, `_score_edges_reference`) on random inputs, fp32: max rel. error <= 1e-5.
* Gate S0-b: write down, with line numbers, our buffer that equals vLLM's `block_input` (expected: `B.bi` after `rhc_up_mix(hc)` of layers 20/24/28/32/36), and the prefill equivalent.

### S1: goldens from vLLM, tap choice, acceptance (GPU windows, about 2 days; first kill point)

* Our own minimal vLLM patch in `tools/q4m_dflash/` (whitelist `dflash` for the Qwen4 model, `block_input` capture at the aux layers), written from the vLLM source. We do not run the recipe's scripts. Dump per round, for 6 Strata prompts + p0..p4, greedy, 256 tokens, k = 3 and 7: tap rows, context positions, anchor, candidate ids / unary logits, edge rows, drafts; `/metrics` per-position acceptance.
* Gate S1-a (drafter correctness): our CUDA drafter fed vLLM's tap rows: top-16 candidate set overlap >= 0.98, greedy draft agreement >= 98 %, final hidden rr <= 2e-2 (the MTP G4 rr limit of 1e-2 failed for honest bf16-order reasons; 2e-2 is set now, before measuring).
* Gate S1-b (acceptance vs vLLM): our engine (taps from our verify, full-vocabulary head), per-position greedy acceptance at k = 3 pooled within 2 pp of vLLM's on the same prompts (binomial SE reported). Then the same with 65536 and 32768 ordered rows (recorded, not gated).
* Tap A/B (proposals only, any choice is exact): `block_input` of L+1 (vLLM), mean / sum of the 4 output streams of L, MLP-side `block_input` of L. Keep the best by pooled tokens per round.
* **Kill K1**: greedy tokens per round at k = 3 with the best tap and the chosen head < 2.45 on the Strata prompts (projected < 84 tok/s at 29.05 ms). Then stop DFlash and do only the section 7 items.

### S2: engine drafter + solo greedy cycle (about 4 days)

* Files of section 2.2, BF16 drafter, zero-touch taps, graphs per T, auto-K at request level with the cost model `cycle(k) = V(k+1) + A + D` and live per-position acceptance.
* Gates: Q5 G1 / G2 re-run unchanged (no verify kernel edited; must be 336 / 336); **G3d**: `generate_dflash == generate_fast` bitwise, 160 tokens, p0..p4, k = 1..7 and auto, eager / graph, ordered 32768 and full head; stop / max_new truncation inside a block; S1-a repeated on our own taps.
* Speed gate S2: Strata protocol, median of 3, 6 prompts: **mean >= 84 tok/s** (today 80.1, +5 %). Report ms per cycle against section 4.3.
* **Kill K2**: below 84 after one round of fixes. Keep the code on a branch, ship nothing.

### S3: sampled drafting + block verification (about 2 days, after or together with M1)

* Philox-Gumbel walk, q rows, `spec_block.cu` (section 3.4), fixed width per request for sampled.
* Gates: section 3.5, all passing. Speed: sampled prose / code (recipe `bench_quick` settings: T = 1, top_p 0.95, top_k 20) >= +15 % over today (56.5 / 67.1).
* **Kill K3**: an exactness test that cannot be fixed -> sampled requests stay on MTP (M1).

### S4: server (about 3 days)

* Prefill taps (last 2048 rows), first block, ring in snapshots, cancel / stop / max_new, drafter option, auto-K, `x-dgxi-debug` acceptance per position.
* Gates: Q7 / Q8b serve gates with the ring digest in "restore == cold"; HTTP gates; bf16 noise band unchanged (the target path is untouched; G1 pins it); tool-eval-bench (same scores as `docs/tool_eval_bench.md` within its noise); recipe `gate_quality` (>= 35/38, 0 loops); needles at 8K / 68K / 213K and 512K; recipe bench re-run with the calibrated contexts of `docs/recipe_bench.md`.
* Speed gates: **agent turns >= 85** (today 75.1), Strata >= 84, no context length slower than today (77.4 / 70.6 / 64.1).
* Acceptance at long context (R2): pooled tokens per round at 32K and 128K >= 0.9 x the short-context value; else the server falls back to MTP beyond the measured length.

### S5: concurrency (about 2 days)

* Options A and B of section 2.4, both measured with `conc_bench` (deployment config, 64 prompts).
* Gate: N = 2 / 4 / 8 aggregate >= today -1 % (98.5 / 129.2 / 128.6) and Q9 per-sequence == solo (12 / 12, 30 / 30 serve). If neither option passes: DFlash only while a single request runs (MTP batched path unchanged), with the switch costs of option B.

### S6: closing on 103 (open-ended, ranked)

1. Verify T = 4 from 25.4 towards 23.0 ms: cross-row MoE gate/up and down (SH.9 item 2), HC wave tail (item 4), folding the two quant launches, GDN / QSA o_proj rows at 70 % of B. Bitwise per row as in Q10; gates Q5 G1-G3.
2. Drafter MXFP8 then NVFP4 MLP / fc (-1.2 / -1.6 ms); gate: pooled acceptance within 1 pp of the BF16 drafter.
3. Per-cycle verify width from the drafts' q values: the drafts of the next block are already in the `SpecDev` copy of the current sync, so the host can pick T from the prefix products of q without an extra sync (greedy at once; sampled only after section 3.4's open point is settled). SH.4 / SH.6 estimated +3.7 % for a free gate; here skipping is free because the drafter has already run.
4. Tap hook instead of recompute (-0.22 ms), if the owner agrees.
5. Long-select attention lanes (SH.9 item 5) for the 100K test.
* Gate: agent turns >= 100, then > 103.3 (cold, median, recipe protocol).

## 6. Risks and kill criteria

| # | risk | effect | handling |
|---|---|---|---|
| R1 | Training taps unknown (private SGLang build); vLLM's `block_input` of L+1 is the recipe's best guess | acceptance below the README's | S1 tap A/B; K1 |
| R2 | Acceptance beyond 40,960 context untested by the authors | long-context gains smaller | S4 gate, MTP fallback by length |
| R3 | Our extra verify row costs about 2 ms; vLLM's whole k = 3 round is 25.7 ms against our 25.4 ms verify alone | DFlash gain smaller for us than for vLLM | S6 item 1; the projection already uses our costs |
| R4 | Block verification bugs bias the distribution | silent quality loss | section 3.5 tests before any sampled request uses it; K3 |
| R5 | Draft vocabulary cut hurts DFlash more than MTP (top-16 candidates need coverage) | lower acceptance | S1 records 32768 / 65536 / full; choose by tok/s |
| R6 | Size: new drafter forward, new GEMV K sizes, a new small attention kernel, selector, block verifier, server and concurrency work | 12 - 15 engineer-days | staged with kill points |
| R7 | Owner rule (no engine refactor) | tap hook needs a small edit | zero-touch recompute first |
| R8 | GPU time is shared with the owner's live server | slow progress | batched windows as in Q5 - SH |

Kill criteria: K1 (S1, < 2.45 tokens per round), K2 (S2, < 84 tok/s), K3 (S3, exactness), and S5's fallback. A DFlash path that does not beat MTP on the S4 gates is not made the default.

## 7. Cheaper ideas from the recipe that apply to our MTP regardless

| # | idea | exact? | expected gain | effort | evidence |
|---|---|---|---|---|---|
| **M1** | **Sample MTP proposals from q instead of taking the argmax**, accept with min(1, P/q), residual max(P - q, 0) (standard rejection, q = MTP softmax over the draft vocabulary at the request temperature) | yes (Leviathan) | sampled tok/s about +10 - 20 % (our sampled / greedy ratio is 0.79 - 0.81, the recipe's 0.92 - 0.97); agent turns (sampled) maybe +5 - 12 % | S - M | `docs/recipe_bench.md`; Q5 sampler design: "deterministic argmax drafts: accept with p(draft)" |
| M2 | Block verification for the MTP chain at K = 2 | yes | sampled: a few % more accepted tokens at K >= 2 (+8 pp per proposal for DFlash in vLLM) | S once S3 / M1 exist | T43a / T44 |
| M3 | MTP drafter MoE experts and dense parts in MXFP8 / NVFP4 (they are BF16: 105 + 53 MB per catch-up, 0.73 ms; 0.25 ms per chain step) | proposals only | about 0.5 ms per K = 2 cycle, +2 % | M | profile 2.2; recipe T46 (NVFP4 draft MLP) |
| M4 | FP8 copy of the draft head (32768 rows: 134 -> 67 MB, or 49152 rows in 100 MB for better chat coverage) | proposals only | +1 % (SH.9 item 9) | S - M | recipe T45 / T08 (FP8 draft head kept) |
| M5 | Trimmed draft vocabulary | proposals only | **already done** (ordered 32768, SH.3 / SH.10, better than their BPE-rank cut) | - | T49 / T51a |
| - | FP8 or NVFP4 **target** weights (FP8 verifier head, NVFP4 weight-only GDN / shared experts, FP8 QSA, Marlin W4A16 MoE) | **no**: changes the model | the recipe's 85 -> 103 step came mostly from these (T47 - T65b); FP8 verifier head saves about 2.2 ms per verify | - | owner decision only; they failed list-copy twice before passing gate v2 (T34, T35, T47). Not in this plan |

Recommended order: M1 now (it is independent, cheap, exact, and its acceptance kernel is half of S3), S0 in parallel (CPU only), then S1. M3 / M4 only if DFlash is killed at K1 / K2.

## 8. Done for this plan on the box

* Downloaded `RadixArk/Qwen4-35B-A3B-Dflash2` at `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` to `~/models/qwen4-dflash2` (`config.json`, `model.safetensors` 790,326,352 B, `README.md`, `.gitattributes`, `.cache/huggingface/` download metadata; 754 MB), with `huggingface_hub` in a throwaway CPU-only `vllm/vllm-openai:qwen4-arm64-cu132` container (`--rm`, no `--gpus`), then `chown`ed to `user` the same way. Nothing ran on the GPU; `dgxi` and the other containers were not touched.
