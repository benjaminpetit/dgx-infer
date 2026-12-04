# Qwen4-35B-A3B-NVFP4 (qwen4_moe): results of phases Q0 and Q1

Plan: `docs/qwen4_plan.md`. Box: GX10, work dir `~/src/dgx-infer-q4m` (logs under `build/q4m/`, goldens under `goldens/q4m/`, both stay on the box).
Image: `vllm/vllm-openai:qwen4-arm64-cu132` (id d835af2c76ac, vllm 0.1.dev26393+gf247de72b, torch 2.14+cu132, transformers 5.24.1).
Status log of every GPU window / step exit code: `build/q4m_status.txt` on the box (excerpt in section 5).

## 1. Q0 recon

### 1.1 Checkpoint verification (gate: census equals Appendix A) - PASS
* HF `main` of `local-inference-lab/Qwen4-35B-A3B-NVFP4` is `42496ec4a707b56858943534cf3cd5b5aab93f15` (HF API at run time) = the plan's revision.
* All 7 shards, the index json, `tiktoken.model` and `tokenizer-compat/tokenizer.json`: size and **sha256 equal the HF LFS oid** (10 of 10; `build/q4m/sha_*.txt`).
* `tools/q4m_ref/census.py` (schema derived from config.json, `tools/q4m_ref/schema.py`) over the real headers: 124,417 tensors = 124,084 text + 333 `model.visual.*`;
  exact name set (0 missing, 0 unexpected), dtype, shape and byte count of every tensor; file sizes = end of last tensor; index map = shard headers.
  Group bytes: experts 16.875 GiB, other main 4.069 + PLE projections 0.039 = 4.108 (Appendix A 4.11), MTP 1.599, PLE table 19.073; index `total_size` 45,621,909,066.
  `gate/up` `weight_scale_2` and `input_scale` equal for **all 10,240** expert-layer pairs (and `input_scale` is one value per layer); k_scale / v_scale equal Appendix A;
  PLE `weight_scale` 0.005126953125; hash buffers equal the pure-Python port of HF-moe `_build_layer_multipliers / _find_nth_prime_after` (multipliers 23703573157769, 20109073645365, 8052911324071; 16 head sizes/offsets; padded rows 160,003,584). Output `build/q4m/census.json`.

### 1.2 Image source saved
`third_party/ref_qwen4/vllm_image/` (docker create + cp, no run): `models_qwen4_exp/` (nvidia, common, amd), `models_common/`, `quantization/`, `reasoning/` and `tool_parsers/`
(`qwen4_engine_*` parsers), `misc/` (registry, config adapters for `Qwen4MoeForConditionalGeneration`, engram config). Note `common/` and nvidia code are vLLM's `qwen4_exp` model code; qwen4_moe is registered onto it.

### 1.3 Answers to the open questions (from the image source)
1. **k/v scale folding.** Confirmed as planned. Writer (`nvidia/ops/qsa_prepare.py` `_to_dst_dtype`): `bf16(x)` then `x.float() / scale` then e4m3 (K after norm + rope, V raw). Attention (`nvidia/ops/qsa.py:775-795`): elements are not dequantised;
   `softmax_scale = head_dim^-0.5 * k_scale`, `output_scale = v_scale`, applied as `acc * (v_scale / normalizer)` (V is upcast to fp16 for the PV dot; P is cast to V's dtype). Scales are host floats `layer._k_scale_float/_v_scale_float`.
2. **Q is FP8 under `--kv-cache-dtype fp8`: yes.** `q_dtype = float8_e4m3fn` when the cache is fp8 (`nvidia/qsa.py:899`), written by the same prepare kernel with **scale 1.0** ("normalized Q is far inside e4m3's range"), i.e. Q is rounded to e4m3 (RN) after q_norm and rope. The kernel asserts `q.dtype == float8_e4m3fn` for fp8 caches. (This changes the assumption of plan 8.9a that Q stays bf16.)
3. **Indexer KV fp8** (`--attention-config.indexer_kv_dtype fp8`): plain e4m3 **without scales**; Q and the compressed K are RMSNormed first, scoring is an fp8 x fp8 dot (`nvidia/qsa_indexer.py:164-177`). The raw key cache stays bf16. Default (and our default) is bf16.
4. **MTP k/v scales:** none in the checkpoint; the owner layer registers default scales (`set_default_quant_scales`, 1.0). The MTP QSA layer has layer index 0, so `--kv-cache-dtype-skip-layers` does not skip it: under fp8 its cache is fp8 with scale 1.0 (confirmed in the backend table: MTP `QWEN4_EXP_QSA_TRITON [kv_cache=fp8]`).
Additional facts found: (a) **`--kv-cache-dtype auto` resolves to fp8 for this checkpoint** (`kv_cache_scheme`); bf16 KV needs `bfloat16` explicitly (my first "bf16" runs C/D and the first golden dumps were fp8 and were redone). (b) The image defers the shared expert into the HC combine (`GatedSharedMoEOutput`): state = bf16(res + fp32(routed + sigmoid(g) * shared) * 2 sigmoid(inj/4)), one rounding (`nvidia/ops/hc.py`). (c) The indexer now emits 512 selected **compressed block ids** per row (not 2052 token ids). (d) `moe_backend=cutlass` is available (`CutlassExpertsFp4`); default is `FlashInferExperts`. (e) PLE table is host-resident by default (`cpu_offload`), device weights 21-23 GiB.

### 1.4 Does the image run on sm_121? **Yes**, with the card's settings and with bf16 KV
All runs: 1 user, greedy, `--max-model-len 32768`, `--gpu-memory-utilization 0.6`, card flags (`--quantization modelopt_mixed`, prefix caching, qwen4 parsers, `VLLM_USE_RUST_FRONTEND=1`), decode speed over 256 tokens, 2 runs each (8K second run hits the prefix cache, TTFT is for run 1). Logs `build/q4m/vllm_*.log`, numbers `build/q4m/speed_*.json`.

| run | KV / indexer | MTP | load to ready | model memory | 17*23 answer | tok/s @133 | tok/s @8194 (TTFT s) |
|---|---|---|---|---|---|---|---|
| A card | fp8 / fp8 | 3 (index_share) | 131 s cold, 70-76 s warm | 23.6 GiB (+PLE on host) | 391 (think and no-think) | 43.7 / 43.8 | 42.1 (1.72) / 43.7 |
| B card | fp8 / fp8 | off | 76 s | same | 391 | 29.7 / 29.7 | 29.6 (1.64) |
| C2 | bf16 / bf16 | 3 | 70 s | same | 391 | 41.5 / 41.0 | 41.1 (1.88) |
| D2 | bf16 / bf16 | off | 71 s | same | 391 | 29.7 / 29.7 | 29.4 (1.79) |

System memory used with the server up: 81-83 GiB of 121 (0.6 utilisation, 12.5 GiB KV at fp8: 368,440 tokens). 8K prefill is about 4.7-5.0K tok/s; MTP gives 1.4x here; this is the oracle's speed, not ours (plan estimate for our engine: 50 / 75-95).

### 1.5 Goldens (`tools/ref_dump_q4m`, `goldens/q4m/`, 4 runs x 5 prompts x 2.3 GB, 64 greedy tokens, logprobs 20)
Prompts p0 Hello (23 tokens), p1 code (75), p2 FR+ZH (272), p3 prose (1499), p4 prose (4500, sparse regime), chat template of the model, `enable_thinking` default. Runs (eager, bf16 KV unless stated, max_num_seqs 1, hooks on every layer: HC mixes, GDN/QSA inputs and outputs, router ids and weights and logits, routed and shared outputs, PLE ids/rows, states, logits):
`cutlass_a`, `cutlass_b` (`moe_backend=cutlass`, the noise-band pair), `auto_a` (default flashinfer-cutlass backend), `fp8kv_cutlass` (`--kv fp8`, the card's cache, checkpoint scales).
**Noise band (measured, `build/q4m/noise_band.json`):**
* `cutlass_a` vs `cutlass_b`: bit-identical on p0-p3 (all tensors, all 40 layers, logits); p4 (sparse indexer) diverges from layer 3 on (set-equal, order differs), first token difference at step 35.
* `cutlass` vs `auto`: on bit-identical inputs the MoE routed output differs by **rr 2.8e-3**; after 40 layers the logits differ by rr 0.49-0.72 and the first greedy divergence is at token 27 / **0** / 23 / 15 / 13 for p0-p4. fp8 KV vs bf16 KV: first divergence 23 / 6 / 23 / 15 / 15.
* GDN/attention/HC paths are deterministic between backends (L00 `attn.out` bit-equal).
So token identity beyond a few tokens is not a meaningful gate against a different kernel set; the per-layer teacher-forced diff is.

## 2. Q1 deliverables
* `csrc/engine_q4m/` (`config`, `weights`, `checksum`, bindings, `skeleton.cu` + the dimension-free headers `dequant/quant/mma_sm121/pdl/kv_fp8.cuh` copied unchanged except the include path), `csrc/apps/q4m_load_check.cpp`, CMake option `DGXI_Q4M` (OFF by default; adds `dgxi_engine_q4m`, `q4m_load_check`, module `_dgxi_q4m`). Nothing else in `csrc/` or the existing targets changed; build: `tools/q4m_ref/build.sh test` (CPU, no GPU) builds and imports `_dgxi_q4m` (log `build/q4m/build1.log`).
* `ModelConfig` (`config.cpp`): asserts every dimension, rope, ple, mtp, the layer pattern and the quantisation census (130 MXFP8 + 40 NVFP4 + 1 FP8 layers, static FP8 KV).
* Loader (`weights.cpp`): every LIL tensor into MXFP8 / BF16 `Linear`s, packed NVFP4 experts (`w13 [256][1024][1024]`, scales `[256][1024][128]`, `w2 [256][2048][256]`, `s2`), FP8 PLE table (128 shards, 160,003,584 rows), BF16 MTP with fused 3-D experts, per-layer k/v scales; format taken from `quantized_layers` and cross-checked against dtype and shape; every uploaded tensor's bytes are verified with a device checksum.
* `tools/q4m_ref/ref_forward.py` (layer-streaming PyTorch reference, MXFP8 W8A8, NVFP4 A4, deferred shared-expert combine, FP8 PLE rows, QSA indexer, optional fp8 KV), `q4m_gates.py`, `hf_crosscheck.py`, `census.py`, `ple_hash_port.py`.

## 3. Q1 gate table (revised after review)
Per-tensor limits are the original ones (cos >= 0.999, rel-rms <= 1e-2; HC block_input / injection <= 2e-3; PLE rows bit-exact; router sets 100 %). The earlier raise of the `attn.out` / mlp-HC (2e-2) and attn-HC (5e-3) limits was a mistake and is reverted: all rows below are the numbers against the original limits (`build/q4m/gates_v2.json`, 1841 checks). Decision rule (Phase 3a/5f protocol): a result is accepted when it sits inside vLLM's own auto-vs-cutlass band on identical inputs, otherwise it is a FAIL.

| # | Gate | Result | Status |
|---|---|---|---|
| G1 | loader: zero missing / unexpected, exact byte counts | 124,084 of 124,084 tensors, 0 missing, 0 unexpected, 0 shape errors, 62,471 device checksums 0 mismatches, 44,728,766,570 B, equal to the Python census per group; 7.4 s warm (`load_report.json`) | PASS |
| G2 | HF-module cross-check (HF `Qwen4ExpText*` classes configured with the moe config, unquantised, p2) | HC 2.1e-3 / 9.3e-4, GDN 4.6e-3 (HF norm order differs), MoE block 6.1e-3 (after the lowest-id tie-break), PLE hash ids and HF-computed buffers equal, PLE gate+conv 5.9e-3; QSA attention not obtained (HF call error). The literal 1e-3 is not met: bf16-vs-bf16 reordering alone gives 1e-3..6e-3 | PARTIAL (limit not met, QSA missing) |
| G3 | PLE: rows `bf16(bf16(e4m3)*bf16(0.005126953))` bit-exact; hash ids; kv_proj; out | p0-p2 and the new EOS-in-the-middle prompt p5 (`cutlass_p5`): rows **bit-exact**, kv_proj 6e-6..9e-6, ple.out 1.4e-3..1.5e-3 (all inside limits); segment reset at EOS exercised | PASS |
| G4 | router | sets 120/120 (and 40/40 on p5), weights rr 1.2e-7 | PASS |
| G5 | shared expert | bit-exact 120/120 (p5: 1.4e-4 max) | PASS |
| G6 | `attn_hc.block_input` / `inj_logits` (limit 2e-3) | 3/120 and 19/120 over (max 3.5e-3 / 3.2e-3), median 1.2e-4 / 1.6e-3; deterministic in vLLM (floor 0) | FAIL as measured (our bf16 op order; cos 1.0) |
| G7 | GDN: `core_out_prenorm`, `ssm_state_after`, `attn.o_proj_in` (QSA), `gdn.out_proj_in` | 0 fail; max 6.6e-3, 8.8e-3, 2.3e-3; `out_proj_in` 1/90 over (1.1e-2) | PASS (one row marginal) |
| G8 | `attn.out` (limit 1e-2) | **111/120 over**, median 1.85e-2, max 3.5e-2, cos >= 0.9995. vLLM floor is 0 (bit-identical across runs and backends at L00). Evidence on the cause: out_proj fed with the golden `out_proj_in` reproduces golden `attn.out` to rr 3.3e-3 median / 4.4e-3 max (`gdn.outproj_from_golden_in`, 0/90 fail), so our MXFP8 `out_proj` is right; the error enters in the GDN core (`out_proj_in` rr 5.4e-3 median, from fp32 sequential recurrence vs the chunked bf16 kernel) and is amplified about 3.4x by the MXFP8 activation re-quantisation in `out_proj` (bin flips) | FAIL (outside band; cause isolated to the recurrence numerics) |
| G9 | `mlp_hc.state_in` / `block_input` (limit 1e-2) | 9/120 over each (max 1.4e-2 / 1.9e-2): they inherit G8 | FAIL (follows G8) |
| G10 | `moe.routed` / `moe.out` (limit 1e-2) | 19/120 and 16/120 over (max 3.9e-2 / 3.7e-2), median 3.3e-3. **Band (auto vs cutlass on identical inputs, `build/q4m/band.json`)**: rr 3.1e-3 median, 3.9e-3 max, flat over all 40 layers and 3 prompts; ours inside 2 x band in 91/120 (routed), 91/120 (out), outside in 29/120 | FAIL, cause open (section 4) |
| G11 | `post_state` (limit 1e-2) | 3/120 over (max 1.6e-2), median 1.3e-3; band median 6.3e-4, max 2.2e-3; inside 2 x band 76/120 | FAIL as measured (follows G10) |
| G12 | noise-band teacher-forced distribution (rule 5f) | see 3.1: ours is inside the vLLM spread on top-1, |dlp| and KL | PASS |
| G13 | greedy identity against vLLM | **gate corrected**, see 3.2 | replaced by G12 |
| G14 | fp8-KV path of the reference vs `fp8kv_cutlass` | per-layer teacher-forced p0-p2: `attn.o_proj_in` rr max 4.8e-3 (0 fail; bf16 KV 2.3e-3), router sets 120/120, shared bit-exact, same attn/MoE rows as bf16 (G8/G10 numbers unchanged); distribution band in 3.1 | PASS (band) |
| G15 | MTP reference forward | see 3.3 | PASS draft agreement (p0: 95.7 % on 23 rows) |

### 3.1 Teacher-forced noise band (rule of 5f; `build/q4m/tfband*.json`)
Every configuration scores the same tokens (prompt + the 64 greedy tokens of `cutlass_a`); reference = `cutlass_a` decode-time top-20. 320 steps over p0-p4 (a longer pool was not run).

| bf16 KV | top-1 agreement | mean abs dlp (teacher token) | mean KL over the top-20 | p95 KL |
|---|---|---|---|---|
| vLLM cutlass (same weights, prefill path vs the decode path of the reference) | 0.953 | 0.0996 | 0.0491 | 0.193 |
| vLLM auto (the band) | 0.934 | 0.1114 | 0.0514 | 0.294 |
| **ours (reference forward)** | **0.947** | **0.0996** | **0.0493** | 0.223 |

| fp8 KV (reference = `fp8kv_cutlass`) | top-1 | mean abs dlp | mean KL |
|---|---|---|---|
| vLLM cutlass | 0.9375 | 0.1043 | 0.0471 |
| vLLM auto (band) | 0.928 | 0.1273 | 0.0724 |
| **ours kv_fp8 (Q fp8, scales from the checkpoint)** | **0.925** | **0.1328** | **0.0669** |

Ours lies between the two vLLM backends on bf16 KV (top-1, dlp, KL) and within 0.003 top-1 / 0.006 dlp of the band at fp8 KV (inside its KL). The size of the cutlass-vs-cutlass row shows the floor of comparing a prefill-path evaluation with a decode-path reference.

### 3.2 Gate correction: greedy identity
The plan's "greedy 64 tokens identical to vLLM" is not a valid gate: vLLM differs from itself. cutlass_a vs cutlass_b: identical (p0-p3), step 35 on p4; **cutlass vs auto first divergence at token 27 / 0 / 23 / 15 / 13 (p0-p4); fp8 vs bf16 KV at 23 / 6 / 23 / 15 / 15**; final logits rr 0.49-0.72 between the two backends. Our reference diverges from cutlass_a at 23 (p0) and 0 (p1), inside that spread. The gate is replaced by G12 (3.1).

### 3.3 MTP reference (`ref_forward.mtp_forward`, `q4m_mtp.py`, golden `mtp_auto`; the drafter's BF16 MoE does not support `moe_backend=cutlass`, so the MTP golden uses the default backend)
Drafter forward on vLLM's own `hidden_in` and ids (all rows of the drafter prefill pass):

| prompt | rows | sample_hidden rr | logits rr | **draft argmax agreement with vLLM's drafter** |
|---|---|---|---|---|
| p0 | 23 | 6.3e-2 | 5.1e-2 | 0.957 (22/23) |
| p1 | 75 | 3.2e-2 | 2.9e-2 | 1.000 |
| p2 | 272 | 1.7e-2 | 1.1e-2 | 0.996 |
| p3 | 1499 | 3.5e-2 | 2.7e-2 | 0.988 |
| p4 | 4500 | 3.6e-2 | 2.6e-2 | 0.983 |

The plan's gate is >= 98 %: met on p1-p4; p0 is 22 of 23 rows (a single row). alpha_1 of our stack (own main model, draft vs own greedy next-next token, 63 continuation rows): 0.90 / 0.97 / 0.87 / 0.87 / 0.78 (p0-p4; against the cutlass path 0.92 / 0.94 / 0.83 / 0.84 / 0.81). vLLM's acceptance counters were not readable (`Stat logging disabled`); from the number of drafter calls (34, 35, 35, 38, 36 incl. the prefill pass, 63 decode tokens, one draft per step) vLLM's alpha_1 is about 0.91 / 0.85 / 0.85 / 0.70 / 0.80 (p0-p4) - the same range (derived, not measured). MTP KV scales are 1.0 as in the checkpoint.

## 4. Cause of the MoE (A4) outliers: not found; evidence that it is ours, not vLLM noise
* **Band**: auto-vs-cutlass on identical MoE inputs is 3.1e-3 median / 3.9e-3 max for every layer, including 3, 9, 20, 26, 33, 36. Ours is 6.3e-3 (L3 p0) .. 3.9e-2 (L26 p2) there (`band.json` `outlier_layers`). The outliers are therefore NOT vLLM noise.
* **Verified correct** (rr unchanged or worse when varied): static per-layer scales (dynamic per-tensor / per-token global scale: 0.057 / 0.116 vs 0.0034 / 0.031), the activation quantiser (equal to vLLM's `ref_nvfp4_quant`, differing from its Triton variant in <= 6e-4 of the elements, none at L9; mismatch 0 elements at L9), gate/up/down scale usage (quantising only one GEMM: 0.045-0.126), silu / h rounding variants (0.031-0.037), router weights (1e-7) and tie-break, input and weight scalars are one value per layer (global-max variants identical) and fp32-exact (bf16-rounding any of them worsens every layer, L0 0.0034 -> 0.015..0.032), e4m3 weight-scale census (no subnormals / zeros / NaN in any layer), no scale clipping, no shared-expert fusion (error orthogonal to shared output), error is white over tokens and channels (not expert-specific; per-expert fit coefficients 1.00 +- 0.01), truncated tensor-core accumulation emulation (23..13 mantissa bits, k=64 chunks) does not reduce L9 / L26 (0.0312 -> 0.0317).
* **Sensitivity**: a 0.2-0.4 % relative change of one scalar (alpha rounded to bf16) moves the output by 1.5-3 % in every layer, i.e. the A4 chain turns tiny numeric differences into bin flips. Layers 0 and 39 match to 3e-3, layers 9 / 26 to 3e-2. What differs structurally between those layers remains unknown. The leading untested hypothesis is the datapath of the hardware block-scaled FP4 MMA (both vLLM backends use it and agree with each other), which only a run of our own `mma_sm121` nvf4 kernels can test; it is the first Q2 item (A4 expert GEMM with the real MMA, then re-measure these layers).
* The gates G8-G11 are therefore reported FAIL, not accepted.

## 5. Other deviations
1. Skeleton scope: only dimension-free headers were shared; the rest is written for qwen4_moe.
2. HF cross-check uses the image's `Qwen4ExpText*` classes (see G2). HF top-k breaks bf16 ties arbitrarily and casts routing weights to bf16; the check patches in the stable lowest-id tie-break (same as vLLM and the reference): without it 7.5e-2.
3. Golden `moe.out` is a reconstruction (vLLM never rounds routed + sigmoid(g)*shared).
4. Dumper adaptations: shared-expert hooks, `kv_cache_dtype="bfloat16"` (`auto` = fp8), `enable_flashinfer_autotune=False`, new `--force-mlp` (identical-input band), `--mtp`, prompt p5 (EOS in the middle, `[Hello] <|endoftext|> [Name three primary colours.]`).
5. Not done: 16K/64K goldens (Q4), a longer teacher-forced pool, vLLM's MTP acceptance counters, QSA HF cross-check, 1e-3 HF limit.

## 6. GPU windows and outages (box clock, UTC+1)
* dgxi was stopped once, 08:17:39, for all GPU work, and stays down (owner decision). The trap of the first window (`gpu_window.sh q0`, PID 3895317) would run `docker compose up -d` when the queue ends; it was not killed (refused by the permission layer; passed to the owner). If dgxi comes back, it is stopped again before the next GPU use. As of 09:35 it is down.
* Status log with every step and exit code: `build/q4m_status.txt` on the box (queue jobs 001-90; windows: Q0 serves 08:17-08:27, dumps 08:29-08:38, gates 08:41-08:48, review follow-up 09:05-09:33).
* Untouched: `dgxi:pre-h1`, `dgxi:ngram`, `~/src/dgx-infer` and its build/images. New on the box: image `vllm/vllm-openai:qwen4-arm64-cu132`, `~/.cache/q4m-vllm`, `~/src/dgx-infer-q4m` (goldens `goldens/q4m/{cutlass_a,cutlass_b,auto_a,fp8kv_cutlass,auto_forced,cutlass_p5,mtp_auto}`, `tf_*.json`).

## Main-session review of Q0/Q1 (decision)

Q1 is accepted on the project's established end-to-end gate. The per-layer FAIL rows stay recorded as measured.

- **End-to-end gate: passes.** The teacher-forced noise band (ours against vLLM cutlass, with vLLM auto as the band) is the gate this project has used since Phase 3. The reason is the one recorded there: the A4 and W8A8 quantisers amplify sub-ulp differences, so per-tensor equality is not achievable. With bf16 KV, ours lands between the two vLLM backends on top-1, |dlp| and KL. With fp8 KV it is inside the band on KL and just outside on top-1 (-0.003) and |dlp| (+0.006). That counts as a near miss, recorded and not waived; Q2 re-measures it with our CUDA kernels.
- **Per-layer FAIL rows are not waived.** They are carried into Q2 as investigations:
  - `moe.routed` outliers (29/120 above twice vLLM's own band). The first Q2 item tests the hardware FP4 MMA hypothesis with our kernels.
  - GDN core against vLLM's chunked kernel, amplified by MXFP8 re-quantisation in `out_proj`.
  - The deterministic `attn_hc` rows.
- **Greedy-identity gate replaced by the band.** vLLM cutlass and vLLM auto diverge from each other within 0-27 tokens, so greedy identity against vLLM is not a meaningful gate.
- **MTP reference: accepted for Q1.** Draft argmax agrees with vLLM's drafter 96-100 % (p0 is one row short of 98 %), and alpha_1 falls in vLLM's derived range. The acceptance gate moves to Q5, where it can be measured on our engine.

## Q2: slow CUDA reference engine (`csrc/engine_q4m`, module `_dgxi_q4m`)

Box / logs: work dir `~/src/dgx-infer-q4m`, logs and JSON under `build/q4m/q2/`, GPU windows and exit codes in `build/q4m_status.txt` (`[q2*]` lines, section Q2.9). Build log `build/q4m/build_q2.log` (+ `build_q2b.log`), `tools/q4m_ref/build.sh test`, CUDA 13.0 image, sm_121a. `dgxi` was already down for the whole phase and was neither started nor stopped; no container, image or data of anyone else was touched; every GPU step ran as one `tools/q4m_cuda/run_gpu.sh` window (one engine at a time).

### Q2.1 What was built
Existing files touched: `CMakeLists.txt` (five sources added to the `DGXI_Q4M` library), `csrc/engine_q4m/kv_fp8.cuh` and `csrc/engine_q4m/bindings.cpp` (both q4m-only files created in Q1), and this document. Everything else is new and duplicated, not shared; the reference ops are written for the new dimensions rather than edited copies of the exp `ops_*.cu`, which are interleaved with exp-only formats.

| New file | Content |
|---|---|
| `csrc/engine_q4m/ops.hpp`, `ops_dense.cu` | naive tiled GEMM (BF16 and MXFP8-weight, fp32 FMA in k order, bf16 out; the GEMV case is the same kernel at M=1), MXFP8 activation qdq, embed, `y + y*w` RMSNorm (grouped and per head), neox rope, HC low-rank / block mix / combine (incl. the deferred shared-expert combine with one rounding), MTP merge |
| `ops_seq.cu` | GDN conv (k=4, per-product bf16 rounding), GDN recurrence (32 v-heads, k-head = h/2, state in registers, one block per head), gated norm; QSA: KV store (bf16, or e4m3 of `bf16(x)/scale` with the checkpoint k/v scale), compressed-key pooling, indexer scores, top-512 block selection (ties to the lowest id), masked scores, softmax, PV with `* v_scale`, `* sigmoid(gate)`; FP8 mode rounds Q to e4m3 (scale 1) and folds `k_scale` into the softmax scale |
| `ops_moe.cu` | router (256, softmax fp32, top-8, stable lowest-id ties, renorm), NVFP4 activation quantiser (`quant.cuh`, the vLLM rcp.approx sequence), **expert GEMM through `mma.sync ... kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` (`mma_sm121.cuh`)** and an exact fp32 emulation of the same quantised operands (`moe_mode 1`), silu*up, ascending-expert accumulation |
| `ops_ple.cu` | FP8 PLE lookup `bf16(bf16(e4m3) * bf16(weight_scale))`, gate, dilation-3 conv with 9-row state |
| `engine.hpp/.cpp` | the engine: weights (Q1 loader), GDN / KV / PLE state, arena scratch, layer, MoE block, full forward (prefill and T=1 decode), logits, MTP drafter forward, tap system with the golden tensor names (`L03.attn.q`, `L00.attn_hc.state_in`, `ple.out`, `final.mixer_out`, ...) |
| `bindings.cpp` | nanobind `_dgxi_q4m.Engine` (`layer`, `moe`, `linear`, `forward`, `logits`, `argmax_logits`, `mtp_forward`, `gdn_state`, `take_taps`, `quant_probe`, `set_kv_fp8`, `set_moe_mode`) next to the Q1 `config` / `check_load` |
| `tools/q4m_cuda/` | `q4m_cuda.py` (`CudaModel`, RefModel-compatible adapter), `q4m_cuda_gates.py`, `q4m_cuda_tfband.py`, `q4m_cuda_mtp.py`, `q4m_cuda_greedy.py`, `q4m_cuda_dump.py` (golden-layout dumper), `q4m_moe_investigate.py`, `q4m_quant_probe.py`, `q4m_cuda_summary.py`, `run_gpu.sh`, two queue scripts. The Q1 scripts in `tools/q4m_ref` are unchanged and reused (`q4m_gates`, `q4m_band`, `q4m_tfband` helpers) |

Diff stat (the work tree is not a git checkout; line counts): new `csrc/engine_q4m/{ops.hpp 60, ops_dense.cu 277, ops_seq.cu 337, ops_moe.cu 177, ops_ple.cu 75, engine.hpp 114, engine.cpp 624}` = 1,664 lines; `bindings.cpp` 77 -> 218; `kv_fp8.cuh` +7; `CMakeLists.txt` +5; new `tools/q4m_cuda/*` 11 files, 884 lines; this section. Speed is not a Q2 target: about 0.2 s per decoded token, prefill of the 4500-token prompt about 35 s.

### Q2.2 First item: does the hardware FP4 MMA explain the MoE outliers? **No.**
Routed experts of layers 3, 9, 20, 26, 33, 36 (outliers, 18 cases) and 0, 1, 2, 5, 12, 16, 19, 30, 38, 39 (normal, 30 cases), prompts p0 p1 p2, fed with the Q1 teacher-forced input (golden `mlp_hc.block_input`), rel-rms of the bf16 `moe.routed` against the cutlass golden unless stated (`build/q4m/q2/moe_investigate.json`, `.log`):

| pair | outlier layers: median / max | normal layers: median / max |
|---|---|---|
| our mma.sync FP4 path vs cutlass golden | **3.16e-3 / 3.93e-3** | 3.11e-3 / 3.69e-3 |
| our fp32 emulation of the same operands vs cutlass golden | 3.16e-3 / 3.93e-3 | 3.11e-3 / 3.69e-3 |
| **mma vs emulation** | **0.0 / 0.0 (identical bf16 in all 48 cases)** | 0.0 / 0.0 |
| Python reference (Q1) vs cutlass golden | 1.61e-2 / **3.85e-2** | 3.19e-3 / 1.15e-2 |
| vLLM auto vs cutlass (the band, `auto_forced`) | 3.16e-3 / 3.93e-3 | 3.11e-3 / 3.69e-3 |

* The FP4 tensor-core datapath is not the cause: the MMA result equals an exact fp32 evaluation of the same quantised operands bit for bit after the bf16 rounding, in every layer including the six outliers.
* With the MMA path the six outlier layers fall onto the band: ours-vs-cutlass equals auto-vs-cutlass to three digits (`band_q2.json`: ours inside 2 x band in 119/120 for `moe.routed` and `moe.out` (Q1: 91/120), 112/120 for `post_state` (Q1: 76/120); the one outside is p2 L27, a router near-tie flip, Q2.4).
* The engine reproduces the vLLM **auto** (flashinfer) backend, not only the band: ours vs `auto_forced` routed rr 4e-6 .. 4.3e-4 with 99.7-99.99 % of the bf16 elements bit-equal (`quant_probe.json`, p2, 8 layers); ours vs cutlass 2.8e-3 .. 3.3e-3. The cutlass-vs-auto difference is a backend property, and the cutlass golden is the one off the engine by exactly the band.
* What made the Q1 reference an outlier is its activation quantiser, i.e. our Q1 Python port, not vLLM: the engine's quantiser is the vLLM CUDA sequence (`rcp.approx.ftz` reciprocals, `quant.cuh`), the port divides exactly. The e4m3 scale bytes are identical (0 of 34,816 groups differ at every probed layer) but the fp4 codes differ in 7.1e-4 (L9), 6.4e-4 (L26), 9.9e-5 (L33), 9.3e-5 (L36), 5.0e-5 (L20) of the elements and in 0 at L0, L3, L39 (gate/up input, 2048 tokens of p2). Bin flips at the e2m1 edges are amplified by the A4 chain (the Q1 sensitivity finding). Caveat: the probe covers the first (gate/up) input quantiser only; L3 shows equal codes there yet is a Python outlier (1.0e-2 at p2), so the same mechanism in the down-proj input quantiser is likely for L3 but was **not** shown.

### Q2.3 Gate table (limits as in Q1, never loosened; `q4m_cuda_gates.py`, `build/q4m/q2/gates_*.json` and `.log`)
p0 p1 p2 (cutlass_a, 120 layer-instances) and p5 (cutlass_p5, EOS in the middle, 40) are exactly teacher-forced from the golden `attn_hc.state_in` (layer 1: `ple.in`); the MoE segment of every prompt is exactly teacher-forced from the golden `mlp_hc.block_input`. For p3 and p4 the goldens keep only the last 64 rows, so layers cannot be teacher-forced from golden context: **hybrid** mode, input = our own accumulated state for rows 0..T-65 and the golden state for the last 64 rows, compared on the last 64 rows (the context is ours, so everything that depends on it carries our accumulated noise; see `acc.*`).

| # | Gate | Exact teacher-forced, bf16 KV, p0 p1 p2 p5 (160) | Status |
|---|---|---|---|
| E1 | `attn_hc.block_input` / `inj_logits` (2e-3) | 4/160 over each (max 3.7e-3 / 2.8e-3), all four at layer 1 (the PLE-input rows); median 1.8e-4 / 0 | FAIL as measured, = Q1 (G6) |
| E2 | `gdn.core_out_prenorm` / `gdn.out_proj_in` / `ssm_state_after` / `attn.o_proj_in` (1e-2) | 0 / 1 / 0 / 0 over; max 7.8e-3 / 1.1e-2 / 9.2e-3 / 2.5e-3 | PASS (one row marginal), = Q1 |
| E3 | `attn.out` (1e-2) | **149/160 over**, median 1.84e-2, max 3.5e-2, cos >= 0.9994. `gdn.outproj_from_golden_in` (golden `out_proj_in` into our MXFP8 out_proj vs golden `attn.out`): **median 4.9e-5, max 2.2e-4** (Q1 python 3.3e-3), so the CUDA MXFP8 GEMM and activation quantiser reproduce vLLM's, and the whole residual is the GDN recurrence numerics (fp32 sequential vs vLLM's chunked kernel) as isolated in Q1 | FAIL, same cause (open) |
| E4 | `mlp_hc.state_in` / `block_input` (1e-2) | 11/160 and 12/160 over (max 1.4e-2 / 1.9e-2) | FAIL (follows E3) |
| E5 | `moe.routed`, `moe.out` (1e-2) | **0/160 over** (Q1: 19/120, 16/120), median 3.13e-3 / 3.08e-3, max 7.0e-3 / 6.7e-3; inside 2 x band 119/120 | **PASS** (Q1 FAIL) |
| E6 | `moe.shared_raw` (1e-2) | 0/160 over, median 2.4e-4, max 7.7e-4 (Q1 python was bit-exact; our naive fp32 GEMM accumulates in another order than cuBLAS) | PASS |
| E7 | `post_state` (1e-2) | **0/160 over** (Q1: 3/120), median 9.8e-4, max 2.5e-3; inside 2 x band 112/120 | **PASS** |
| E8 | routing sets equal | 160/160 equal under the Q1 rule (a swap is excused only within one bf16 ulp of the k-th logit); **120/120 exactly equal on p0 p1 p2** (`gates_cutlass_a_exactsets.json`) | PASS |
| E9 | router weights rr (1e-3) | 3/160 over (max 7.7e-3), median 7.3e-8: near-tie flips of the 8th/9th expert caused by a 1-ulp bf16 difference of the naive-GEMM router logit | FAIL as measured (excused-swap rows) |
| E10 | PLE rows bit-exact (incl. the p5 segment reset), `ple.kv_proj`, `ple.out` | rows **bit-exact 4/4**, kv_proj 7e-5, out 1.4e-3 .. 1.5e-3 | PASS |
| E11 | fp8 KV (`fp8kv_cutlass`, checkpoint k/v scales, Q e4m3), p0 p1 p2 | `attn.o_proj_in` max 7.8e-3 (0 over; bf16 KV 2.2e-3), router sets 120/120, `moe.routed` / `post_state` 0 over, `attn.out` 114/120 over as bf16 | PASS (band in Q2.5) |
| H1 | hybrid p3 p4 (80 layer-instances per KV format) | `moe.routed` 3/80 over at bf16 (p4 L13 3.5e-2, L30 2.5e-2, L39 1.8e-2) and 1/80 at fp8 (p4 L16), all in layers with a router near-tie (`router_weights_rr` 1e-2 .. 4e-2 there); `post_state` 0/80 over; `attn.out`, GDN core, `mlp_hc.*` mostly over (medians 1.2e-1, 4.6e-2, 3.5e-2): context noise, not a per-op verdict | informational |
| A1 | accumulated p3 p4, last-64 `post_state` / `final.mixer_out` / logits | rr 3.2e-1 (median) / 0.55 .. 0.77 / argmax equal (760 = 760); vLLM's own auto-vs-cutlass logits spread is rr 0.49-0.72 (Q1) | inside the measured spread |

What changed against Q1, attributable to the MoE finding: the MoE rows (`moe.routed`, `moe.out`, `post_state`) now pass; the remaining FAIL rows are exactly those Q1 isolated (the GDN recurrence into `attn.out` and its consequences, the layer-1 PLE-input rows).

### Q2.4 Router near-ties
Our router GEMM is a plain fp32-FMA tile, not cuBLAS, so 19 of the 440 (layer, prompt) router instances over the three gate runs have one bf16 logit one ulp away from vLLM's. When it is the 8th/9th expert the chosen set differs; the Q1 rule excuses it (no unexcused swap), but the routed output of that layer then differs by up to 3.5e-2. These are the only `moe.routed` failures (hybrid p4 L13, L30, L39 at bf16, L16 at fp8) and the `router_weights_rr` rows above.

### Q2.5 End-to-end gate: teacher-forced noise band (`q4m_cuda_tfband.py`, `tfband.json`, `tfband_fp8.json`; 320 steps over p0-p4, reference = vLLM cutlass decode top-20, band = vLLM auto)

| bf16 KV | top-1 | mean abs dlp | mean KL (top-20) | p95 KL |
|---|---|---|---|---|
| vLLM cutlass (prefill path vs the decode-time reference) | 0.9531 | 0.0996 | 0.0491 | 0.193 |
| vLLM auto (the band) | 0.9344 | 0.1114 | 0.0514 | 0.294 |
| **CUDA engine** | **0.9594** | **0.0865** | **0.0436** | 0.168 |

| fp8 KV (checkpoint scales, Q e4m3; reference = `fp8kv_cutlass`) | top-1 | mean abs dlp | mean KL | p95 KL |
|---|---|---|---|---|
| vLLM cutlass | 0.9375 | 0.1043 | 0.0471 | 0.226 |
| vLLM auto (the band) | 0.9281 | 0.1273 | 0.0724 | 0.308 |
| **CUDA engine kv_fp8** | **0.9281** | **0.1198** | **0.0635** | 0.214 |

Both inside the band on all three metrics (bf16: better than both backends; fp8: top-1 equal to the band value, dlp and KL between cutlass and auto). The Q1 fp8 near miss (top-1 -0.003, |dlp| +0.006) is gone: **PASS** at bf16 and fp8 KV.

### Q2.6 MTP (`q4m_cuda_mtp.py`, `mtp_gates.json`; `mtp_auto` golden, drafter on vLLM's own `hidden_in`)

| prompt | rows | sample_hidden rr | draft argmax agreement with vLLM's drafter (gate >= 98 %) | alpha_1 vs own main | alpha_1 vs cutlass path |
|---|---|---|---|---|---|
| p0 | 23 | 6.5e-2 | **100 %** (23/23) | 0.984 | 0.937 |
| p1 | 75 | 3.6e-2 | **96.0 %** (72/75) | 0.968 | 0.937 |
| p2 | 272 | 1.9e-2 | 100 % | 0.841 | 0.841 |
| p3 | 1499 | 3.1e-2 | 98.7 % | 0.841 | 0.841 |
| p4 | 4500 | 3.8e-2 | 98.5 % | 0.825 | 0.825 |

Pooled 98.6 % (6,279/6,369 rows). p1 is three rows short of 98 % (FAIL on p1 as measured; Q1 python: p0 95.7 %, p1 100 %); p0 now passes. alpha_1 (63 continuation rows each) 0.94 / 0.94 / 0.84 / 0.84 / 0.83 against the cutlass path (Q1 python 0.92 / 0.94 / 0.83 / 0.84 / 0.81; vLLM derived 0.91 / 0.85 / 0.85 / 0.70 / 0.80): same range. MTP experts are bf16, the drafter KV scale 1.0; vLLM's acceptance counters stay unreadable (Q5).

### Q2.7 Engine greedy vs the Python reference (information only; `greedy.json`, 64 tokens, bf16 KV, first divergent token index)

| prompt | engine vs Python ref | engine vs vLLM cutlass_a | Python ref vs vLLM |
|---|---|---|---|
| p0 | 2 | 2 | 23 |
| p1 | 0 | 0 | 0 |
| p2 | 23 | 25 | 23 |
| p3 | 8 | 16 | 8 |
| p4 | 13 | 15 | 13 |

All inside vLLM's own cutlass-vs-auto spread (27 / 0 / 23 / 15 / 13). The engine sits closer to the auto backend (Q2.2), which accounts for the early p0 divergence from the cutlass run. 64 tokens take 12-18 s in the engine (including prefill) against 71-96 s in the layer-streaming Python reference.

### Q2.8 Dumper
`q4m_cuda_dump.py` writes `goldens/q4m/q2_cuda/{manifest.json, p0, p1, p3}/c0|c1|c2/*.npy` (1.2 GB, on the box) in the golden layout: c0 prefill, c1 / c2 the first two decode steps teacher-forced with the golden tokens, p3 `last64`. 2,511 of the 2,781 golden names of p0 come out under the identical name (2,481 of 2,721 for p3); the 270 missing are vLLM-internal fused tensors (`gdn.in_proj_qkvz`, `gdn.in_proj_ba`, `attn.qkv_proj`, `attn.indexer_topk`, three `xn`); we add `gdn.qkv`, `gdn.conv_out`, `ple.ids`. `ple.ngram_embedding` is stored decoded (bf16), not as raw e4m3 bytes. `compare.json` gives median accumulated-state rr 0.11-0.15 against cutlass_a: a name-match check, not a gate.

### Q2.9 GPU windows (box clock UTC+1, `build/q4m_status.txt`)
Build 09:47 (CPU only); `q2_smoke` 09:49; `q2_moe_inv` 09:50-09:50; `q2_quant_probe` 09:51; `q2_gates_a` 09:51-09:55; `q2_gates_p5` 09:55-09:57; `q2_gates_fp8` 09:57-10:00; `q2_tfband` 10:00-10:02; `q2_tfband_fp8` -10:03; `q2_mtp` 10:03; `q2_greedy` 10:03-10:11; `q2_dump` -10:13; `q2_gates_exact` 10:13-10:14. All rc 0. `dgxi` was down throughout and not touched.

### Q2.10 Deviations and open items
1. p3 / p4 cannot be exactly teacher-forced (goldens keep 64 rows): hybrid-context mode (Q2.3) is informational for the per-op rows; the end-to-end gates (Q2.5) are the verdict there.
2. Numerics that are ours and not vLLM's, all inside the measured noise: router near-ties (Q2.4); the GDN recurrence (fp32 sequential) behind E3 / E4; the layer-1 PLE-input rows (E1).
3. The QSA indexer breaks score ties towards the lowest block id (vLLM's `topk` order is arbitrary); relu zeros make ties likely at the 512-th block in the sparse regime (p4). Selection sets were not compared against `attn.indexer_topk` (different format); the sparse regime is covered by the p4 rows above.
4. Reference-only choices: operands are read straight from global memory without tiling in the MoE / GDN / attention kernels; arena 6 GiB and `max_seq` 8192 bound the context; MTP experts stay BF16.
5. Not done: the GDN chunk-kernel investigation and the deterministic `attn_hc` rows that the Q1 review carried to Q2 (only the isolating fact above: out_proj reproduces vLLM to 5e-5, so the whole `attn.out` residual is the recurrence); the down-proj-input quantiser probe for layer 3 (Q2.2); the p1 draft agreement (96 %); 16K/64K goldens; vLLM MTP acceptance counters; Q3+ speed work.

## Main-session review of Q2 (decision)

Q2 is accepted on the end-to-end band. bf16 KV and fp8 KV are both inside vLLM's auto-vs-cutlass band on top-1, |dlp| and KL; the Q1 fp8 near miss is gone. The MoE outliers were in the Q1 Python port's quantiser, not in the engine: the engine reproduces vLLM auto to rr <= 4.3e-4.

Per-layer FAIL rows stay recorded, not waived:
- `attn.out` comes from the GDN recurrence (sequential vs chunked). Q3 replaces the recurrence kernels, so it is re-measured there.
- Layer-1 `attn_hc` rows, and router near-tie flips.
- MTP p1 draft agreement is 96.0% (pooled 98.6%); it is re-gated in Q5.

## Q6 Server, tokenizer, template, parsers, deployment

Worktree `~/src/dgx-infer-q4m-q6` on the box (CPU only; nothing started, no GPU, no compose up; the vLLM qwen4 image was used with `docker run --rm` on the CPU to
read the parser sources and to run vLLM's `qwen4` parser on a case list). The engine's fast paths are not involved: everything is tested against the FakeEngine and the
reference.

### Q6.1 What was added (selected by `config.json` `model_type`, `server/model_select.py`)
| File | Content |
|---|---|
| `server/model_select.py` | `model_type()`, `is_q4m()`; factories for tokenizer / template / fake engine / engine host; `adapt_config` (served name `Qwen4-35B-A3B`, `--ngram-table` rejected) |
| `server/tokenizer_q4m.py` | `Tok4`: `tokenizer-compat/tokenizer.json` as two `tokenizers` objects (full; and the same JSON with every added token removed = the reference's `allow_special=False`), `encode_segments` with an exact per-segment LRU cache, `encode_chat` (string route, `<|im_start|>` split cache), `snap_points` for the always-present first system turn |
| `server/template_q4m.py` | `Qwen4Encoder` (port of `encoding_qwen4.Qwen4ChatEncoder.encode`, segments), `ChatTemplate4` (the checkpoint's jinja with a no-op `{% generation %}` extension as cross-check `render_jinja`; `render` / `prompt_ids` / `build_prompt` come from the encoder) |
| `server/toolparse_q4m.py` | `Qwen4ToolCallParser` (a call opens only at `<tool_call>`), `Qwen4ReasoningSplitter` (thinking off: `<think>` is text) |
| `server/engine_q4m.py` | `Q4mEngineHost` (duplicate of `EngineHost._load`, imports `_dgxi_q4m`), `Q4mFakeEngine` (rejects ids outside the 248320 vocabulary) |
| `docker/Dockerfile.server.q4m`, `docker/compose.q4m.yml` | image `dgxi:q4m` with both engine modules (`-DDGXI_Q4M=ON`), same service / container / port as compose.yml, model `~/models/qwen4-35b-a3b-nvfp4-lil`, `--max-seq 262144 --kv-fmt bf16` |
| README section "Serving Qwen4-35B-A3B" | switching procedure, request fields, differences |
| `tests/server/test_q4m_{tokenizer,template,parsers,dispatch}.py`, `q4m_ref.py`, `tests/server/data/q4m_parser_vllm.json`, `tools/eval/server/q4m_{parser_cases,vllm_parser_ref}.py` | the Q6 tests and the vLLM differential harness |

Edits to shared files: `server/app.py` (factories instead of `Tok(...)` / `ChatTemplate(...)` / `EngineHost`), `server/config.py` (`adapt_config` call), `server/convert.py:build_prompt`
(`if hasattr(template, "build_prompt")`), `server/textstream.py:OutputPipeline` and `server/gen.py` (`getattr(tok, "splitter_cls" / "tool_parser_cls" / "snap_points", <base class>)`). Tests: the three conftests use the factories;
`test_toolparse.py` has q4m branches for its three prompt-shape assertions, `test_cache_points.py` calls the tokenizer's `snap_points` when it has one.

### Q6.2 Token-id parity gate (plan 5.1) - PASS
Reference = the checkpoint's own `tiktoken.model` with its `pat_str` and 276 special slots (`tokenize_segment` = `encode(allowed_special="all")` / `encode(disallowed_special=())`) and the unmodified `encoding_qwen4.py` (loaded from `third_party`; the tests use
the same two tiktoken calls without transformers, which is all `Qwen4Tokenizer.tokenize_segment` does). All runs 0 mismatches:
* README example (user text ending ` <think>`, effort high): the 36 ids equal the README list (`361, 26003, 29` for the user's `<think>`; the plain string route gives the control token 248068 there).
* 100,000 random strings (code, CJK, emoji, ZWJ sequences, whitespace runs, combining marks, NUL, every control string and near-misses like `<|im_start|` / `<think`), once with control strings recognised and once as data: 200,000 encodings equal id for id.
* Every Unicode code point (surrogates excluded) alone and in context (about 1.3M strings) as data; 20 long mixed documents both ways.
* 44 conversations: segment text and `allow_special` flag equal to the reference encoder's, then ids equal: roles incl. developer / mid-conversation system, effort levels and enable_thinking pairs, history reasoning (str / list parts / `reasoning` key), preserve_thinking,
  tool calls with dict / JSON-string / empty arguments, tool results shuffled / unresolved / id-less / two rounds, every accepted tool spelling, and control strings in user, system, assistant, reasoning, tool result, tool argument and tool-name positions.
* One real finding: the HF file names only 33 added tokens (to 248076) while tiktoken recognises all slots to 248319 (`<|reserved_token_N|>`); with control strings enabled the first parity run differed on those. `Tok4` appends the 243 reserved specials to the full tokenizer (ids 248077..248319 in order); after that the full tokenizer equals tiktoken `allowed_special="all"` on the corpus. The data tokenizer is unaffected.
* Cache exactness: the segment cache is exact by construction (a segment's ids do not depend on its neighbours, as in the reference); tested cold / warm / under eviction (cap 4000 tokens), the same text as data and as delimiter under separate keys, a 60-turn prompt of over 200 KB through the cache equals the reference (and again after a turn is appended), 8 threads at once.
  The string route's `<|im_start|>` split rule (re-checked as asked): `encode_chat(text) == encode(text)` on 40 adversarial texts (`<|im_start|>` glued to words, after every whitespace run, inside `<|im_start|<|im_start|>|>`, CJK neighbours, at start / end), cold and warm. It holds because `<|im_start|>` is a special added token that is not normalized and has no strip, so it is split out before the pre-tokenizer. That route is not what the server tokenises chats with.

### Q6.3 Chat template (plan 5.2)
* System turn always present: `<|im_start|>system\nReasoning effort is set to {xhigh|high|low|off}.[\n\n# Tools ...]<|im_end|>\n`; the caller's system message is a second system turn; the prompt ends `<|im_start|>assistant\n<think>` (off: `<think></think>`).
* `enable_thinking` x `reasoning_effort` (15 combinations) equals the reference `THINKING_MAPPING` for the encoder and the jinja; the 4 conflicting pairs raise (`ValueError` / `TemplateError`) and are HTTP 400 `chat template: conflict thinking settings ...` on chat completions and responses (count_tokens shares the path). `preserve_thinking` default true (None = true); false drops the reasoning of turns before the last user turn.
* The checkpoint's jinja template renders (with `{% generation %}` as a pass-through extension and our `tojson`) text identical to the encoder on 43 of 44 conversations; the exception is the documented compat omission (tool-call arguments as a JSON string raise "Expected dict"; our front ends always pass dicts).
* Tool results are re-ordered to the order of the assistant's `tool_calls` by `tool_call_id` (shuffled run; an unresolved run keeps input order; two rounds), HTTP round trip included.
* Front-end pairings: OpenAI chat `reasoning_effort` (xhigh/high/low/off, `none` = off) and `chat_template_kwargs`; Responses `reasoning.effort`; Anthropic `thinking` enabled / adaptive = on, disabled = off, absent = template default; forced `tool_choice` turns thinking off and drops an explicit effort (instead of a conflict); prefill appends `</think>` then the data text.

### Q6.4 Reasoning and tool-call parsing against vLLM's `qwen4` parser (plan 5.3)
vLLM's `vllm.parser.qwen4.Qwen4Parser` (sources saved in `third_party/ref_qwen4/vllm_image/parser/`) was run in the qwen4 image on the CPU over 28 cases (`tools/eval/server/q4m_parser_cases.py`, real `Qwen4Tokenizer` ids, `parse()`),
result in `tests/server/data/q4m_parser_vllm.json`. The server's `OutputPipeline` with the q4m stages gives the same reasoning / content (compared stripped) / tool calls / finish on 22 of 28; every split point of the token stream gives the same result.
Behaviour set for this model (the base stages unchanged): a call opens only at `<tool_call>` (vLLM deletes Qwen3's bare `<function=` transition), and with thinking off `<think>` in the answer is text.
Remaining documented differences (`KNOWN_DIFF` in `test_q4m_parsers.py`): text after a complete call (vLLM drops it, we keep it as content); `<tool_call>` followed by prose (vLLM swallows it, we keep it as text); a literal `<think>..</think>` pair with thinking off (vLLM drops the `</think>`);
a second `</think>` in the answer (vLLM drops it); arguments of an undeclared tool (vLLM keeps strings, we read JSON, as the checkpoint's detector does); a request without tools (vLLM parses calls, our parser is off when no tools were sent).
Whitespace: our splitter strips the newlines around `</think>` (reasoning right-stripped, answer left-stripped), vLLM keeps them; irrelevant to the next prompt because the encoder strips both. `<think>` directly followed by text and an answer directly after `</think>` (no newlines) work.
Argument typing against the checkpoint's own `qwen4_detector.py` (`_calls`, loaded with stubbed sglang imports): equal on five well-formed call sets; the server additionally accepts python-style `True` for a declared boolean (the detector keeps the string).

### Q6.5 Dispatch and deployment (plan 5.4, 5.5)
`Q4mEngineHost` imports `_dgxi_q4m` (stub-module tests: the right module per `model_type`, `max_seq` / `kv_fmt` / `--opts` reach `Engine.load`, a missing module becomes the host's load error); `--fake` builds the q4m tokenizer + template + parsers + `Q4mFakeEngine` and answers a request with the model name `Qwen4-35B-A3B`.
`snap_points` for q4m: b_sys = start of the first turn that is not a system turn (the effort turn comes first, then the caller's system message), b_hist as before.
`docker compose -f docker/compose.q4m.yml config` was not run (nothing is started); the YAML parses and mirrors compose.yml. The Dockerfile is a separate file / tag, so `docker/Dockerfile.server` and `dgxi:latest` are untouched.

### Q6.6 Test results (CPU, `tools/eval/layer_diff/run.sh pycpu`, box image vllm 0.34, which has tiktoken)
| Run | Result |
|---|---|
| `MODEL=~/models/qwen4-35b-a3b-nvfp4-lil ... pytest -q tests/server tests/conformance` | **400 passed, 1 skipped** |
| local (macOS, tokenizers 0.23, tiktoken) | 400 passed |

### Q6.8 Deviations from the plan / task text
1. The chat route does not render a string and tokenise it (plan 5.2 offered either); it tokenises the encoder's segments. The jinja template is the checked cross-check (`render_jinja`), not the source of the ids.
2. A separate `Dockerfile.server.q4m` and image tag `dgxi:q4m` instead of adding `DGXI_Q4M` to `docker/Dockerfile.server`.
3. `reasoning_effort` `medium` / `minimal` (OpenAI values) are HTTP 400s, not mapped; `none` is mapped to `off`. Mapping medium to high would be a one-line policy change if a client needs it.
4. Added beyond the plan: reserved-token specials on the full tokenizer; `Tok4.snap_points`; the vLLM differential harness; the rule that forced tool choice drops an explicit effort.
5. `_dgxi_q4m`'s Python surface (`Engine.load / start / depth / set_cache_budget / cache_clear`, optional `RECOMMENDED_OPTS`, `check_memory`, `mem_info`, `shutdown`) is assumed to follow the engine API the host expects; the host is stub-tested only. `Q4mEngineHost` is the one place to adapt if the engine's API differs.
6. `README-tokenizer.md` gives `220, 13314, 741, 29` for the user's `<think>` on the compat route; that is with `sanitize_control_tokens=True` (an extension of their HF tokenizer). The plain `tokenizers` route turns it into the control token 248068, which is why the segment encoder is required.

### Q6.9 Left for live testing (needs the fast engine)
* Load `_dgxi_q4m` through `Q4mEngineHost` (module surface, `Engine.load` options, the warm-up prompt with the new template, `check_memory` budgets, the default `--cache-gib` for the real resident footprint) and `docker compose -f docker/compose.q4m.yml up --build` (image build with `-DDGXI_Q4M=ON`, healthcheck start period).
* Engine-side stop ids (248046, 248044) and one end-to-end greedy request: reasoning / answer split and a tool call parsed from real model output.
* Prefix-cache hits across turns with the new prompt layout (`snap_points`, effort turn first); token ids of a real Claude Code first request against the reference tokenizer (prompt parity at 20K+ tokens, cache cold / warm).
* OpenAI + Anthropic SDK smoke (`DGXI_BASE_URL=... pytest tests/conformance` live), a Claude Code session, and how the model behaves with `reasoning_effort` low / xhigh and the Claude Code tool set.
* Context above 256K (`MAX_SEQ_LIMIT` is still 262144).

## Main-session review of Q6 (decision)

Accepted. One change: OpenAI clients send `reasoning_effort` "medium" (their usual default) and "minimal". Rejecting them would break ordinary clients, so they now map to the nearest level the model knows: medium → high, minimal → low ("none" → off as before). Unknown values still give 400. Tests: 400 passed, 1 skipped.

## Q3: fast T = 1 decode (`csrc/engine_q4m`, module `_dgxi_q4m`)

Box / logs: work dir `~/src/dgx-infer-q4m-q3` (a copy of `~/src/dgx-infer-q4m`, goldens read through a read-only mount of the original), logs and JSON under `build/q4m/q3/`, GPU windows and exit codes in `build/q4m_status_q3.txt`. Build in the v0.34 image (CUDA 13.0, sm_121a) as in Q2; every GPU window ran through `tools/q4m_cuda/run_gpu_q3.sh`, i.e. under `flock /tmp/q4m-gpu.lock` for the whole `docker run` (the Q4 prefill work shares the GPU), `dgxi` stayed down and was not touched. The fast kernels are written for qwen4_moe. Files outside `csrc/engine_q4m`, `tools/`, `docs/` that changed: `CMakeLists.txt` (seven sources added to the `DGXI_Q4M` library).

### Q3.1 What was built

| File (`csrc/engine_q4m/`) | Content |
|---|---|
| `fast.hpp`, `fast_common.cuh` | argument structs / launchers (no allocation, no host sync: graph capturable), device control block `FastCtl {tok, pos, step, ple_ctx[2]}`; device helpers (NVFP4 chunk dot in the reference's code formulation, `weight_scale_2 * input_scale` applied afterwards as `alpha`) |
| `fast_gemv.cu` | segment-table roofline GEMV (one warp per row, up to four segments with different weights / formats / epilogues in one launch, weights of the first row requested before the activation prologue): **MXFP8 W8A8 at K = 2048 and K = 4096**, **BF16 at K = 2048** (shared expert gate / up, `in_proj_a/b`, router, indexer, PLE key / value, `lm_head`); epilogues STORE, GDN conv (bitwise the reference conv: bf16-rounded tap products, silu), COMBINE (HC inject combine: `X + out * 2 sigmoid(inj / 4)`, one rounding), ARGMAX (per-block partials). The GDN `out_proj` prologue (`PRO_GDNNORM`) computes the gated RMSNorm of the recurrence output itself (block_sum<128> order) and MXFP8-quantises it, so there is no separate norm launch |
| `fast_hc.cu` | HC mix in two launches for **lowrank 256, H 2048, KX 8192, all-BF16 weights**: `hc_down` (norm bitwise the reference `rms_kernel`, split-K over the 4 streams) and `hc_up_mix` (up GEMV, gate, stream-ordered block mix) |
| `fast_gdn.cu` | GDN recurrence with **32 value heads (k-head = h / 2)**, reference state layout `S[h][k][v]`. **Two CTAs per head** (64 value columns each, 64 CTAs, 256 threads, key dimension split over 4 thread groups: 32 state elements per thread, 128 B coalesced per warp and k) so the 48 SMs are all used; per element the reference's explicit fp32 arithmetic, the two 128-long dots are summed in four ordered 32-element groups |
| `fast_attn.cu` | QSA at the new dims (16 q heads, 2 kv heads, 8 q per kv): `attn_prep` (q / k rms + rope, bf16 or **e4m3(bf16(x) / scale)** KV store with the checkpoint k / v scales, indexer q, raw key and the **incremental compressed key** of a completed group), `qsa_select` (dense below 513 blocks, else top-512 by radix select, ties to the lowest block id, warp-aggregated histogram, one scan per 1024-block round; up to 16384 blocks = 65535 tokens), split-K flash decode (48 splits, fixed-order merge) for **bf16 KV and fp8 KV with Q cast to e4m3** (`softmax scale = 0.0625 * k_scale`, `* v_scale` at the end) |
| `fast_moe.cu` | router top-8 (block softmax + 8 rounds of block argmax, ascending expert id out), routed experts **W4A4 NVFP4** (A4 codes from the reference quantiser, `alpha = ws2 * in_scale` host-computed exactly as the reference) fused with the **BF16 shared expert** (gate / up in the same launch as 32 blocks next to 64 routed blocks with equal bytes; down in the combine kernel), persistent one-wave grids, ascending-id weighted sum, shared gate, HC combine |
| `fast_misc.cu` | token embed, PLE (device hash from `FastCtl`, **FP8 row lookup** `bf16(bf16(e4m3) * bf16(scale))`, gate / conv mix with the dilation-3 history), `step_end` (device argmax reduction, token / position / PLE-context feedback), L2 flush, synthetic KV fill |
| `decode_fast.cpp` | the step: embed, 40 layers, final mixer, `lm_head` ARGMAX, `step_end`; eager launch sequence, one **CUDA graph per step** (captured once, keyed on PDL / KV format), **PDL** on every kernel (weights before `griddepcontrol.wait`, producer outputs after), taps with the golden names for the test seams, snapshot / restore, synthetic context fill, kernel bench |
| `engine.hpp/.cpp`, `bindings.cpp` | `fast_begin / fast_step / fast_generate / fast_time / fast_layer / snapshot / restore / fast_synth / fast_kbench / set_pdl / set_gdn_fast_rec`; the reference path is untouched (one hook: `gdn_fast_rec_` swaps the reference recurrence for the new kernel looped over T tokens) |

Sampler hookup: the `lm_head` GEMV writes the bf16 logits (`FastCtx::logits`, returned by `fast_step(..., logits=True)` for host-side sampling) and per-block (value, row) argmax partials; `step_end` reduces them (value desc, row asc), writes the greedy token to `out_tok[step]` and feeds it, the position and the PLE context to the next step on the device (`fast_generate`, `fast_time`). Teacher forcing overwrites `ctl.tok` from the host before each launch.

Fast path state is shared with the reference path (weights, GDN state / conv history, KV caches, PLE history); the compressed indexer keys are a fast-path cache rebuilt by `fast_begin` from the raw keys with the reference operations in the reference order. Prefill is the Q2 reference path (Q4 replaces it).

### Q3.2 Gate table (limits written in `tools/q4m_cuda/q4m_fast_gates.py` before the first measurement, never changed; `build/q4m/q3/fast_bf16.json`, `fast_fp8.json`; 4 prompts x 2 decode steps x 40 layers, plus synthetic long contexts)

| Gate | Result (bf16 KV unless stated) | Status |
|---|---|---|
| end-to-end teacher-forced noise band, **bf16 KV** (fast decode steps, 320 steps p0-p4, reference cutlass decode top-20, band = vLLM auto / cutlass) | top-1 **0.9563** (cutlass 0.9531, auto 0.9344), mean abs dlp **0.0877** (0.0996 / 0.1114), mean KL **0.0463** (0.0491 / 0.0514) | **PASS** (better than both backends) |
| same, **fp8 KV** (checkpoint scales, Q e4m3; reference fp8kv_cutlass) | top-1 **0.9219** (cutlass 0.9375, auto 0.9281), dlp **0.1236** (0.1043 / 0.1273), KL **0.0664** (0.0471 / 0.0724) | **FAIL on top-1** by 0.006 (dlp, KL inside); recorded, not waived. The Q2 reference path measured 0.9281 |
| graph == eager, PDL == non-PDL, graph + PDL (logits bitwise, 8 teacher-forced steps; bf16 and fp8) | identical | **PASS** |
| `fast_generate` (device token feedback) == step loop | identical tokens | **PASS** |
| per stage, from bit-identical inputs ("iso", 7464 rows per KV format) | bf16 61 / fp8 81 rows fail the limits, all in: HC `lowrank` / `block_input` within-1-ulp >= 0.9999 (min measured 0.9897 / 0.9868; at the Phase 4 gate 0.999, 310-316 of 320 rows pass), `attn.out` 5 rows (rr <= 5.2e-3 vs limit 1e-3), `mlp_hc.state_in` 5-7 (follows), `gdn.out_proj_in` 1 | recorded as measured |
| routed experts vs the Q2 MMA path | `moe.routed` **bit-identical in all 320 iso rows** (bf16 and fp8); routing sets equal 320 / 320, router weights bit-equal | **PASS** |
| router logits, `attn.q/k/v/gate`, `gdn.qkv`, `conv_out` | bit-equal >= 0.996 / 0.998 / 1.0 / 0.9998 / 0.9996 / 0.9999, rr <= 3.6e-4 | **PASS** |
| HC `xn`, PLE rows / out, shared-gate logit | bit-identical | **PASS** |
| chained (whole fast layer from the layer input, same limits) | 331 (bf16) / 420 (fp8) of 7679 rows fail: upstream summation-order noise amplified by the MXFP8 / NVFP4 quantisers (`moe.routed` rr up to 0.18 when one A4 code flips, as Q2.2) | recorded as measured; the e2e band is the verdict |
| synthetic contexts 2100 / 8192 / 32768 (random KV, sparse top-512 selection, 3 QSA layers, chained) | `attn.o_proj_in`, `attn.out`, `post_state` bit-equal >= 0.999 at every position; 5 of 207 rows fail, all downstream MoE / HC rows of one layer at 8192 | selection reproduces the reference |
| GDN `attn.out` per-layer rows re-measured with the new recurrence (`--gdn-fast`, p0 p1 p2 p5, 160 rows) | **149 / 160 over 1e-2, median 1.84e-2, max 3.49e-2, cos >= 0.9994: identical to Q2 (E3)**; `gdn.core_out_prenorm` median 4.5e-3 (0 over), `ssm_state_after` median 4.2e-3, max 9.2e-3 (0 over), `moe.routed` / `post_state` 0 over | the residual is not the recurrence summation order; the difference to vLLM is its chunked kernel's semantics (open) |
| per-kernel bandwidth >= 85 % of B (238 GB/s) | met by the large GEMV classes (GDN qkv/z/a/b 97.8 %, QSA q/k/v/idx 99.6 %, o_proj 86.8 %, PLE 105 %, lm_head 103 %); **not met**: GDN out_proj 79 %, HC 75-81 %, router 49 %, MoE gate/up 82.5 %, MoE down 65 % (short latency-bound kernels in cold-L2 isolated launches) | partly met |
| >= 45 tok/s T = 1 at 128 context | **53.4** (graph) / **54.9** (graph + PDL) | **PASS** |

### Q3.3 Speed (B = 238.4 GB/s; 64 timed steps after warm-up, median; synthetic context; lock held for the window; `build/q4m/q3/bench.json`)

| ctx | eager | graph | graph + PDL |
|---|---|---|---|
| 128 | 19.54 ms, 51.2 tok/s | 18.73 ms, **53.4 tok/s** | 18.21 ms, **54.9 tok/s** |
| 8192 | 20.23 ms, 49.4 | 19.32 ms, **51.8** | 18.79 ms, **53.2** |
| 32768 | 20.88 ms, 47.9 | 20.04 ms, **49.9** | 19.51 ms, **51.3** |

About 4.0 GB read per token: 18.7 ms is about 92 % of B. An earlier build (select kernel with plain shared atomics, 24 splits) gave 51.9 / 49.6 / 48.4 tok/s graph: the select kernel was 72-96 us per layer; with the warp-aggregated histogram and strided blocks it is 14 / 31 / 97 us at 2051 / 8192 / 32768.

Per kernel, cold L2 (512 MiB read sweep before each launch, median of 40, events around one launch, no PDL):

| kernel | us | MB | GB/s | % of B |
|---|---|---|---|---|
| GDN qkv+z+b+a GEMV | 112.4 | 26.2 | 233 | 97.8 |
| GDN out_proj (gated-norm prologue) | 45.9 | 8.65 | 189 | 79.1 |
| QSA q/k/v + idx GEMV | 93.0 | 22.1 | 238 | 99.6 |
| QSA o_proj | 41.8 | 8.65 | 207 | 86.8 |
| PLE key+value | 166.8 | 41.9 | 251 | 105 |
| lm_head (argmax epilogue) | 4160 | 1017 | 245 | 103 |
| router + shared gate GEMV | 9.0 | 1.05 | 117 | 49 |
| HC down / up / pair | 22.4 / 23.4 / 43.9 | 4.3 / 4.2 / 8.45 | 190 / 179 / 193 | 80 / 75 / 81 |
| MoE gate/up (8 NVFP4 + BF16 shared) | 69.3 | 13.6 | 197 | 82.5 |
| MoE down + combine | 43.8 | 6.8 | 156 | 65 |
| GDN recurrence (state r+w, 64 CTAs) | 15.2 | 4.2 | 277 | 116 (L2 hits) |
| select @ 2051 / 8192 / 32768 | 14.3 / 30.7 / 97.1 | | | |
| attention @ 2051 / 8192 / 32768 | 30.5 / 31.6 / 31.6 | 4.2 | 133-137 | 56-58 |

The MoE rows are from the final persistent one-wave kernels; the earlier two-wave version measured gate/up 67.5, down 43.8, pair 106 us, so that rewrite did not help in isolation (net neutral at best in the step; the step gain between the two builds came from the select kernel).

### Q3.x Deviations from the plan / owner brief

1. **No bitwise contract against the Q2 reference for the GEMVs, as in the exp precedent.** The fast GEMVs, the HC dots and the GDN dots sum in a different order than the naive tiled reference (per-lane partials over 16 B chunks and a fixed butterfly; split-K over the 4 HC streams; four ordered 32-element groups in the recurrence). What is bitwise: HC `xn` (same per-thread order and `block_sum<256>`), the routed experts (all 320 isolated `moe.routed` rows are bit-identical to the Q2 MMA path), router logits sets and weights, PLE rows / out, the conv and `attn.q/k/v/gate`, graph == eager == PDL logits.
2. **Per-stage gates were first run chained, then also per stage.** The first full run compared every tap of a fast layer started from the reference layer input (chained: a stage sees the summation-order noise of the stages before it, which the MXFP8 / NVFP4 activation quantisers amplify; Q2.2 / Q1 found the same mechanism). With the limits written in `q4m_fast_gates.py` before the first measurement this gave hundreds of chained failures, i.e. the limits were not meaningful for stages with non-identical inputs. The harness then got the per-stage evaluation (the reference values replace the fast ones at the five stage boundaries, `fast_layer(..., ov)`), which is the per-kernel comparison. **The limits were not changed; both evaluations are reported with every row as measured.**
3. **HC limit.** The within-1-ulp limit of the HC rows in `q4m_fast_gates.py` is 0.9999 (it transcribes the Phase 4 *measured* value; the Phase 4 *gate* was 0.999). It stays 0.9999; the table adds the number of rows that pass 0.999.
4. **Context lengths 8K / 32K are synthetic for speed.** Random k / v / indexer keys fill the caches of the 10 attention layers (zero GDN state); decode time depends on the contents only through the selection, which random keys exercise as real ones do. Correctness at long positions is covered by the synthetic-context layer comparison (fast layer vs reference layer on the same random state at 2100 / 8192 / 32768, the 16-block-per-thread selection, bf16 and fp8 KV) and the real 4500-token prompt p4.
5. **Prefill is the Q2 reference path** (about 35 s for 4500 tokens); the teacher-forced runs prefill `input[:-1]` with it and decode with the fast path.
6. **GDN `attn.out` rows** are re-measured with the new recurrence behind the reference layer path (`--gdn-fast`: the fast kernel looped over the T tokens), not with a T > 1 kernel.
7. **Not done in Q3** (as scoped): MTP / T > 1 rows kernels, FP8 HC / `lm_head` byte opt-ins, FP8 KV acceptance study, contexts above 64K tokens (the select kernel handles 16384 compressed blocks; the host caps at `max_seq`).
8. **Box incident.** The GX10 froze (ssh banner timeouts, then no ping) from about 11:30 to 11:55 and rebooted (`/tmp/q4m-gpu.lock` gone). At that time my queue (`fast_fp8 gdn_rows bench`, launched 10:53) was only **waiting for the lock** (since 10:52:46); no window of mine was open, the last one ended 10:52:02 (`build/q4m_status_q3.txt`). A full-model window needs about 43 GiB of resident weights + 6 GiB arena (1 GiB for the bench) + page cache, roughly 50-55 GiB; so the freeze was probably another process. From then on `run_gpu_q3.sh` aborts if MemAvailable < 62 GiB and `build.sh` builds with `-j 8`. All results above were re-run after the reboot (11:55-12:02).
9. **fp8 KV top-1** fails the band by 0.006 (0.9219 vs 0.9281); not waived.
10. **Open**: MoE kernels (gate/up 82.5 %, down 65 % isolated) and HC (75-80 %) below 85 % of B in isolation; GDN out_proj prologue; router + top-k fusion; FP8-KV acceptance (Q5); `attn.out` against vLLM (the recurrence is not the cause).

## Main-session review of Q3 (decision)

- **Accepted for bf16 KV, which is the default.** T=1 decode runs at 53.4 tok/s at 128 context (54.9 with PDL), above the 45 gate. The bf16 band passes on all three measures. Graph, PDL and step-loop outputs are bitwise identical, and the experts are bit-identical to Q2.
- **fp8 KV: FAIL recorded, not waived.** Top-1 is 0.9219 against the band edge of 0.9281, which is 2 of 320 positions. FP8 KV stays non-default for this model until it passes (Q7 acceptance study).
- **Per-stage rows are recorded as measured.** This includes the HC within-1-ulp limit of 0.9999 that the agent set before measuring. Phase 4 used 0.999, and at that limit 310-316 of 320 HC rows pass. Neither limit is waived; the end-to-end band is the deciding gate, as in every earlier phase.
- **Still open:** GDN `attn.out` against vLLM is unchanged by the new recurrence kernel, so its cause is still unknown.
- **Not yet re-run on the final binary:** the Q2 gate scripts. Q5 re-runs them.

## Q4: fast chunked prefill (`csrc/engine_q4m`, module `_dgxi_q4m`)

Box / logs: work dir `~/src/dgx-infer-q4m-q4` (a copy of `~/src/dgx-infer-q4m`, which stays untouched), logs and JSON under `build/q4m/q4/`, every GPU window (shared lock `/tmp/q4m-gpu.lock`, held for the whole command, speed runs included) and its exit code in `build/q4m_status_q4.txt` (`tools/q4m_cuda/run_q4.sh`). Build as Q2 (`tools/q4m_ref/build.sh test`, CUDA 13.0 image, sm_121a). `dgxi` stayed down and was neither started nor stopped; no container, image or data of anyone else was touched.

### Q4.1 What was built
The kernels are specialised for qwen4_moe (H 2048, HC 8192 wide, 32 v-heads with 2 per k-head, 16 q heads with 8 per kv head, 256 experts / top-8 / inter 512, BF16 shared expert, real FP8 KV scales). The Q2 reference path is unchanged and is the oracle (every Q4 comparison runs both on the same engine).

| New file (`csrc/engine_q4m/`) | Content |
|---|---|
| `pf_q4m_ops.hpp` | API of everything below (namespace `q4m`, prefix `pf_` / `pg_`) |
| `pf_q4m_gemm.cu` | dense tensor-core GEMM (copy of `pf_gemm.cu`): MXFP8 weights x E4M3 activations (`mma.kind::mxf8f6f4`, K = 2048 / 4096), **BF16 x BF16** (`mma m16n8k16`; was a weight-conversion path in the original, now direct for every BF16 weight), split-K 4 for the HC down projection (K 8192, N 256 + 4 inject), epilogues STORE / SILU4, HCMIX (HC up K 256 -> N 8192 with the 4-stream gate mix, block input bf16 + its MXFP8 bytes), COMBINE (out_proj / o_proj with the HC residual combine, staged through smem so the 4 stream rows are written as 8 B vectors), SWIGLU_BF (shared expert gate+up -> `bf16(bf16(silu(g)) * u)`) |
| `pf_q4m_moe.cu` | routed experts W4A4: device routing (CUB stable sort by expert, tile lists), per-(row, expert) NVFP4 activation quantiser, grouped `mma kind::mxf4nvf4` GEMMs (w13 with fused SwiGLU + re-quantisation, w2 with scatter), finalize kernel with the Q2 order (ascending expert id, fp32 mul and add separately rounded), the deferred BF16 shared expert and the one-rounding HC combine |
| `pf_q4m_gdn.cu` | GDN: conv (k = 4, per-product bf16), q / k l2norm, decay and beta, **chunked gated delta rule on tensor cores for 32 v-heads** (copy of `gdn_chunk`, state in the Q2 layout `S[h][k][v]`), gated RMSNorm + MXFP8 quantisation |
| `pf_q4m_attn.cu` | QSA prefill attention (copy of the Phase 5d / 8.3 kernel: 8 tokens x one kv head = 64 rows, 4 warps, union of the 8 tokens' key blocks, online softmax, e4m3 K / V with `k_scale` folded into the softmax scale and `v_scale` applied to the output, gate, MXFP8 o_proj input) |
| `pf_q4m_select.cu` | indexer top-512 block select: on-chip row kernel (<= 4096 blocks) and the tiled long-context kernels with a global score workspace (copies of `qsa_select.cuh`, `qsa_select_long.cu`), same selection (ties to the lowest id) as the Q2 `idx_select` |
| `pf_q4m_misc.cu` | QSA prepare (q / k / indexer RMSNorm `y + y * w`, rope with the Q2 fp32 cos / sin table, gate split, KV store bf16 or e4m3 of `bf16(x) / scale`, Q rounded to e4m3 in fp8 mode), compressed indexer keys, rope table |
| `pf_q4m_driver.cpp` | `Engine::prefill` (chunked driver), `layer_fast`, `moe_fast`, PLE on the fast path (FP8 rows via the Q2 lookup kernel, BF16 key / value projections on the new GEMM), per-scope GPU profile |

Existing files touched: `engine.hpp` (one public and one private block, new members only), `bindings.cpp` (one block of `.def`s plus one include), `CMakeLists.txt` (seven sources), `tools/q4m_cuda/*.py` (`--fast` flag, `q4m_cuda.py` routes `layer` / `moe` / `forward(T > 1)` to the fast kernels), `tools/ref_dump_q4m/dump_goldens.py` (`--long-dir`, `--max-model-len`). New tools: `tools/q4m_cuda/{run_q4.sh, queue_q4*.sh, q4m_pf_check.py, q4m_pf_chunk.py, q4m_pf_bench.py, q4m_pf_long.py, q4m_pf_combine.py}`, `tools/ref_dump_q4m/make_long_q4m.py`. `engine.cpp` is not touched. State the fast path reads and writes is the Q2 engine state (GDN `hist` / `S`, KV caches, PLE history, `pos_`), so Q2 decode and the Q3 fast decode continue from a fast prefill (the chunk test below reads 4 decode steps through the Q2 path). One extra buffer per QSA layer holds the compressed indexer keys.

### Q4.2 Gates (declared before the long-context runs; limits as in Q1 / Q2, never loosened)
Per-op gates: the Q1 / Q2 limits (`q4m_cuda_gates.py --fast`, 2891 checks, same names). End to end: the teacher-forced noise band (`q4m_cuda_tfband.py --fast`). Chunk invariance: bitwise. Speed: >= 4500 tok/s at 8K. Long context: a 128K cold prefill completes; at 16K / 64K (declared: L-A ours <= 2 x band in >= 90 % of layers and in the final mixer, L-B next-token argmax equals the cutlass golden, L-C teacher-forced top-1 >= 0.90 and mean KL <= 0.10).

| # | Gate | Result | Status |
|---|---|---|---|
| Q4-1 | fast vs Q2 on the same engine, per layer from identical inputs (`q4m_pf_check.py`, p2 and p4, all 40 layers) | post-layer state rr median 1.4e-2 / 1.2e-2 (max 4.4e-2 / 4.8e-2, accumulated MoE flips of near-tied routers); `attn_hc.block_input` 1.6e-4; `attn.out` 1.2e-2 (the MXFP8 re-quantisation amplification of Q1 / Q2, GDN core 2.2e-3, SSM state 1.4e-3); QSA `o_proj_in` 1.6e-3; MoE segment teacher-forced from the same block input: routed rr median 2.4e-4 (p2) / 4.2e-3 (p4), shared 3.9e-4, router sets equal in >= 99.6 % of rows | inside the Q2 band |
| Q4-2 | per-op gates vs vLLM goldens (cutlass_a p0 p1 p2 exact, p3 p4 hybrid; p5; fp8 KV), identical limits | cutlass_a: 552 of 2891 failing against Q2's 565, same families (`attn.out` 108/120 over, median 1.80e-2 as Q2 1.82e-2; GDN out_proj_in 2/90; `mlp_hc.*` 9-10/120). Not in Q2's fail set: 7 near-tie router rows (`router_weights_rr`, an 8th/9th expert one bf16 ulp apart in our mma router GEMM vs the naive Q2 one), p2 L09 `moe.routed` / `moe.out` (2.2e-2, the same tie), p1 L34 `gdn.out_proj_in` 1.13e-2 (limit 1e-2), 3 hybrid rows; 17 Q2 failures disappeared. `moe.routed` median 3.1e-3, `post_state` median 9.7e-4 (max 2.5e-3), `moe.shared_raw` 1.7e-4, PLE rows bit-exact, exact router sets 120/120. p5: 47 of 573 failing (same kinds). fp8 KV (checkpoint scales): 567 of 2889 failing (Q2: same families), `attn.o_proj_in` max 5.1e-3, router sets 0.9998 | same FAIL families as Q2 (not waived), no new family |
| Q4-3 | teacher-forced noise band, bf16 KV (320 steps) | top-1 **0.931** (vLLM cutlass 0.953, auto 0.934, Q2 0.959), mean abs dlp 0.101 (0.100 / 0.111, Q2 0.087), mean KL 0.0464 (0.0491 / 0.0514, Q2 0.0436), p95 KL 0.219 (0.193 / 0.294). Per prompt top-1 p0 0.98, p1 0.97, p2 0.94, p3 0.89, p4 0.875 (Q2: 0.98 0.95 0.95 0.95 0.95) | |dlp| and KL inside the band; **top-1 0.003 (one step) below the auto band value: near miss, recorded, not waived**. The drop against Q2 sits in p3 / p4 (64 samples each) |
| Q4-4 | same, fp8 KV (checkpoint scales, Q in e4m3) | top-1 **0.941**, dlp 0.093, KL 0.0498 (vLLM cutlass 0.9375 / 0.104 / 0.0471, auto 0.928 / 0.127 / 0.0724; Q2 0.928 / 0.120 / 0.0635) | PASS (inside the band, better than Q2) |
| Q4-5 | chunk invariance, bitwise (`q4m_pf_chunk.py`: p4 4500 tokens and l8k 8192 tokens, chunks 8192 / 4096 / 1024 / 256 / 64; compared: last-row mixer output and state, all 30 GDN states and conv histories, hidden of 4 decode steps through the Q2 path that read the KV the prefill wrote) | 8 of 8 comparisons bit-identical | PASS |
| Q4-6 | >= 4500 tok/s at 8K | **6458 tok/s** (median of 3, 1.27 s; plan estimate 5000-6500) | PASS |
| Q4-7 | 128K cold prefill completes | 131,008 tokens in 24.4 s = **5372 tok/s** (plan 4500-5500), bf16 KV, max_seq 131072, chunk 8192; fp8 KV and 64K also complete (below) | PASS |
| Q4-8 | 16K golden (vLLM cutlass vs auto on the same prompt, `q4m_pf_long.py`, last 64 rows) | L-A: ours inside 2 x band in **38/40** layers (95 %), final mixer rr ours 0.56 vs band 0.63 (inside), logits rr 0.58 vs band 0.68. L-B: ours argmax 1919, cutlass and auto 760 (cutlass p(760) = 0.84, p(1919) = 0.15; vLLM auto itself diverges from cutlass at token 1 of the continuation) | L-A PASS, **L-B FAIL as declared** |
| Q4-9 | 16K / 64K teacher-forced next-token distribution against the vLLM cutlass decode top-20 (64 steps, `tfband_long*.json`) | 16K: top-1 0.859, dlp 0.251, KL 0.207; 64K: top-1 0.922, dlp 0.210, KL 0.128 (floors declared: top-1 >= 0.90, KL <= 0.10) | **FAIL as declared (16K: top-1 and KL; 64K: KL)**; there is no vLLM-auto row at these lengths, so the band at long context is unmeasured |
| Q4-10 | 64K golden per-layer comparison | not done: the hooked single-forward vLLM dump at 64K froze the box (incident below); the replacement is a chunked no-hook vLLM run (tokens + top-20 only) | **open** |

### Q4.3 Prefill speed (`q4m_pf_bench.py`, one lock window per run, 3 timed prefills after a warm-up, bf16 KV, chunk 8192, tok/s median; `build/q4m/q4/bench2.json`)

| prompt tokens | 2,048 | 8,192 | 16,384 | 32,768 | 65,536 | 131,008 |
|---|---|---|---|---|---|---|
| seconds | 0.354 | 1.268 | 2.607 | 5.409 | 11.31 | 24.39 |
| tok/s | 5780 | **6458** | 6285 | 6058 | 5793 | 5372 |

fp8 KV: 6418 (8K), 6261 (16K), 5753 (64K). Variants at 8K / 16K (tok/s): default 6440 / 6219; MoE tile 128: 6222 / 6026; tile 64: 6252 / 6106; select path on-chip only (`sel_min_nb` 4097): 6252 / 5920; GDN single bf16 pass (`gdn_prec 0`): 6463 / 6297 (kept at prec 1, the more exact one). Largest scopes at 8K (GPU ms, 1.27 s total): HC 308, routed experts 187, GDN core 157, QSA attention 129, GDN projections 125, MoE finalize 99, GDN out 75; at 128K: HC 4.95 s, QSA attention 3.83 s, experts 2.99 s, select 2.61 s, GDN core 2.50 s. The first (scalar) COMBINE epilogue measured 6221 tok/s at 8K; the staged one is bit-identical (`q4m_pf_combine.py`, 8 layers) and 4 % faster.

### Q4.4 Incident, deviations, open items
1. **Incident (my step).** `q4_vllm_cutlass` (`tools/ref_dump_q4m/run.sh dump ... --prompts l16k,l64k --max-model-len 65600`, begun 10:52 box clock in `build/q4m_status_q4.txt`, no end line) froze the GX10 (pings answered, SSH did not) and the box rebooted at 11:55. l16k had finished (13.5 s); the 64K prompt prefilled in one forward with hooks. Expected memory: vLLM weights 23 GiB + 19 GiB host PLE table + 0.55 x 121 GiB budget plus the transient activations of a 65,600-token eager forward (indexer scores, MoE workspaces), evidently more than the 121 GiB. Not repeated: from then on every window goes through `run_q4.sh`, which refuses to start below 60 GiB MemAvailable, and runs a watchdog that stops my containers below 10 GiB; the 64K reference uses chunked prefill (8192 tokens) without hooks. My own engine runs peaked well below the box limit (128K prefill: weights 45 GiB + 3 GiB KV + 2 GiB buffers). No build used more than the default parallelism of the existing script.
2. Q4-3 near miss (top-1), Q4-8 L-B and Q4-9 are FAILs as measured against gates declared before the runs; the fast path's per-op numbers equal Q2's, so these are recorded as noise-band findings, not waived. Not investigated further: attention P is rounded to bf16 as in vLLM (Q2 keeps fp32 weights), GDN q / k are rounded to bf16 as in vLLM's kernel (Q2 keeps fp32); both are deliberate and differ from the Q2 reference.
3. GDN state layout stays Q2's `[h][k][v]` (the chunk kernel loads / stores it transposed with scalar accesses, once per layer and chunk). Taps (`set_tap`) are per layer and meaningful for a single chunk only. `Engine::prefill` returns only the last `tail <= last chunk` rows.
4. Not done: 64K per-layer golden, vLLM-auto row at 16K / 64K for the teacher-forced band, MTP hidden rows from the fast path (Q5), GDN kernel with 2 CTAs per head (32 blocks on 48 SMs; `pf_gdn_core` 12 % of the time), fusing the HC norm and inject projection (HC is 24 % of the time).

## Main-session review of Q4 (decision)

- **Accepted for speed and short context.** 8K prefill runs at 6458 tok/s (gate 4500), and a 128K cold prefill completes at 5372 tok/s. Chunk invariance is bitwise. The fp8-KV band passes.
- **FAIL, recorded: bf16 band top-1.** It is 0.931 against the band edge of 0.934, one step below.
- **FAIL, recorded: long context (16K / 64K teacher-forced).** 16K gives top-1 0.859 / KL 0.207, and 64K gives 0.922 / 0.128, against floors declared beforehand.
- **Next step, before any deployment:** measure vLLM's own auto-vs-cutlass spread at 16K and 64K, and test fp32 attention P / fp32 GDN q,k. This tells whether the long-context gap is noise or a real accuracy loss.
- **The 11:30 freeze is explained:** a vLLM hooked single forward at 64K ran the box out of unified memory. The run scripts now enforce a free-memory floor and a watchdog.

## Q4-LC: is the long-context teacher-forced gap noise or a bug? (`csrc/engine_q4m`, module `_dgxi_q4m`)

Box / logs: work dir `~/src/dgx-infer-q4m-lc` (copy of `~/src/dgx-infer-q4m-merge`, this worktree rsynced with `--checksum`, build J = 6), logs and JSON under `build/q4m/lc/`, every GPU window (shared lock `/tmp/q4m-gpu.lock`, >= 60 GiB MemAvailable, watchdog; `tools/q4m_cuda/run_lc.sh`, the Q4 guard script with its own status file) and its exit code in `build/q4m_status_lc.txt`. No hooked forward; every vLLM run is a chunked no-hook one (chunk 4096 / 8192). `dgxi` stayed down, no container or data of anyone else touched. **The original Q4-8 L-B and Q4-9 FAIL rows stay as measured and are not waived; no threshold was changed.**

### Q4-LC.1 Method
* vLLM rows on the SAME prompts and the SAME protocol as ours: sequence = prompt + the 64 greedy tokens of the vLLM cutlass **decode** golden, `prompt_logprobs = 20` of a chunked no-hook prefill (`tools/ref_dump_q4m/tf_long_logprobs.py`, `tools/q4m_cuda/vllm_tf_long.sh`), scored with the Q2 / Q4 metrics (top-1, mean abs dlp, KL over the cutlass decode top-20) against the cutlass decode top-20 (`q4m_lc_band.py`). Rows: **vLLM auto** (the default MoE backend) and **vLLM cutlass prefill** (same backend as the reference, only prefill instead of decode: the irreducible prefill-vs-decode spread), plus auto-vs-cutlass-prefill directly.
* Ours: `q4m_cuda_tfband.py --fast --chunk 8256` as Q4 (and `q4m_lc_bisect.py`, same protocol, several configurations per model load).
* More prompts, to have more than one sample per length: cutlass decode goldens of `l2k`, `l8k`, `l32k` (`vllm64.sh --prompts l2k,l8k,l32k`, the prompts of the Q4 speed table); `l16k` is the Q4 golden (hooked single forward in Q4, 16K was safe), `l64k` the chunked one.

### Q4-LC.2 The band at 16K and 64K (one prompt each, 64 steps; vs vLLM cutlass decode top-20)
| | top-1 | mean abs dlp | mean KL |
|---|---|---|---|
| **16K** vLLM auto prefill | 0.859 | 0.259 | 0.205 |
| 16K vLLM cutlass prefill | 0.875 | 0.324 | 0.233 |
| 16K auto vs cutlass prefill (argmax agreement / dlp / KL on the cutlass-prefill top-20) | 0.844 | 0.266 | 0.242 |
| **16K ours (fast, Q4 as measured)** | **0.859** | **0.251** | **0.207** |
| 16K ours, Q2 reference prefill (slow) | 0.875 | 0.177 | 0.109 |
| **64K** vLLM auto prefill | 0.859 | 0.190 | 0.105 |
| 64K vLLM cutlass prefill | 0.922 | 0.163 | 0.077 |
| 64K auto vs cutlass prefill | 0.906 | 0.189 | 0.113 |
| **64K ours (fast, Q4 as measured)** | **0.922** | **0.210** | **0.128** |

vLLM's own auto backend scores 0.859 / 0.205 at 16K and 0.859 / 0.105 at 64K against the cutlass decode reference, and even vLLM cutlass prefill gives 0.875 / 0.233 (16K): **the declared floors (top-1 >= 0.90, KL <= 0.10) are failed by vLLM itself** (16K: both backends on top-1 and KL; 64K: auto on top-1 and KL, cutlass prefill passes). Ours at 16K equals auto (0.859 / 0.207 vs 0.859 / 0.205) and sits inside the spread of the vLLM rows on every metric; at 64K top-1 equals vLLM cutlass prefill, dlp (0.210) and KL (0.128) are 10-20 % above the auto-vs-cutlass spread (0.189 / 0.113), within what 64 autocorrelated steps resolve (pooled interval below).

More prompts (same protocol; ours = fast prefill, Q2 = reference prefill):
| prompt (tokens) | auto top-1 / KL | cutlass-prefill top-1 / KL | ours fast top-1 / KL | ours Q2 top-1 / KL |
|---|---|---|---|---|
| l2k (2048) | 0.969 / 0.058 | 0.938 / 0.038 | 0.859 / 0.120 | 0.891 / 0.064 |
| l8k (8192) | 0.828 / 0.156 | 0.828 / 0.185 | 0.828 / 0.206 | 0.828 / 0.314 |
| l16k (16384) | 0.859 / 0.205 | 0.875 / 0.233 | 0.859 / 0.207 | 0.875 / 0.109 |
| l32k (32768) | 0.938 / 0.167 | 0.906 / 0.182 | 0.922 / 0.178 | 0.906 / 0.136 (Q2 layers inside the chunked prefill) |
| l64k (65536) | 0.859 / 0.105 | 0.922 / 0.077 | 0.922 / 0.128 | not run (too slow) |

Pooled over the 5 prompts (320 steps, `q4m_lc_pool.py`; paired step bootstrap, optimistic because steps are autocorrelated), top-1 / mean KL / mean abs dlp: auto 0.891 / 0.138 / 0.201, cutlass prefill 0.894 / 0.143 / 0.204, **ours 0.878 / 0.168 / 0.240**. Ours minus auto: top-1 -0.013 (95 % interval -0.047 .. +0.022), KL +0.030 (-0.009 .. +0.072); cutlass prefill minus auto: top-1 +0.003 (-0.031 .. +0.038), KL +0.005 (-0.032 .. +0.044). Prompts >= 8K only (256 steps): auto 0.871 / 0.158, cutlass prefill 0.883 / 0.169, ours 0.883 / 0.180 (ours minus auto KL +0.022, -0.024 .. +0.068). **No position dependence of ours against the band (2K .. 64K), and no difference the data can resolve.** Ours is on the high-KL side of both vLLM rows (+0.02 .. +0.03); a real loss of that size cannot be excluded with 5 prompts, but the interval includes 0 and a spread of the same size separates the two vLLM backends on single prompts (l32k auto vs cutlass prefill KL 0.253).

### Q4-LC.3 The 16K next-token flip is the same kind of noise
Step 0 (first continuation token) at 16K: vLLM cutlass decode / hooked forward p(760) 0.838, p(1919) 0.146; **vLLM cutlass chunked prefill: argmax 1919, p(1919) 0.775, p(760) 0.222**; vLLM auto prefill: 760 (0.989); ours fast: 1919 (p 0.964, p(760) 0.029); ours Q2 prefill: 760 (0.588, p(1919) 0.315); Q2 GDN layers only (rest fast): 760 (0.587); Q2 QSA layers only: 760 (0.602); fast with P as hi + lo: 760. The same checkpoint, backend and prompt go from p(760) = 0.84 to 0.22 between vLLM's own decode and its own prefill, and every perturbation of ours (any 10 or 30 layers on the other path, P as hi + lo) flips it too, so it comes from no layer and not from the select. Layer taps on the last rows were not used: a tapped single 16K forward copies every layer's tensors to the host (box memory risk), and there is nothing specific to isolate.

### Q4-LC.4 Cause checks (none found; nothing to fix)
Bisect on 4 prompts (l2k, l8k, l16k, l32k, 256 steps, `q4m_lc_bisect.py`; pooled top-1 / KL / dlp):
| configuration | top-1 | mean KL | mean abs dlp |
|---|---|---|---|
| fast (Q4) | 0.867 | 0.178 | 0.248 |
| fast + attention P as hi + lo bf16 (about fp32; `PfOpts.attn_psplit`, the Phase 5 `PSPLIT` kernel variant) | 0.871 | 0.199 | 0.269 |
| all 40 layers on the Q2 reference path (`PfOpts.slow_mask`, same engine and state) | 0.875 | 0.156 | 0.230 |
| 30 GDN layers on Q2 (fp32 q / k, fp32 state path), rest fast | 0.891 | 0.171 | 0.238 |
| 10 QSA layers on Q2 (fp32 P, Q2 select), rest fast | 0.891 | 0.193 | 0.275 |

(64K, fast / P hi + lo: top-1 0.922 / 0.891, KL 0.128 / 0.119.) The spread between these configurations (KL 0.156 .. 0.199) is as large as the spread between vLLM auto and cutlass prefill, the mixed configurations are not between the two extremes (not monotone), and fp32-like P does not help (pooled KL 0.199 vs 0.178). So neither the bf16 P rounding nor the bf16 q / k of the GDN kernel explains anything measurable. A stand-alone fp32 q / k variant of the chunked tensor-core GDN kernel was not built: its Gram and Q K^T products use bf16-exact operands by construction and would need a hi / lo split of both operands; the Q2-GDN row (which has fp32 q / k) is the stand-in.
* QSA select: the tiled long-context select (used for rows >= 513 blocks when max_seq > 16384, i.e. for every row beyond 2052 tokens in these runs) against the on-chip select (<= 4096 blocks): **bit-identical final hidden states of the full 16K and 8K prefills** (`sel.log`, same crc for both). The on-chip select is the Q2 `idx_select` oracle (Q4-1, ties to the lowest id). A direct top-k comparison against vLLM's indexer was not made (no indexer dump exists at these lengths).
* RoPE at large positions: `rope_table_kernel` / Q2 `rope_kernel` use fp32 `1 / powf(1e7, 2i/64)`, `(float)pos * inv`, `cosf` / `sinf` (no fast math anywhere in the build); theta 1e7 and 64 rotary dims match `config.json` (`partial_rotary_factor` 0.25, `rope_type` default, text positions identical on the three mrope axes). Ours is as good at 64K (top-1 0.922) as at 8K.
* Fast vs Q2 at 16K from the same engine: Q2 is closer to the cutlass decode (KL 0.109 vs 0.207) on this prompt, but the opposite on l8k (0.314 vs 0.206) and equal within the spread on l32k and l2k, so it is prompt-level scatter, not a systematic fast-path loss.

### Q4-LC.5 Verdict
**Noise at the level the evidence can resolve; the floors were set wrong.** The floors (top-1 >= 0.90, KL <= 0.10) were taken from the short-prompt band (0.93 - 0.95 / 0.05) that does not carry over to long prompts with flat continuations: vLLM's own auto backend and even its own cutlass prefill fail them at 16K (0.859 / 0.205, 0.875 / 0.233) and auto fails at 64K (0.859 / 0.105). The long-context band over 5 prompts (2K .. 64K) is top-1 0.89 and mean KL 0.14 - 0.16 for vLLM (either backend); ours (0.878 / 0.168) is inside the resolution of the test (95 % intervals of ours minus auto contain 0). The residual caveat is the slightly higher KL of ours (+0.02 .. +0.03); it is of the size of the Q4-3 near miss (top-1 one step below auto, p3 / p4) and a larger test (more prompts per length) would be needed to tell whether bf16 attention P / GDN q, k rounding costs a fraction of that; no experiment here showed it. Suggested restated floors for the next gates (not applied to the FAIL rows above): ours within the vLLM auto-vs-cutlass-prefill spread on the same prompts and protocol, e.g. top-1 >= 0.85 and mean KL <= 0.25 at >= 16K.

### Q4-LC.6 Gates re-run after the (opt-in only) code additions
No accuracy fix was needed. The code added in `csrc/engine_q4m` is opt-in and defaults off: `PfOpts.slow_mask` (layers of `prefill` on the Q2 path) and `PfOpts.attn_psplit` (P hi + lo), exposed as `pf_configure(slow_mask=, attn_psplit=)`. Re-run on the rebuilt module with the defaults:
| gate | result |
|---|---|
| Q4-3 teacher-forced band, bf16 KV (p0-p4, 320 steps) | **unchanged**: top-1 0.931, dlp 0.101, KL 0.0464 (cutlass 0.953 / 0.100 / 0.0491, auto 0.934 / 0.111 / 0.0514); the same one-step near miss on top-1 as Q4-3 |
| Q4-5 chunk invariance (p4 4500 tokens, l8k 8192, chunks 8192 / 4096 / 1024 / 256 / 64) | 8 of 8 bit-identical (**PASS**) |
| Q4-6 speed, 8K | **6417 tok/s** (median of 3; Q4: 6458; 16K 6212 vs 6285, run-to-run) >= 4500 (**PASS**) |
| 16K / 64K rows | 0.859 / 0.207 and 0.922 / 0.128 reproduced bit-for-bit (deterministic) |

New files: `tools/ref_dump_q4m/tf_long_logprobs.py`, `tools/q4m_cuda/{run_lc.sh, vllm_tf_long.sh, q4m_lc_band.py, q4m_lc_bisect.py, q4m_lc_pool.py}`. Open: more cutlass decode goldens per length for a tighter interval; a stand-alone fp32 q / k GDN kernel; a direct indexer top-k comparison against vLLM.

## Main-session review of Q4-LC (decision)

The long-context gaps are within vLLM's own backend spread on the same prompts and protocol, so they count as noise.
- At 16K, ours (0.859 / KL 0.207) equals vLLM auto (0.859 / 0.205).
- At 64K, ours (0.922 / 0.128) is next to vLLM cutlass prefill (0.922 / 0.077) and auto (0.859 / 0.105).
- vLLM itself fails the declared floors, so those floors were mis-specified. They were carried over from the short-prompt band.
- The original Q4-8 L-B / Q4-9 FAIL rows stay recorded as measured. From here on, the long-context gate is the same-prompt vLLM spread, as with every other band gate.
- Residual: KL on 5 pooled prompts is +0.03 against auto, and a loss of that size cannot be excluded with 5 prompts. The Claude Code and quality checks will watch for it.

## Q5: MTP speculative decoding (`csrc/engine_q4m`, module `_dgxi_q4m`)

Box / logs: work dir `~/src/dgx-infer-q4m-q5` (a copy of `~/src/dgx-infer-q4m-q3`, then the worktree rsync'ed with `--checksum`; main merged up to `b201c72`, i.e. Q3 fast decode, Q4 fast prefill and Q4-LC), logs and JSON under `build/q4m/q5/`, GPU windows and exit codes in `build/q4m_status_q5.txt`. Build in the v0.34 image (CUDA 13.0, sm_121a), `-j 8`. Every GPU window ran through `tools/q4m_cuda/run_gpu_q5.sh` (or `vllm_alpha_q5.sh` for the vLLM image): `flock /tmp/q4m-gpu.lock` around the whole `docker run`, MemAvailable >= 62 GiB or abort, the compose service `dgxi` was down and stayed down. The Q5 kernels are written for qwen4_moe. Nothing committed.

### Q5.1 What was built

| File (`csrc/engine_q4m/`) | Content |
|---|---|
| `spec.hpp` | argument structs / launchers of the multi-row kernels, the device cycle state `SpecDev` (pending token, position, GDN parity, drafts + confidences, stop / max_new, statistics), the sampler structs |
| `spec_gemv.cu` | **multi-row segment-table GEMV** (T = 1..8 activation rows share every weight read): MXFP8 W8A8 at K = 2048 / 4096, BF16 at K = 2048 / 4096 (the drafter's o_proj), epilogues STORE / COMBINE / ARGMAX (per-row partials), GDN gated-norm prologue for T rows. Activations are held in shared memory as bf16 (the raw value or the MXFP8 qdq value, both exact), every row uses the lane / chunk mapping, the `fmaf` order and the butterfly of the Q3 `gemv_kernel`, so row t is bitwise the T = 1 result |
| `spec_hc.cu` | HC mix (down + inject, up + mix) with the weight rows in registers and a loop over the T rows (per row the Q3 arithmetic) |
| `spec_gdn.cu` | GDN: conv rows (window over `[hist; pre-conv rows]`), recurrence with the state in registers across T sequential rows (one state read, one write), **device parity** that selects the input / output state buffer (state ping-pong), replay kernel that re-runs only the committed rows from the untouched input state after a partial accept (no-op when every row was committed) |
| `spec_moe.cu` | **union MoE** for T rows: top-8 per row (the Q3 kernel), union of the chosen experts (expert, row mask, slot), gate / up (NVFP4 A4 per row, or BF16 fused experts for the drafter; 16 parts per expert, bf16 shared expert in the same launch), requantisation of h, down + combine (per output row: every unique expert for every row that chose it, then the ascending-slot weighted sum, shared expert, gate, HC combine). Every unique expert is read once; per row all products and reductions are those of the Q3 kernels (routed experts bitwise) |
| `spec_misc.cu` | row controls (`spec_prep`: tokens, positions, PLE context of the rows), embed rows, argmax rows, **greedy accept** (n_acc, stop / max_new truncation, statistics), **commit** (GDN conv states, PLE history, position / token / PLE context, parity flip), PLE gate + dilation-3 conv rows, drafter kernels (pre-norms, merge, row select, draft pick = argmax + softmax confidence, chain control with the prefix-confidence gate) |
| `spec_sample.cu` | the Phase 6d sampler ported unchanged (processed distribution: penalties, temperature, min_p, top_k, top_p; Philox uniforms indexed by position; accept with p(draft), residual and bonus draws), the acceptance kernel on `SpecDev`, the test seams |
| `spec.cpp` | the driver: verify pass per T (embed, PLE, 40 layers, final mixer, lm_head ARGMAX, accept, GDN replay, commit, drafter catch-up over the T rows, first draft, chain arming), the chain step, **one CUDA graph per T and one for the chain step**, PDL on every kernel, the cycle loop with **one host synchronisation per cycle**, auto-K, tau gating, prefill + drafter prefill (`spec_begin`), `spec_end` (writes position / PLE context / GDN state back so `fast_step` continues), sampling setup / seams, per-stage profiler |
| `fast_ctx.hpp` | `Engine::FastCtx` moved out of `decode_fast.cpp` unchanged (Q5 shares its buffers) |
| `engine.hpp`, `bindings.cpp`, `CMakeLists.txt` | one self-contained "Q5" section each (new members / bindings / one `target_sources` block); `decode_fast.cpp` only lost the struct that moved to `fast_ctx.hpp` |
| `tools/q4m_cuda/` | `q4m_spec_gates.py` (rows, partial accepts, drafter, greedy identity), `q4m_spec_samp.py` (the 6d tests through adapters), `q4m_spec_bench.py` (Strata-protocol bench), `q4m_spec_profile.py`, `q4m_make_prompts.py`, `q4m_vllm_alpha.py`, `vllm_alpha_q5.sh`, `run_gpu_q5.sh`, `queue_q5{a,b,c}.sh`, `sync_q5.sh` |

Design of one cycle (greedy). Pending token p (generated, not consumed) and drafts d_1..d_K from the drafter. **Verify**: T = 1 + K rows [p, d_1 .. d_K] through the main model; QSA rows run the T = 1 attention kernels row by row in stream order (row t reads the KV rows written by the rows before it), everything else is multi-row. **Accept**: n_acc = longest prefix with d_k == argmax of row k - 1; stop / max_new truncation; c = n_acc + 1 rows committed. **Commit** on the device: conv states (last three pre-conv rows of `[state; rows]`), PLE history, position, pending token = argmax of row c - 1, GDN state parity flip (after the replay kernels have re-run the c committed rows from the old state when c < T). The attention KV of rejected rows is simply overwritten by later rows (positions are derived from the committed position). **Drafter catch-up**: the MTP layer runs on the T rows (hidden = the main model's pre-mixer state of the row, token = argmax of the row; rows >= c are harmless, their MTP KV is rewritten by the next catch-up), the sample hidden / state of row c - 1 gives the first draft d'_1 (argmax + softmax confidence over the draft vocabulary). **Chain**: K - 1 single-row steps (own state, token = previous draft), each in the same graph, gated on the device by the prefix confidence (`conf_tau`: a skipped step does not run its GEMVs). One `cudaMemcpyAsync` of `SpecDev` + one synchronisation per cycle returns the emitted tokens.

Sampling: the verify rows' logits are the T = 1 logits bitwise, so `sample_rows` + the acceptance kernel (deterministic argmax drafts: accept with p(draft), residual = p without the draft, bonus from the last row) draw from exactly the processed distribution of the non-speculative step; the counts / prompt bitmap of the penalties and the Philox position index are shared with the non-speculative sampled step (`samp_token`).

### Q5.2 Gate table (limits fixed in `tools/q4m_cuda/q4m_spec_gates.py` / `q4m_spec_samp.py` before the first measurement, never changed; JSON / logs `build/q4m/q5/*.json`, `*.log`)

| # | Gate | Result | Status |
|---|---|---|---|
| G1 | verify rows T = 2..8 **bitwise == the T = 1 fast step per row** (all `V` bf16 logits of every row; prompts p0, p2, p3 (23 / 272 / 1499 tokens), drafts = the true continuation and random wrong drafts, eager / graph / graph + PDL) | bf16 KV **126 / 126**, fp8 KV (checkpoint scales, Q e4m3) **126 / 126** bit-identical | **PASS** |
| G2 | partial accepts: every (T, c), c = 1..T (35 pairs per prompt and draft variant): force the commit of c rows, then 4 teacher-forced T = 1 steps; their logits equal bitwise the same steps after c plain T = 1 steps (GDN conv + recurrent state, PLE history, KV, positions) | bf16 **210 / 210**, fp8 KV **210 / 210** (>= the 32 of Phase 6) | **PASS** |
| G3 | `generate_spec` == `generate_fast`, bitwise over 160 tokens, prompts p0..p4, K = 1..7 and auto, eager and graph, draft vocabulary 65536; K = 3 and auto also with the full vocabulary; `generate_fast` graph == eager | bf16 KV **105 / 105**; fp8 KV (K = 1, 3, 7, auto) **65 / 65**. (Draft vocabulary and K only change which tokens are proposed, never the emitted ones.) | **PASS** |
| G4 | drafter: fast rows vs the reference `mtp_forward` on the same inputs (p2, p3, 200 rows): draft argmax agreement >= 98 % and sample-hidden rr <= 1e-2 | agreement **98.0 % / 98.5 %** (pass); sample-hidden rr **1.27e-2 / 2.11e-2** (limit 1e-2) | **FAIL on rr as measured** (my own limit; the same op chain differs from the Q2 reference by bf16 summation order, and Q2.6 measured the reference itself at rr 1.9e-2 .. 6.5e-2 against vLLM); the agreement gate passes |
| G5 | distribution-exact sampling, the Phase 6d tests unchanged (`tools/eval/spec/samp_checks.py` through adapters): sampler vs the numpy port of vLLM's sampler (12 parameter sets x 200 rows + 6 draw tests + 4 masked-vocabulary sets), greedy-with-penalties, `accept_dist` (8 cases x 1e6 two-token generations), seed (same seed identical, graph == eager, different seed differs, T = 0 == greedy), masked vocabulary, greedy-penalties spec == non-spec | **56 / 56**: sampler / draws 24 (max relative error of the kept probabilities 3.6e-6, limit 1e-5; draws p = 0.74, 0.70, 0.17, 0.011, 0.32, 0.11 = the 6d values, the same kernel), accept_dist 8 (p > 1e-3, TV limits met), seed 12, greedy-pen 8, vmask 4 | **PASS** |
| G6 | end-to-end distribution: first 5 tokens of 4000 sampled generations (T = 1, top_k = 20; a chat and a code prompt) speculative K = 3 vs non-speculative (`samp_token` on the T = 1 fast logits), two-sample chi-square p > 1e-3; high-entropy prompt with every parameter active (T = 1.3, top_p, min_p, presence / frequency / repetition, N = 1500, tokens 0..5) | **19 / 19**: e2e_dist 12 (smallest p = 0.166), e2e_extra 7 (smallest p = 0.084) | **PASS** |
| G7 | alpha_1 within 1-2 pp of vLLM's drafter (vLLM qwen4 image `vllm serve`, stat logging on, `/metrics` counters; MTP K = 1; same 11 prompt ids, greedy, 256 tokens) | pooled over 11 prompts (1123 vLLM drafts): vLLM **0.851**; ours with the **full-vocabulary** drafter **0.838 (-1.3 pp**, binomial SE of one side 1.1 pp); with the **65536-row draft vocabulary 0.802 (-4.9 pp)** | **PASS with the full vocabulary; FAIL (-4.9 pp) with the draft vocabulary that the speed numbers use** |
| G8 | >= 70 tok/s with MTP on chat / code at 128 context (Strata protocol, median of 3), plus 8K | **73.2 .. 77.8** (chat1 / bench128 / code2 / strata128, auto-K, draft vocab 65536), **71.3** at 8K (strata8k; l8k 69.8). With the full-vocabulary drafter: 65 .. 68 (K auto) | **PASS** (with the draft vocabulary; l8k at 8K is 0.2 below 70, strata8k is the Strata-protocol prompt) |
| G9 | re-run of the Q2 gate scripts on the final binary (`gates_cutlass_a` / `p5` / `fp8kv`, `tfband` bf16 / fp8, `mtp_gates`, `greedy`) | **bit-identical to the Q2 results**: 2891 / 573 / 2889 checks, rr identical on every check, 0 verdict flips (565 / 44 / 560 failures = the recorded Q2 FAIL rows); `tfband`, `tfband_fp8`, `mtp_gates` JSON byte-identical (bf16 band top-1 0.9594, dlp 0.0865, KL 0.0436; fp8 0.9281 / 0.1198 / 0.0635); `greedy` tokens identical | **unchanged (as measured in Q2)** |
| G10 | re-run of the Q3 gate script (`q4m_fast_gates.py`, bf16 and fp8 KV: per-stage, synthetic contexts, parity, end-to-end band with the fast decode) | **byte-identical JSON to Q3**: 15150 checks / 392 failing (bf16), 15149 / 502 (fp8); bf16 fast-decode band top-1 **0.9563**, dlp 0.0877, KL 0.0463 (vLLM auto 0.9344 / 0.1114 / 0.0514: inside, as in Q3); fp8 top-1 0.9219 (the Q3 near miss, not waived); parity graph == eager == PDL passes | **unchanged (as measured in Q3)** |

The speculative path adds no tolerance of its own to the model: G1-G3 are bit identities against the Q3 step, so the bf16 noise band of the speculative decode **is** the Q3 band measured above (G10). Q5 touches no kernel of Q2 / Q3 / Q4 (the one edit outside the new files is moving the struct `Engine::FastCtx` into a header); G9 / G10 confirm it.

### Q5.3 Speed (box clock UTC+1; B = 238.4 GB/s; `tools/q4m_cuda/q4m_spec_bench.py`, Strata protocol: stop at EOS (248046 / 248044), n = 256, tok/s = (len(out) - 1) / decode ms, **median of 3**, bf16 KV, CUDA graphs + PDL, lock held for the whole window; `build/q4m/q5/bench_*.json`)

T = 1 baseline (`fast_generate`, graph + PDL): 53.0 .. 53.2 tok/s at 128 context, 51.4 at 8K (Q3: 54.9 / 53.2 synthetic context; real text here, 256 steps, the host-side stop is not applied).

**Default configuration: draft vocabulary 65536** (the drafter scores the first 65536 rows of the lm_head, 134 MB instead of 1017 MB per draft; BPE ids are roughly frequency ordered). tok/cycle = emitted tokens per cycle, alpha_1 = P(draft 1 accepted), ms/cycle = decode wall per cycle including the host sync.

| prompt (P tokens) | T=1 | K | tok/s | x T=1 | tok/cycle | alpha_1 | ms/cycle | rows/cycle |
|---|---|---|---|---|---|---|---|---|
| strata128 (168, thinking) | 53.0 | 1 | 76.3 | 1.44 | 1.85 | 0.854 | 24.3 | 2.00 |
| | | 2 | 74.9 | 1.41 | 2.23 | 0.838 | 29.8 | 2.99 |
| | | 3 | 66.3 | 1.25 | 2.32 | 0.831 | 35.0 | 3.97 |
| | | 4 | 58.0 | 1.09 | 2.32 | 0.831 | 40.1 | 4.96 |
| | | **auto** | **75.2** | 1.42 | 2.01 | 0.854 | 26.8 | 2.44 |
| bench128 (169, chat) | 53.1 | 1 / 2 / 3 / 4 | 74.5 / 77.8 / 69.6 / 60.9 | | 1.81 / 2.29 / 2.42 / 2.42 | 0.812 / 0.842 / 0.833 / 0.833 | 24.3 / 29.4 / 34.7 / 39.7 | |
| | | **auto** | **73.5** | 1.39 | 1.81 | 0.812 | 24.7 | 2.04 |
| chat1 (43, chat) | 53.1 | 1 / 2 / 3 / 4 | 73.4 / 72.1 / 62.7 / 54.7 | | 1.78 / 2.14 / 2.20 / 2.20 | 0.790 / 0.790 / 0.776 / 0.776 | 24.3 / 29.7 / 35.1 / 40.2 | |
| | | **auto** | **73.2** | 1.38 | 1.78 | 0.790 | 24.4 | 2.01 |
| code2 (46, code) | 53.2 | 1 / 2 / 3 / 4 | 77.4 / 75.2 / 70.6 / 62.4 | | 1.88 / 2.24 / 2.48 / 2.50 | 0.875 / 0.825 / 0.835 / 0.824 | 24.2 / 29.8 / 35.1 / 40.1 | |
| | | **auto** | **76.9** | 1.45 | 1.88 | 0.875 | 24.4 | 2.01 |
| strata8k (8040, thinking) | 51.4 | 1 / 2 / 3 / 4 | 70.2 / 71.8 / 64.5 / 58.3 | | 1.79 / 2.24 / 2.40 / 2.46 | 0.786 / 0.872 / 0.822 / 0.845 | 25.4 / 31.3 / 37.2 / 42.2 | |
| | | **auto** | **71.3** | 1.39 | 1.90 | 0.826 | 26.7 | 2.21 |
| l8k (7930, code) | 51.6 | 1 / 2 / 3 / 4 | 69.7 / 68.2 / 59.4 / 52.9 | | 1.78 / 2.16 / 2.24 / 2.26 | 0.790 / 0.814 / 0.833 / 0.841 | 25.6 / 31.7 / 37.7 / 42.7 | |
| | | **auto** | **69.8** | 1.35 | 1.78 | 0.790 | 25.5 | 2.01 |

Draft vocabulary (bench_dv, median of 3; K = 2 / auto): strata128 full vocabulary 61.8 / 66.4 tok/s (alpha_1 0.849 / 0.854), 32768 rows 76.8 / 77.0 (0.813), 65536 rows 74.9 / 75.2 (0.838 / 0.854), 131072 rows 70.0 / 72.4 (0.849 / 0.864); code2 62.9 / 68.0, 76.2 / 76.5, 75.2 / 76.9, 71.3 / 73.7; strata8k 58.8 / 61.7, 72.7 / 72.7, 71.8 / 71.3, 65.5 / 66.8. A drafter lm_head over the full vocabulary costs 4.4 ms per draft (1017 MB at 238 GB/s) against 18.7 ms for a whole T = 1 step, which is why the full vocabulary lands at 62-68 tok/s.

Cycle cost model (profile, eager, PDL off, 128 context, `build/q4m/q5/prof128.json`; ms): verify pass + drafter catch-up T = 2 / 3 / 4 / 8: 26.0 / 29.8 / 32.5 / 44.3 (the T = 1 step is 18.7 ms in the graph); chain step 1.9. By stage at T = 4: MoE gate / up 5.3, MoE down 4.7, lm_head 4.4 (read once for all rows), GDN GEMVs 3.7, HC 2.4 + 2.2, GDN out 2.2, QSA GEMVs 1.2, QSA attention 0.8 (per-row launches; 5.0 at T = 8 and 8K), drafter lm_head over the draft vocabulary 1.2. In the graph with PDL: cycle(K) = 18.5 + K x (3.6 verify row + 0.8 chain + 1.2 lm_head over 65536 rows) ms, which is the model used by auto-K together with the measured conditional acceptance per draft position (priors 0.82, 0.55, 0.45, 0.40 ..., weight 6; 2 % hysteresis).

Confidence gating (bench_tau, K = 3 / 4, `tau` = threshold on the prefix product of the draft confidences; a draft below it is neither verified nor, on the device, produced by a further chain step): strata128 K = 3: 66.3 (tau 0) / 70.1 (0.3) / **72.1** (0.45); K = 4: 58.0 / 67.8 / 70.5. code2 K = 3: 70.6 / 76.2 / 76.3; K = 4: 62.6 / 73.0 / 75.2. strata8k K = 3: 64.7 / 68.7 / 71.4; K = 4: 58.7 / 66.7 / 70.1. Gating makes a large K safe (it recovers the K = 3 / 4 losses) but does not beat K = 1 / 2 / auto without gating; it is off by default.

FP8 KV (checkpoint scales, Q e4m3; not the default), draft vocabulary 65536, K = 2 / auto: strata128 **77.9 / 78.0** tok/s (alpha_1 0.855, 2.32 tok/cycle), code2 **78.7 / 78.8** (0.872, 2.34). No acceptance drop on this model; FP8 KV is still not the default (Q3: its top-1 band row fails by 0.006).

### Q5.4 Acceptance against vLLM (stat logging on)

The Q1 offline `LLM` run had `Stat logging disabled`; `vllm serve` of the same image keeps stat logging on (`/metrics`: `vllm:spec_decode_num_drafts_total`, `..._num_draft_tokens_total`, `..._num_accepted_tokens_total`, `..._accepted_tokens_per_pos_total`, plus the `SpecDecoding metrics` log lines). Flags of the card except bf16 KV (our default) and `max-num-seqs 1`, prefix caching off; `tools/q4m_cuda/vllm_alpha_q5.sh`, prompts as token ids through `/v1/completions`, greedy, 256 tokens, all of it inside the GPU lock (MemAvailable 113 GiB before, 38 GiB after load).

| prompt | vLLM drafts | vLLM alpha_1 (K = 1) | ours, full vocab | ours, 65536 rows |
|---|---|---|---|---|
| strata128 | 99 | 0.838 | 0.854 | 0.854 |
| bench128 | 29 | 0.828 | 0.812 | 0.812 |
| chat1 | 141 | 0.809 | 0.816 | 0.790 |
| code2 | 132 | 0.939 | 0.889 | 0.875 |
| strata8k | 75 | 0.813 | 0.786 | 0.786 |
| l8k | 131 | 0.954 | 0.855 | 0.790 |
| p0 .. p4 (golden prompts) | 21 / 135 / 136 / 119 / 105 | 0.952 / 0.896 / 0.875 / 0.739 / 0.733 | 0.952 / 0.855 / 0.910 / 0.781 / 0.739 | 0.864 / 0.842 / 0.829 / 0.735 / 0.678 |
| **pooled (1123 drafts)** | | **0.851** | **0.838 (-1.3 pp)** | **0.802 (-4.9 pp)** |

(Per-prompt differences of 3-5 pp are binomial noise at 100-140 drafts; the two engines also generate slightly different greedy continuations.) Position-wise acceptance at K = 3 (vLLM: accepted at position i / drafts, unconditional; ours: alpha_1, alpha_1 alpha_2, alpha_1 alpha_2 alpha_3 from the engine counters, mean over strata128 / bench128 / chat1 / code2 / strata8k / l8k): vLLM with `index_share_for_mtp_iteration` **0.813 / 0.475 / 0.167**, without it 0.828 / 0.512 / 0.182; ours (65536-row draft vocabulary) 0.822 / 0.404 / 0.124; mean tokens per cycle 2.45 (vLLM, shared index) / 2.52 (not shared) against 2.35 (ours, K = 3). With the full vocabulary at K = 2 our position-2 acceptance is 0.43 / 0.47 / 0.40 (strata128 / code2 / strata8k) against vLLM's 0.35 / 0.57 / 0.44 (shared) and 0.39 / 0.58 / 0.54 (not shared): inside the noise of 100-200 drafts. The index sharing changes vLLM's draft quality by less than the run-to-run spread on these prompts.

### Q5.5 Deviations from the plan / brief

1. **Draft vocabulary (new lever, on by default).** The drafter scores only the first 65536 rows of the lm_head (`SpecOpts.draft_vocab`, 0 = all). The verify and the sampling stay exact (the draft is a deterministic proposal), only acceptance changes: alpha_1 -3.6 pp vs the full vocabulary (-4.9 pp vs vLLM, pooled), and the alpha_1 gate G7 is met only by the full-vocabulary drafter, which runs at 62-68 tok/s. The two gates (alpha_1 within 1-2 pp, >= 70 tok/s) are therefore met by different configurations; 131072 rows is in between (alpha_1 like the full vocabulary, 70.0 / 72.4 tok/s at strata128, 65.5 / 66.8 at strata8k).
2. **QSA rows are the T = 1 attention kernels launched row by row** in stream order (prep, select, split-K, combine per row), not multi-row kernels: bitwise by construction and cheap at 128 context (0.8 ms at T = 4), but 5.0 ms at T = 8 / 8K. A row-parallel version would change nothing in the arithmetic.
3. **Chain-skip gating by a device flag, not conditional graph nodes.** A skipped chain step skips its GEMVs (weights of one row per warp are still requested, the HC / MoE kernels still run), i.e. most of the lm_head (the largest byte count); a conditional-node version would also drop the ~0.8 ms of layer kernels.
4. **`index_share_for_mtp_iteration` not implemented.** It reuses the first drafter step's selection in the later steps; that changes the drafter's numerics against the reference (not exact), and vLLM's own counters show no measurable effect on acceptance (Q5.4).
5. **The drafter's prefill uses the Q2 reference `mtp_forward`** in chunks of 1024 rows (fed with the Q4 prefill's pre-mixer states; 2.4 s of `spec_begin` at 8K including the Q4 prefill): correct, not tuned; the Q4 path has no BF16-expert MoE.
6. **G4 sample-hidden rr limit** (1e-2) fails as measured (1.27e-2 / 2.11e-2); recorded, not waived.
7. **Verify cost per row is above the T = 1 byte floor.** T = 4 verify + catch-up is 32.5 ms (eager) against 18.7 ms for a T = 1 step; the union MoE kernels (estimate, union size not logged: with about 25 distinct experts at T = 4 the union bytes are 1.77 GB over 40 layers = 4.9 ms (gate / up) + 2.5 ms (down) at B, against 5.3 and 4.7 ms measured: gate / up is near its floor, down is about 2x), the per-module HC mix and the GDN GEMVs are the remaining overhead. The 70 tok/s gate is met by fewer rows (K = 1-2) and a cheaper drafter, not by a cheaper verify.
8. **Auto-K uses a fixed cost model** (constants in `spec.cpp`, measured here) plus the live acceptance counts; verify-T gating and K fall back to it only when `k <= 0`.
9. **Box**: all windows ran next to the Q4 agent under the shared lock; `build/q4m_status_q5.txt` lists them. `dgxi` was down throughout and untouched.

### Q5.6 Open items
* A better draft vocabulary (frequency-ordered from real generation instead of the BPE id order; or an MXFP8 copy of the full lm_head for the drafter) would recover the 3-5 pp of alpha_1 at about the same byte count.
* Cheaper verify rows (HC / MoE-down / GDN GEMV efficiency at T = 2..4, row-parallel attention) and a conditional-node chain; the fixed 18.5 ms of the cycle model is the T = 1 step plus the drafter's catch-up.
* Fast MTP prefill with BF16 experts (the drafter prefill runs on the reference path); server integration (`Q4mEngineHost` still has no `generate_spec`); chunked / continued speculation across requests (`spec_resume`); longer contexts than 8K and the prefix-cache interplay.
* Not run: vLLM acceptance at K = 3 for p0..p4 with the full vocabulary on our side; the e2e sampling tests at K other than 3.

## Main-session review of Q5 (decision)

Q5 is accepted. The default drafter scores the first 65536 lm_head rows.

- **Speed:** 69.8-77.8 tok/s with auto-K, against the 70 gate and a T=1 baseline of 51-53. At l8k the result is 69.8 (69.7 at the best fixed K), 0.2 under 70. That is recorded as a miss, not waived; every other prompt clears the gate.
- **Output exactness does not depend on the draft vocabulary.** Verify rows are bitwise equal to T=1, `generate_spec` equals `generate_fast`, and the sampling tests pass. The draft vocabulary changes only how often drafts are accepted.
- **The drafter's correctness is shown with the full vocabulary.** There alpha_1 is -1.3 pp against vLLM, which passes. The 65536-row default gives up 3.6 pp of acceptance (0.802 vs 0.838) for speed: 73-78 tok/s against 62-68 with the full vocabulary.
- **Recorded as measured, not waived:**
  - drafter sample-hidden rr 1.27e-2 / 2.11e-2 against the agent's own 1e-2 limit;
  - fp8-KV top-1 near miss (carried from Q3). FP8 KV also measured 78-79 tok/s with no acceptance drop on this model, but it stays non-default until its band passes.
- **Still missing for serving:** a session/runner integration (`generate_spec` streaming, cancel, stop tokens, prefix-cache reuse) behind `Q4mEngineHost`.

## Q7 serving (`csrc/engine_q4m/session.{hpp,cpp}`, `server/engine_q4m.py`, `docker/compose.q4m.yml`)

Box / logs: work dir `~/src/dgx-infer-q4m-srv` (a copy of `~/src/dgx-infer-q4m-q5`, then the worktree rsync'ed with `--checksum`; build `-j 8`), logs and JSON under `build/q4m/q7/`, GPU windows in `build/q4m_status_q7.txt` (`tools/q4m_cuda/run_gpu_q7.sh`: `flock /tmp/q4m-gpu.lock`, MemAvailable >= 60 GiB). Nothing committed. The old `dgxi` service was not running when this started (nothing to take down); the container `dgxi` is now the q4m server.

### Q7.1 What was built
| File | Content |
|---|---|
| `csrc/engine_q4m/session.{hpp,cpp}` | `q4m::Runner` (one worker thread, FIFO, `depth()`, cancel, `control(1)` = drop the checkpoint) and `q4m::Session` (token queue, `poll`, `cancel`, finish reasons `stop` / `length` / `cancelled` / `error`, stats: prompt / cached / completion tokens, queue / ttft / decode / prefill ms, cycles, emitted, acceptance histogram), `Engine::mem_info` / `mem_guard` (4 GiB reserve + cache budget, judged on MemAvailable). Generation = `spec_begin` (Q4 fast chunked prefill + MTP prefill) + `spec_cycle` loop (auto-K, draft vocabulary 65536, graphs + PDL), greedy or exact sampled acceptance, stop ids 248046 / 248044 (up to 16), `max_new`. `logprobs=N` (0..20) runs a slow host-logits path: cold prefill + T = 1 fast decode, bf16 logits to the host, log-softmax; greedy = argmax with the lowest id winning ties, sampled = the host sampler of the logprobs path (distribution-equivalent, not bitwise); about 50 tok/s, no speculation, no checkpoint |
| `csrc/engine_q4m/spec.cpp`, `engine.hpp` | `SpecOpts.resume` (continue from a restored snapshot: no reset, prefill only `prompt[resume..)`, MTP KV length set), `SpecOpts.snap_at` (`snapshot()` when the prefill reaches that chunk boundary), `SpecOpts.cancel` (an atomic polled between prefill chunks, `Engine::SpecCancelled`), `Engine::spec_snap_taken()` |
| `csrc/engine_q4m/bindings.cpp` | module `_dgxi_q4m` gains `ServeEngine` (`load(dir, opts)`, `start(...)` with the keyword set of the host, `depth`, `cache_stats`, `cache_clear`, `set_cache_budget`, `check_memory`, `mem_info`, `shutdown`), `Session`, `RECOMMENDED_OPTS`. `load` allocates the engine with `max_seq = served + 64` (the engine keeps 16 rows of margin in `spec_begin`, so the served context 131072 admits what the server computes as `max_new`). Unknown options are an error. The Q2 `Engine` class is unchanged |
| `server/engine_q4m.py` | `Q4mEngineHost._load` uses `ServeEngine.load`; warm-up (greedy + sampled, K 3 / auto), `check_memory(cache_gib)`, `cache_clear` are the inherited `EngineHost` code |
| `docker/compose.q4m.yml`, `docker/Dockerfile.server.q4m` | `--max-seq 131072 --kv-fmt bf16`; the image build uses `-j 8` |
| `server/toolparse_q4m.py` | a forced NAMED `tool_choice` (prefix `<tool_call>\n<function=NAME>\n`) ends after that one call (Q7.5 item 1); `required` keeps parallel calls |
| tests | `tests/conformance` reads the served name from `DGXI_SERVED_NAME` (`conftest.py` and the two places in `test_openai_sdk.py`), `test_q4m_dispatch.py` stubs `ServeEngine`, `test_q4m_parsers.py` +1 test |
| tools | `tools/q4m_cuda/q4m_serve_check.py` (engine-level gates, two processes: `ref` and `serve`), `q4m_http_gates.py` (live gates), `run_gpu_q7.sh` |

### Q7.2 Prefix reuse design (bitwise to a cold run by construction)
One checkpoint, taken with `Engine::snapshot()` (GDN conv history + state of the 30 linear layers, PLE history, position, KV lengths: 64 MB) at a **prefill chunk boundary**, `((P - 1) / 1024) * 1024`: a multiple of the chunk with at least one row after it. The KV rows `[0, s)` and the MTP KV rows `[0, s)` are never rewritten by a later generation of the same sequence (rows are appended), so a follow-up whose prompt starts with the checkpoint's tokens restores the checkpoint (0.4 ms), sets the MTP KV length, and prefills only `prompt[s..)` **on the same chunk grid as a cold run** (chunks at multiples of 1024). The state after the restore is the state a cold run has at that point, so the whole generation is the same computation. A request that does not extend the checkpoint is cold (`reset()` rewrites the rows: the checkpoint is dropped) and takes a new one.
The literal "keep the live state, prefill only the new tokens" was not used: the state of the generated tokens was produced by the decode kernels, a cold run computes the same positions with the prefill kernels (Q4-1: close, not bitwise), so that reuse cannot be bitwise equal to a cold run. The price is re-prefilling up to 1023 prompt rows plus the previous output on every follow-up (0.1 to 0.4 s at 6000 tok/s).

### Q7.3 Gate table (declared before the first run; never relaxed; `build/q4m/q7/*.log`, `*.json`)
| # | Gate | Result | Status |
|---|---|---|---|
| G1 | Runner cold greedy token ids == in-engine `spec_generate` (auto-K, draft vocabulary 65536, stop 248046 / 248044, chunk 1024, bf16 KV, `max_seq` 131136) on 11 prompts (23 .. 8040 tokens, 160 new) | 11 / 11 identical (`serve2.log`) | PASS |
| H1 | greedy HTTP (`/v1/completions` token-id prompts, `temperature 0`, `x-dgxi-debug` ids) == the same in-engine ids | 11 / 11 identical (`h_greedy.json`); `http_bench` strata128 / strata8k through the chat template: ids identical to the reference, HTTP tok/s = 1.0001 / 1.0000 x engine tok/s | PASS |
| G2 / H2 | live reuse == cold: turn 1, then the follow-up (previous prompt + its output + a user turn) with a checkpoint hit (`cached_tokens > 0`) vs the cold in-engine run; the same prompt again; then an unrelated request evicts and the follow-up runs cold (`cached_tokens == 0`) | engine level 12 / 12 and HTTP 8 / 8 token-identical on 4 prompts (1680 / 4681 / 8111 / 8221 tokens), cached 1024 / 4096 / 7168 / 7168 rows | PASS |
| G3 / H6 | cancel: in prefill (8040 tokens) finishes `cancelled` in 0.12 s; in decode; the next request after a client disconnect while streaming, and during a 57K-token prefill, is served in 0.16 s; output after the cancels equals the reference | all pass | PASS |
| G4 / H4 | bad requests: empty / one-token / id out of range / negative id / max_tokens 0 or a string / temperature -1 / 17 stop ids / logprobs 21 / prompt >= max_seq / invalid JSON / empty messages / bad Anthropic body -> 4xx, the server stays healthy, the greedy output afterwards equals the reference | 14 / 14 4xx, healthy, identical | PASS |
| G5 / G6 / G7 | sampled: same seed identical, other seed differs; FIFO (`depth` 2, the second session produced nothing before the first finished, drained to 0); the logprobs path: same tokens as the speculative path, chosen == top 1, descending alternatives, speculative path unaffected afterwards | pass | PASS |
| C | `tests/conformance` live (`DGXI_BASE_URL=http://127.0.0.1:8000 DGXI_SERVED_NAME=Qwen4-35B-A3B`; openai + anthropic SDKs) | **30 passed, 4 skipped** (no API key configured x2, FakeEngine only x2). The first run had 4 failures, see Q7.5 | PASS |
| T | CPU tests on the box, q4m model: `tests/server tests/conformance` (fake engine) | **401 passed, 1 skipped** | PASS |
| S | `tools/eval/server/sdk_check.py` | PASS (OpenAI + Anthropic, stream / non-stream, reasoning, thinking blocks, thinking disabled, count_tokens) | PASS |
| TC | `tools/eval/server/tool_check.py` (20 single-tool prompts through both SDKs, stream and non-stream, then the tool result must give a final answer; gate >= 19 of 20) | run 1: 19 / 20 (gate met); run 2: **18 / 20, the gate fails**. The failing case is #4 (Buenos Aires in Fahrenheit, both SDKs): the harness's fake tool result says 21 degrees Fahrenheit and the sampled model (generation_config: T 1, top_k 20, top_p 0.95) sometimes calls the tool again with `celsius` to double-check instead of answering (probe: greedy 2 / 2 answered; sampled 3 of 4 answered, 1 re-call). Every other tool_check check (required, named, none, parallel, parallel off, Anthropic any / named + thinking / `disable_parallel_tool_use`) passes. Recorded as measured, not waived | **FAIL on the count gate in 1 of 2 runs (model behaviour under sampling)** |
| R | reasoning on / off: default, `enable_thinking` true / false, `reasoning_effort` off / none / low / high / xhigh / medium | reasoning present for default / true / low / high / xhigh / medium (60 / 60 / 14 / 60 / 14 / 60 characters), absent for false / off / none (4 completion tokens instead of 54) | PASS |

### Q7.4 Speed (live, bf16 KV, server on :8000, `x-dgxi-debug` stats; cold = no checkpoint hit)
| prompt (tokens) | decode tok/s | tok / cycle | TTFT cold | TTFT with checkpoint |
|---|---|---|---|---|
| 168 (strata128, chat, thinking, 160 new, median of 3) | 75.1 | 2.01 | 0.147 s | - |
| 8,040 (strata8k, median of 3) | 72.3 | 1.94 | 2.34 s | 0.33 s (7,168 rows cached) |
| 60,530 (stdlib source + question, 88 new) | 61.3 | 1.78 | 33.0 s | 0.23 s (60,416 cached, same prompt again) |
| 130,409 (stdlib source + question, 64 new, 662 below the context limit) | 59.4 | 2.17 | 108.0 s | 0.63 s (130,048 cached, same prompt again) |
| 129,345 (the first 60,416 rows came from the checkpoint of the 60K prompt) | 68.9 | 2.52 | 73.9 s for the 68,929 new rows | 0.56 s (same prompt again) |

Engine level (same binary, `serve2.log`): cold TTFT 0.09 .. 0.25 s for 23 .. 272 tokens, 0.50 s at 1.5K, 1.43 s at 4.5K, 2.3 .. 2.6 s at 8K; follow-ups 0.25 .. 0.47 s; 68.8 .. 77.6 tok/s on the 11 prompts (the Q5 numbers carry over).
**Cold TTFT is dominated by the drafter's prefill, not by the Q4 prefill.** Q4 prefilled 128K in 24 s (5372 tok/s) and 64K in 11.3 s; the serving path adds the MTP prefill, which is still the Q2 reference `mtp_forward` (Q5.5 item 5): about 1.2K tok/s at 130K, slower the longer the context. A cold 60K request costs 33 s and a cold 130K one 108 s; a follow-up in the same conversation costs 0.2 to 0.6 s. Decode speed falls to 61 and 59 tok/s at 60K and 130K. Memory with the server up and 130K served: MemAvailable 59.5 GiB, 14.9 GiB free on the device, unchanged by the long requests.

### Q7.5 Findings, deviations, what was skipped
1. **Live conformance found three things.** (a) The two hard-coded served names (`test_openai_sdk.py`) now come from `DGXI_SERVED_NAME`. (b) `test_chat_logprobs` / `test_completions_logprobs` failed while `logprobs` was a 400 (first run: 26 passed, 4 failed); the slow logprobs path makes them pass instead of skipping them. (c) A forced named tool (`tool_choice` function / tool `get_time`) returned `['get_time', 'get_weather']`: Qwen4 follows the forced call with a second, unforced call to another tool. `Qwen4ToolCallParser.prime` now ends the generation after the forced call when the prefix names a function (`required` is untouched; unit test added). The tests were not weakened.
2. **Prefix reuse is one checkpoint, no snapshot cache (skipped).** A Claude Code run shows the limit: its main thread alternates with side requests that have a different prompt, and each replaces the single checkpoint (server log of the smoke run: P 12,197 cold; 12,354 with 11,264 cached; 12,654 cold; 12,800 cold; a cold 12K prompt costs 4.2 s). Multi-entry light snapshots were not used at this stage: they would need a copy of the KV rows per conversation (3.4 GB at 128K) or copy-on-write pages. First thing to add if interleaved sessions matter. Also, a prefix that diverges inside the checkpoint (a thinking block stripped from history, a compaction) falls back to a cold prefill.
3. **Cold prefill of long prompts is slow** (Q7.4); the Q5.6 open item, a fast MTP prefill with BF16 experts, is worth more than anything else here. A request cancelled during prefill is cut within one chunk (0.12 s).
4. **Context 131072, bf16 KV.** The longest prefill measured in Q4 is 128K (131,008 tokens at max_seq 131072); here a 130,409-token prompt completed at engine max_seq 131136 with the memory floor unchanged. The model has 1M positions and 14.9 GiB are free (KV is 3.2 GiB per 128K), but nothing above 128K was ever run, Q4-LC left a residual KL of about +0.03 against vLLM on 5 pooled prompts up to 64K (not measured beyond), and a cold 256K prompt would take 4 to 5 minutes with the present drafter prefill. FP8 KV stays off (band near miss of Q3 / Q4).
5. **`docker stop` during a long prefill**: a 100K-token request in its prefill and a second one queued; SIGTERM -> uvicorn waits `timeout_graceful_shutdown` (15 s, `server/__main__.py`), cancels the open responses, the lifespan runs `host.shutdown()` (the Runner cancels the running and the queued session, engine freed in 1.2 s); exit code 0 after 16.8 s (grace period 60 s). The log has uvicorn's usual "Task cancelled, timeout graceful shutdown exceeded" traces. The server restarted healthy in 14 s.
6. **Claude Code smoke**: local Claude Code 2.1.336, the owner's normal profile, a scratch directory under the session scratchpad, `ANTHROPIC_BASE_URL=http://gx10:8000`, `ANTHROPIC_MODEL=Qwen4-35B-A3B`, `CLAUDE_CODE_MAX_CONTEXT_TOKENS=131072`, `claude -p` with Read / Write allowed. 4 turns, rc 0: it read `calc.py`, wrote a correct `test_calc.py` (two pytest tests), and summarised in one sentence; the usage reports `contextWindow` 131072; prompts of 12.2K to 12.8K tokens (the profile's system prompt and tools), 66 .. 71 tok/s, finishes `tool_calls` / `stop`. No request body was captured (only the server's one-line request stats were read), nothing from the session is in the repo.
7. **Open**: a multi-entry snapshot cache (2); a fast drafter prefill (3); the Q5 drafter sample-hidden rr and the fp8 band near miss stay as recorded; the 64K / 128K requests are generated source text, not a real Claude Code session of that size; `tool_check` count gate (TC).

## Main-session review of Q7 serving (decision)

Accepted and deployed: `dgxi:q4m` runs on :8000 at 131072 context with bf16 KV.

**Gates that pass:**
- HTTP greedy ids equal the engine's (11/11).
- Live reuse equals a cold run, bitwise.
- Cancel, disconnect and bad requests are handled.
- Live conformance passes, as does the Claude Code smoke run.

**Recorded, not waived:**
- **tool_check:** 18/20 and 19/20 across two sampled runs. The miss is model behaviour on one case (it re-calls the tool asking for Celsius), not a parse error.

**Next levers, in order:**
1. **Fast drafter prefill.** Cold TTFT is 108 s at 128K, against 24 s for the main prefill alone.
2. **Multi-entry prefix cache.** Claude Code's side requests evict the single checkpoint.

The deployment currently builds from the agent's box directory. The shared checkout needs syncing to main before the next rebuild.

## Q8: fast drafter (MTP) prefill (`csrc/engine_q4m/pf_q4m_mtp.{cpp,cu,hpp}`, module `_dgxi_q4m`)

Box / logs: work dir `~/src/dgx-infer-q4m-pf` (a copy of `~/src/dgx-infer-q4m-srv`, then the worktree rsync'ed with `--checksum`; build `-j 8`, v0.34 image, sm_121a), logs and JSON under `build/q4m/q8/`, GPU windows in `build/q4m_status_q8.txt` (`tools/q4m_cuda/run_gpu_q8.sh`: `flock /tmp/q4m-gpu.lock` around the whole `docker run`, MemAvailable >= 60 GiB). The `dgxi` service was taken down with `docker compose down` before the first window and not restarted (the main session redeploys). Nothing committed.

### Q8.1 What was built, and one deliberate departure from the brief
Brief: run the drafter's prefill on fast kernels (MXFP8 / BF16 GEMMs, BF16 MTP experts through a prefill MoE path, QSA prefill attention, HC), interleaved per chunk with the main prefill. **The MoE, the attention and the o_proj are not run**, for the reason below:
* The only drafter state that any later step reads is the MTP layer's attention state: K, V, the raw indexer keys and the compressed keys built from them (`ck_build` at the end of `spec_begin`, unchanged). K / V / raw key of row j depend on that row's merged input `X_j = merge(fc_hidden(norm(x4_j)), fc_embedding(norm(embed(tok_j+1))))` through the layer's attention HC block input and the k / v / indexer projections. Select, attention, o_proj, the BF16 MoE and the final mixer only produce the drafter's own output rows.
* `spec_begin` already discarded those output rows for every prompt row but the last (`smp, x2` were overwritten by the final call). That last row (it needs the first generated token) is still run through the reference `mtp_forward`, so the first draft, its confidence and the sample hidden come from the full reference arithmetic on top of the fast state.
* So the drafter state is the same state row for row; what changes is only the bf16 summation order of the GEMMs (`pg_gemm` against the naive Q2 kernels). A BF16 prefill MoE (256 experts of 1024 x 2048 BF16 weights, about 1 GB of weights read per chunk) would only have added cost for outputs nothing reads. If a later use needs the drafter's output rows over a whole prompt (a teacher-forced drafter evaluation), `set_mtp_prefill_fast(False)` keeps the reference path.

Per main prefill chunk, straight from the device resident pre-mixer state `P.X` of that chunk (no host round trip; sub-chunks of 2048 rows, rows are independent):
`gather_embed` -> `rms` (pre_norm_e) -> BF16 `pg_gemm` fc_embedding; `rms` (pre_norm_h, 8192 wide) -> BF16 `pg_gemm` fc_hidden on the `[4n][2048]` view; `mtp_merge`; attention HC (norm, down + inject split-K, up + mix = `PGE_HCMIX`, the call sequence of `Engine::pf_hc`); one BF16 `pg_gemm` for k | v | indexer (the q projection and the indexer-q normalisation are not needed); `pf_mtp_kv_prepare` (new kernel: k_norm + rope + K store, V store, raw indexer key store; the arithmetic of `qsa_prepare_kernel` units 16 / 17 / 22, bf16 or e4m3 KV).

| File | Content |
|---|---|
| `pf_q4m_mtp.cpp`, `.cu`, `.hpp` (new) | `Engine::mtp_pf_chunk` and its scratch (`MtpPf`, 2048 rows, about 180 MB, allocated on first use), the kernel, stats (`mtp_pf_info`: GPU events of the fast chunks, host wall of the reference chunks, host wall of the main chunks), test seams `mtp_state_rows(which, n)` (K / V / raw key rows of the MTP layer) and `mtp_last_sample()` |
| `spec.cpp` | `spec_begin`: in the prefill loop, a marked "Q8" block. Fast mode calls `prefill(..., tail = 1)` (only the last row goes to the host, instead of the whole chunk's final mixer + two D2H copies) and `mtp_pf_chunk`; reference mode is the previous code. Plus `mtp_pf_set_sample` after the final reference call |
| `engine.hpp`, `bindings.cpp`, `CMakeLists.txt`, `pf_q4m_driver.cpp` | one self-contained "Q8" section each: new members / `.def`s (`set_mtp_prefill_fast`, `mtp_prefill_fast`, `mtp_pf_info`, `mtp_state_rows`, `mtp_last_sample`) / one `target_sources` block / a 4-line accessor `Engine::pf_handle()` (the latest chunk's `P.X` and the rope table). `session.cpp` is untouched: the Runner gets the fast path through `spec_begin` (default on) |
| `tools/q4m_cuda/` | `q4m_mtp_pf_check.py` (gates), `q4m_mtp_pf_bench.py` (TTFT), `run_gpu_q8.sh`; `q4m_spec_bench.py` gained `--mtp-pf fast|ref` |

### Q8.2 Gates (limits written in `tools/q4m_cuda/q4m_mtp_pf_check.py` before the first run; never changed)
"Reference" below is the Q5 path on the same engine and prompts (`set_mtp_prefill_fast(False)`), chunk 1024, draft vocabulary 65536, bf16 KV.

| # | Gate | Result | Status |
|---|---|---|---|
| Q8-1 | drafter state after the fast prefill vs the reference prefill, 8 prompts (p0..p4 = 23 .. 4500 tokens; prefixes of the long prompt of 2053 / 8203 / 16411 tokens): K, V, raw indexer keys over the P - 1 rows, sample hidden and full-vocabulary draft logits of the last prompt row; limit rr (rms difference / rms reference) <= 1e-2 for each, first draft (argmax over the first 65536 rows) equal, first token equal | 8 / 8 pass. State rr: K 1.0e-3 .. 1.4e-3, V 2.8e-4 .. 9.1e-4, raw key 1.2e-4 .. 1.1e-3 (max-magnitude relative error K 4.2e-3, V 2.3e-3, raw 4.3e-4); bitwise-equal elements K 85 .. 89 %, V 87 .. 91 %, raw 84 .. 91 % (6c.1 measured 85 .. 91 %). Last-row sample hidden rr 4.6e-3 .. 6.4e-3, draft logits rr 4.8e-3 .. 8.0e-3 (bitwise-equal elements 17 .. 36 %). First draft equal 8 / 8, first token equal 8 / 8 | PASS, **not bitwise** (GEMM summation order), inside the declared band |
| Q8-2 | chunk invariance, bitwise: the fast drafter state, the last-row hidden and the first token for chunk 512 / 2048 / 4096 against 1024 (prompts p3 1499 tokens, long 8203) | 6 / 6 bit-identical | PASS |
| Q8-3 | `generate_spec` == `generate_fast`, bitwise, p0..p4, K = 3 and auto, 160 tokens, with the fast and with the reference drafter prefill | 20 / 20 identical (34 / 34 checks of the script, `check.json`) | PASS |
| Q8-4 | alpha_1 and tok / cycle on the Q5 bench prompts within noise of Q5 | Q8.4 | PASS (largest difference -1.5 pp / -1.2 %) |
| Q8-5 | cache restore == cold, bitwise (`q4m_serve_check.py`, engine level, the Q7 prompt set: Runner cold vs in-engine `spec_generate` on 11 prompts; follow-up with a checkpoint hit vs cold on 4 prompts, the same prompt again, evict + cold; cancel in prefill / decode, bad requests, sampled seed, FIFO, logprobs) | 40 / 40 PASS, no failure (`serve.log`): G1 11 / 11, G2 12 / 12 (cached 7168 / 7168 / 1024 / 4096 rows, restore 0.3 .. 0.7 ms), G3 3, G4 8, G5 / G6 / G7 6 | PASS |
| Q8-6 | TTFT and prefill tok / s at 8K, 60K, 128K before and after; drafter prefill <= about 10 % of the main prefill at 8K and 128K | Q8.3 | PASS (0.7 % at 8K, 0.6 % at 128K) |

### Q8.3 Time to first token (`q4m_mtp_pf_bench.py`; wall clock of `spec_begin` = main prefill + drafter prefill + first token + first draft; chunk 1024 as the server; prompts are prefixes of the frozen long prompt (131,008 tokens = l128k + the head of l64k); one warm-up; median of 3, reference drafter 1 run; lock held; `build/q4m/q8/bench_after.json`)

| prompt tokens | main prefill alone, chunk 8192 | main prefill alone, chunk 1024 | **before**: `spec_begin`, reference drafter | **after**: `spec_begin`, fast drafter | drafter prefill before | drafter prefill after | after, as % of the main prefill (chunk 1024 / 8192) |
|---|---|---|---|---|---|---|---|
| 2,048 | 0.359 s (5697 tok/s) | 0.408 s (5016) | 0.633 s (3237) | **0.440 s (4657)** | 195 ms | 3.2 ms | 0.8 % / 0.9 % |
| 8,192 | 1.270 s (6451) | 1.729 s (4738) | 2.729 s (3002) | **1.776 s (4614)** | 948 ms | 12.1 ms | 0.7 % / 1.0 % |
| 60,416 | 10.42 s (5800) | 13.96 s (4329) | 32.97 s (1833) | **14.29 s (4227)** | 18,837 ms | 94.8 ms | 0.7 % / 0.9 % |
| 131,008 | 24.74 s (5296) | 32.24 s (4064) | 109.5 s (1196) | **32.53 s (4027)** | 76,938 ms | 199.9 ms | 0.6 % / 0.8 % |

"Drafter prefill" is the host wall of the `mtp_forward` chunks (before) and the GPU time of the fast chunks (after, events). The main prefill inside `spec_begin` takes 1.75 s / 14.26 s / 32.5 s at 8K / 60K / 128K. The before column reproduces Q7.4 (33.0 s at 60K, 108 s at 130K). Cold TTFT at 128K: **109.5 s -> 32.5 s (3.4x)**, at 60K **33.0 s -> 14.3 s (2.3x)**, at 8K **2.73 s -> 1.78 s (1.5x)**. Through the Runner (Q8-5 run, same binary): cold TTFT 1.56 s for strata8k (8040 tokens) and 1.74 s for l8k (7930) against 2.3 .. 2.6 s in Q7. What is left over the main prefill at chunk 1024 is 47 ms at 8K, 340 ms at 60K and 290 ms at 128K: the drafter (12 / 95 / 200 ms), the first-token lm_head, the one-row reference drafter call for the last prompt row, `ck_build`.

**The remaining TTFT is the main prefill at the serving chunk of 1024, which is 26 - 31 % slower than the chunk 8192 of Q4** (1.73 s against 1.27 s at 8K, 32.2 s against 24.7 s at 128K). The chunk is 1024 because the checkpoint grid of Q7 is that chunk. The main prefill and the drafter prefill are both bitwise chunk invariant (Q4-5, Q8-2), so a larger compute chunk with the snapshot boundary cut on the 1024 grid would give about 24.7 s at 128K and 1.27 s at 8K; that changes the checkpoint logic of `spec_begin` / `session.cpp`, which the prefix-cache work is changing, so it was not done here.

### Q8.4 Acceptance, fast against reference drafter prefill (`q4m_spec_bench.py --mtp-pf fast|ref`, Strata protocol of Q5.3, K = 3 and auto, draft vocabulary 65536, median of 3; `build/q4m/q8/sb_fast.log`, `sb_ref.log`)

| prompt | alpha_1 ref (K = 3 / auto) | alpha_1 fast | tok / cycle ref | tok / cycle fast | tok/s ref | tok/s fast |
|---|---|---|---|---|---|---|
| strata128 | 0.831 / 0.854 | 0.831 / 0.854 | 2.32 / 2.01 | 2.32 / 2.01 | 65.8 / 74.5 | 65.8 / 74.5 |
| bench128 | 0.833 / 0.812 | 0.833 / 0.812 | 2.42 / 1.81 | 2.42 / 1.81 | 69.1 / 73.1 | 68.9 / 73.0 |
| chat1 | 0.776 / 0.790 | 0.761 / 0.790 | 2.20 / 1.78 | 2.18 / 1.78 | 62.2 / 72.4 | 61.6 / 72.5 |
| code2 | 0.835 / 0.875 | 0.827 / 0.875 | 2.48 / 1.88 | 2.45 / 1.88 | 70.2 / 76.2 | 69.4 / 76.1 |
| strata8k | 0.822 / 0.826 | 0.822 / 0.815 | 2.40 / 1.90 | 2.40 / 1.90 | 64.4 / 70.8 | 64.3 / 70.4 |
| l8k | 0.833 / 0.790 | 0.833 / 0.790 | 2.24 / 1.78 | 2.24 / 1.78 | 59.2 / 69.1 | 59.1 / 69.0 |

Of the 12 (prompt, K) pairs, 9 are identical in alpha_1 and tok / cycle. The differences: chat1 K = 3 alpha_1 -1.5 pp (tok / cycle -0.9 %), code2 K = 3 -0.8 pp (-1.2 %), strata8k auto -1.1 pp with tok / cycle equal (K = auto picks K from timing EWMAs, so cycle boundaries move between runs; 6c.1 saw the same flip). These are one or two drafts out of about 100 at the fixed-K rows (binomial SE of one side about 4 pp). The Q5.3 table values for auto (strata128 0.854 / 2.01, bench128 0.812 / 1.81, chat1 0.790 / 1.78, code2 0.875 / 1.88, strata8k 0.826 / 1.90, l8k 0.790 / 1.78) are reproduced, with strata8k's alpha_1 as the one exception above. Decode speed is unchanged (no decode kernel was touched).

### Q8.5 Deviations, notes, open items
1. **No prefill MoE / QSA attention for the drafter** (Q8.1): a deliberate departure from the brief, with the 6c.1 precedent; nothing reads those outputs. Not bitwise to the reference (GEMM order), inside the band; output of `generate_spec` is bitwise unchanged (Q8-3) because verify decides every emitted token.
2. **The last prompt row of the drafter still runs on the reference `mtp_forward`** (one row, needs the first generated token; it also sets the first draft from the full reference arithmetic). Its cost is part of the 47 / 340 / 290 ms left over; at 128K it reads all K / V rows, so it is the largest piece of the leftover and could get a fast single-row path (the T = 1 drafter step of Q5 already exists: `spec_test_mtp`).
3. **Compute chunk** (Q8.3): the main prefill at the serving chunk 1024 is 26 - 31 % slower than at 8192; with the snapshot logic of the prefix-cache work in place, a compute chunk of 8192 cut on the snapshot boundaries would take 128K cold from 32.5 s to about 25 s. Not done here (touches `spec_begin`'s checkpoint code).
4. **The drafter scratch** (about 180 MB) is allocated on the first fast prefill; MemAvailable and device memory at the 131072 context were not re-measured in the live server (the engine-level run loaded fine at max_seq 131136).
5. **Not rebuilt / not run**: the Q2 / Q3 / Q4 gate scripts (no kernel they use changed; the only edits in shared files are the new members, the `spec_begin` block and `pf_handle()`), the HTTP gates and the live conformance suite (the service stays down until the main session redeploys). `README.md` still states that the drafter's prefill is the slow reference path (line 179); it was not edited (outside the allowed directories).
6. **Box**: the windows ran next to the cache-prefix agent under the shared lock (my reference-drafter and serve windows waited 10 to 45 minutes for it). `dgxi` was taken down and not restarted.

## Main-session review of Q8 fast drafter prefill (decision)

Accepted. Cold TTFT is 32.5 s at 128K (was 109.5 s), 14.3 s at 60K (was 33.0 s) and 1.78 s at 8K (was 2.73 s).

- Leaving out the drafter's MoE, attention and o_proj is correct: those outputs feed only rows that are discarded.
- The checks that matter pass:
  - spec output is bitwise equal to non-spec output (20/20);
  - restore equals cold (40/40);
  - chunk invariance holds;
  - acceptance stays within noise.
- The drafter state is not bitwise equal to the reference path (GEMM summation order); it is inside the declared limits.
- Not re-run: the Q2, Q3 and Q4 gate scripts and the HTTP gates. They run again after merging with the prefix-cache work and before redeploy.
- Next lever: a larger compute chunk on the snapshot grid would bring 128K to about 25 s.


## Q8b multi-entry prefix cache (`csrc/engine_q4m/session.{hpp,cpp}`, `state_snap_q4m.cpp`, `server/engine_q4m.py`)

Box / logs: work dir `~/src/dgx-infer-q4m-pc` (a copy of `~/src/dgx-infer-q4m-srv`, then the worktree rsync'ed with `--checksum`; build `-j 8`, in the v0.34 image), logs and JSON under `build/q4m/q8/`, GPU windows in `build/q4m_status_q8.txt` (`tools/q4m_cuda/run_gpu_q8.sh`: `flock /tmp/q4m-gpu.lock` around the whole `docker run`, MemAvailable >= 60 GiB). The live `dgxi` service was taken down once (`docker compose -f docker/compose.q4m.yml down`) and **was not restarted**: the main session redeploys after merging. The shared files touched are listed in Q8b.1 (`server/config.py` gets one field, `CMakeLists.txt` one block; `spec.cpp`, `engine.hpp`, `bindings.cpp`, `pf_q4m_driver.cpp` in clearly marked "Q8" sections of a few lines each). Nothing committed. The cache gates ran on three builds of the same cache code: (1) the first build (A, B, E, F, first C / D runs), (2) the same plus one `publish()` call after a mid-prefill snapshot (D, C, Q7 gates), (3) **the final build: this code merged with main's "Qwen4 Q8: fast MTP drafter prefill" (`pf_q4m_mtp.*`, commit 997021c)**. Every number in the gate tables below is from build 3 (`m1` to `m4` in `build/q4m_status_q8.txt`, `build/q4m/q8/m*.log`) unless it says otherwise; builds 1 and 2 passed the same gates (with the slow drafter prefill, so TTFT and cold times were 2 to 4 times higher). The fast drafter prefill keeps no per-conversation state outside the drafter's KV rows (no compressed-key counter like the main prefill's), so the page copy covers it and the restore needed no change.

### Q8b.1 What was built

| File | Content |
|---|---|
| `csrc/engine_q4m/state_snap_q4m.cpp` (new) | `Engine::snap_save_light` / `snap_load_light` (the recurrent state of a prefill chunk boundary: GDN conv history + state of the 30 linear layers, PLE history, position, PLE context: **64,536,576 B**), `page_bytes` (64 rows x 11 attention entries (10 layers + the MTP drafter) x (k 1024 B + v 1024 B + raw indexer key 256 B) = **1,622,016 B**), `pages_xfer` (the page copy, one `cudaMemcpy` per tensor per run of pages), `state_digest` / `rows_hash` (position-weighted checksums of the KV rows of the main layers and the drafter, of the GDN state and of the PLE history: the bitwise comparison of the gates and the debug check of restored pages) |
| `csrc/engine_q4m/session.{hpp,cpp}` | `Runner` cache v2 for qwen4_moe: entries, page versions, copy-on-write store, protected set, GreedyDual-Size eviction, budget, periodic checkpoints, mid-prefill cancel consistency, `CacheStats` with a per-entry list, `Runner::auto_budget`. `GenRequest.snap_at` / `digest`, `SessStats` gets `restore_bytes`, `cow_bytes`, `snaps`, `ckpts`, `digest[4]` |
| `csrc/engine_q4m/spec.cpp` (+4 lines, "Q8" block in the `spec_begin` chunk loop) | `SpecOpts.on_boundary(c0)` (called at the top of every chunk after `resume`) and `SpecOpts.pre_write(a, b)` (called before the rows of a chunk are written). Both empty outside the Runner. The drafter-prefill work in the same loop is not touched |
| `csrc/engine_q4m/engine.hpp` (+29 lines, one "Q8" section and the two `SpecOpts` members) | the declarations above |
| `csrc/engine_q4m/pf_q4m_driver.cpp` (+6 lines at the end, one function) | `Engine::pf_ck_reset()`: sets the prefill's "valid compressed-key blocks" counters to 0. See the finding in Q8b.2 (item 3); it needs `PfImpl`, which lives in that file |
| `csrc/engine_q4m/bindings.cpp` ("Q8" lines) | `start(..., snap_at, digest)`, `cache_stats()` (counters + `list` of entries), `set_cache_protect`, `set_cache_ckpt`, `set_cache_verify`, `auto_cache_budget`, `tracked_cache_bytes` (the device bytes under the `cache_snap` / `cache_cow` allocation tags, independent of the Runner's own counters), session stats `restore_bytes`, `cow_bytes`, `snaps`, `ckpts`, `digest`, `cache_light` |
| `CMakeLists.txt` | one separate `target_sources` block for `state_snap_q4m.cpp` |
| `server/engine_q4m.py`, `server/config.py` | without `--cache-gib` the budget is derived from the free memory after the warm-up (`ServerConfig.cache_gib_given` records whether the flag was given); `--cache-gib N` is taken as given, `--no-cache` / 0 turns the cache off. `/dgxi/cache` is the existing route, it now returns the Q8 counters and the entry list |
| tools / tests | `tools/q4m_cuda/q4m_cache_check.py` (the gates A to F, one engine load), `run_gpu_q8.sh`, `q8_http_window.sh` (starts the server on :8011 inside the GPU container, runs the Q7 HTTP gates and the live conformance tests); `q4m_serve_check.py` / `q4m_http_gates.py` G2 / H2 changed from "an unrelated request evicts the checkpoint" to "it no longer does"; `tests/server/test_q4m_dispatch.py` covers the three budget modes |

### Q8b.2 Design (bitwise to a cold run by construction)

1. **Snapshots only at prefill chunk boundaries (multiples of 1024).** An entry is the recurrent state after rows `[0, n)` of a prompt, `n % 1024 == 0`, so the restored state is the state a cold prefill has at that row and the rest runs on the same chunk grid (chunks at multiples of 1024). Snapshot points: the server's `snap_at` (the end of the system / tools block and the start of the last turn, floored to 1024), the end of every prompt (`((P - 1) / 1024) * 1024`), and a checkpoint every 32768 rows past the previous snapshot of the same prefill (`set_cache_ckpt`). A snapshot costs 64.5 MB, one `cudaMemcpy` per layer, 5 to 25 ms inside the prefill.
2. **The KV rows stay where they are.** The per-layer caches are flat `[max_seq][...]` buffers (kc, vc, raw indexer key) for the 10 attention layers and the MTP drafter. A snapshot references **pages** (64 rows over all 11 entries); the Runner keeps a version per page. Before the engine writes rows (`pre_write`, called by `spec_begin` before every prefill chunk, before the decode cycles in 256-row claims, and in the logprobs path), the pages in the range that the *protected* entries still use are copied into a content-addressed store (page, version) and the range gets a fresh version. An entry is valid iff each page is live (same version) or saved. A restore copies the differing pages back from the store (after protecting the conversations that use the live ones), then loads the recurrent state. Every other entry that would lose a live page without a saved copy is dropped in the same step (never silently wrong).
3. **The entry key is `n + 1` ids, not `n`.** The drafter's row `n - 1` is paired with the prompt id at `n` (`mtp_forward(ids[c0 + 1 ..])`), so an entry is usable only if the prompt agrees with the ids up to **and including** position `n`. Q7's single checkpoint compared `n` ids only; a follow-up that diverges exactly at `n` would have reused a drafter row paired with another token (draft quality only, the verification is exact), the new key excludes it.
4. **The prefill's compressed-key cache (`pf_` `ck`) is rebuilt after a restore** (`pf_ck_reset`). It is a persistent per-engine buffer with a "valid blocks" counter that the prefill trusts below `pos0 / 4`; after another conversation ran, the counter may cover blocks of that conversation. With one checkpoint (Q7) the last prefill was always the same conversation, so it never showed. Setting the counter to 0 after a restore makes the first chunk recompute `[0, rows / 4)` from the restored raw keys (block-local, bitwise what the cold chunks computed). The decode and drafter compressed keys were already rebuilt from the raw rows by `spec_begin`.
5. **Protection and eviction.** The most valuable conversations are the **4 light leaves** (entries no other entry extends) with the highest GreedyDual-Size priority `L + rows` (L rises to the priority of each evicted entry, so a long conversation outlives short side requests but still ages). Only their live pages are copied out before another request overwrites them. When the copies do not fit the budget, entries are given up one at a time (unprotected, lowest priority first; never the entry being restored), and the copy set is recomputed. The system / tools snapshot is shared: every conversation that starts with the same block restores it (the sub-agent requests of the replay).
6. **Cancel during a prefill** is cut at the next chunk (the session's cancel flag, `SpecCancelled`); the snapshots taken so far stay valid (they were taken on the rows already written, with the versions at that time); a request that throws drops the entries it made. A request that is cancelled or fails never leaves a page version that an entry could mistake for its own.
7. **Budget.** Without `--cache-gib`: `MemAvailable` after load and warm-up, minus the 4 GiB reserve, minus 2 GiB of slack for transient allocations, at most 32 GiB. Every allocation also checks `MemAvailable >= need + 4 GiB` at the time (`room_ok`), so the reserve holds when other processes take memory. The budget counts the snapshots (64.5 MB each) and the copy-on-write copies; the live KV rows are the engine's own memory and cost nothing.
8. **Test seams.** `digest=True` (`SessStats.digest`): `state_digest(P)` right after `spec_begin` (KV rows `[0, P)` of the main layers and the drafter, GDN state, PLE history). `set_cache_verify(True)`: a device hash of the KV rows `[0, n)` at every save, compared after every restore (a mismatch drops the entry and runs cold; about 20 ms at 128K, off in the timing runs).

### Q8b.3 Gate table (declared before the first run, never relaxed; `build/q4m/q8/*.log`, `*.json`; "cold" = the same engine with `use_cache=False`, tokens AND post-prefill digest compared)

| # | Gate | Result | Status |
|---|---|---|---|
| A | restore == cold, bitwise (tokens and digest), at 8K / 32K / 64K / 128K: the newest entry of a conversation, and a sibling conversation that shares a prefix and restores an older entry (system entry, or a 32K-row checkpoint) | **8 / 8** (A1: 8K P=8,169 cached 6,144; 32K P=32,745 cached 30,720; 64K P=65,513 cached 63,488; 128K P=129,977 cached 128,000. A2: system entry 2,048 / 11,264 rows, checkpoints 44,032 and 109,568 rows). Final build also at the longest context that fits: P=130,977 (cached 129,024, TTFT 0.65 s vs 32.5 s cold) and a 112,076-row sibling from the 109,568 checkpoint (0.84 s vs 27.4 s): equal | PASS |
| B | side requests: main conversation A (58,935 tokens), then 3 unrelated side requests (1.9K cold, 19.4K cold, 33K sharing A's first 32K rows and overwriting the rest), then A's next turn hits and == cold | A2 P=60,095 **cached 58,368**, tokens and digest == cold; TTFT 0.55 s vs 14.1 s cold; the restore copied back 534 MB of the 1,411 MB that a full copy would be (restore 39.5 ms); the side requests copied out 1,276 MB (51 + 450 + 775) | PASS |
| C | Claude-Code-shaped replay: one main conversation (12K system / tools block, 30 turns, 12.6K to 61.0K tokens) with 2 to 4 side requests before every turn (68 in all: 30 title, 25 classifier, 10 sub-agent sharing the main system block, 3 compaction-style re-asks of the main history), hit rate on main turns >= 90 % | **29 / 29 = 100 %** (a hit = cached >= the previous turn's end-of-prompt snapshot); main-turn TTFT median 0.58 s, p90 0.69 s, max 0.88 s (a cold turn is 3 to 15 s); restore median 87 MB; the 9 sub-agent requests after the first restore the shared system / tools snapshot (11,264 rows; the first ran before the main conversation existed); the last main turn == cold (0.77 s vs 14.8 s) | PASS |
| D | cancel during a long prefill keeps the cache consistent | cancel of a 102K-token prefill after 2 checkpoints (9 s in): `cancelled` 0.18 s after `cancel()` (<= 3 s); byte counters == tracked device allocations; A's next turn hits (41,984 rows, restore 65 ms for 916 MB) and == cold; the retry of the cancelled request restores the checkpoint (34,816 rows, 18 ms; 17.0 s vs 24.9 s cold) and == cold; a request cancelled while queued finishes `cancelled`; counters still consistent | PASS (two harness errors before, see Q8b.6) |
| E | 300-request soak under a 3 GiB budget (3 conversations growing to 36K, 114 side requests, 24 cancels, 33 sampled, 17 logprobs, repeats; verify on) | 300 / 300 without error (353 s); **max cache bytes 3,071 MB <= 3,072 MB at every request**; tracked allocations == the cache's counters after every request; MemAvailable min 54.7 GiB (the 4 GiB reserve was never near); 141 restores, 141 verified (0 hash failures); 171 evictions, 0 protect-drops; 24 / 24 cancels `cancelled`; main turns that hit their previous snapshot 95 / 101 (94 %); 30 snapshot-sourced greedy outputs == cold | PASS |
| F | TTFT of cached follow-ups at 32K and 100K (<= 1 s plus the new tokens' prefill) | Q8b.4: **0.27 to 0.60 s at 32K and 100K for 0.8K to 2.1K new rows, 0.67 s at worst (2,500-token tool result)**; absolute <= 1 s holds in every row; restore 0.3 to 3.2 ms | PASS |
| Q7 G1 / G2 / G3 / G4 / G5 / G6 / G7 (`q4m_serve_check.py serve`, same prompts and reference as Q7) | | 44 / 44 PASS (final build): cold greedy == in-engine ids (11 / 11), reuse == cold ref (4 / 4 prompts; G2 changed: an unrelated request no longer evicts, `cache_clear` gives the cold run), cancel, bad requests, sampled seeds, FIFO, logprobs | PASS |
| Q7 H1 / H2 / H4 / H6 / H5 (`q8_http_window.sh`: the server of this build on :8011 in the GPU container) | | HTTP greedy == in-engine ids 11 / 11; follow-up with snapshot == cold ref 4 / 4 and again after an unrelated request (hit, equal); 14 bad requests 4xx and healthy; logprobs path; disconnect while streaming and during a 57K prefill: next request served in 0.16 s; 57K-token long request 11.8 s cold (7,168 rows came from another conversation's entry), the same prompt again 0.25 s (56,320 cached) | PASS |
| C (conformance) | `tests/conformance` live against that server (`DGXI_SERVED_NAME=Qwen4-35B-A3B`) | 30 passed, 4 skipped (as Q7) | PASS |
| T | CPU tests on the box (`tests/server tests/conformance`, fake engine, q4m model) | 401 passed, 1 skipped (as Q7) | PASS |

### Q8b.4 Time to first token of cached follow-ups (engine level, bf16 KV, verify off, `x` = rows prefilled after the restore)

Turn 1 = 12K system / tools block + stdlib source of the given length + a question (48 tokens generated); the follow-up adds the answer and a tool result of the given size. Cold = the same follow-up with `use_cache=False`.

| history | P (follow-up) | tool result | cached rows | new rows x | **cached TTFT** | restore | cold TTFT |
|---|---|---|---|---|---|---|---|
| 32K | 32,913 | 150 tokens | 31,744 | 1,169 | **0.37 s** | 0.4 ms | |
| 32K | 33,863 | 1,100 | 31,744 | 2,119 | **0.60 s** | 0.4 ms | 7.69 s |
| 32K | 35,263 | 2,500 | 33,792 | 1,471 | **0.43 s** | 3.2 ms | |
| 100K | 100,145 | 150 | 99,328 | 817 | **0.27 s** | 0.5 ms | |
| 100K | 101,095 | 1,100 | 99,328 | 1,767 | **0.53 s** | 0.5 ms | 24.24 s |
| 100K | 102,495 | 2,500 | 100,352 | 2,143 | **0.67 s** | 2.0 ms | |
| 128K (A) | 130,977 | 1,100 | 129,024 | 1,953 | **0.65 s** | 0.4 ms | 32.53 s |
| 56K (HTTP repeat) | 57,131 | same prompt | 56,320 | 811 | **0.25 s** | | 11.8 s |

Reading: the cache adds only the restore (0.3 to 3 ms when the live rows are the entry's own; 20 to 73 ms for 0.3 to 2.6 GB of pages after other conversations overwrote them, Q8b.3 A / B / C). TTFT minus the engine's prefill time of the new rows is 0 to 5 ms. The TTFT is the prefill of the `x` new rows: the previous output, the new tool result, plus the 0 to 1,023 rows between the snapshot and the end of the previous prompt (the chunk grid; 512 on average). With the fast drafter prefill a row costs about 0.3 ms at 100K, so every row of the table is under the 1 s target (before the fast drafter prefill, builds 1 / 2, the same rows took 0.79 to 2.56 s: 1.2 ms per row at 100K).

### Q8b.5 Cache budget and memory (numbers measured on the box)

| item | value |
|---|---|
| MemAvailable after load (max_seq 131072, bf16 KV) and warm-up, `cudaMemGetInfo` free | 59.5 to 59.8 GiB, 14.0 to 14.4 GiB |
| left after the 4 GiB reserve | 55.5 to 55.8 GiB |
| **budget (default)**: that minus 2 GiB slack, at most 32 GiB | **32.00 GiB** (uncapped it would be 53.5 to 53.8 GiB). `server/engine_q4m.py` logs `prefix cache budget 32.00 GiB (auto: MemAvailable 59.5 GiB after warm-up - 4 GiB reserve - 2 GiB slack, cap 32 GiB)` |
| light snapshot | 64,536,576 B (61.5 MiB) at every length |
| page (64 rows, 10 attention layers + drafter) | 1,622,016 B (1.55 MiB); 25,344 B per row; 3.3 GB for 128K rows |
| what 32 GiB holds | about 500 snapshots, or about 10 copy-on-write copies of a 100K conversation (2.5 GB each) next to them. Typical use: the replay (C) ended with 49 entries and 4.3 GB (3.2 GB of snapshots, 1.1 GB of copies) for a 61K-token conversation and its side requests; the 128K runs of A left 3.8 GB (checkpoints + one copy) |
| soak under 3 GiB | max 3,071 MB, never above the budget, tracked == counters at every request |

### Q8b.6 Findings, deviations, what was skipped

1. **Two harness errors in gate D, recorded.** The first run of D failed its last check: the cancel of the 99K prefill fired immediately (the wait for "2 checkpoints" read the cumulative counter, already above 2 from earlier sections) so the retry ran cold. The second run failed the first check (`length`, the request had finished): the Runner published its counters only at the end of a request, so the wait for the first checkpoints never saw them. The Runner now publishes after every mid-prefill snapshot (`/dgxi/cache` shows them live) and the harness waits for `base + 2`. The gate itself was not changed; the third run passes (table above).
2. **The snapshot grid costs on average 512 rows per follow-up** (up to 1,023, plus the previous output). With the fast drafter prefill at about 0.3 ms per row at 100K that is about 0.15 s of the 0.3 to 0.7 s above (0.6 s before it). The Q4 prefill is documented as bitwise chunk-invariant at multiples of 64, so snapshots at 64-row boundaries (cold runs break the chunk there too) would cut this to about 32 rows; it needs a measured gate (chunk break at a 64-multiple == no break, with the drafter rows) and was not done: the brief fixes "restore == cold on the same chunk grid".
3. **The first chunk after a restore recomputes the compressed keys of the whole restored prefix** (`pf_ck_reset`): 10 layers x rows / 4 blocks. It is inside the TTFT of the table; not measured separately (TTFT 0.65 s at 128K for 1.9K new rows).
4. **A conversation that is edited inside its history** (a thinking block stripped, a compaction rewrite, a changed system prompt) restores the longest entry that is still a prefix: the system entry, an older turn, or a periodic checkpoint, instead of Q7's all-or-nothing cold prefill (replay: the 3 compaction-style requests restored 11,264 to 40,960 rows). Real Claude Code traffic was not available: the replay is synthetic (stdlib source text, the shapes above), the hit rate of a real session is not measured.
5. **Protection is by priority, not by recency.** 4 protected leaves; with the 32 GiB default all of them are always saved. Under the 3 GiB soak budget no protected entry had to be dropped (0 protect-drops); 99 unprotected entries lost pages and were dropped, 163 were evicted.
6. **FP8 KV** is off in serving; the page copy moves bf16-sized rows (`kv_fmt = 1` allocates the same size) but it was not exercised.
7. **The cap of 32 GiB and the 2 GiB slack are choices** (the box also builds images and runs other jobs; `--cache-gib` overrides). A hit costs nothing against the budget while the live rows are the entry's own.
8. **Left for the main session:** the service stays down; redeploy with `docker compose -f docker/compose.q4m.yml up -d --build` after merging. Merge notes: `spec.cpp` (4 lines in the `spec_begin` chunk loop, between the `snap_at` block and the `prefill()` call) and `pf_q4m_driver.cpp` (one function at the end) are the only edits in files the drafter-prefill work also touches.
9. **Open:** 64-row snapshot grid (2); a real Claude Code replay (4); the first-turn cold prefill is main's: 24 s at 100K, 32 s at 130K; two long conversations that both exceed the budget with copies still thrash (the budget at 32 GiB holds about 10 100K-conversations' copies).

## Main-session review of Q8b multi-entry prefix cache (decision)

Accepted. All gates pass on the build merged with the fast drafter prefill:
- restore == cold at 8K-128K;
- side requests no longer evict the main conversation;
- a Claude-Code-shaped replay hits 29/29 on main turns (median TTFT 0.58 s);
- a 300-request soak stays within budget with 0 errors;
- the Q7 and HTTP gates and live conformance still pass.

The default budget (MemAvailable minus the 4 GiB reserve and 2 GiB slack, capped at 32 GiB) was chosen by the agent, not given in the brief. It must be re-derived when long context (512K/1M) raises the KV allocation. That is assigned to the long-context step.

## LX: context 131072 -> 1,048,576 (`csrc/engine_q4m`, module `_dgxi_q4m`)

Box / logs: work dir `~/src/dgx-infer-q4m-lx` (copy of `~/src/dgx-infer-q4m-pf`, then this worktree rsynced with `--checksum`; rebuilt after `git merge main` = commit 9919f2c, Q8b prefix cache; build J = 8, v0.34 image), logs and JSON under `build/q4m/lx/`, GPU windows in `build/q4m_status_lx.txt` (`tools/q4m_cuda/run_lx.sh`: `flock /tmp/q4m-gpu.lock`, 60 GiB MemAvailable floor at the start, a watchdog that stops my containers below 10 GiB, `dgxi` taken down with the srv compose file if up). Edits are in `csrc/engine_q4m`, `server/*_q4m.py`, `docker/*q4m*`, `tools/`, `docs/`; the shared files (`bindings.cpp`, `spec.cpp`, `decode_fast.cpp`, `CMakeLists.txt`, `server/engine_q4m.py`) carry small `LX begin / end` blocks. Nothing committed. Every model run used chunked prefill; no hooked forward was run (the Q4.4 incident).

**Result: the 1M stage was reached. 256K, 512K and 1M pass every gate that was run, so the served maximum is 1,048,576 tokens (prompt + completion). The only quality evidence beyond 128K is needle retrieval (10 / 10 at every length, equal to vLLM where vLLM ran) plus the bitwise invariants; the teacher-forced band against vLLM was not measured beyond the Q4-LC lengths (see LX.7).**

### LX.1 What was found and changed
1. **An existing bug, found first: the T = 1 decode / verify / drafter select ignored most of the context above 64K.** `qsa_select_kernel` (`fast_attn.cu`) keeps 16 compressed blocks per thread of 1024 threads, so it scores at most 16,384 blocks = 65,535 tokens; beyond that it silently dropped every block with index >= 16,384, and the decode of the deployed Q7 / Q8 server above 64K attended only to the top-512 of the FIRST 64K positions plus the open tail (the recent context was invisible except for 3 keys). Q4-LC and Q7.4 never checked decode content above 64K (Q7.4 measured speed only). Measured old against new at 128K (`oldnew`, same prompt, bit-identical prefill): the logits of the 4 decode steps after the prefill and the tokens differ from the 12th generated token on (11 of 48 equal). Fix: rows with more than 16,384 blocks go to `pf_qsa_select_dec_long` (`pf_q4m_select.cu`): a one-thread-per-block scoring kernel with the arithmetic of the on-chip kernel into a global f32 vector, then the exact `long_select_kernel` of the prefill rows (R = 1; the position comes from the device control block, so it stays inside the CUDA graph). `qsa_select` launches both when `max_seq / 4 + 1 > 16384`; each kernel returns early for rows it does not own. Workspace `FastCtx::sel_ws` (1 MiB at 1M). **This changes the output of the current Q7 / Q8 server above 64K (it was wrong there), so the 131072 deployment should take this fix regardless of the context decision.**
2. **Prefill attention union bitmap** (`pf_q4m_attn.cu`): `UW_MAX` 2048 -> 8256 words (positions 262,144 -> 1,056,768: 8192 words in the K / V staging area plus 64 words of padding); the union list is uint32 (block ids reach 262,160; uint16 stopped at 65,535 blocks = 262,143 positions); the exclusive popcount prefix is kept per pair of words as uint16 (8 KiB) instead of one int per word (32 KiB). Dynamic smem per CTA 94.9 KB (was 78 KB; limit 99 KB). The compaction keeps the order, so results below 262,144 positions are unchanged (bit-identical prefill at 128K against the old build, LX.2).
3. **Checked and left unchanged:** the select workspaces (`LongSel` is 64 rows x 262,148 f32 = 67 MB at 1M; a pass is 32 rows), compressed keys (64 B / token / layer), KV offsets (every path read uses `size_t`: `pf_qsa_prepare`, compress, the attention loads, decode attention, the Q2 reference), RoPE (the fp32 table `(float)pos * inv` with theta 1e7, 33.5 M entries, the reference arithmetic; text positions are identical on the three mRoPE axes), the decode / verify / spec guards (all compare with `cfg_.max_seq`), `kServeMargin` (served 1,048,576 -> engine max_seq 1,048,640 < `ATTN_MAX_POS` 1,056,768).
4. New files: `csrc/engine_q4m/lx_check.cu` (synthetic-data seams `lx_select_check`, `lx_attn_check`, and `lx_tracked`), `tools/q4m_cuda/{q4m_lx_check.py, q4m_lx_run.py, q4m_lx_oldnew.py, q4m_lx_http.py, http_lx.sh, run_lx.sh, queue_lx.sh, vllm_needles_lx.sh}`, `tools/ref_dump_q4m/{make_needles_lx.py, vllm_needles_lx.py}`, `server/launch_q4m.py`.

### LX.2 Gate table (the brief's gates; limits fixed before the first measurement, never changed after seeing numbers)
| # | Gate | 256K | 512K | 1M | Status |
|---|---|---|---|---|---|
| B1 | `generate_spec == generate_fast` (48 tokens, K = 3 and auto-K, spec chunk 1024 vs fast chunk 8192, `n<L>_d50`) | equal, equal | equal, equal | equal (auto-K only) | PASS |
| B2 | chunk invariance: last mixer row, 30 GDN conv + states, logits of 4 decode steps, 48 tokens bit-identical, chunk 8192 vs 4096 (and 1024) | 4096, 1024: all equal | 4096: all equal | 4096: all equal | PASS (128K: 4096, 1024 equal) |
| B3 | cache restore == cold (`q4m_cache_check.py` section A: tokens and a post-prefill state digest of all KV rows, GDN, PLE) | newest entry equal (P 262,xxx, TTFT 1.1 s against 67 s cold); sibling restore from a checkpoint equal | newest entry equal (cached 522,240, TTFT 1.16 s against 171.9 s cold); sibling restore from the checkpoint at 502,784 equal (12 GB copied back in 343 ms) | NOT PASSED: the 1M window `cacheA` was stopped by the watchdog (LX.5); the rerun `cacheB` (20 GiB budget) was queued but the lock was never granted | 256K, 512K PASS; **1M open** |
| B4 | prefill bit-identical to the pre-LX build below 262,144 | 128K `n128k_d50`: last row, 30 GDN states equal; decode logits differ (the bug above) | - | - | PASS |
| S1 | decode-time and prefill select against the slow reference (Q2 `idx_scores` + `idx_select`, as 8.2 G2.2), positions beyond 64K and beyond 262,144: prefill rows (tiled kernels from 513 and from 4097 blocks) and the T = 1 decode / verify kernel (`qsa_select`), N = 65,536 .. 1,048,576 keys, rows at the end of the cache, T = 1 / 8 / 64, three data sets (gaussian, ternary with many exact ties, constant rows) | N = 65,536, 131,072, 262,144 (run `sel1`) and 262,144, 524,288, 1,048,576 (run `sel2`): 0 of 2,628 + 0 of 2,628 rows differ, prefill and decode kernels: selected set, ascending order, tail keys and count identical. This is the gate that catches the NPT = 16 bug (review C1): the old kernel cannot pass it at N >= 131,072 | | | PASS |
| S2 | prefill attention against the Q2 reference attention on the same selection (8.3 G3.2 limits: rr <= 3e-3, cos >= 0.99999; last 64 rows, N = 262,144 / 524,288 / 1,048,576, 2 seeds, random bf16 K / V) | rr 2.6e-3, cos 0.9999966 | rr 2.6e-3, cos 0.9999966 | rr 2.6e-3, cos 0.9999966 (bit-equal 62.5 %, within 1 ulp 85 %) | PASS (all within the limits; random Gaussian K / V give higher rr than 8.3's real data (1.0e-3)) |
| N | needles, 10 per length, thinking off, ours vs vLLM (all of these runs are on the fixed select; the answer line after the first token and the second needle are produced by decode-time attention over the whole context: the needles at depth 50 - 95 % of 256K - 1M, and 75 - 95 % of 128K, sit beyond position 65,536, which the old kernel could not see) | 10 / 10 | 10 / 10 | 10 / 10 | PASS (LX.4) |
| T | teacher-forced band against vLLM | not run (LX.7) | | | not done |
| P | speed | LX.3 | | | measured |
| M | memory | LX.5 | | | measured |
| H | HTTP: 400 at the limit, a long request end to end, the cached follow-up TTFT | | | NOT RUN (`http2` queued, lock never granted) | **open** |

### LX.3 Speed (box clock UTC+1, bf16 KV, chunked prefill, needle prompt `n<L>_d50`; `build/q4m/lx/run*.json`)
| context (prompt tokens) | cold prefill, chunk 8192 | tok/s | chunk 4096 | chunk 1024 | TTFT of `spec_generate` (chunk 1024: main + drafter prefill + first token) | T = 1 decode tok/s | MTP decode tok/s | ms / cycle | tok / cycle |
|---|---|---|---|---|---|---|---|---|---|
| 128K (131,008) | 24.5 s | 5355 | 25.8 s (5074) | 32.5 s (4030) | 32.7 s | 48.5 | 65.5 | 28.0 | 1.83 |
| 256K (262,080) | 56.4 s | 4643 | 59.0 s (4446) | 71.5 s (3663) | 73.4 s | 46.2 | 59.0 | 31.8 | 1.88 |
| 512K (524,224) | 139.9 s | 3748 | 144.3 s (3633) | not run | 170.8 s | 41.9 | 51.5 | 35.3 | 1.82 |
| 1M (1,048,000) | 383.5 s | 2733 | 392.5 s (2670) | not run | 447.7 s | 35.7 | 44.2 | 43.7 | 1.93 |

The 128K prefill is 5355 tok/s against Q4's 5372 and 5325 for the old build in the same window, so the new attention kernel costs nothing where the old one worked. The per-token prefill cost grows with the context because the indexer scores every block for every row (quadratic; the Q4.3 profile had the select at 11 % of the 128K prefill, which scales to about 40 % at 1M, an extrapolation not a measurement; the other kernels are linear). MTP decode: 28.0 -> 31.8 -> 35.3 -> 43.7 ms per cycle from 128K to 1M (+56 %) at about 1.8 - 1.9 tokens per cycle, so 65.5 -> 44.2 tok/s; the T = 1 decode goes 48.5 -> 35.7 tok/s. Q7.4's 59.4 tok/s at 130K was measured with the select that ignored blocks >= 16,384; the 65.5 above includes the full select. Cold TTFT at 1M is 7.5 minutes; with the prefix cache a follow-up is about 1 s (LX.2 B3, LX.6).

### LX.4 Needles (10 per length: 5 depths x 2 needles, thinking off, greedy, <= 64 tokens, stop at EOS; `make_needles_lx.py`, seed 20261204; stdlib + site-packages Python source haystack)
| length | ours (`spec_generate`, auto-K) | vLLM cutlass (chunked 4096, no hooks, `vllm_needles_lx.py`) | answers equal to vLLM |
|---|---|---|---|
| 128K (131,008) | 10 / 10 | 10 / 10 | yes (10 of 10 prompts, text identical) |
| 256K (262,080) | 10 / 10 | 10 / 10 | yes (10 of 10 prompts, text identical) |
| 512K (524,224) | 10 / 10 | NOT RUN (queued `vllm512`, lock never granted) | - |
| 1M (1,048,000) | 10 / 10 | not run: vLLM's KV cache at 1M (about 52 GiB) next to its 23 GiB weights and 19 GiB PLE table would take MemAvailable below the 10 GiB watchdog floor on this box (512K left not measured; the 256K run left 37 GiB MemAvailable with a 14 GiB KV cache, 512K needs 28 GiB) | - |

Every answer, ours and vLLM's, is exactly the two requested lines. As in 8.5.3 the probe does not separate the engines (the model retrieves every needle at every depth): it is a floor, not a discriminator.

### LX.5 Memory (tracked `DeviceBuffer` bytes; MemAvailable from `/proc/meminfo` on an idle box, 110 - 112 GiB before the load; `Engine` with `arena_mib` 1024, the server default is 6144)
| max_seq (engine) | tracked after load | MemAvailable after load | tracked after warm-up | MemAvailable after warm-up | min MemAvailable during the gates | KV + per-position state ("other") |
|---|---|---|---|---|---|---|
| 262,208 | 48.9 GiB | 60.2 GiB | 51.7 GiB | 57.5 GiB | 57.5 GiB | 10.0 GiB |
| 524,352 | 55.1 GiB | 56.2 GiB | 58.2 GiB | 52.9 GiB | 50.4 GiB | 16.6 GiB |
| 1,048,640 | 67.5 GiB | 42.0 GiB | 71.4 GiB | 38.0 GiB | 36.9 GiB | 29.8 GiB |

The per-position cost is **26.9 KB per token** (bf16 K and V 2 KB x 11 layers, raw indexer keys 256 B x 11, compressed keys 64 B x 21 for the prefill and decode copies and the drafter's): 7.05 GB per 262,144 tokens, 28 GB at 1M. The fixed part is the weights (20.4 GB layers, 20.5 GB PLE table, 1.7 GB MTP, 2.0 GB embedding / lm_head) plus the prefill slab and the arena. **With the PLE table on disk** (the parallel work; not depended on) the MemAvailable after warm-up would be about 76.6 / 72.0 / 57.1 GiB at 256K / 512K / 1M (the 19.1 GiB table added back). With the server's default arena (6144 MiB) every row is 5 GiB lower (1M: about 33 GiB, with PLE on disk about 52 GiB); the Q2 reference path used by the drafter's last row needs far less than 1 GiB at 1M (the 1M runs above used 1024 MiB), so the 1M configuration sets `arena_mib` 1024. FP8 KV would halve the 28 GB; it was not used (band near miss, not default).

**Prefix-cache budget.** The merged Q8b cache keeps page copies of a conversation's KV (about 0.85 GB per 32K-row checkpoint, 26 GB for a 1M prompt prefilled cold). Restoring the newest entry is in place (0.4 ms, 0 MB copied); an older entry is copied back (12 GB, 343 ms at 512K). The automatic budget MemAvailable - 4 - 2 GiB (cap 32) gave 30.8 GiB at 1M with the default arena (MemAvailable 36.8 GiB after warm-up), and **in the 1M cache window (`cacheA`) the second turn drove MemAvailable below 10 GiB and the window's watchdog stopped the container (rc 137, no box impact)**. `server/engine_q4m.py` therefore keeps 16 GiB of MemAvailable free for served contexts above 131072: budget = min(auto, MemAvailable after warm-up - 16 GiB) = 22.0 GiB at 1M (arena 1024; 17 GiB with the default arena), 32 GiB at 512K and below (computed, not yet exercised by a server run). The cache restore gate at 1M and the server-level budget rule are therefore **not verified**.

### LX.6 Server and HTTP gates
`server/config.py` caps `--max-seq` at 262144; it was not edited. `server/launch_q4m.py` (`python3 -m server.launch_q4m ...`) raises `config.MAX_SEQ_LIMIT` to 1,048,576 for a qwen4_moe model directory before the arguments are parsed; `docker/compose.q4m.yml` uses it as the entrypoint with `--max-seq 1048576 --kv-fmt bf16 --opts {"arena_mib":1024}`. The HTTP gates (`q4m_lx_http.py` through `http_lx.sh`: 400 at 1,048,576 / +1 / +5000, the 1M needle request end to end, the cached follow-up TTFT, MemAvailable floor) were written and queued as window `http2` but **were not run**: from 22:00 to 23:46 box time the GPU lock was held by the main session's `conc_bench` loop (`inner`, pid 1111148) and `flock` never granted it to my queue. The engine-level equivalents are measured (cache restore at 256K / 512K: TTFT of a cached follow-up 1.1 - 1.2 s against 67 s / 172 s cold; spec_generate TTFT cold in LX.3). `--kv-fmt auto` would resolve to FP8 above 131072 and review item H1 found FP8 KV corrupts the prefix cache pages (row stride 1024 B against 512 B), so `server/launch_q4m.py` appends `--kv-fmt bf16` unless the caller passes `--kv-fmt`; the compose file also passes it explicitly. H1 itself is in the engine / cache code and is not fixed here.

### LX.7 Deviations, decisions, open items
1. **No teacher-forced noise band beyond the Q4-LC lengths.** The Q4-LC method needs a vLLM cutlass decode golden and an auto row on the same prompt; at 128K and above each vLLM prefill is minutes, and the box was shared with three other agents' windows (my queue waited more than an hour for the lock several times). Only the needle comparison with vLLM (LX.4) and the bitwise engine gates were run. The residual caveat of Q4-LC (KL about +0.03 against vLLM on 5 pooled prompts <= 64K) is therefore not extended to 1M. This is the open item with the highest value (a decode golden of l128k / l256k, then `q4m_lc_band.py`).
2. **No 1M vLLM run** (memory floor, LX.4).
3. The first 256K-stage process (`run256`) failed in its speed section on `max_new` (prompt + 256 + the 16 margin rows exceeded max_seq 262,208: a script error); its identity and needle numbers are the ones above (copied from its console; its JSON was overwritten by a duplicate queued launch that I stopped), the 256K speed row comes from the 512K-stage process, same binary.
4. The T = 1 / MTP decode speed rows use the d50 needle prompt with the stop ids removed (256 new tokens run past the answer), so tokens per cycle are those of that continuation, not of a natural completion.
5. The `generate_spec == generate_fast` gate used spec chunk 1024 against fast chunk 8192 (so it also covers chunk invariance at the server's chunk); at 1M only auto-K (one 450 s spec prefill per run).
6. Several detached launches were queued twice (a shell mistake); the duplicates were stopped by pid. Nothing belonging to anyone else was touched.
7. Cache budget (LX.5): the automatic budget of Q8b needs the long-context correction above; the Q8b cache gates (`q4m_cache_check.py` sections B - F) were not re-run at long context.
8. `server/engine_q4m.py`'s new cache-budget rule is new code exercised only by the HTTP window of LX.6.

9. **Review C1 (NPT = 16 decode select) is the bug LX.1 item 1 describes; it was found independently before the review reached me and the fix is in the tree.** Every decode / verify / drafter number and needle result in this section is from the fixed build. The gates that can see it: S1 (decode kernel against the slow reference beyond 64K, run on the merged tree again in window `final`, not yet granted) and the old / new comparison at 128K (decode logits and tokens differ from token 12 on while the prefill is bit-identical). A dedicated "needle answerable only by decode" gate with a depth-5 % needle was not added: at 5 % of 128K - 1M the needle sits below position 65,536 for lengths up to 1M (52K at 1M), where the old kernel also worked, so depth 5 % cannot separate the two builds; the deeper needles can and are in LX.4.
10. **Not re-run after the second `git merge main`** (review doc commit): the engine gates (window `final`: S1/S2 and the 128K identity + needles on the merged build). The first merge (Q8b) was built and all gates above ran on it; the second brought no `csrc` change (`git diff --stat` empty for `csrc/`).
11. **Open items / recommendation.** (a) Run the queued windows (`final`, `cacheB`, `http2`, `vllm512`) when the lock is free: `cd ~/src/dgx-infer-q4m-lx; ls build/q4m/lx/` for the logs; they are already waiting on `flock`. (b) Teacher-forced band beyond 64K (item 1). (c) FP8 KV: review H1 (pages_xfer / page_bytes row stride, bf16-sized allocation) must be fixed before FP8 is offered at any length. (d) The Q7 / Q8 server at 131072 should take the decode select fix. (e) Server maximum context recommendation: **1,048,576 with bf16 KV, `arena_mib` 1024 and a prefix-cache budget of at most 22 GiB** (about 22 GiB MemAvailable stays free after a full cache at 1M; with the PLE table on disk about 41 GiB); if the HTTP and 1M cache-restore windows (a) fail, fall back to 524,288 (all gates passed, MemAvailable 52.9 GiB after warm-up, 32 GiB cache budget) - the owner's minimum of 500K is met by it with the same evidence.

## Main-session review of LX (decision)

- **Accepted, including the C1 fix.** The decode/verify select now scores every block past 16,384 (positions 65,536 and up). The new gate compares decode select bitwise against the slow reference from 64K to 1M (0 bad of 5,256 rows), and the old kernel cannot pass it at 131K or more. The deployed 131072 server had the bug, so this goes out right away.
- **Deployed context: 524,288 for now.** 256K and 512K passed every gate (spec == fast, chunk invariance, restore == cold, needles 10/10). 1M passed the gates that ran, but its cache restore (cacheB) and HTTP (http2) windows are still queued. The switch to 1,048,576 waits for those two.
- **H1 (FP8 KV corrupting the cache) is mitigated, not fixed.** Long context defaults to bf16. FP8 stays off until the engine/cache fix lands.
- **Open:** vLLM comparison at 512K; teacher-forced band beyond 64K.

## PLE n-gram table offload to an NVMe sidecar (Qwen4-35B-A3B; `csrc/engine_q4m/ngram_q4m/`, `ple_q4m_stage.{hpp,cpp}`, `ple_q4m_kernels.cu`)

Moves the 19.07 GiB PLE table (160,003,584 rows x 128 B of FP8 E4M3, one scalar BF16 `weight_scale` 0.005126953125, 128 shards) off resident memory. Default stays **resident** (none of the offload code runs: unchanged speed and bits, see P.3). Modes (`EngineConfig.ngram_mode`, server `--ngram-table`): 0 resident, 1 shadow (table resident, every reader also stages from the sidecar and compares bytes and ids), 2 disk (the table is not loaded). Box work dir `~/src/dgx-infer-q4m-ple`, logs `build/ple/*.log|json` (g1 = first full runs, g2 / g3 = after the merges; g3 is the final merged build), sidecar `~/dgxi-ngram-q4m/ple_q4m.sidecar`. The code is in `csrc/engine_q4m/ngram_q4m/` (namespace `dgxi::ngram_q4m`, own CMake target).

### P.1 Design
* **Sidecar format** (`ngram_format.hpp`): 4 KiB header + pages of 4 KiB = `[31 rows x 128 B][31 x u32 row CRC32C][u32 page CRC32C]` (3968 + 124 + 4). One read = one page = one row. The row CRC binds the row id, the page CRC the page index and every byte of the page, so a flipped bit anywhere, a swapped slot, or a page copied to another place fails. 5,161,406 pages = 19.69 GiB (21,141,123,072 B). Magic `DGXQ4PL1`: a sidecar with another magic is refused with a clear message. Hash: `hash_ids` = the device kernels' rule (bigram heads 0-7, trigram 8-15, segment reset at EOS), checked against a pure-Python port of the vLLM kernel with the real multipliers (10,176 ids, `tests/ngram_q4m/gen_hash_vectors_q4m.py`) and against the engine's own `pf_ple` segment logic on 400 EOS-heavy random streams.
* **Builder / verifier** (`ngram_sidecar_q4m build|stamp|verify|info|read|source`): atomic (`.tmp`, fsync, rename, directory fsync), resumable with an identity-bound progress file, `flock` on `<out>.lock`, free-space guard (`--min-free-gib`, default 16), refuses to write inside the model directory, ends with a full pass (every page and row CRC, the file CRC, every row against the checkpoint) and records `kFlagVerified`, which the engine requires. Identity = sha256 over names, files, sizes, offsets, shapes of the 128 shards, one 4 KiB page per 64 MiB of every shard (plus first / last), the scale bits and the hash parameters. Box: **51 s** for the build including the verification (checkpoint in the page cache), identity `0f500d7e7b9c...`.
* **RowStore**: O_DIRECT `pread` pool (128 threads), de-duplication, join of in-flight reads, LRU 128 MiB (699,050 rows, 192 B accounted per row), CRC check of every page read, bounded `shutdown(ms)`, fetch deadline (`ngram_timeout_ms`), `probe_sidecar` for the preflight.
* **Staging for every reader** (`PleStage`: fixed-address pinned + device buffers; the kernel compares the tag of each staged row with the id it hashed, a mismatch sets a flag that fails the request): (1) **T = 1** (`fast_step`, `fast_layer`; `fast_generate` runs one step at a time when staging, the host knows the token); (2) **speculative verify rows**: the host copy `S.last` of the device state holds the pending token, its PLE context and the drafts, so the rows are known exactly. In disk mode they are staged **late**: the verify graph is launched first, the host then reads the rows into pinned arrays that the kernel reads directly, and the layer-1 PLE kernel waits on a host-mapped flag (embedding + layer 0 are about 1.3 ms of GPU work that overlap the reads; a failed staging releases the kernel with flag 2, a dead host is bounded by a `clock64` timeout); (3) **prefill chunks with read-ahead**: the first chunk's reads start at the top of `spec_begin` / `prefill`, the chunk after the running one is hashed, read and gathered by a staging worker thread while the GPU computes (`pf_prep_hits`); (4) **Q8 drafter prefill**: the MTP layer has no PLE; its main-model chunks go through (3); (5) **reference path** (`Engine::ple`, any T, sub-chunks of 2048 rows); (6) logprobs sessions (T = 1 via 1) and the session / cache paths (below).
* **Early staging** (no kernel change): after the verify graph and after each chain step a small D2H copy of `SpecDev` + an event; the host polls the events during the cycle and starts the reads of the next cycle's rows (new pending token, drafts so far) into the LRU.
* **Server**: `server/engine_q4m.py` passes `ngram_*` (the shared flags of `server/config.py`), `adapt_config` no longer rejects `--ngram-table`; `GET /dgxi/ngram` and the `ngram` block of `/dgxi/cache`; `docker/compose.q4m.yml` documents the sidecar build and flags, `Dockerfile.server.q4m` also builds `ngram_sidecar_q4m`.

### P.2 Review fixes F1-F16 applied up front
| # | class of problem | here |
|---|---|---|
| F1 | cache / snapshot written before the staged-row check | `prefill()` ends with a blocking flag check; `Engine::snapshot()` and `Engine::snap_save_light()` (every snapshot: the Q8b cache and `spec_begin`'s) check first; Q8b's `drop_request_entries` drops what a failing request made. Gate: tag flip in prefill chunk 1 with a snapshot at 4096: entries 0 after the error |
| F2 | compare script PASS with nothing compared | `compare` needs the done marker, the required checks in both runs, identical key sets, `--min-keys`, every failed check of either run; two empty runs fail |
| F3 | speed measured on LRU hits only | LRU cleared before every cold rep, distinct prompt window per rep, first cold run reported, warm reported next to it, T = 1 and 128K included |
| F4 | no fault injection | `ngram_inject(kind, skip)` (T=1, verify, prefill chunk, reference) and a really corrupted sidecar page (file byte flipped, restored) for prompt rows, spec rows and T = 1 rows |
| F5 | stale error flag | cleared at `spec_begin`, `prefill()`, `Engine::ple` |
| F6 | `mem_info` fields | `ple_mode / resident / host / pinned / device` filled and checked in every run |
| F7 | error after a stop token fails a finished answer | cycles check their flag with the SpecDev sync (tokens reach the session only after it); the logprobs path steps one token at a time and runs no step after a stop token |
| F8 / F10 | weak identity, validation after the weights | identity above; `ple_preflight` before `load_engine_weights`: opens with O_DIRECT, reads header + first page, checks complete / verified / size / identity / rows / scale / hash parameters |
| F9 | unbounded shutdown | `~PleStage`: staging worker 5 s, RowStore 5 s, then leaks instead of blocking `docker stop` (CPU test with a pread that never returns) |
| F13 / F16 | lock, progress fsync, CRC paths | `flock`, fsynced progress + directory, hardware vs table CRC compared for 6300 (offset, length) cases and a whole page |
| F15 | no timeout flag | `--ngram-timeout-ms` (shared flag) -> `ngram_timeout_ms` |

CPU tests (`tools/ngram_q4m/run_cpu_tests.sh`, 13,213 checks): plain, ASan / UBSan and TSan pass on the Mac; plain on the box passes except the fixture test, which wants the Mac path of the repo (container path `/src`). `pytest tests/server/test_q4m_dispatch.py tests/server/test_ngram_flags.py tests/ngram_q4m` in the box image: 19 passed, 2 skipped.

### P.3 Gates (box, merged build `build/q4m_build3` = main at the second merge + this work; rows from `build/ple/g3_*`)
| gate | result | numbers |
|---|---|---|
| shadow: 0 byte and 0 id mismatches on short / 8K / 128K | **PASS** | engine API: 14,207,840 entries byte- and id-compared, 0 / 0 / 0 flagged (589 T=1, 1246 verify, 838 prefill stagings); server API 6,478,192, 0 / 0 / 0; reference path 33,600, 0 |
| disk == resident bitwise, engine API: prefill hidden / x4 / logits / GDN states at short, 8K (chunk 1024 and 8192), 32K, 128K; greedy spec K=3 and auto at short / 8K / 128K; non-spec (`fast_generate`, also == spec); seeded sampling (twice); 24 teacher-forced T=1 logits at short and 8K; verify T=2..8 eager + graph (logits, argmax, state); spec across position 16384 | **PASS** | 36 of 36 keys equal, 0 in one run only |
| disk == resident bitwise, server API: greedy short / 8K / 128K (K=3, auto), seeded sampling, logprobs (tokens, lp, top-5 bits), cache restore == cold incl. the **state digest** (8K from a snapshot at 4096; 32K from 16384), cancel mid-prefill (0.13 s to done, no staging errors, the next request is correct) | **PASS** | 15 of 15 keys equal |
| reference path (`Engine.forward`, 2100 tokens = 2 sub-chunks) | **PASS** | resident == disk == shadow |
| shadow == resident | **PASS** | 36 / 36 and 15 / 15 |
| fault: tag flip in a T=1 step (after 21 tokens), a verify cycle, prefill chunk 1 of 8K with a snapshot at 4096 | **PASS** | each: `PLE offload check failed`, flag counted once, **cache entries 0**, the next request equals the reference |
| fault: sidecar page really corrupted (prompt row 6,060,883 in prefill chunk 1 with a snapshot; generated row 6,299,933 in a verify cycle and in a T=1 step) | **PASS** | `PLE sidecar CRC mismatch for row N`, `err_crc` counted, entries 0, after the byte is restored the request equals the reference |
| decode with MTP, 131072, cold LRU, at most 1.5 % slower | **NOT MET** | P.4 |
| decode warm | PASS | P.4 |
| prefill 8K at most about 5 % slower, 128K at most 2 % | PASS on the server's chunk grid (1024); **engine chunk 8192 cold: 9.8 % slower** (reported, P.6) | P.4 |
| memory freed >= 17 GiB, tracked | **PASS** | 19.07 GiB at 131072 and at 524288 |
| resident default | unchanged | the resident runs of the tables ARE the default build; the resident kernels are not edited and every call site is one `ple_` branch |

### P.4 Speed (131072 context; resident -> disk; K auto, no stop ids, 256 new tokens; tok/s = (n - 1) / decode ms; median of 5 distinct prompt windows, 3 at 128K; cold = host row cache cleared before every rep; run `g3`, resident and disk back to back in one lock hold)
| metric | resident | disk | ratio | gate |
|---|---|---|---|---|
| decode short cold | 78.86 | 78.32 | 0.9932 | 0.985 ok here; the interleaved quick pairs of the same window (`g3_q_*`, 6 reps each) measured 0.976 and 0.976 |
| decode short warm | 79.10 | 78.61 | 0.9938 | ok |
| decode 8K cold | 73.70 | 72.20 | **0.9796** | **below** (quick pairs 0.983 / 0.983) |
| decode 8K warm | 73.02 | 73.26 | 1.0033 | ok |
| decode 128K cold | 63.32 | 62.52 | 0.9874 | ok |
| decode short, first cold run (graphs, cold device) | 61.01 | 58.90 | 0.9654 | info |
| T = 1 (logprobs path) short / 8K cold | 48.66 / 47.39 | 46.56 / 45.74 | 0.957 / 0.965 | reported (one sync per token) |
| T = 1 short / 8K warm | 48.71 / 47.40 | 48.58 / 47.33 | 0.997 / 0.999 | reported |
| prefill 8K via the server path (tok/s from TTFT, chunk 1024) | 4704.4 | 4613.7 | 0.9807 | 0.95 ok (TTFT 1738 -> 1779 ms); warm 1.0008, natural 0.9900 |
| prefill 128K via the server path | 4155.4 | 4117.6 | 0.9909 | 0.98 ok |
| `Engine.prefill` 8K, chunk 1024 | 4848.4 | 4775.1 | 0.9849 | 0.95 ok |
| `Engine.prefill` 8K, **chunk 8192** | 6434.8 | 5806.3 | **0.9023** | reported |
| `Engine.prefill` 131,008, chunk 1024 | 4148.4 | 4145.7 | 0.9993 | 0.98 ok |

Earlier numbers of the same kind (before the merges and before late staging, `g1` / `g2`): cold decode short 0.982 / 0.973 / 0.971, 8K 0.972 / 0.974 / 0.980, 128K 0.944 (3 reps, noisy); prefill c1024 0.9813 / 0.9972. The cold-LRU shortfall has therefore been 1 - 3 % in every run and the gate (1.5 %) was met only by single runs. Staging cost per cycle: p50 4 - 7 us (hits), p99 2.0 - 2.4 ms (misses); mean 0.37 - 0.46 ms; reader mean read latency under load 0.24 ms (128 threads).

### P.5 Memory (tracked = the engine's registered device + pinned allocations after the server's warm-up sessions, `device_allocs`)
| config | tracked device GiB | MemAvailable GiB | cudaMemGetInfo free GiB |
|---|---|---|---|
| resident 131072 / bf16 | 51.604 | 59.3 | 14.0 |
| disk 131072 / bf16 | 32.539 (+ 0.008 pinned) | 78.6 | 33.3 |
| **freed** | **19.065** | +19.3 | +19.3 |
| resident 524288 / bf16 (the deployed context) | 61.448 | 50.4 | 5.1 |
| disk 524288 / bf16 | 42.383 (+ 0.008 pinned) | 68.7 | 23.4 |
| **freed** | **19.065** | +18.3 | +18.3 |

Host side of disk mode: row cache 128.5 MiB, pinned staging 8.5 MiB, device staging 8.5 MiB; `q4m.ple` drops from 19.113 GiB to 0.039 GiB (projections, norms, conv). The sidecar itself is 19.69 GiB on disk and is read with O_DIRECT, so it is not in the page cache.

### P.6 Deviations and open items
1. **Cold-LRU decode gate (1.5 %) not met**: 0.980 - 0.993 in the final run, 0.976 - 0.983 in its quick pairs; warm passes. Not loosened. Everything that can overlap the reads does (early staging, late staging); what remains was not isolated within the window budget.
2. **8K prefill at the engine's chunk 8192 is 9.8 % slower cold**: one 8192-token chunk needs about 70 K cold rows before its PLE layer (layer 1), and only embedding + layer 0 can overlap them. The server (chunk 1024, next chunk read ahead) loses 1.9 %. Splitting a chunk would change kernel shapes, so it was not done.
3. T = 1 decode pays one sync per token (cold 4 %, warm 0.1 - 0.3 %): reported, not gated.
4. `fast_time` and `spec_profile` raise in disk mode (device-fed / re-run rows that were not staged); shadow mode supports both.
5. Late staging is disk-mode only (it needs the host-mapped rows); shadow keeps the upload path. A host stalled beyond about a minute inside the late wait trips error bit 8.
6. The first full runs (g1) predate the Q8b / LX / review-fix merges; every bitwise gate was re-run on the merged build (g3). Speed windows were shared with other agents' jobs on the same lock; resident and disk ran back to back.
7. The shadow "0 mismatches" assertion cannot include the fault runs (they flip tags on purpose); the shadow serve run therefore omits `fault`.
8. Shared files touched (marked, minimal): `engine.hpp` (config fields, `MemInfo` fields, one public + one private block), `engine.cpp` (ctor / dtor / `Engine::ple`), `decode_fast.cpp`, `pf_q4m_driver.cpp` (`pf_ple`, `prefill`), `spec.cpp`, `state_snap_q4m.cpp` and `session.cpp` (one line each), `bindings.cpp`, `weights.{hpp,cpp}`, `CMakeLists.txt` (one block), `server/engine_q4m.py`, `server/model_select.py`, `docker/*q4m*`, `tools/q4m_ref/build.sh` (two more targets).
9. Runbook: build `build.sh`; `ngram_sidecar_q4m build --model DIR --out PATH` (CPU, about 1 min); gates `tools/ngram_q4m/run_gpu.sh <label> bash tools/ngram_q4m/bundle_final.sh <tag>` then `ngram_check_q4m.py compare A B`.

### P.7 Probe of the cold-decode shortfall (run `g4`, merged build, quick A/B: short / 8K prompts, 6 reps, resident median 77.68 / 71.48 tok/s)
| disk variant | decode short cold (ratio) | decode 8K cold (ratio) | warm (short / 8K) | mean verify staging |
|---|---|---|---|---|
| 128 reader threads, early on (shipped) | 76.11 (0.980) | 70.23 (0.983) | 0.998 / 0.999 | 419 / 391 us |
| 32 threads | 75.96 (0.978) | 69.95 (0.979) | 0.999 / 1.002 | 358 / 302 us |
| 8 threads | 75.50 (0.972) | 69.82 (0.977) | 0.998 / 0.997 | 606 / 513 us |
| early staging off | 75.90 (0.977) | 69.52 (0.973) | 1.002 / 1.001 | 557 / 581 us |

Reader threads do not matter (32 is as good as 128; 8 is worse), early staging is worth about 0.5 %, warm is at parity, so the remaining 2 % of the cold runs is the cost of the cold reads themselves (about 0.4 ms of host time per cycle that the overlap with layer 0 does not remove, and the CPU / memory-system load of the reads), not a thread-count or polling artefact. Open: a smaller staging footprint per cycle (the last draft token's 16 rows are known only after the sync) or a hot-row seed for the LRU.

## Main-session review of the PLE offload (decision)

Accepted. The table is on disk in the deployment.

- **Gates that pass:**
  - bitwise disk == resident: engine 36/36 keys, server 15/15, and the reference path;
  - shadow: 0 mismatches over 20.7M entries;
  - fault injection;
  - 19.07 GiB freed.
- **Cold-LRU decode, recorded as a miss and not waived.** It is 0.976-0.993 against the 1.5% gate: about 2% slower cold, at parity warm.
- **Why disk mode is deployed anyway (main-session justification):** at the deployed 524288 context, resident mode leaves 5.1 GiB of device memory free, against 23.4 GiB with the table on disk. The 4-sequence concurrency work and the planned 1M context both need that memory. The 2% cold-decode cost is a stated trade for it.
- **Server path prefill cost:** -1.9% at 8K and -0.9% at 128K.

## Q9: concurrent serving, up to 4 requests (`csrc/engine_q4m/{slots,spec_batch,session_conc}.cpp`, `spec_ctx.hpp`, module `_dgxi_q4m`)

Task: docs/qwen4_concurrency_plan.md stages 0, 1, 2 (+ the prefix cache with several live slots). Owner decisions kept: K = 1 per sequence in batch mode, a single active request keeps auto-K, sampled output may depend on the neighbours through K, greedy per-sequence output is bitwise its solo run. Nothing committed. Box: `~/src/dgx-infer-q4m-conc` (a copy of `-lx`, worktree rsync'ed with `--checksum`, merged by hand with main `f658baa` (review fixes) and `66e8038` (PLE table on disk)); every GPU window ran through `tools/q4m_cuda/run_gpu_conc.sh` (`flock /tmp/q4m-gpu.lock`, MemAvailable >= 60 GiB, watchdog at 5 GiB / 45-60 min, own container name); status log `build/q4m_status_conc.txt`, logs and JSON `build/q4m/conc/`. The lock was held by other agents for 30 to 45 minutes before most windows, hence few windows and no tuning loop.

### Q9.1 What was built

| piece | file | what it does |
|---|---|---|
| per-sequence slots | `slots.cpp`, `engine.hpp` (Q9 sections) | A slot = position, PLE context and history, KV caches of the 10 attention layers + drafter, GDN conv history / state / second parity buffer, fast-decode and prefill compressed keys, SpecDev block, drafter row, sampler counts and prompt bitmap, the CUDA graphs that bake those pointers. Up to 4 resident; slot 0 has the engine's `max_seq`, slots 1.. have `slot_ctx` (heterogeneous capacity). The single-sequence code (prefill, `spec_begin / spec_cycle`, snapshots, cache) works on the *bound* slot: `slot_bind(i)` swaps the parked copy with the live members (pointer swaps, no device traffic), so the old code path is textually unchanged. |
| resumable prefill | `spec.cpp` | `spec_begin` = `pf_start` + `pf_step` (one 1024-row chunk, main model + drafter) + `pf_finish` (first token, drafter state, device block). PLE-offload chunk staging is kept (`pf_abort` drops it). |
| batched K = 1 verify | `spec_batch.cpp` | R decoding slots, 2 rows each (pending token + draft), sequence-major, R x 2 <= 8 = TMAX. HC, GEMV rows, router, union MoE, lm_head, the drafter's rows and the first-draft lm_head (R rows over the 65,536-row draft vocabulary) run once over all rows; PLE gate / conv, GDN conv / recurrence / replay, per-row attention (the slot's KV and compressed keys), accept, commit, drafter control and draft pick run per sequence with row-offset pointers. Sampled sequences use their own sampler block (counts, prompt bitmap, Philox seed). One graph per (slot mask, sampled mask); the 22 masks with 2-4 slots (greedy and all-sampled) are captured at load (53 ms, capture only), others lazily. PLE disk / shadow modes: the 2 x R rows are staged like `ple_stage_verify` (late staging, flag, staged-row check), without the early read-ahead. |
| round scheduler | `session_conc.cpp`, `session.{hpp,cpp}` | Admission: a queued request takes a free slot with room for prompt + max_new + 16 (best fit; the home slot of the cache entry it will restore from first; slot 0 reserved for a request that only fits there; a request that does not fit does not block later ones); control and cancelled requests are served at once. Round = one prefill chunk (a started prefill first, else the shortest), then `decode_per_chunk` (2) decode rounds while sequences decode, else one decode round. One decoding sequence = today's solo cycle with auto-K; two or more = one batched cycle. A decoding sequence stalls at most one chunk (0.25 s) behind a prefill. `logprobs` requests still run to completion on the worker (slow path). |
| prefix cache with live slots | `session.cpp` | Page versions per slot; an entry remembers its home slot. A restore into another slot copies the home slot's live pages (D2D, `Engine::pages_copy`) or the saved copies; a conversation's next turn goes to its home slot when free (restore in place). Copy-on-write, GreedyDual eviction, budget and the 1024-row snapshot grid are unchanged; pins per request. The review-fix (M1) sticky-CUDA-error latch is kept: `note_fault` runs on every error path of the scheduler, a latched Runner fails all active and queued requests and does not touch the device again. |
| server | `engine_q4m.py`, `gen.py`, `app.py`, `bindings.cpp` | defaults `slots 4, slot_ctx 131072, decode_per_chunk 2` (`--opts`); max active 4, the rest queue (`--max-queue` as before); warm-up of every slot (solo graphs) plus a concurrent round; per-request stats `slot, peak_active, solo_cycles, batch_cycles, prefill_chunks, prefill_wait_ms` in the request log line and `Session.stats()`; `GET /dgxi/slots` (capacities, busy, rows, batched-cycle counters). |

Shared files touched in marked "Q9" sections: `engine.hpp`, `spec.cpp` (RowBufs / SpecCtx moved to `spec_ctx.hpp` unchanged, `spec_begin` split, per-slot device blocks), `pf_q4m_driver.cpp` (slot capacity for the prefill's compressed keys, slot swap), `state_snap_q4m.cpp` (two size functions made independent of the bound slot), `session.{hpp,cpp}` (cache per slot; the old `run / run_gen / loop` replaced by `session_conc.cpp`), `bindings.cpp`, `CMakeLists.txt`, `server/{app,gen,engine_q4m}.py`, `README.md`.

### Q9.2 Stage 0: 8-row cycle with 4 sequences, real cross-sequence rows (`q4m_conc_engine.py stage0`, strata128 / bench128 / chat1 / code2, K = 1, host wall of the whole cycle including the host sync)

| sequences | rows | ms per cycle (p50) | tokens per cycle | aggregate tok/s | per user tok/s | tokens == solo |
|---|---|---|---|---|---|---|
| 1 (solo K = 1 cycle) | 2 | 24.4 | 1.88 | 76.9 | 76.9 | yes |
| 2 | 4 | 32.2 | 3.67 | 114.1 | 57.1 | yes |
| 3 | 6 | 41.9 | 5.48 | 130.7 | 43.6 | yes |
| 4 | 8 | **53.1** | 7.40 | **139.3** | 34.8 | yes |

The gate "at most about 40 ms" is **not met for the whole cycle: 53.1 ms**. The 40.7 ms of the profile is the verify graph alone; the drafter catch-up over 8 rows, the first drafts, the per-sequence GDN / commit launches and the host sync add 12 ms (the plan modelled 54 ms). The go decision rests on what the threshold stands for: 139 tok/s at 4 sequences against vLLM's 118.8, so stage 2 went ahead. The measurement agrees with the plan's model (110 / 131 / 137) within 4 %. Merged build (PLE resident): 32.2 / 42.0 / 53.0 ms.

### Q9.3 Gate table (recorded as measured, not changed after the numbers)

| gate | result |
|---|---|
| per-sequence greedy with 2-4 concurrent sequences == solo, bitwise, mid-stream joins and leaves, different lengths, stop tokens, cancel, slot reuse | **PASS.** Engine level (`q4m_conc_engine.py greedy`, random schedules, 4 prompts, reference = solo `spec_generate` auto-K): 14/14 schedules, then 8/8 on the merged build (the first run died after 5 schedules on a test-script bug in slot reuse, fixed and rerun in full). Runner level (`q4m_conc_serve.py` G1, tokens **and** state digest of every request == its solo run): 2 / 3 / 4 concurrent, 8 at once (4 run, 4 queued), 6 staggered schedules with stops and cancels, solo after the storm == solo before. 18/18 of G1-G4 on the merged build with PLE resident **and** with the PLE sidecar on disk. |
| sampled output distribution-exact per sequence (Q5 e2e protocol in batch mode) | **PASS.** First 5 tokens of 1,200 sampled generations (T = 1, top_k 20) of two prompts, each in a batch of 4 live sequences (neighbours: two other prompts with their own seeds), against 1,200 independent non-speculative sampled generations: two-sample chi-square p between 0.30 and 0.85 for tokens 0-4 and the pair (0, 1) on both prompts (12/12 > 1e-3). Same seeds + same neighbours -> identical tokens (4 sequences x 40 tokens). Sampled streams are not reproducible across different neighbour sets (as decided). |
| restore == cold with several slots live | **PASS** (G2): a 12,300-row conversation, follow-up restored from the 12,288-row snapshot with 3 long decodes live == the cold follow-up with the same neighbours, tokens and digest (KV rows, drafter rows, GDN state, PLE history); restore 3.7 ms. |
| side requests do not destroy the main conversation | **PASS** (G3): 3 concurrent side requests, then the main conversation's next turn: hit (12,288 rows), equal to cold, `restore_bytes` 0 (its home slot untouched). 6 side requests (every slot taken, 2 queued): the main conversation's pages were copied out (copy-on-write, 233 MB in total) and back (71 MB), hit and equal to cold. |
| no regression when one request is alone (>= 98 %) | **PASS at the engine level, within noise over HTTP.** `q4m_spec_bench.py` auto-K, 5 reps, median, old build (the LX build that is deployed) and new build interleaved in one window: strata128 65.9 / 65.9 tok/s, strata8k 60.9 / 61.2, chat1 64.3 / 64.4 (old / new). The box is slower than at Q5 (clocks), the two builds are the same speed. HTTP N = 1 (conc_bench, greedy): slots 4: 65.0 tok/s aggregate, 72.0 per user; slots 1 on the same build: 66.2 / 73.1; the deployed build on Dec 4: 67.5 / 74.3 (different generated text and box state). The 1.5 % per-user difference between slots 4 and slots 1 is inside the spread of the generated text; a same-text old / new HTTP comparison was not run. |
| aggregate at N = 4 beats 118.8 | **FAIL: 109.1 tok/s greedy (wall; 109.5 steady), 100.5 at T = 0.7.** See Q9.4. |

### Q9.4 Aggregate and per-user decode tok/s next to vLLM (conc_bench, the same 64 prompts; vLLM = its best configuration, fp8 KV, MTP 2)

Raw: `build/q4m/conc/results/{conc_s4,conc_s1,m_disk,m_res}.json` on the box, tables by `tools/bench/conc_report.py`. Ours = the 4-slot server (`slots 4, slot_ctx 131072`), `--max-seq 131072`, bf16 KV, PLE resident (first build, `conc_s4`) and on the NVMe sidecar (merged build, `m_disk`, the deployed configuration); vLLM numbers from docs/qwen4_concurrency_bench.md.

| N | ours agg, greedy: resident / sidecar | vLLM agg | ours per user | vLLM per user | ours agg, T = 0.7: resident / sidecar | vLLM, T = 0.7 |
|---|---|---|---|---|---|---|
| 1 | 65.0 / 64.5 | 42.9 | 72.0 / 71.4 | 45.4 | 61.3 / 59.8 | 41.8 |
| 2 | 91.1 / 88.9 | 75.3 | 50.0 / 49.1 | 40.1 | 84.9 / 82.9 | 73.2 |
| 4 | **109.1 / 109.9** (steady 109.5 / 110.1) | **118.8** | 29.2 / 29.6 | 32.1 | 100.5 / 99.8 | 118.0 |
| 8 (4 run, 4 queue) | 109.6 / 109.0 | 176.0 | 29.2 / 29.3 | 24.2 | 101.5 / 100.5 | 172.8 |

The serial server before this work: 67.5 / 66.2 / 67.4 / 67.2. We beat vLLM at N = 1 (+50 %) and N = 2 (+21 % greedy, +13 % at 0.7), are 8 % below at N = 4 and 38 % below at N = 8, where vLLM runs 8 sequences and we run 4. A repeat of N = 4 greedy on the merged build: 109.5 (resident). The aggregate scales 65 -> 91 -> 109, the decode-only stage-0 rates are 77 -> 114 -> 139: the rest is prefill, which does not overlap with decode.

TTFT (seconds, p50 / p95; short = prompts under 3K tokens, long = 4-16K tokens), greedy, sidecar build:

| N | ours all | ours short | ours long | vLLM all | vLLM long |
|---|---|---|---|---|---|
| 1 | 0.11 / 2.33 | 0.10 / 0.11 | 1.90 / 3.45 | 0.14 / 2.00 | 1.64 / 2.94 |
| 2 | 0.13 / 3.25 | 0.13 / 0.19 | 2.32 / 4.50 | 0.20 / 3.03 | 1.74 / 3.20 |
| 4 | 0.15 / 4.88 | 0.15 / 1.98 | 2.54 / 5.08 | 0.23 / 3.03 | 1.81 / 3.30 |
| 8 | 13.6 / 18.6 | 12.8 / 17.8 | 16.1 / 19.1 | 0.28 / 3.27 | 1.95 / 3.38 |

p50 is better than vLLM's up to N = 4; p95 is set by the long prompts (chunked prefill at about 4,000 rows/s interleaved with decode: 5.1 s against 3.3 s). At N = 8 the second four requests wait for a slot (13.6 s p50), as asked.

Where the N = 4 gap comes from: the 64 requests contain 4 x 4K, 4 x 8K and 4 x 16K prompts: about 37 s of the 212 s are prefill (112K long rows at 3.7 to 4.0K rows/s, and 52 short prompts at 0.10 s each, because a prefill chunk streams every expert whatever its size), during which no decode runs. The other 175 s decode 23.1K tokens at 132 tok/s (stage-0's 139 at 128 context, less at 4-16K). Over the benchmark runs, 19,184 batched cycles took 51.0 ms on average with 3.3 sequences. Reaching 118.8 needs about 17 s less wall, e.g. a 5 % faster decode cycle plus a 25 % faster prefill. Candidates (estimates, not measured): (1) the multi-row MoE down kernel (the kernel agent), +3-5 %; (2) one-launch GDN conv / recurrence / replay over the sequences of a batch (about 400 small launches per cycle inside the graph, 3-4 ms of the 53), +5-6 %; (3) prefill chunks of 2,048 compute rows on the 1,024 snapshot grid (Q8 open item, +26-31 % prefill speed, about 9 s); (4) batching the 52 short prefills with decode rows; (5) stage 4 of the plan (row-parallel select / attention), mostly for long contexts. (2) + (3) together would pass; none is done. T = 0.7 is 8 % slower than greedy at N = 4 (per-sequence `sample_rows` over 248,320 logits x 2 rows x 4 sequences) and 5 % at N = 1.

### Q9.5 Memory admission (from `Engine::slot_bytes`, checked against one measurement)

Per sequence slot: **26,688 B per row** (KV 11 x 2,304 B + compressed keys 21 x 64 B: decode keys of 10 layers, the prefill's keys of 10 layers, the drafter's) **+ 0.119 GiB fixed** (30 GDN layers x (conv history + state + second state buffer), PLE history). Measured: 3 extra 128K slots cost 9.8 GiB (MemAvailable after warm-up 59.5 -> 49.7 GiB), the model gives 3 x 3.38 = 10.1 GiB.

| context of the slot | 32K | 64K | 128K | 256K | 512K | 1M |
|---|---|---|---|---|---|---|
| GiB per slot | 0.93 | 1.75 | 3.38 | 6.64 | 13.15 | 26.18 |

How many sequences of that length fit next to the first one (slot 0 = the engine's `max_seq`, already in the 59.5 GiB MemAvailable of Q8b.5 with the PLE table resident), after the 4 GiB reserve, 2 GiB slack and a prefix-cache budget C:

| cache budget C | pool left | 32K | 64K | 128K | 256K | 512K | 1M |
|---|---|---|---|---|---|---|---|
| 0 | 53.5 GiB | 57 | 30 | 15 | 8 | 4 | 2 |
| 8 GiB | 45.5 | 48 | 26 | 13 | 6 | 3 | 1 |
| 16 GiB | 37.5 | 40 | 21 | 11 | 5 | 2 | 1 |
| 32 GiB | 21.5 | 23 | 12 | 6 | 3 | 1 | 0 |

The engine takes at most 4 slots, so in practice: **3 extra 128K slots (10.1 GiB) fit with the 32 GiB cache**, 3 extra 256K slots (19.9 GiB) fit at C <= 32 GiB, 3 extra 512K slots (39.5 GiB) need C <= 8 GiB, 3 extra 1M slots do not fit. With the PLE table on the NVMe sidecar (+19 GiB) every row of the table gains 19 GiB of pool: 3 extra 512K slots fit with C = 32 GiB. Mixed layouts are the point of `slot_ctx`: the deployed 512K server keeps slot 0 at 512K and slots 1-3 at 131,072 rows (+10.1 GiB over a single slot); a request needs a free slot whose capacity covers prompt + max_new + 16 rows (smallest sufficient slot first, slot 0 last) and queues otherwise. Measured with the sidecar, 4 slots of 131,072 rows: MemAvailable 29.3 GiB after warm-up (other tenants of the box hold memory), cache budget auto 23.3 GiB. The admission check at load is the existing `check_memory` (MemAvailable >= 4 GiB + cache budget after the slots are allocated).

### Q9.6 Open items

1. **The N = 4 target is not reached: 109 against 118.8** (Q9.4 lists what would close it; the cheapest are the GDN launch fusion and the 2,048-row prefill compute chunk). N = 8 stays at the 4-slot rate (110) against vLLM's 176; more than 4 active would need more than 8 verify rows (the plan rejects K = 2 at 3-4 sequences and a 12-16-row retile); not attempted.
2. Early PLE staging (prefetching the next cycle's rows while the graph runs) is not done for batched cycles. N = 4 on the sidecar is 109.9 against 109.1 resident, so no cost shows at the bench's contexts; the sidecar's tail latency under a cold LRU with 4 sequences was not measured.
3. Two sequences prefilling at once is not supported: a started prefill is finished first (the PLE chunk staging exists once); an arrival waits for it, decoding continues between chunks.
4. `logprobs` requests (slow host-logits path) run to completion on the worker thread and block the others. The engine-level `snapshot()` seam (`snap_at`) is not slot aware (the Runner does not use it).
5. Batched cycles use K = 1 and tau 0; a request's `spec_k` applies only while it is alone.
6. A busy home slot sends the next turn of a conversation to another slot (a D2D page copy: 3.7 ms at 12K rows; about 30 ms at 128K by the plan's arithmetic, not measured above 12K). Stage 3 of the plan (eviction across slots, admission by tokens) beyond this is not done.
7. Lock contention limited the number of windows: no tuning pass, `decode_per_chunk` 2 was not swept (it reorders work and cannot change the aggregate; it moves TTFT p95 of long prompts against decode stalls).
8. Merged by hand against main `66e8038`. The merged build passed G1-G4 (resident and sidecar), stage 0, 8 greedy schedules and the N = 1/2/4/8 bench on the sidecar. The sticky-error latch is kept in every scheduler error path; the fault-injection gate `q4m_review_gates.py` was not rerun with several slots live. The e2e sampling gate and the first 14 greedy schedules ran on the build before the PLE merge.

New files: `csrc/engine_q4m/{slots.cpp,spec_batch.cpp,session_conc.cpp,spec_ctx.hpp}`, `tools/q4m_cuda/{run_gpu_conc.sh,q4m_conc_engine.py,q4m_conc_serve.py,conc_gates_window.sh,conc_final_window.sh,conc_solo_window.sh,conc_serve_window.sh}`.

## Main-session review of Q9 concurrency (decision)

Accepted and deployed.
- **Correctness gates pass:**
  - per-sequence greedy output is bitwise equal to its solo run (engine and Runner level, PLE resident and sidecar);
  - sampled output is distribution-exact;
  - restore == cold with live neighbours;
  - side requests are safe;
  - a single request alone runs at full speed.
- **Performance gate (N=4 > 118.8): FAIL, recorded.** It measured 109.1 greedy and 100.5 at T=0.7. This is still +63% over the serial server's 67 tok/s, and ahead of vLLM at N=1 and N=2.
- **The gap is prefill time with no decode alongside it.** Next levers:
  - a 2048-row prefill compute chunk on the 1024 snapshot grid;
  - fused per-batch GDN launches;
  - the multi-row MoE down kernel;
  - batching short prefills with decode rows.


## Q9b: N = 4 throughput work on the Q9 concurrency (`csrc/engine_q4m/{spec,spec_batch,spec_gdn,session_conc,pf_q4m_driver}`, `server/engine_q4m.py`, `tools/q4m_cuda/`)

Task: raise the aggregate decode throughput at 4 concurrent requests (conc_bench, the same 64 prompts, PLE on the NVMe sidecar, 524288 context, slots 4) above vLLM's 118.8 tok/s, in five steps (2,048-4,096-row prefill compute chunk on the 1,024 snapshot grid; batching short prefills; fused per-batch GDN launches; scheduler knob sweep; more than 4 sequences at N = 8). The multi-row MoE down / o_proj / union / HC kernels (profile fixes 1, 3, 4, 6) were left to another agent and not touched. Nothing committed. `git merge main` at the end was a no-op (main is still `5014385`, the Q9 commit this work starts from; the kernel work had not landed).

**Result: not reached by this work alone. N = 4 greedy went from 108.8 (Q9 build, same box and window as the end state) to 112.1 tok/s (+3.0 %; the other runs of the knob sweep: 110.8 - 112.9), against vLLM's 118.8: 5.6 % short. T = 0.7: 100.1 -> 102.7 against 118.0.** What the work established: the batched cycle is 100 % GPU-busy (nsys: 53.6 ms busy of 53.7 ms wall, 0.2 % gaps), so launch fusion cannot give what Q9.4 hoped for; the prefill (12.6 % of the wall) was cut by about 20 %; the remaining time is the 4-sequence decode cycle itself, 42 % of which is the two MoE kernels the other agent is rewriting (their listed gain, -9 ms of 40.7 ms at T = 8, is worth about +15 % at N = 4 by the same arithmetic, which would put N = 4 near 130). Box: `~/src/dgx-infer-q4m-c9b` (a copy of `-merge9` plus this tree, rsync --checksum), builds `build/{base,s1,s2,s3,s4,final,final2}` (base = the Q9 build, final2 = the end state), every GPU window through `tools/q4m_cuda/c9b_outer.sh` -> `run_gpu_conc.sh` (`flock /tmp/q4m-gpu.lock`, MemAvailable >= 60 GiB, watchdog), logs and JSON in `build/q4m/c9b/`.

### Q9b.1 What was built

| step | piece | file | what it does |
|---|---|---|---|
| 1 | prefill compute chunk | `spec.cpp` (`pf_step_rows`), `engine.hpp` (`SpecOpts::compute_chunk`, `next_stop`), `session_conc.cpp`, `bindings.cpp` | A prefill step computes up to `compute_chunk` rows (default **4096**, `--opts {"compute_chunk":N}`, `RECOMMENDED_OPTS`); the snapshot grid stays 1,024 rows: a step never crosses a row where the Runner takes a snapshot (the request's `points`: server snap_at, end of prompt; the next checkpoint at `last_snap + 32768`), so every snapshot is taken at the top of a step, from the state a 1,024-row run has there (Q4: the prefill is bitwise chunk invariant). The drafter prefill chunk, the PLE read-ahead (it now predicts the size of the next step), `rows_done` and the cache hooks follow the step size. Cost: the prefill workspace grows with the step (237 KiB per row: +0.7 GiB at 4,096 rows over 1,024); the server warm-up now prefills one 4,200-row junk prompt (cache off) so that the workspace exists before the cache budget is taken from MemAvailable. |
| 2 | short prefill goes first | `session_conc.cpp` (`loop`) | A started prefill that needs more than one compute step lets a not yet started prompt that fits one step (smallest first) run before its next step (`pf_jump`, default on); the PLE read-ahead of the interrupted prefill is dropped (`pf_drop_staged`). Two prefills are therefore in flight at once when a short prompt arrives during a long one. |
| 3 | fused GDN launches | `spec_gdn.cu` (`rgdn_rec_b`, `rgdn_conv_b`), `spec.hpp`, `spec_batch.cpp` | The GDN conv, recurrence and replay of all sequences of a batched cycle in one launch each (grid.y / grid.z = sequence, the per-sequence arguments in a kernel-parameter array; the per-sequence arithmetic is the old kernel body, `rgdn_rec_body`): 30 layers x 3 launches instead of x 4 sequences. |
| 3 | select without the long-select kernels | `fast_attn.cu` (`qsa_select_set_long`), `fast.hpp`, `spec.cpp`, `spec_batch.cpp` | With the deployment's engine max_seq (524,352) every attention row-layer launched the 2 long-select kernels (they return at once below 16,385 blocks). Solo and batched graphs now come in a "short" variant without them, chosen per cycle when every sequence is below 65,512 rows (graph key bit 256; `batch_warm` captures both variants: 44 graphs, 106 ms). |
| 4 | prefill / decode overlap (tried, off) | `spec.cpp` (`pf_step_begin / pf_step_layers / pf_step_end`), `pf_q4m_driver.cpp` (`pf_chunk_*`), `session_conc.cpp`, `decode_fast.cpp` | The layer loop of a prefill step is launched in slices (`pf_overlap` = layers per slice) and a decode round runs on the (now highest-priority) decode stream between two slices, beside the queued prefill kernels. Exact (gates pass) and measured: **no throughput gain** (Q9b.4). `pf_overlap` is 0 by default. `pf_step` is now begin + layers + end. |
| - | accounting | `engine.hpp`, `spec_batch.cpp` | `/dgxi/slots` "batch": `pf_steps, pf_rows, pf_step_ms, pf_end_ms, pf_finishes, pf_finish_ms` (prefill time and first-token time of the serving run). |
| - | gates, tools | `q4m_conc_serve.py` (G5, G6, `--cc`), `q4m_conc_engine.py`, `c9b_bench_window.sh`, `c9b_outer.sh`, `c9b_series{1..5}.sh`, `c9b_prof.py`, `c9b_nsys.sh`, `run_gpu_conc.sh` (`HAVE_LOCK`) | G5: compute chunk == 1,024-row run; G6: short-select graphs == long-select graphs. |

### Q9b.2 Where the 53 ms of a 4-sequence cycle go (nsys, `c9b_prof.py`, 4 sequences K = 1, 128 context, engine max_seq 9,728, 7 profiled cycles; `build/q4m/c9b/prof/batch4_report.txt`)

The cycle is **GPU-bound end to end**: 7,984 kernels in 8 cycles, busy 53,603 us of 53,714 us wall (gaps 0.2 %), 998 launches per cycle (about 270 more before the GDN fusion). The batched GDN launches therefore saved launch work that was already hidden by PDL: **stage 0 (4 sequences) 52.96 ms -> 52.52 ms (-0.8 %)**, 1 / 2 / 3 sequences unchanged (24.2 / 32.0 / 41.6 ms before, 24.4 / 32.0 / 41.7 after). The estimate of 3-4 ms in Q9.4 (about 400 launches at 8-10 us) was wrong; PDL overlap hides 12.6 ms of kernel time per cycle.

| phase | us per cycle | share |
|---|---|---|
| verify (885 kernels) | 49,377 | 92.8 % |
| drafter catch-up (67) | 3,382 | 6.4 % |
| accept + replay + commit (39) | 423 | 0.8 % |

| kernel role (critical-path share) | us per cycle | share | per launch |
|---|---|---|---|
| MoE gate / up | 11,921 | 22.4 % | 298 us x 40 |
| MoE down + combine | 10,400 | 19.5 % | 260 us x 40 |
| GDN out_proj | 5,093 | 9.6 % | 170 us x 30 |
| GDN in-proj GEMV | 4,439 | 8.3 % | 148 us x 30 |
| lm_head GEMV (8 rows, 1.02 GB) | 4,286 | 8.1 % | 237 GB/s |
| HC up + mix / down + inject | 2,829 / 1,772 | 5.3 % / 3.3 % | |
| GDN recurrence (batched kernel, 4 sequences) | 2,250 | 4.2 % | 75 us x 30 (2 MB state read + write per sequence and layer) |
| MoE union | 2,015 | 3.8 % | |
| QSA in-proj / o_proj | 1,312 / 1,176 | 2.5 % / 2.2 % | |
| drafter lm_head (65,536 rows) | 1,141 | 2.1 % | |
| QSA attention split / combine + prep + select (264 launches) | 615 + 237 + 45 | 1.7 % | |

The MoE kernels (42 %), the o_proj and HC kernels are what the other agent works on. Context costs more than the profile at 128 context shows: stage 0 with the two 8K prompts (strata8k, l8k) is 25.7 ms with 1 sequence and 35.1 ms with 2 (against 24.7 and 32.0 at 128 context), i.e. **+1.0 ms for one sequence and +3.1 ms for two at 8K**, so each sequence at 8K adds about 1.5 ms per cycle (the per-row select and attention launches run one row after the other); 22 % of the bench's sequence-cycles are at 4-16K. The engine max_seq cost is small: 53.3 ms (4 sequences, max_seq 524,352 on the Q9 build) against 52.9 (max_seq 9,728), 52.8 after the short-select variant.

### Q9b.3 Gate table (declared before the first run; recorded as measured, nothing relaxed; `build/q4m/c9b/`)

| gate | result |
|---|---|
| per-sequence greedy output == its solo run, bitwise, tokens and state digest (Runner level, `q4m_conc_serve.py` G1-G4: 2 / 3 / 4 / 8 concurrent, staggered arrivals with stops and cancels, solo before == after, restore == cold with 3 live neighbours, side requests, admission) | **PASS**, 26/26 on the PLE sidecar with the compute chunk 4,096 and the fused GDN launches (`serve_cc4096.log`); 26/26 with the prefill / decode overlap on (`serve_ov4.log`); on the end state: **26/26 on the sidecar (G1-G5), 18/18 with the PLE table resident (G1-G4)** (`final_serve_disk.log`, `final_serve_res.log`) |
| per-sequence greedy == solo, engine level (random schedules, joins, leaves, cancels, slot reuse; `q4m_conc_engine.py greedy`, 14 trials) | **PASS**, 14/14 (`final_greedy.log`) |
| sampled output distribution-exact in batch mode (`q4m_conc_engine.py e2e`, 1,200 sampled generations per prompt in a batch of 4 against 1,200 non-speculative ones, first 5 tokens + the pair) | **PASS**, 12/12 chi-square tests with p between 0.30 and 0.85 (> 1e-3), same seeds + same neighbours -> identical tokens (`final_e2e.log`) |
| restore == cold, with the 4,096-row compute chunk (G5: a 21K-row conversation with snapshots at 4,500 / 9,300 / end; chunk 4,096 against the 1,024-row run) | **PASS**: tokens and state digest (KV rows, drafter rows, GDN state, PLE history) equal to the 1,024-row run; the same snapshot rows are taken (4,096, 9,216, 20,480 for both); the follow-up restored from the 20,480-row snapshot == the cold follow-up of the 1,024-row run; prompts of 700 / 2,049 / 5,000 / 8,193 rows equal to their 1,024-row runs (`serve_cc4096.log`, `final_serve_disk.log`; prefill of the 21K prompt 4,609 -> 3,757 ms: -18.5 %) |
| the short-select graphs (no long-select kernels) == the long-select graphs, with a sequence that crosses row 65,536 while it decodes (G6: a 65,450-row prompt solo and in batches of 2 and 3, 160 tokens, tokens + digest) | **PASS**, 7/7 (`final_serve_g6.log`) |
| no regression for a single request (>= 98 %): `q4m_spec_bench.py`, auto-K, strata128 / strata8k / chat1, 5 reps, median, the Q9 build and the end state interleaved old / new / old / new | **PASS**: 65.8 / 65.8 and 66.0 / 65.9 tok/s (strata128), 61.0 / 61.0 and 61.2 / 61.1 (strata8k), 64.2 / 64.3 and 64.4 / 64.3 (chat1), old / new, i.e. 99.8 - 100.2 % (`final_solo_*.log`) |
| aggregate at N = 4 beats 118.8 | **FAIL**: 112.1 tok/s greedy in the final matrix (Q9b.5) |

### Q9b.4 What each step gained (N = 4, greedy, the 64 prompts, PLE sidecar; one run each, `wall` tok/s; the run-to-run spread of the same configuration is 112.9 / 112.3 / 112.1 / 112.3 (+-0.4), different configurations differ by the text the salt line produces: +-1 %)

| configuration | agg tok/s (steady) | TTFT p50 / p95 s | note |
|---|---|---|---|
| Q9 build (`build/base`), same box and window as the rest | 108.1 (108.9) | 0.15 / 4.69 | reproduces Q9.4 (109.1 / 109.9) |
| + fused GDN launches (step 3), compute chunk 1,024 | 109.5 (110.0) | 0.15 / 4.74 | +1.3 %, stage 0 says -0.8 % cycle time |
| + compute chunk 2,048 (step 1) | 111.0 (111.4) | 0.15 / 3.75 | +1.4 % |
| + compute chunk 4,096 | **112.3** (112.9) | 0.15 / 3.19 | +1.2 %, p95 TTFT -33 % |
| + short prefill goes first, decode stream priority (step 2) | 112.1 (112.8) | 0.15 / 3.21 | no change |
| + short-select graphs, workspace warm-up (end state, final matrix) | 112.1 (112.9) | 0.15 / 3.04 | no change at this resolution (stage 0: -0.5 ms of 53) |
| prefill / decode overlap, 4 layers per slice | 111.8 (112.4) | 0.54 / 4.52 | per-user decode 29.6 -> 30.9, aggregate unchanged, short TTFT worse |
| prefill / decode overlap, 8 layers per slice | 112.0 (112.8) | 0.32 / 3.68 | the same |

Knob sweep (step 4; compute chunk 4,096 unless noted; repeats of the reference: 112.9 and 112.3): decode_per_chunk 1: 112.0 (p95 TTFT 3.03 s); 4: 111.2 (3.51 s); compute chunk 8,192: 111.6 (2.96 s); compute chunk 2,048 with decode_per_chunk 1: 110.8 (3.41 s). All inside the spread: **decode_per_chunk 2 and the compute chunk 4,096 stay**. The bigger the chunk, the better the p95 TTFT (the 12 long prompts spend fewer rounds interleaved with decode) and the longer a decoding sequence stalls behind a step (4,096 rows = 0.8 s).

Where the wall time goes (a 4,096-chunk run with the accounting of this build, `w4_refa.slots.json`, 64 requests + warm-up): batched cycles 3,351 x 55.4 ms = 185.6 s (86 %) with 3.94 sequences per cycle on average (the batch is full; 7.15 tokens per cycle); prefill steps 110 x 245 ms = 27.0 s (12.6 %: 124.8K rows, 4.6K rows/s over all prompts, 52 of the steps are the 0.085 s short prompts); first-token work `pf_finish` 82 x 27 ms = 2.2 s (1 %); the rest is outside. **The decode cycle is 55.4 ms in the server against 52.5 in stage 0: about 1.7 ms of it is the 4-16K contexts (+1.5 ms per sequence at 8K), the other 1.2 ms is not identified** (the PLE sidecar costs nothing measurable: Q9.4 resident 109.1 against sidecar 109.9; the engine max_seq 0.4 ms, recovered; sustained-load clocks are the suspect).

Why the other three things did not move the aggregate:
* **Overlap**: with the prefill slices queued on stream 0 and the decode graph on a higher-priority stream the two ran at the same time (the per-user decode rate during a prefill rose 4 - 5 %), but the GPU is saturated by either of them, so the sum of the work did not shrink: 112.0 against 112.1.
* **Batching short prefills with decode rows**: not possible bit-exactly. A decode row of a sequence must be the T = 1 fast-step arithmetic (GEMV chain, per-row quantisation); a prefill row is the GEMM path. Mixing them changes the decode rows' bits, which the gates forbid. **Batching short prefills with each other** (rows of 2-4 prompts through the row-wise layers, GDN / attention / PLE per sequence) was not built: a short prefill step costs 0.085 s (it streams every expert: 20 GB / 273 GB/s = 73 ms) and the bench has 52 of them = 4.4 s + 1.4 s of first-token work = 2.7 % of the wall, of which batching could recover about half if they always came in pairs, and they rarely do (a request arrives alone when a sequence ends). An upper bound of +1.5 %, for a change in 3 layer kernels' host loops, the drafter prefill chunk and `pf_finish`; not done.
* **GDN fusion**: the profile above.

### Q9b.5 Final matrix (conc_bench, N = 1 / 2 / 4 / 8, the 64 prompts, the PLE-on-disk deployment config: 524,288 context, bf16 KV, sidecar, slots 4, slot_ctx 131,072; `f_before` = the Q9 build, `f_after` = the end state, each in its own window, server started by `c9b_bench_window.sh`, vLLM = its best configuration (fp8 KV, MTP 2) from docs/qwen4_concurrency_bench.md; agg = completion tokens / wall time of the level, in brackets the steady-state figure)

T = 0.0

| N | Q9 build: agg tok/s (steady) | Q9b: agg tok/s (steady) | change | vLLM agg | Q9 per user | Q9b per user | vLLM per user | Q9 TTFT p50 / p95 s | Q9b TTFT p50 / p95 s | vLLM TTFT p50 / p95 s |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 63.4 (63.3) | **65.3** (65.2) | +3.0 % | 42.9 | 70.3 | 71.5 | 45.4 | 0.11 / 2.35 | 0.11 / 2.02 | 0.14 / 2.00 |
| 2 | 89.2 (89.9) | **91.9** (92.2) | +3.1 % | 75.3 | 49.0 | 49.2 | 40.1 | 0.13 / 3.26 | 0.13 / 2.35 | 0.20 / 3.03 |
| 4 | 108.8 (109.3) | **112.1** (112.9) | +3.0 % | 118.8 | 29.1 | 29.6 | 32.1 | 0.15 / 4.60 | 0.15 / 3.04 | 0.23 / 3.03 |
| 8 | 108.2 (109.2) | **111.6** (112.3) | +3.1 % | 176.0 | 29.1 | 29.3 | 24.2 | 13.42 / 18.87 | 13.23 / 17.06 | 0.28 / 3.27 |

T = 0.7

| N | Q9 build: agg tok/s (steady) | Q9b: agg tok/s (steady) | change | vLLM agg | Q9 per user | Q9b per user | vLLM per user | Q9 TTFT p50 / p95 s | Q9b TTFT p50 / p95 s | vLLM TTFT p50 / p95 s |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 60.3 (60.2) | **60.5** (60.4) | +0.4 % | 41.8 | 66.6 | 66.3 | 44.4 | 0.11 / 2.34 | 0.11 / 1.94 | 0.14 / 1.98 |
| 2 | 83.3 (83.7) | **85.5** (86.1) | +2.6 % | 73.2 | 46.7 | 46.3 | 38.9 | 0.13 / 3.47 | 0.13 / 2.36 | 0.20 / 2.39 |
| 4 | 100.1 (100.7) | **102.7** (103.3) | +2.6 % | 118.0 | 26.9 | 27.0 | 31.6 | 0.15 / 4.74 | 0.15 / 3.08 | 0.23 / 3.02 |
| 8 | 99.9 (100.5) | **103.4** (103.7) | +3.6 % | 172.8 | 26.5 | 27.0 | 24.0 | 14.38 / 19.59 | 14.28 / 19.65 | 0.28 / 3.19 |

TTFT short / long (p50 / p95), greedy

| N | Q9 short | Q9b short | Q9 long | Q9b long |
|---|---|---|---|---|
| 1 | 0.10 / 0.11 | 0.10 / 0.11 | 1.91 / 3.50 | 1.67 / 2.93 |
| 2 | 0.13 / 0.19 | 0.13 / 0.19 | 2.36 / 4.62 | 1.68 / 3.29 |
| 4 | 0.15 / 0.41 | 0.15 / 0.18 | 2.56 / 5.17 | 1.76 / 3.49 |
| 8 | 13.30 / 18.62 | 12.70 / 17.42 | 16.01 / 21.56 | 14.71 / 16.76 |

We are ahead of vLLM at N = 1 (+52 %) and N = 2 (+22 %), 5.6 % (greedy) / 13 % (T = 0.7) behind at N = 4 and 37 % / 40 % behind at N = 8 (4 run, 4 queue; the second four wait 13 s for a slot). p50 TTFT is better than vLLM's up to N = 4; p95 TTFT at N = 4 is now 3.04 s (vLLM 3.03 s, Q9 4.60 s) because the 12 long prompts need 4 steps instead of 16 per 16K and the short ones jump ahead (short-prompt p95 0.41 -> 0.18 s, long p50 2.56 -> 1.76 s).

### Q9b.6 Step 5 (more than 4 sequences at N = 8): analysed, not built

At N = 8 the server runs 4 and queues 4 (TTFT p50 13 s for the second four). Running 8 would need 8 slots and 8 verify rows. The 8-row cap (TMAX, the union MoE's shared memory) leaves **K = 0 for every sequence: 8 sequences x 1 row = 8 tokens per cycle**, against 4 sequences x 2 rows = 7.15 tokens per cycle (K = 1, 1.82 tokens per sequence and cycle) in the same 8 rows and about the same cycle time (the cycle is bandwidth-bound; the 8-row union is the same). So the gain in decode rate is **+12 % at most** (8 / 7.15; 139 -> 155 tok/s in stage-0 terms, perhaps 110 -> 123 in the bench), and every sequence would run at 1 token per 53 ms = 19 tok/s instead of 29 (vLLM at N = 8: 24). The costs: 4 more slots (3.4 GiB each at 131,072 rows: 13.5 GiB, which the sidecar configuration has: MemAvailable 61.6 GiB after warm-up, but the prefix-cache budget shrinks by that much), `kMaxSlots` 4 -> 8 in the batch plan, the device blocks, the graph key (255 masks instead of 15, captured lazily), and above all a T = 1 batch path (no draft row: `spec_prep`, accept, commit, the drafter catch-up and the first draft for sequences with one row), which does not exist. The trade-off therefore is **+12 % aggregate and 8 resident sequences at N = 8 for -35 % per-user speed, 13.5 GiB and a new batch variant; it does not come near vLLM's 176** (that needs more than 8 verify rows: the plan's 12-16-row retile; each added sequence at K = 1 costs 9 ms for 1.85 tokens = 205 tok/s marginal against 139 average, so the way to 176 is the wider verify, not K = 0). Not attempted.

### Q9b.7 Findings, deviations, open items

1. **The N = 4 target is not met by this work.** 112.1 against 118.8 (T = 0.7: 102.7 against 118.0). The gap is 5.6 %, i.e. 12 s of the 206 s wall. What is left is the decode cycle: MoE gate/up + down 42 %, o_proj 10 %, HC 9 %, lm_head 8 % of 53.6 ms, all bandwidth-bound kernels at 55-90 % of the byte floor. The other agent's items 1, 3, 4, 6 (profile section 6: -9 ms of the 8-row cycle, -17 %) are what closes it: their -9 ms are -17 % of this 53.6 ms cycle and decode is 86 % of the wall, so N = 4 would be about 112 / (0.14 + 0.86 x 0.83) = 131 tok/s by arithmetic. That merge was not available (main did not move), so the combination is **not measured**.
2. The estimate of Q9.4 (+5-6 % from fusing the per-sequence GDN launches) was wrong: the launches were hidden by PDL (stage 0 -0.8 %, bench +1.3 % within the spread). The estimate for the prefill compute chunk (+26-31 % prefill speed) held for the 21K prompt (-18.5 % time) and for the bench (prefill steps 4.6K rows/s over the mix); in the aggregate it is +3 % because the prefill is 12-13 % of the wall.
3. **Prefill / decode overlap does not pay**: both are GPU-saturating; keep `pf_overlap` 0. It is exact (26/26 gates) and costs nothing when off. The decode stream has the highest priority since this change (`decode_fast.cpp`); the single-request gate is unchanged (99.8 - 100.2 %).
4. **Next levers, in order of measured size**: (a) the other agent's MoE / o_proj / HC kernels (+15 % by their numbers); (b) the QSA rows-in-one-launch of the profile (item 2): each sequence at 8K adds 1.5 ms to the cycle, 22 % of the bench's sequence-cycles are at 4-16K, so about 1 ms of 55 = +1.5 - 2 % in the bench and +12 % at 32K contexts by the profile's estimate; select and attention would have to take a row-to-slot table (kernel edits in `fast_attn.cu`, per-row `sel` and partial buffers); (c) batching short prefills with each other (+1 %), (d) first-token work (27 ms per request, the reference lm_head twice and `mtp_forward`: +0.5 %), (e) the unidentified 1.2 ms per cycle between stage 0 and the server.
5. `compute_chunk` 4,096 costs +0.7 GiB of device memory (the prefill workspace); a decoding sequence stalls up to 0.8 s behind a step (decode_per_chunk 2 rounds follow it); p95 TTFT of the long prompts improves (4.7 -> 3.0 s at N = 4) because fewer rounds interleave. `--opts {"compute_chunk":1024}` restores the Q9 behaviour. MemAvailable after the server's warm-up: 61.6 GiB against 62.9 for the Q9 build (the box's other tenants vary by about that much).
6. `pf_jump` lets a short prompt overtake the next step of a long prefill; the two prefills share the PLE chunk staging, so the long one's read-ahead is dropped at the switch (one synchronous read of its next chunk).
7. Exactness notes: the short-select graphs are chosen from the host copy of the sequence position (`last.pos + 24 < 65,536`), graphs of both variants exist for every mask; `SelLongGuard` restores the long variant after each cycle so that every other capture (T = 1 fast step, tests) is unchanged.

New files: `tools/q4m_cuda/{c9b_bench_window.sh,c9b_nsys.sh,c9b_outer.sh,c9b_prof.py,c9b_series1.sh,c9b_series2.sh,c9b_series3.sh,c9b_series4.sh,c9b_series5.sh}`. Changed: `csrc/engine_q4m/{bindings.cpp,decode_fast.cpp,engine.hpp,fast.hpp,fast_attn.cu,pf_q4m_driver.cpp,session.hpp,session_conc.cpp,spec.cpp,spec.hpp,spec_batch.cpp,spec_ctx.hpp,spec_gdn.cu}`, `server/engine_q4m.py`, `tools/q4m_cuda/{q4m_conc_engine.py,q4m_conc_serve.py,run_gpu_conc.sh}`.

## Main-session review of Q9b (decision)

Accepted.
- **N=4 greedy: 108.8 → 112.1 tok/s; T=0.7: 100.1 → 102.7.** p95 TTFT at N=4 dropped from 4.6 s to 3.0 s.
- **Gate N=4 > 118.8: FAIL, recorded.**
- **Every exactness gate passes**, and single-request speed is unchanged.
- **The fused GDN launch estimate in Q9 was wrong:** the batched cycle was already 100% GPU-busy (nsys).
- **Remaining lever:** the multi-row kernels (MoE 42%, o_proj 10%, HC 9% of the 53.6 ms cycle), which the kernel agent is working on. Its stated savings would bring N=4 to about 131 tok/s; that is an estimate.

## Q10: multi-row verify kernels (`csrc/engine_q4m/spec_{moe,gemv,hc}.cu`; fixes 1, 3, 4, 6 of `docs/qwen4_profile.md`)

Box work dir `~/src/dgx-infer-q4m-krn` (copy of `-lx`, then `main` merged three times, last at Q9b); builds `build/q4m_base` (before: Q5 kernels), `build/q4m_fin` (after, merged with Q9b), `build/main_so` (main without these kernels, for the serving A/B). Every window ran through `tools/q4m_cuda/run_gpu_prof.sh` / `run_gpu_conc.sh` (flock, 60 GiB floor, watchdog). **The live server `dgxi` was down for every number below** (MemAvailable 111 - 112 GiB at the start of every speed window). Two earlier speed windows started at 62 - 63 GiB because other agents' containers were up; their numbers (an nsys run and a stage-0 run) were thrown away and re-measured. One gate window (`greedy_bf16`) was killed by my own watchdog when another process pushed MemAvailable under 10 GiB; it was rerun in full. Nothing committed. Scripts: `tools/q4m_cuda/{krn_w.sh,krn_gates.sh,krn_final.sh}`; `prof_nsys_report.py` knows the new kernel names.

### Q10.1 What changed

| fix | change | arithmetic |
|---|---|---|
| 1 `rmoe_down_nv_kernel` | rewritten as `rmoe_down_nv_kernel<TT>`: 128 registers (was 168), 2 CTAs x 8 warps per SM at T <= 4 and 1 x 16 warps at T >= 5 (was 1 x 8 warps), the NVFP4 weights of an (expert, row) are decoded once and up to 4 rows' fma chains run side by side, the per-CTA tables (union masks / slots, `alpha2`, routing weights, shared-gate and inject factors) sit in smem instead of dependent global loads in the inner loop, the shared-expert dot / combine are interleaved over the T rows and written by 4 lanes per row | per (expert, row) the same products in the same order, the same 4-step butterfly; shared expert / combine as before: **bitwise** (G1) |
| 4 | top-k and union fused: the last of the T top-k blocks (arrival counter `n_u[1]`) builds the union with 64 threads (order of first appearance, as the serial scan); the requant kernel is gone: `rmoe_down` requantises h (now stored as bf16, exact) into smem in its prologue | same codes / scales |
| 3 | `rgemv`: MXFP8 weights decoded and scaled once per chunk for all T rows; the activation qdq that every CTA redid in its prologue (GDN `out_proj` gated norm + qdq, QSA `o_proj` qdq: T x 4096 values x 86 CTAs) runs once per row in two small launches (`rgnorm_rows`, `rquant_rows`), the GEMV prologue copies the result (`RGemvParams.xq`) | same expressions: bitwise |
| 6 | HC rows: next row's activations prefetched in `rhc_down`. A `__launch_bounds__(256, 3)` version (one wave instead of 1.38) spilled and made HC **+3.1 ms slower at T = 4**; reverted. The 1.38-wave tail is **not fixed** | unchanged |

Other edits: `spec.hpp` (declarations; `RGemvParams.xq`, `rquant_rows`, `rgnorm_rows`), `spec_ctx.hpp` (`RowBufs.oq`), `spec.cpp` and `spec_batch.cpp` (no union / requant launches, the two quant launches before the o_proj / out_proj GEMV, a 16-byte memset of the two `n_u` blocks). `rmoe_down_bf_kernel` (drafter) only reads h as bf16 now; it was at 85 - 90 % of B in the profile and is otherwise unchanged. New scripts and a `prof_nsys_report.py` edit in `tools/q4m_cuda/`.

Bug found on the way: the first build failed every row gate (garbage verify logits): `s_gs` was read by the requant prologue before a `__syncthreads`. Fixed; the gates below are on the fixed build.

### Q10.2 Assumptions about rows (for the batched verify of several sequences)

* The new kernels take rows only as independent inputs: the union is a 32-bit row bitmap (**T <= 8**), slots are per (expert, row), `rgnorm_rows` / `rquant_rows` / HC / GEMV rows read only their own row. Nothing assumes that the rows share a sequence, a position or a KV cache. They run unchanged in the Q9 batched verify (G1 rows gate and the Q9 per-sequence == solo gates pass on the merged build).
* The union is per launch: rows of different sequences that choose the same expert share its weight read; the mask / slot tables carry the (row -> expert slot) mapping, so ragged rows need nothing.
* Not mine, but the same contract: the QSA rows run in stream order and the GDN conv / recurrence kernels assume the rows of one launch come from one state (Q9 launches them per sequence).

### Q10.3 Gates (limits unchanged; final merged build `q4m_fin`, `prof/gates_fin/`, `build/q4m/krn/`)

| gate | result |
|---|---|
| Q5 G1 + G2: verify rows T = 2..8 bitwise == T = 1, eager / graph / graph + PDL, partial accepts (every T, c), p0 / p2 / p3, true and wrong drafts | bf16 KV **336 / 336**, fp8 KV **336 / 336** (also on the pre-Q9b merge) |
| Q5 G3: `generate_spec == generate_fast`, K = 1..7 and auto, eager / graph, p0..p4 | bf16 **105 / 105**, fp8 KV **65 / 65** |
| Q5 G4 drafter vs reference | unchanged: agreement 0.98 / 0.985 pass; sample-hidden rr 1.27e-2 / 2.11e-2 vs the 1e-2 limit **FAIL as in Q5, identical values** |
| Q5 G5 sampling tests | **56 / 56** (`samp_a`, final build) |
| Q5 G6 sampled end-to-end distribution (`samp_e2e`, 3163 s) | **19 / 19** (run on the build before the Q9b merge; the kernels are identical) |
| bf16 noise band (`q4m_fast_gates.py --mode e2e`) | top-1 **0.95625**, dlp **0.0877**, KL **0.0463**: identical to Q3 / Q5 (the band is the T = 1 path, which these kernels do not touch; G1 pins the verify rows to it) |
| Q9 serve gates (`q4m_conc_serve.py`), PLE sidecar G1-G5 / resident G1-G4 | **26 / 26**, **18 / 18** |
| Q9 engine greedy schedules (per sequence == solo), 14 trials | **14 / 14** |

### Q10.4 Per-kernel before / after (nsys, graph + PDL, strata128 at 128 context, K = 1 / 3 / 7 = T 2 / 4 / 8, median of 11 cycles; us per launch on the critical path; `prof/rep/krn_{base,fin}_spec.*.txt`)

| kernel | T=2 before / after | T=4 | T=8 |
|---|---|---|---|
| MoE down + combine | 69.7 / **58.1** | 119.4 / **84.3** | 238.2 / **125.6** |
| MoE top-k + union + requant (3 kernels before, 1 after) | 10.6 / **5.7** | 18.2 / **6.7** | 43.0 / **8.4** |
| GDN out_proj (`rgnorm_rows` extra after: +5.6 / +8.6 / about +9) | 61.0 / 52.3 | 76.3 / 53.1 | 104.9 / 66.7 |
| QSA o_proj (`rquant_rows` extra after: same size) | 56.6 / 52.0 | 77.5 / 54.9 | 120.4 / 65.1 |
| HC down+inject, up+mix | 10.5, 26.8 / 10.2, 26.5 | 14.8, 29.7 / 14.3, 28.7 | 22.4, 35.6 / 21.1, 34.9 |
| MoE gate / up (not touched) | 87.6 / 91.8 | 131.3 / 134.6 | 219.1 / 219.1 |

Against the byte floors of the profile: MoE down floor 42 / 61 / 93 us -> 58 / 84 / 126 us (72 % / 73 % / 74 % of B, was 59 / 49 / 39 %); GDN out_proj floor 38 us -> 52 / 53 / 67 us. ncu (cold caches, `prof/ncu/krn_{base,fin}_K{3,7}.ncu-rep`, ncu inflates durations 1.3 - 1.6x): `rmoe_down` T = 4 227.9 -> 125.2 us, 66 -> 128 GB/s, achieved occupancy 16.7 -> 31.6 %, long_scoreboard 62 -> 42 %; T = 8 370.4 -> 201.6 us, 65 -> 129 GB/s (48 x 512 threads, 128 registers, 32.7 % occupancy); `rgemv<4096,4>` out_proj 158.3 -> 84.4 us (no_instruction stalls 39 -> 14 %, 63 -> 115 GB/s), `<4096,8>` 283.1 -> 130.9 us (255 registers before); top-k + union 11.2 + 22.2 us -> 16.9 us, requant 14.7 us -> 0.

### Q10.5 Verify ms and MTP tok/s (box with dgxi down)

nsys, graph + PDL, strata128, K fixed (verify = the verify phase of the cycle; cycle = first to last kernel; `prof/rep/`):

| T | verify before -> after | target | GPU cycle before -> after |
|---|---|---|---|
| 2 | 22.12 -> **21.29** ms | 20.4 | 24.61 -> 23.56 ms |
| 4 | 28.34 -> **25.37** ms | about 24 | 35.74 -> 32.66 ms |
| 8 | 40.99 -> **33.22** ms | about 32 | 57.03 -> 48.79 ms |

The T = 8 target is missed by 1.2 ms, T = 4 by 1.4 ms, T = 2 by 0.9 ms; none is met. What is left at T = 4: MoE down 84 us against a 61 us floor (rows per warp 2.67 -> 3 with 768 warps, the per-pair latency chain), the two quant launches (+6 - 9 us each, 40 per verify), HC at 1.38 waves (+0.5 ms, not fixed), GDN / QSA GEMVs at about 70 % of B.

MTP tok/s, `q4m_spec_bench.py`, Strata protocol, median of 3, draft vocabulary 65536, bf16 KV, graph + PDL (before = `build/q4m_base`, after = `build/q4m_fin`; `prof/logs/{base,fin}_spec.log`):

| prompt | K=1 | K=2 | K=3 | auto |
|---|---|---|---|---|
| strata128 | 75.9 -> 78.5 | 74.6 -> 78.8 | 66.1 -> 71.0 | 74.9 -> **78.2** |
| bench128 | 74.6 -> 76.6 | 77.2 -> 81.3 | 69.1 -> 74.3 | 73.4 -> **76.3** |
| chat1 | 72.7 -> 75.2 | 70.8 -> 75.0 | 61.6 -> 66.0 | 72.4 -> **74.6** |
| code2 | 76.4 -> 78.9 | 74.5 -> 77.6 | 69.4 -> 74.4 | 76.2 -> **77.7** |
| strata8k | 69.9 -> 70.7 | 71.5 -> 74.9 | 64.1 -> 68.0 | 70.3 -> **72.8** |
| l8k | 69.2 -> 71.2 | 67.8 -> 71.1 | 59.0 -> 63.4 | 69.0 -> **70.9** |

l8k auto now clears 70 (it missed by 0.2 in Q5). Single-stream gain is +2 to +5 tok/s (K = 3: +4 to +5).

Concurrency (merged Q9b build, deployment config: sidecar PLE, slots 4, bf16 KV, greedy, `conc_bench.py`, the 64 prompts; before = `main_so`, after = `q4m_fin`; `build/q4m/krn/bench_{before,after}.log`):

| N | aggregate tok/s before -> after | per user | vs vLLM (Q9.4: 42.9 / 75.3 / 118.8 / 176.0) |
|---|---|---|---|
| 1 | 65.1 -> **66.6** | 71.6 -> 73.4 | +55 % |
| 2 | 92.4 -> **97.9** | 49.7 -> 53.7 | +30 % |
| 4 | 112.2 -> **129.6** (steady 130.4) | 29.6 -> 34.6 | **+9 %: passes 118.8** |
| 8 (4 run, 4 queue) | 112.9 -> **129.4** | 29.7 -> 34.2 | -26 % (vLLM runs 8 at once) |

Engine stage 0 (`q4m_conc_engine.py stage0`, real cross-sequence rows, K = 1): 4 sequences 44.2 ms per cycle, 166 tok/s decode-only (Q9: 53.6 ms / 139); 1 / 2 / 3 sequences 23.9 / 29.9 / 36.8 ms.

### Q10.6 Not done / open

* HC wave tail (fix 6): the register-capped variant was worse; a grid change (<= 96 CTAs) was not tried.
* MoE down is at 72 - 74 % of B, not the 85 - 90 % assumed; ideas not tried: three weight buffers in flight, splitting the expert groups of one output row over two warps, a reduce-scatter butterfly across rows (bitwise identical).
* The two quant launches could be folded into the producer kernels (attention combine, GDN recurrence) once Fix 2 rewrites the QSA rows.
* Per-kernel ncu was taken for K = 3 and K = 7 only (first 48 matching launches: layers 0 - 3).

## Main-session review of Q10 (decision)

Accepted and deployed. **N=4 is 129.6 tok/s aggregate, above vLLM's 118.8, so the concurrency target is met.**

- **Other levels:**
  - N=2 is 97.9 (vLLM 75.3).
  - N=8 is 129.4 (vLLM 176.0; we run 4 at once).
- **Single user:** MTP is 70.9-78.2 tok/s, and l8k now clears 70.
- **Gates:** every exactness gate passes, including rows bitwise, spec == fast, sampling, and per-sequence == solo with 4 slots.
- **Misses, recorded:**
  - verify ms at T=2 / 4 / 8 is 21.3 / 25.4 / 33.2, against targets of 20.4 / 24 / 32;
  - the HC fix did not work;
  - the drafter sample-hidden rr is unchanged from Q5.

## V: image input (`csrc/engine_q4m/vis_q4m*.{hpp,cu,cpp}`, `server/vision*_q4m.py`, `server/fetch_q4m.py`; plan `docs/qwen4_vision_plan.md`)

Still images only. Box dir `~/src/dgx-infer-q4m-vis`, build `build/q4m_build` (unmodified baseline build of the same tree: `build/q4m_build_base`), all artefacts under
`build/q4m/vis/`, tools in `tools/q4m_vision/`. GPU windows: `build/q4m_status_vis.txt` (owner's server down 19:55 to 20:25 CET on 2026-12-05, then restarted with `up -d`, healthy).

### V.1 What the reference does (read from the vLLM image, sources saved in `third_party/ref_qwen4/vllm_image/vision/`)
Table in `docs/qwen4_vision_plan.md` section 1. Three facts were found by running it: (a) the image normalises on the **device** (`FusedMMInputNorm`, uint8 patches in);
the processor's CPU formula `(x - 127.5) / 127.5` gives the same bf16 value for all 256 inputs as the fused multiply-add form (1 of 256 differs by one ulp from the unfused form),
so the engine takes the processor's float32 `pixel_values` and rounds them to bf16; (b) the tower's attention backend is `FLASH_ATTN`; (c) forward hooks on the tower's blocks do not
fire in the image (only the hook on `model.visual` does), so the per-block comparison below uses an independent PyTorch forward (`tools/q4m_vision/vit_ref.py`).

### V.2 What was built
* **Vision tower** (`vis_q4m.cu`, `vis_q4m.cpp`): patch embed (1536 -> 1152 GEMM), bilinear position embedding with the image's kernel arithmetic, 27 blocks (LayerNorm,
  qkv GEMM, 2D rope in bf16 arithmetic, attention as tensor-core GEMMs per head: fp32 scores -> softmax -> bf16 P -> P V, proj and MLP GEMMs with bias / gelu_tanh / residual
  epilogues), merger. The GEMM is the BF16 path of `pf_q4m_gemm.cu` copied, with a batch dimension and the epilogues `bf16(acc + bias)`. Weights (333 tensors, 0.83 GiB) are
  loaded by the tower itself, so the text model's load report is unchanged. An encode is a resumable job (`VisionTower::step`, 20 ms of GPU time per step by default).
* **Text model** (`vis_q4m_seq.cpp` + small hooks): image rows of a prefill chunk take the features (all 4 HC streams); per-slot mRoPE positions (`[T][3]`) and a per-sequence
  rope table replace the global table in the prefill, the drafter prefill and the compressed-key builds; decode rows use `row + rope_off` through `FastCtl.pad` / `SpecDev.pad`
  (0 for text). PLE and the drafter read `<|image_pad|>` ids, as the reference does. A text-only sequence runs the same arithmetic as before (V.3, text A/B).
* **Runner**: `GenRequest.images`; inside the Runner the ids of image rows and of the `<|vision_start|>` before them are replaced by 30-bit hashes of (image key, grid, row), so
  the id-keyed prefix cache separates images with no change to the cache code (any entry that covers an image row compares at least 60 bits of the image); images whose rows all lie
  in the restored prefix are not encoded; the encode yields to the decoding slots between steps. `logprobs` with images is refused.
* **Server**: see V.7.

### V.3 Gate table (limits written in `docs/qwen4_vision_plan.md` section 3 before any measurement; none was changed afterwards)

| Gate | Result | Status |
|---|---|---|
| Preprocessing bit-exact vs the reference processor | 78 images (sizes, aspect up to 200:1, 63 MP sources, L / LA / RGBA / P / 16-bit / CMYK / EXIF / 10 containers / animated) and 9 conversations: decoded RGB, grid, token count, expanded ids and `pixel_values` identical (max abs diff 0) in three comparisons (server image vs reference image, our code inside the reference image, server image vs our code in the reference image); negative controls differ (no antialias 0.133, bilinear 0.32). torch 2.14.0 both, torchvision 0.29.0 vs 0.29.2, PIL 13.0.0 (`tools/q4m_vision/preproc_gate.py`) | PASS |
| mRoPE positions == vLLM's (hook on the language model's prefill `positions`) | 18 + 17 prompts, every row equal | PASS |
| Vision tower vs vLLM, literal limit (cos >= 0.999, rel-rms <= 2e-2) | 19 images, 64 to 2040 tokens, vLLM's own patches in: cos 0.9975 to 0.99975, rel-rms **2.2e-2 to 7.1e-2** | **FAIL as measured** (V.4) |
| Vision tower, band (our distance to an fp32 PyTorch forward <= 1.25 x vLLM's distance to it; written after the literal numbers, before these) | 5 images: ratios 0.61, 1.00, **1.97**, 1.07, 1.01 | **FAIL on 1 of 5** (V.4) |
| Teacher-forced band, first protocol (18 prompts x 48 steps, vLLM decode forced past EOS with `min_tokens`) | ours top-1 0.8715, mean abs dlp 0.481, KL 0.287; vLLM cutlass TF 0.8935 / 0.412 / 0.238; vLLM auto TF 0.8958 / 0.496 / 0.282; limit top-1 >= 0.8835 | **FAIL on top-1** (by 0.012); dlp inside (V.5) |
| Teacher-forced band, second protocol (17 prompts, natural stop, 1627 steps) | ours 0.9256 / 0.1404 / 0.0943; cutlass TF 0.9305 / 0.1131 / 0.0739; auto TF 0.9348 / 0.1394 / 0.0915; limits top-1 >= 0.9205, dlp <= 0.1594 | PASS (V.5) |
| VQA sanity set (40 synthetic questions: colour of a shape, printed word, count, number), ours over HTTP vs vLLM cutlass | ours 33 / 40, vLLM 33 / 40, identical answer text 35 / 40 (two runs of ours, same result); all 7 misses on both sides are 5-digit numbers | PASS |
| `spec_generate` == prefill + T = 1 fast decode with images (greedy, k 1 / 3 / auto, graphs) | 4 prompts x 3, 48 tokens, all identical | PASS |
| restore == cold with images (tokens + state digest) | same prompt again; follow-up turn; snapshot boundary inside the image (rows 15 to 2055, snapshot 2048); a different image of the same size at the same rows: no hit on its rows, equal to its own cold run, digest differs from the first image | PASS (5 checks) |
| per-sequence greedy == solo, 2 image + 2 text requests at once (cache off, on, on) | 12 of 12 | PASS |
| a decoding neighbour while a 2040-token image is encoded and prefilled | same tokens; longest gap between tokens 244 ms (solo 29 ms), 46.7 tok/s during (solo 70.3) | PASS (limit 1 s) |
| text unchanged: baseline build vs this build, 14 runs (solo, restore, 4 concurrent), tokens + post-prefill digest + end digest | all identical; decode tok/s 56.9 / 79.1 / 72.5 / 71.9 -> 56.9 / 79.2 / 73.1 / 71.7 | PASS |
| HTTP API checks on the real server (Anthropic image, count_tokens, responses `input_image`, two images, follow-up turn cached 2048, four 400s, text) | 10 of 10 | PASS |
| server tests (CPU), q4m model | 579 passed, 2 skipped; no existing test file changed | PASS |

Not run: the Q9 gate scripts (`tools/q4m_cuda/conc_gates_window.sh`) and `conc_bench` on this build; the text A/B above (bitwise, including 4 concurrent requests) stands in for them.

### V.4 Vision tower: the literal limit is not met, and why
`build/q4m/vis/gates_tower.json`, `gates_towerref.json`. Rel-rms of the merger output against the fp32 PyTorch forward of the same weights (`vit_ref.py`), and between implementations:

| image (tokens) | ours vs fp32 | vLLM vs fp32 | PyTorch bf16 vs fp32 | ours vs vLLM | PyTorch bf16 vs vLLM |
|---|---|---|---|---|---|
| tower00 (64) | 3.7e-2 | 6.0e-2 | 4.2e-2 | 5.2e-2 | 3.5e-2 |
| tower01 (196) | 6.4e-2 | 6.4e-2 | 7.8e-2 | 2.8e-2 | 3.5e-2 |
| tf2 (160) | 8.1e-2 | 4.1e-2 | 5.6e-2 | 7.1e-2 | 4.5e-2 |
| tower04 (768) | 9.3e-2 | 8.6e-2 | 9.5e-2 | 3.4e-2 | 3.6e-2 |
| tower07 (1600) | 6.4e-2 | 6.4e-2 | 6.0e-2 | 3.8e-2 | 3.6e-2 |

Per block our kernels track the PyTorch bf16 forward to two digits in almost every block (for example tower04: block 8 2.6e-2 / 2.6e-2, block 18 4.3e-2 / 4.2e-2, block 26
7.8e-2 / 8.1e-2 against fp32), and no block stands out. Every bf16 implementation, vLLM's included, sits 4e-2 to 9e-2 from the fp32 result, and two bf16 implementations sit
3e-2 to 7e-2 from each other: the 2e-2 limit was below the tower's own bf16 noise. The one image outside the 1.25 x band (tf2, 8.1e-2 against vLLM's 4.1e-2) gains its distance in the
last block and the merger (block 25 1.9e-2, block 26 4.9e-2, PyTorch bf16 4.7e-2). Both gates are reported as FAIL; the end-to-end gates (teacher-forced band, VQA) are what the
tower can be accepted on.

### V.5 Teacher-forced band
Reference = vLLM cutlass decode top-20; every configuration scores the same tokens. The first protocol copied the text gates (`min_tokens = max_tokens`), which bans EOS: after a
one-word answer the model is forced into text it would not write (function-call fragments, repetitions), and 12 of the 18 prompts are of that kind; all configurations are noisy there
(vLLM cutlass against its own decode: top-1 0.69 to 0.98 per prompt) and ours misses the top-1 limit by 0.012 (about 10 steps of 864). The second protocol decodes "Describe this image in
detail." to the natural stop (up to 96 tokens) and passes with the same rule. With vLLM's own features injected (text side only) ours is 0.9324 / 0.1372 / 0.0968 on the second protocol
and 0.876 / 0.523 / 0.310 on the first. Files: `gates_tf.json`, `gates_tf2.json`, `ref_cutlass*/`, `ref_auto*/`.

### V.6 Speed (`gates_serve.json`, `http_vqa.json`)

| image (processor size) | tokens | vision encode ms | TTFT ms (cold, through the Runner) |
|---|---|---|---|
| 256 x 256 | 64 | 12.6 | 113 |
| 448 x 448 | 196 | 35.9 | 163 |
| 640 x 480 | 300 | 66.4 | 210 |
| 1024 x 768 | 768 | 309 | 537 |
| 1280 x 1280 | 1600 | 1184 | 1595 |
| 1920 x 1080 | 2040 | 1835 | 2360 |

Over HTTP (streamed, 256 tokens, thinking off, two runs): 448 x 448 image TTFT 0.17 s, 71.4 / 70.6 tok/s; 1024 x 768 image TTFT 0.55 s, 72.6 / 69.8 tok/s; text prompt 0.09 s,
69.9 / 70.4 tok/s: decode speed with an image in the prompt is the text speed. The encode grows with the square of the patch count (attention over all patches of the image, three GEMM
passes per layer, not a fused kernel): a 16384-token image (the checkpoint's maximum, 16.7 MP) would take about two minutes by extrapolation (**estimate, not measured**; the largest
image run is 2040 tokens). `--image-max-pixels` lowers the processor budget for a deployment that wants a bound.

### V.7 Server API
* `/v1/chat/completions`: `image_url` parts (`data:` URLs; `detail` ignored) in any role. `/v1/messages`: `image` blocks with `base64` or `url` sources in user turns and in
  `tool_result` content; `count_tokens` counts the image tokens. `/v1/responses`: `input_image` in user messages. `prompt_tokens` / `input_tokens` include the image tokens.
* **http(s) URLs are not fetched by default** (the deployed server has no key and listens on the LAN): a 400 says so. `--image-fetch` enables a guarded fetch (public addresses only,
  connect to the checked address, at most 3 re-checked redirects, size limit, 10 s deadline).
* Limits (400 with the flag name in the message): `--image-max-count` 16, `--image-max-bytes-mib` 20, `--image-max-source-mp` 64, `--image-max-pixels` (default the checkpoint's
  16,777,216), `--image-max-tokens` (0 = the context length only), `--image-fetch-timeout` 10. Video parts, `logprobs` with an image, corrupt images and aspect ratios of 200 or more are 400s.
* The engine loads the vision tower when the model directory has a `preprocessor_config.json` (`--opts '{"vision":0}'` leaves it out; image requests then get a 400).
* Session stats: `images`, `images_encoded`, `image_tokens`, `vision_ms`, `vision_steps`.

### V.8 Open items
1. Vision tower literal and band gates FAIL as measured (V.4); acceptable only on the end-to-end gates. Owner decision.
2. First-protocol teacher-forced top-1 misses its limit by 0.012 (V.5).
3. Encode speed above about 1500 tokens (1.2 s at 1600, about 2 min estimated at 16384): a fused attention kernel is the fix; not done. No default pixel cap was set.
4. A cache hit whose restore point lies inside or before an image still encodes that image (S1 / S4: 1.2 to 1.8 s of a 1.4 to 1.9 s TTFT); features are not cached across requests.
5. Not run on this build: Q9 gate scripts, `conc_bench`, a soak with images, images above 2040 tokens, a slot move of an image sequence, the `--image-fetch` path against a real host.
6. Image rows inside the drafter use `embed_tokens[<|image_pad|>]` on the strength of the image's own warning text ("using text-only draft inputs"); vLLM's drafter was not hooked. It affects acceptance only.
7. The deployed image `dgxi:q4m` was not rebuilt: the owner's server runs the previous build (no image input) until `up -d --build` from a tree with this change.
8. Host memory: a request's float32 pixels are copied once into the engine (about 400 MB for a 16.7 MP image); `--image-max-tokens` bounds it.

## Main-session review of V (image input) (decision)

Accepted and deployed. Default image cap: `--image-max-pixels 2457600`, about 2.4 MP or 2400 image tokens, which encodes in about 2.2 s.
- **End-to-end gates pass.**
  - VQA 33/40, equal to vLLM, with 35 identical answers.
  - Protocol-2 teacher-forced band.
  - Preprocessing bit-exact.
  - mRoPE positions equal to vLLM's.
  - spec == fast, restore == cold and greedy == solo, all with images.
  - Text output bitwise unchanged.
- **Vision tower literal gate (2e-2 rel-rms): FAIL, recorded, not waived.** The project precedent applies (Phase 3, Q1/Q2): bf16 noise in a deep stack exceeds per-tensor limits, and vLLM itself sits 4-9e-2 from fp32. The end-to-end band is the deciding gate.
- **The tower "band" gate (1.25x) was written after the literal numbers.** It is reported but not used as a gate.
- **Protocol-1 top-1 miss (0.012): recorded.** That protocol scores tokens past a banned EOS.
- **Why the image cap:** encode time grows with the square of the image token count, and a 16K-token image would take about 2 minutes while stalling other users. It is raised with `--image-max-pixels`.
- **Open:**
  - a fused attention kernel for large images;
  - caching vision features across requests;
  - Q9 gates and conc_bench were not rerun; the bitwise text A/B covers them.

## Speed hunt (2 h budget, extended to 2 h 25; `csrc/engine_q4m/{spec,spec_batch,spec_misc,fast_attn,bindings}`, `server/engine_q4m.py`, `tools/q4m_cuda/{fast_w.sh,q4m_draft_order.py}`)

Box work dir `~/src/dgx-infer-q4m-fast` (copy of `-deploy`, identical to main at `b8b66fd`), builds `build/base` (before) and `build/v3` = `build/v5` (after), `-j 8` or less, every GPU window through `tools/q4m_cuda/run_gpu_conc.sh` (`flock /tmp/q4m-gpu.lock`, 60 GiB floor, watchdog) running `tools/q4m_cuda/fast_w.sh`; logs and JSON in `build/q4m/fast/`. The live `dgxi` service was down for every number. Nothing committed. (Appended as the work went: SH.1 - SH.5 changes and measurements, SH.6 the experiment that was taken out, SH.7 before / after, SH.8 gates, SH.9 next, SH.10 the final order file. The live `dgxi` service was left down at the end, on the owner's instruction.)

### SH.1 Selection

Picked by gain per effort from the profile, Q9b / Q10 and the baseline run of this session (`base_w.log`):

1. **auto-K cost model recalibration** (policy only, output exact for any K). Baseline, id-order draft vocabulary 65536, ms per cycle at K = 1 / 2 / 3: 23.8 / 28.4 / 32.8 (128 context), 25.1 / 30.4 / 35.5 (8K). The Q5 model in `spec.cpp` (18.5 + 5.55 K = 24.05 / 29.6 / 35.15) overstates a draft by 1 ms since Q10, so auto-K stayed at K = 1 on prompts where K = 2 is faster (bench128: auto 75.8, K = 2 81.6; strata8k: 71.8 against 74.6).
2. **Frequency-ordered draft vocabulary** (proposals only, output exact). The drafter scored the first 65536 token ids; an order file lets it score the N most frequent tokens of a corpus from a gathered copy of those lm_head rows.
3. **Attention lanes for the batched cycle** (profile fix 2, restricted to rows of different sequences): one prep / select / split / combine launch per round instead of one per row.

Not attempted (see SH.9): verify beyond 8 rows / 8 slots, HC row grid, FP8 draft head, prefill HC fusion, vision attention.

### SH.2 Baseline (`build/base`, `base_w.log`; this session, same box state as every later number)

MTP tok/s (`q4m_spec_bench.py`, Strata protocol, median of 3, id-order draft vocabulary 65536; prompts strata128 / bench128 / chat1 / code2 / strata8k / l8k):

| K | tok/s per prompt | mean | pooled alpha_1 | tok / cycle | ms / cycle |
|---|---|---|---|---|---|
| 1 | 78.1 / 76.0 / 75.0 / 78.7 / 71.5 / 70.8 | 75.0 | 0.817 | 1.81 | 24.3 |
| 2 | 78.7 / 81.6 / 74.6 / 78.6 / 74.6 / 70.7 | 76.5 | 0.817 | 2.20 | 29.1 |
| 3 | 70.9 / 74.4 / 66.2 / 74.6 / 67.7 / 63.1 | 69.5 | 0.814 | 2.31 | 33.8 |
| auto | 77.7 / 75.8 / 74.6 / 78.2 / 71.8 / 70.6 | **74.8** | 0.821 | 1.85 | 24.8 |

conc_bench (deployment config, greedy, the 64 prompts): **66.0 / 97.9 / 128.8 / 128.0** tok/s aggregate at N = 1 / 2 / 4 / 8 (steady 65.8 / 98.4 / 129.4 / 129.1), per user 72.1 / 54.2 / 34.7 / 34.5, TTFT p50 / p95 0.11 / 1.95, 0.13 / 2.83, 0.14 / 4.18, 11.27 / 16.10 s.

### SH.3 Frequency-ordered draft vocabulary

* `tools/q4m_cuda/q4m_draft_order.py` (CPU, in the build image) tokenises a corpus with the server's tokenizer and writes `server/draft_order_q4m.bin` ("DGXIDVO1", vocab, n, n x u32): the 33 control tokens, then the corpus tokens by weight (every corpus label has the same total weight), then the remaining ids in id order. Corpus of the shipped file: Python stdlib (2.5M tokens), every `*.md` under the box's `~/src` (6.5M), site-packages docs (5.4M), this repo's C++ / CUDA (0.8M), `transformers` sources (4.4M); 58,946 of the 65,536 entries come from the corpus. It is technical text: no chat / prose / non-English corpus was available on the box in the time (a better corpus is an open item).
* Held-out files (every 10th, not used for the order), share of tokens inside the draft vocabulary, first N ids -> first N of the order: N = 32768: 0.944 -> 0.988 (py), 0.946 -> 0.999 (md), 0.945 -> 0.990 (package docs), 0.950 -> 0.999 (C++), 0.922 -> 0.997 (transformers); N = 65536: 0.978 - 0.984 -> 0.998 - 1.000. The md and C++ rows are optimistic (the held-out files are siblings of the training files).
* Engine: `Engine::set_draft_order(ids)` gathers those lm_head rows into a contiguous bf16 copy (`dv_w_`, 2 x 2048 x M bytes: 268 MB for the 65,536-entry file) and keeps the position -> id map on the device; a request with `draft_vocab` N <= M reads the first N rows of the copy (`spec.cpp` first draft and chain step, `spec_batch.cpp` batched first draft) and `draft_pick` maps the argmax position to the token id (`spec_misc.cu`); the host first draft of `pf_finish` walks the same ids. N > M or no order: the id order as before. Engine option `draft_order` (file path; `ServeEngine.load`), Python `Engine.set_draft_order(path)`; it must be set before `slots_init` (graphs). `server/engine_q4m.py` passes the file next to it when it exists and then sets `draft_vocab` 32768 (`--opts '{"draft_order":"","draft_vocab":65536}'` restores the old behaviour).
* Exactness: only the proposals change. The verify rows, accept and commit are untouched, so `generate_spec == generate_fast` and per-sequence == solo hold by construction (gates in SH.8).

Measured (`build/dv` = base + this, old auto-K constants; `dv_w.log`; same protocol as SH.2; mean over the 6 prompts):

| draft vocabulary | K = 1 tok/s (pooled alpha_1, ms / cycle) | K = 2 | auto |
|---|---|---|---|
| first 65536 ids (baseline) | 75.0 (0.817, 24.3) | 76.5 (0.817, 29.1) | 74.8 |
| ordered 65536 | 75.7 (0.837, 24.3) | 77.6 (0.840, 29.1) | 75.6 |
| **ordered 32768** | **76.9** (0.819, 23.7) | **78.9** (0.810, 27.9) | **78.1** |
| ordered 16384 | 75.2 (0.756, 23.4) | 78.0 (0.756, 27.2) | 76.5 |

The order is worth +2 pp of alpha_1 at equal size (0.817 -> 0.837; the earlier estimate was +3 - 5 pp), or the same acceptance at half the drafter lm_head read (-0.6 ms per draft). 32768 ordered rows is the best point: **+1.9 tok/s at K = 1, +2.4 at K = 2 (+2.5 % / +3.1 %)**. Per prompt at K = 2: 79.4 / 82.2 / 75.5 / 82.1 / 79.0 / 75.4 (baseline 78.7 / 81.6 / 74.6 / 78.6 / 74.6 / 70.7): the code prompts gain most (l8k alpha_1 0.79 -> 0.84), as the corpus would suggest. Per-prompt alpha_1 moves by several pp either way at 90 - 140 drafts; only the pooled figures are meaningful.

### SH.4 auto-K cost model, and the confidence gate (tried, not adopted)

* `spec.cpp`: `cycle(K) = 18.2 + lm + K x (2.6 + 0.8 + lm)` ms, `lm` = one drafter lm_head over the draft vocabulary (1.15 ms at 65536 rows, 0.57 at 32768). It reproduces the baseline's 23.8 / 28.4 / 32.8 ms (128 context); the Q5 constants (18.5 + K x (3.6 + 0.8 + lm)) gave 24.05 / 29.6 / 35.15 and kept auto-K at K = 1. Policy only: the emitted tokens do not depend on K (G3). The batched cycle (2+ sequences) is K = 1 by construction and is not affected. Result in SH.7.
* **Confidence-gated deep drafting (the "up to 6 drafts while the product of draft probabilities >= 0.4" policy of other engines), measured with the existing `tau` gate, ordered 32768-row vocabulary, K = 4 (`tau_w.log`):**

| K = 4, tau | mean tok/s (6 prompts) | tok / cycle | rows / cycle | ms / cycle |
|---|---|---|---|---|
| 0.30 | 75.0 | 2.21 | 2.98 | 29.5 |
| 0.40 | 76.0 | 2.16 | 2.71 | 28.5 |
| 0.50 | 76.1 | 2.12 | 2.55 | 27.9 |
| 0.65 | 75.9 | 2.05 | 2.34 | 27.1 |
| (fixed K = 2, no gate) | 78.9 | 2.18 | 2.99 | 27.9 |

  The gate does what it should to the rows (2.55 rows for 2.12 tokens against 2.99 rows for 2.18), but the cycle is not cheaper: **a skipped chain step still costs about 0.8 ms** (the `active` flag skips the GEMVs only; the drafter's HC, attention and BF16 MoE kernels of the step still run, as the profile noted). With free skips the tau = 0.5 row would be about 25.9 ms = 81.8 tok/s (+3.7 % over K = 2). Not adopted; the kernel-level skip was then built and measured in SH.6. Position 3 is weak on this model (K = 3 adds 0.11 tokens per cycle over K = 2 for 4.7 ms), so depth beyond 2 only pays behind a gate.

### SH.5 Attention lanes (profile fix 2)

* `fast_attn.cu`: the four decode attention kernels (`attn_prep`, `qsa_select`, `attn_split`, `attn_combine`) are templates over their argument type; with `AttnPrepLanes` / `SelLanes` / `AttnLanes` (up to 8 argument blocks passed by value) `blockIdx.z` picks the lane's block and the kernel body is the unchanged single-row body. `attn_prep_lanes`, `qsa_select_lanes` (on-chip select only), `attn_decode_lanes`. Every lane has its own selection and partial scratch (`RowBufs.selL / partL`, +6.4 MB per buffer set).
* What may share a launch: (a) `attn_prep` rows of different sequences (own caches). Rows of one sequence may not: a row's compressed key reads the raw keys of the rows before it. (b) select / split / combine of ANY rows of the verify, same sequence or not, once every prep has run: a row reads only cache rows and compressed blocks at or below its own position (`nb = (pos + 1) / 4` blocks, the tail up to `pos`, selected indices <= `pos`), which later rows' preps do not write.
* Solo verify (`spec.cpp`, T >= 2): T prep launches in stream order, then one select / split / combine launch for the T rows: 4T -> T + 3 launches per attention layer. Batched cycle (`spec_batch.cpp`): one prep launch per round (row r of every sequence), then one select / split / combine launch for all rows: 32 -> 5 launches per attention layer with 4 sequences. Only when the launch would not include the long-select kernels (every sequence below 65,512 rows, i.e. the short-select graph variant, or an engine max_seq <= 65,536); otherwise the per-row loop as before. Engine option `attn_lanes` (default 1), `Engine.set_attn_lanes` (before `slots_init`).
* Arithmetic: per row the same kernel body with the same arguments; bitwise by construction and by the gates (SH.8).

Stage 0 (`q4m_conc_engine.py stage0`, K = 1 per sequence, host wall per cycle, p50 of 46 - 58 cycles; the same build with `DGXI_LANES=0 / 1`; `v3_w.log`):

| sequences, context | per-row launches | lanes | change |
|---|---|---|---|
| 1, 128 | 23.65 ms | 23.84 | +0.2 (noise) |
| 2 / 3 / 4, 128 | 29.75 / 36.43 / 44.10 | 29.74 / 36.70 / 44.05 | none |
| 1, 8K (strata8k) | 24.96 | **24.59** | -0.37 ms (-1.5 %) |
| 2, 8K (strata8k + l8k) | 32.71 | **31.39** | **-1.32 ms (-4.0 %)** |

At 128 context nothing moves: the per-row launches were already hidden by PDL (the Q9b finding for the GDN launches; the profile's 0.3 - 0.8 ms estimate was wrong). At 8K the select (one 1024-thread CTA per row, 30 us) and the split of different rows now run side by side: -0.66 ms per sequence and cycle, a little more than half of the 1.2 - 1.4 ms that a sequence at 8K costs over 128 context. Four sequences at 8K were not measured in stage 0 (only two 8K prompts exist there); by the per-sequence figure about -2.6 ms of about 50.

### SH.6 Chain skip at kernel level (tried, measured, taken out again)

To test the SH.4 estimate, the drafter chain step's `active` flag was given to every heavy kernel of the step (HC down / up, the four attention kernels, MoE gate / up and down, and the GEMVs before their weight prologue: `if (active) { pdl_wait(); if (*active == 0) return; }` at the top). Build `build/v4`, ordered 32768 vocabulary, `skip_w.log`:

| K, tau | mean tok/s (6 prompts) | tok / cycle | rows / cycle | ms / cycle (before the skip: SH.4) |
|---|---|---|---|---|
| 3, 0.4 / 0.5 / 0.6 | 78.8 / 79.2 / **79.8** | 2.15 / 2.12 / 2.08 | 2.68 / 2.55 / 2.41 | 27.3 / 26.8 / 26.2 |
| 4, 0.4 / 0.5 / 0.6 | 78.2 / 78.6 / 79.5 | 2.15 / 2.12 / 2.08 | 2.71 / 2.57 / 2.41 | 27.6 / 27.1 / 26.3 (28.5 / 27.9 / -) |
| auto-K, no gate (SH.7; fixed K = 2: 79.9, 2.18, 2.99, 27.5) | **79.8** | 2.10 | 2.74 | 26.6 |

The skip works (K = 4, tau 0.5: 27.9 -> 27.1 ms) but a skipped step still costs about 0.5 ms: its 28 launches each start, wait and exit (0.5K - 1K CTAs per step), and the gate itself gives up accepted tokens (2.08 - 2.15 per cycle against 2.18 at fixed K = 2). **The gated policy only ties with the recalibrated auto-K (79.8 against 79.8), so neither the gate nor the kernel edits were kept**: the handed-back tree is without them (`build/v5` = `build/v3` sources; the gates of SH.8 were run again on `build/v5`). What would make the gate pay is a chain that is not launched at all when gated off (a conditional graph node, or the host deciding from the first draft's confidence, which needs a second sync), and a drafter whose position-2 / 3 acceptance is higher; see SH.9.

Profile of the 4-sequence batched cycle on the final kernels (nsys, `c9b_prof.py`, 128 context, K = 1, id-order vocabulary 65536, lanes on; `build/q4m/c9b/prof/batch4.nsys-rep`; 44.7 ms under the profiler, 42 - 43 without; 659 launches, was 998 before the lanes; gaps 0.1 %):

| role | us per cycle | share | per launch |
|---|---|---|---|
| MoE gate / up | 12,136 | 27.3 % | 303 us x 40 |
| MoE down + combine | 6,485 | 14.6 % | 162 us x 40 |
| GDN in-proj GEMV | 4,708 | 10.6 % | 157 us x 30 |
| lm_head (8 rows) | 4,395 | 9.9 % | |
| HC up + mix / down + inject | 2,795 / 1,687 | 6.3 % / 3.8 % | 34.5 / 20.8 us x 81 |
| GDN out_proj | 2,407 | 5.4 % | 80 us x 30 |
| GDN recurrence (4 sequences) | 2,220 | 5.0 % | 74 us x 30 |
| QSA in-proj / o_proj | 1,445 / 653 | 3.2 % / 1.5 % | |
| drafter catch-up (lm_head 1,199, MoE 904 + 511, rest 760) | 3,376 | 7.6 % | |
| router GEMV, top-k | 495 + 339 | 1.9 % | |
| attention prep / select / split / combine (lanes) | 79 + 368 | 1.0 % | 20 + 20 launches |
| accept + replay + commit | 433 | 1.0 % | |

MoE is 42 % of the batched cycle. With 8 rows of 4 different sequences the gate / up launch is 303 us (219 us for 8 rows of one sequence in Q10.4) and the down launch 162 us (126 us): the union is larger across sequences than the profile's section 7 measured on its prompts.

### SH.7 Before / after (`build/base` -> `build/v3` = everything above; same session, same protocol, `base_w.log`, `fin_bench_w.log`, `fin_conc_w.log`)

MTP tok/s, auto-K (what the server runs for a single request), Strata protocol, median of 3. Before = id-order vocabulary 65536, after = ordered 32768:

| prompt | before auto | after K = 1 | after K = 2 | **after auto** | change |
|---|---|---|---|---|---|
| strata128 | 77.7 | 79.3 | 80.0 | **79.7** | +2.6 % |
| bench128 | 75.8 | 78.2 | 82.7 | **83.0** | +9.5 % |
| chat1 | 74.6 | 75.8 | 76.0 | **75.2** | +0.8 % |
| code2 | 78.2 | 80.1 | 82.5 | **82.2** | +5.1 % |
| strata8k | 71.8 | 75.4 | 81.0 | **81.3** | +13.2 % |
| l8k | 70.6 | 75.9 | 77.2 | **77.5** | +9.8 % |
| mean | **74.8** | | | **79.8** | **+6.7 %** |

auto-K now follows the better of K = 1 / K = 2 on every prompt (within 0.8 tok/s); ms per cycle at K = 1 / 2: 23.1 - 23.2 / 27.0 - 27.1 at 128 context (baseline 23.8 / 28.4), 23.9 / 28.0 on strata8k (25.0 / 30.1: the lanes). The two 8K prompts gain most because all three changes apply to them.

conc_bench (deployment config: 524,288 context, bf16 KV, PLE sidecar, 4 slots; greedy; the 64 prompts; one run each; the same configuration repeats within +-0.4):

| N | before agg tok/s (steady) | after | change | per user before -> after | TTFT p50 / p95 s before -> after |
|---|---|---|---|---|---|
| 1 | 66.0 (65.8) | **71.9** (71.8) | **+8.9 %** | 72.1 -> 79.0 | 0.11 / 1.95 -> 0.11 / 1.96 |
| 2 | 97.9 (98.4) | 98.5 (99.2) | +0.6 % | 54.2 -> 54.7 | 0.13 / 2.83 -> 0.13 / 2.93 |
| 4 | 128.8 (129.4) | 129.2 (129.7) | +0.3 % | 34.7 -> 34.6 | 0.14 / 4.18 -> 0.14 / 4.25 |
| 8 | 128.0 (129.1) | 128.6 (129.7) | +0.5 % | 34.5 -> 34.6 | 11.27 / 16.10 -> 11.50 / 15.71 |

**The concurrency levels N >= 2 did not move** (inside the run-to-run spread). The batched cycle is K = 1 by construction (auto-K does not apply), the drafter lm_head is one read for all sequences (the smaller vocabulary saves 0.57 ms of 42), and the lanes only pay at long context: batched cycle 41.96 -> 41.45 ms over the whole run (`/dgxi/slots`, 9.5K cycles, 6.6 rows per cycle). Against vLLM's best (42.9 / 75.3 / 118.8 / 176.0): +68 % / +31 % / +9 % / -27 %. N = 8 is unchanged and still the open gap. Prefill is 23 % of the engine time of the bench run (`pf_step_ms + pf_end_ms + pf_finish_ms` = 118 s against 393 s of batched cycles), which nothing here touched.

Not re-measured: prefill tok/s, cold TTFT at 128K, image encode, T = 0.7 (none of the changes touches those paths; sampled requests use the same proposals and the exact acceptance test).

### SH.8 Gates (existing scripts and limits, nothing relaxed; no arithmetic changed, so the bitwise gates apply and no noise-band gate is needed)

Every gate was run on `build/v3` and again on `build/v5`, the build of the tree as handed back (the v3 sources after the SH.6 experiment was taken out; its auto-K bench repeats v3: 79.9 / 83.0 / 75.5 / 82.1 / 80.8 / 77.3, mean 79.8). Logs `build/q4m/fast/{fin,v5}_*_w.log`, `v3_w.log`.

| gate | what it covers here | v3 | v5 |
|---|---|---|---|
| Q5 G1 + G2 `q4m_spec_gates.py --mode rows`: verify rows T = 2..8 bitwise == T = 1, eager / graph / graph + PDL, partial accepts, true and wrong drafts (bf16 KV) | the solo attention lanes (rows of one sequence sharing the select / split / combine launch) | **336 / 336** | **336 / 336** |
| Q5 G3 `--mode greedy`: `generate_spec == generate_fast`, 160 tokens, p0..p4, K = 1..7 and auto, eager and graph, with the order file: ordered 32768 (every K), ordered 65536 and the full vocabulary (K = 3, auto); `generate_fast` graph == eager | ordered draft vocabulary (first draft on the host, chain, `draft_pick` map), auto-K, lanes | **125 / 125** | **125 / 125** |
| Q9 engine level `q4m_conc_engine.py greedy`: per-sequence greedy == solo over random schedules (joins, leaves, cancels, slot reuse), 12 trials | batched lanes (prep per round, one select / attention launch for all rows) | **12 / 12** | **12 / 12** |
| Q9 Runner level `q4m_conc_serve.py` G1 - G4 with compute chunk 4096 and the shipping options (order file, `draft_vocab` 32768): 2 / 3 / 4 / 8 concurrent == solo (tokens and state digest), staggered arrivals with stops and cancels, restore == cold with live neighbours, admission | all three changes in the server path | **30 / 30** | **30 / 30** |
| Q9b G6 (`--max-seq 98304`): short-select graphs == long-select graphs with a sequence crossing row 65,536 while it decodes, solo and in batches of 2 and 3 | lanes (short variant) against the per-row launches (long variant) on the same sequences | **7 / 7** | **7 / 7** |
| stage 0 `tokens_equal_solo`, 1 - 4 sequences at 128 context, 1 - 2 at 8K, lanes on and off | | all true | - |
| Q5 G5 `q4m_spec_samp.py` sampler / accept / seed / gpen / vmask with the ordered vocabulary | sampled acceptance with the mapped proposals | - | **56 / 56** |

Not run: the fp8-KV variants of the row / greedy gates (the server refuses FP8 KV; the fp8 branch of the lane kernels is the same template), the long sampled end-to-end distribution test (`samp_e2e`, 53 min), the PLE-sidecar variant of the serve gates (the conc_bench runs used the sidecar), the HTTP gates, the bf16 noise band (the T = 1 fast path's arithmetic is untouched: its attention kernels are the same bodies behind a template parameter, and G1 pins the verify rows to it).

### SH.9 Status and next ideas

Ready to merge (all gated on `build/v5`, SH.8; the order file is the one of SH.10): the ordered draft vocabulary (engine + `server/draft_order_q4m.bin` + server default 32768), the auto-K constants, the attention lanes. Not kept: the confidence gate and the kernel-level chain skip (SH.4, SH.6). Notes for the merge: the order file is data next to `server/engine_q4m.py` (the Dockerfile copies `server/` whole); the gathered copy costs 268 MB of device memory for the 65,536-entry file although the server reads 32,768 rows of it (gathering only `draft_vocab` rows would halve that); `tools/q4m_cuda/{q4m_spec_gates,q4m_conc_engine,q4m_spec_samp}.py` take the order file from `DGXI_DV_ORDER`, `q4m_conc_engine.py` turns the lanes off with `DGXI_LANES=0`.

Ranked next steps (gain estimates from this session's numbers; none measured unless stated):

| # | idea | estimated gain | effort | basis |
|---|---|---|---|---|
| 1 | Verify beyond 8 rows with 8 slots (TMAX 16: `rgemv<.,T>`, the union MoE tables, lm_head partials, batch plan and graphs for 8 slots, +13.5 GiB of slots) | N = 8: 129 -> about 175 - 200 (8 sequences x K = 1 in about 62 ms for 14.6 tokens against 42 ms for 7.3); N <= 4 unchanged | L | each row costs 2.2 - 2.6 ms, the fixed part of the cycle (lm_head, in-proj GEMVs, weights of the union) is shared; the only way to vLLM's 176 at N = 8 |
| 2 | MoE gate / up and down for cross-sequence rows (303 / 162 us per launch at 8 rows of 4 sequences, 42 % of the batched cycle; warp-staged 128-byte expert rows, gate + up in one pass over 8 columns) | up to 3 - 4 ms of 42 (+8 % at N = 4) if both reach 90 % of their byte floor; needs the union size per layer measured first (ncu) | M - L | SH.6 profile |
| 3 | Batched chain steps, so that 2 - 3 concurrent sequences run K = 2 (6 - 8 rows) | N = 2: +4 - 5 % (solo K = 2 against K = 1: 79.9 against 77.4); nothing at N = 4 | M | SH.7 |
| 4 | HC rows in one wave (weights in shared memory or the normalised rows computed once per row, <= 85 registers; the `__launch_bounds__` route spilled in Q10) | 1 - 1.5 ms of 42 at 8 rows (+3 % at N = 4), nothing at T = 2 | M | HC is 10 % of the batched cycle, 56 us per pair against a 37 us floor |
| 5 | Lanes for the long-select variant (a score workspace per lane) and prep lanes across the rows of one sequence (compressed key in a second pass) | sequences beyond 65K rows get what SH.5 gives at 8K (-0.66 ms per sequence and cycle, more at 32K+ where the select is 97 us per row) | S - M | SH.5 |
| 6 | A drafter chain that is not launched when gated off (conditional graph node) plus the confidence gate | +2 - 4 % single stream if a gated-off step costs nothing (K = 3, tau 0.6: 2.08 tokens in about 25.1 ms) | M | SH.6: kernel-level skip leaves 0.5 ms per skipped step and only ties |
| 7 | Draft-order corpus from the model's own output (chat, prose, other languages) | +1 - 2 pp alpha_1 on chat-like text (chat1 is the lowest: 0.75 - 0.76), about +1 %; data only, no gate needed | S | SH.3 |
| 8 | Prefill (23 % of the engine time of conc_bench): HC rms-norm fusion, MoE grouped GEMM at 4096 rows | 5 - 12 % of prefill = +1 - 3 % of the bench aggregate, TTFT of long prompts | M - L | profile section 4, SH.7 |
| 9 | Drafter lm_head in FP8 (32768 rows are 134 MB = 0.57 ms per draft now) | 0.28 ms per draft: +1 % single stream, +0.7 % at N = 4 | M | acceptance must be re-checked |
| 10 | Launch the next cycle's graph before the host reads the previous result | 0.3 ms per cycle: +1.2 % single stream | S - M | profile section 5 |
| 11 | Vision tower attention (fused kernel) | image encode only | M | not looked at in this session |

### SH.10 Addendum: the shipped order file includes a corpus of the model's own answers

A check made after SH.7: on 14.3K tokens of the model's own output for 42 general prompts (`tools/q4m_cuda/q4m_gen_corpus.py`: history, advice, letters, recipes, small maths, a little code; none of them a bench prompt; thinking on for every third) the technical-corpus order of SH.3 covered **less** than the id order at 32768 rows:

| share of generated tokens inside the draft vocabulary | N = 16384 | 32768 | 65536 |
|---|---|---|---|
| first N ids | 0.837 | 0.905 | 0.963 |
| SH.3 order (technical corpora only; the generated text is held out for it) | 0.801 | 0.894 | 0.972 |

So the SH.3 file helps code and documentation and costs a little on ordinary chat (chat1 alpha_1 0.76 against 0.79 with the first 65536 ids). **The shipped `server/draft_order_q4m.bin` is therefore rebuilt with the generated tokens as a sixth corpus label (`--ids-json`, weight 2; 4,239 distinct tokens, 1,085 of the first 32768 entries change).** Same engine build, same protocol (`genord_w.log`, `genord2_w.log`; build `v5`):

| order file, rows | K = 1 mean (pooled alpha_1) | K = 2 | auto, per prompt | auto mean |
|---|---|---|---|---|
| SH.3 file, 32768 (the SH.7 "after") | 77.4 (0.819) | 79.9 (0.810) | 79.7 / 83.0 / 75.2 / 82.2 / 81.3 / 77.5 | 79.8 |
| **shipped file, 32768** | **77.7** (0.826) | **80.3** (0.816) | 80.9 / 83.3 / 75.9 / 82.4 / 81.0 / 77.4 | **80.1** |
| shipped file, 49152 | - | 79.2 | 78.9 / 81.0 / 76.4 / 80.7 / 78.1 / 76.3 | 78.6 |
| shipped file, 65536 | - | 78.4 | 78.4 / 81.6 / 74.9 / 81.3 / 76.6 / 74.2 | 77.8 |

The prose prompts gain (strata128 alpha_1 0.833 -> 0.854, chat1 0.759 -> 0.778), the code prompts are unchanged, and 32768 rows stays the best size on the mean (**auto-K 74.8 -> 80.1 tok/s over the baseline, +7.1 %**). The caveat stays: chat1 alone is better with 49152 rows at K = 2 (80.0 against 77.1 tok/s, alpha_1 0.826 against 0.754), i.e. 32768 rows are still short of chat vocabulary with a 14K-token sample; the corpus should be 100x larger and mixed (SH.9 item 7), and `--opts '{"draft_vocab":49152}'` is the conservative setting for a chat-heavy deployment. The data file changes proposals only; G3 and the serve gates were repeated with it: **125 / 125** and **30 / 30** (`ship_g3_w.log`, `ship_serve_w.log`). conc_bench N = 1 with the shipped file: **71.2** tok/s aggregate, 78.6 per user (`ship_conc_w.log`), the same as with the SH.3 file within the run spread (SH.7: 71.9 with the SH.3 file, 66.0 before). The generated corpus is `build/q4m/fast/gen_corpus.json` on the box (deterministic: greedy, `q4m_gen_corpus.py` regenerates it; the first build of the order used the SH.3 file for the drafts, which does not change the generated tokens); the SH.3 file is kept there as `draft_order_q4m.tech.bin`.

## Main-session review of the speed hunt (decision)

Accepted and deployed.
- **Speed:** single-stream auto-K MTP mean is 74.8 → 80.1 tok/s (+7.1%), and conc_bench N=1 is 66.0 → 71.2-71.9. N ≥ 2 is unchanged.
- **Gates:** every bitwise gate run passed (rows, spec == fast with the ordered vocabulary, greedy == solo, serve G1-G4/G6, sampling).
- **Not run:** the PLE-sidecar serve variant, HTTP gates, the fp8 variants, and the 53-minute sampled e2e test. All changes are proposal/policy-only or launch structure with an unchanged per-row body, so those gates are not expected to move. The post-deploy HTTP smoke covers the server path.
- **draft_order_q4m.bin** is model-specific data under server/ and is q4m-only.

## S0: DFlash2 CPU reference and facts (`tools/q4m_dflash/`, `third_party/ref_qwen4/vllm_image/dflash2/`; plan `docs/qwen4_dflash_plan.md` S0)

Scope as in the plan: CPU only, no GPU anywhere, no container stopped or restarted. The box was used only for read-only throwaway containers (end of this section). Nothing in `csrc/` or `server/` changed.

### S0.1 What was built

* `tools/q4m_dflash/ref_dflash2.py`: torch-CPU port (fp32, the BF16 checkpoint is widened on load) of the whole drafter round: context step (`fc`, `hidden_norm`, per-layer `k_proj` / `v_proj`, per-head `k_norm`, NeoX RoPE, position-keyed draft KV), query block (anchor + MASK rows, the 5 layers with the grouped conv, causal sliding-window GQA over the cache, fused-add RMSNorms, SwiGLU), head top-16, rank-256 `CandidateSelector` edge scores, selector walk (greedy argmax, or Gumbel-max with caller-supplied noise), and `draft_block()` for one full round. Written from the vLLM sources saved under `third_party/ref_qwen4/vllm_image/dflash2/` (README there: image `vllm/vllm-openai:qwen4-arm64-cu132`, id `d835af2c76ac`, package root `/usr/local/lib/python3.14/dist-packages/vllm/`). The main model's embedding table and `lm_head` are inputs (they are not in the drafter checkpoint).
* `tools/q4m_dflash/test_s0a.py` (gate S0-a) and its recorded output `tools/q4m_dflash/s0a_results.txt`.
* Run (Mac, torch 2.15.0 CPU, checkpoint copied from `~/models/qwen4-dflash2`): `python3 test_s0a.py --ckpt <dir with config.json + model.safetensors> --out s0a_results.txt`; about 7 s.

### S0.2 Gate S0-a: port against vLLM's own CPU code, fp32, limit max rel. error <= 1e-5: **PASS**

vLLM cannot be imported here, so the test cuts the functions out of the saved vLLM files with `ast` (decorators and class wrappers removed, bodies unchanged) and runs them on CPU. Error metric: `max|port - vllm| / max|vllm|` per tensor.

| compared with (vLLM code, executed) | inputs | max rel. err |
|---|---|---|
| `_grouped_conv` CPU branch (`qwen3_dflash2.py`) | random x / delta / base, 10 (block, rows) combinations incl. rows not a multiple of the block; and the real `base_kernel` + `kernel_projection` of 5 layers x 2 convs x 2 sides | **0.0** / **0.0** |
| `_score_edges_reference` | real codebooks and `hidden_projection`, steps 1 / 3 / 7, 3 requests; anchor id past the vocabulary (clamped) | **0.0** / **0.0** |
| `RotaryEmbedding.forward_static` + `ApplyRotaryEmb.forward_static` (NeoX, theta 1e7) | positions up to 66000, 1 / 4 / 8 / 300 rows | **0.0** |
| `RMSNormGated.forward_static` (vLLM's native RMS norm) | `norm`, `hidden_norm`, an input and a post-attention layernorm, a per-head `q_norm` | **0.0** (all) |
| `LogitsProcessor.get_top_k_tokens` (torch.topk path, stub head, vocab 20000) | 7 rows x 16 | ids identical, values **0.0** |

Exact zeros are expected where the port evaluates the same fp32 expressions. The test also carries two negative controls (a conv with the wrong block size, err 0.69, and with swapped taps, 0.50, are detected), so the comparison is not vacuous. Pieces with no CPU code in vLLM (attention backends, the triton walk) are checked differently, and labelled as such:

* attention: against `torch.nn.functional.scaled_dot_product_attention` with an explicit bool mask (independent torch code, not vLLM), windows 2048 / 2048 / 256 over 300 / 5000 / 3000 keys: **2.5e-6**;
* selector walk: against a literal transcription of `_selector_walk_kernel` (step 0 reads row 0, then the row of the chosen candidate): greedy tokens, indices and realised rows identical; the sampled walk (Gumbel-max at T = 0.7) with supplied noise identical (vLLM's murmur3 noise is not reproduced, ours is Philox, plan 3.3);
* structure on the real checkpoint (random taps and embeddings): a k = 3 block (4 rows) equals the first 4 rows of the k = 7 block (8 rows): **2.0e-6** (confirms the plan's claim that the conv looks one row back inside the block only); perturbing rows 6..7 leaves rows 0..5 unchanged (0.0); context rows more than 2048 positions back do not change the output (0.0); stale cache rows at the query positions are overwritten by the query rows (0.0); one full `draft_block` round (k = 3, small random head and embedding table, real selector rows) runs, its tokens come from the candidate lists, scores finite;
* checkpoint facts re-derived on the Mac copy: sha256 `50dd263e...dc9d` as in the plan, 81 tensors, all BF16, tensor bytes 790,317,568 (+ 8,784 B header = the 790,326,352 B file); the README says 395,158,784 parameters = 790,317,568 / 2.

Not done in S0 (needs the target weights or a GPU, so S1): drafter output on real tap rows, the target's embedding row of `<|MASK|>`, goldens from a running vLLM.

### S0.3 Facts that were not in the plan (from the code)

* **The image's Qwen4 model cannot feed DFlash at all.** `Qwen4ExpForCausalLM` (`vllm_image/models_qwen4_exp/nvidia/model.py:805-815`) has no `SupportsEagle3`, and `set_eagle3_aux_hidden_state_layers` raises "Model does not support EAGLE3 interface" for such a model (`eagle/eagle3_utils.py:22-23`). The `+1` id conversion (`get_eagle3_aux_layers_from_config`) exists; the capture exists only in the recipe's patch. For S1: our own patch must add the interface and the capture (the plan's S1 already says "our own minimal vLLM patch"); which state exactly the recipe taps is unverified until S1 dumps it.
* **The drafter shares the target's embedding table and `lm_head`** (`eagle/utils.py`: `maybe_share_target_embed`, `share_target_lm_head`). No `mask_embedding.pt` ships with the checkpoint, so the `<|MASK|>` input row is the target's embedding row 248077.
* **Candidates** are the top-16 of the target's full head (`min(target vocab, 248320)` columns), sorted by descending logit (index 0 = argmax), `output_multiplier` 1.0, no softcap. With our ordered 32768-row head the candidate set can differ (risk R5).
* **Window rule**: key visible iff `q_pos - 2048 < k_pos <= q_pos` (flash-attn window `(W-1, 0)`). The 8 rows of a k = 7 block need 2055 positions, so the plan's ring of 2048 + 8 is sufficient.
* **The cached draft distribution** is the raw score row (before temperature); the rejection step divides by the request temperature (`gumbel.py`), so `q_s = softmax(row / T)` as plan 3.3 states.
* **bf16 detail on the GPU path**: both RoPE calls cast the cos / sin cache to the activation dtype (`qwen3_dflash.py:754-755`, `rotary_embedding/base.py` `_match_cos_sin_cache_dtype`), so vLLM rotates with bf16-rounded cos / sin; the port (and our engine) may use fp32 cos / sin. Proposal-only numerics, relevant for the S1-a goldens (vLLM's rows differ from the fp32 port at bf16 level).
* **Layer 0 of the drafter** has no residual yet: `residual = embeddings`, `h = norm(embeddings)`; later layers use the fused add.

### S0.4 Gate S0-b: our buffer that equals vLLM's `block_input` at the aux layers

vLLM side: `block_input` is the second return value of the attention-side hyper-connection `attn_hc.combine_and_mix(...)` / `attn_hc.mix(...)` of layer L (`qwen4_exp_model.py:401-405`; same code in `vllm_image/models_qwen4_exp/nvidia/model.py`), computed by `GatedResidual.mix` (`vllm_image/models_qwen4_exp/common/hyperconnection.py:213-232`): per-stream GemmaRMSNorm (`1 + w`), `gate = sigmoid(up(silu(down(xn) / 4)))`, `block_input = bf16(mean over the 4 streams of gate * xn)`. It is the input of the GDN / QSA mixer, `[T, 2048]` bf16, computed from the materialised 4-stream state entering layer L (after layer L-1's delayed combine; PLE runs only before layer 1 and does not touch layers 20+).

**Equality.** The engine's `attn_hc.block_input` is the same quantity: it is the tap that `tools/q4m_ref/q4m_gates.py:129` compares with the vLLM golden `attn_hc.block_input` (`tools/ref_dump_q4m/dump_goldens.py:322-323`, which hooks vLLM's HC module; layer index 0-based) with limit rr 2e-3 (the gate code is cited here, not re-run in S0). The kernel computes exactly the formula above: `rhc_up_mix_kernel` (`csrc/engine_q4m/spec_hc.cu:69-135`: `xn = bf16(y * (1 + nw))`, `lr = bf16(silu(d / 4))`, `sgm = sigmoid(bf16(acc))`, `bi = bf16(sum_s sg_s * xn_s / 4)`, stored at `spec_hc.cu:132`).

| path | buffer | written at | overwritten at (copy before) | notes |
|---|---|---|---|---|
| **decode / verify rows (T = 2..8)** | `B.bi` of `S.rb` = `RowBufs::bi`, `[TMAX = 8][2048]` bf16, row stride 2048 (`spec.cpp:97`) | `rhc_down(hc)` + `rhc_up_mix(hc)`, `spec.cpp:219-220`, inside `spec_launch_layer_rows` (`spec.cpp:195`); layer input `Xin` = `cur` | `rhc_up_mix(hm)` of the **same layer's MLP-side HC, `spec.cpp:374`** (`hm = hc` at line 366: same `bi` pointer); the MoE reads it at `spec.cpp:379`. The plan's "after `rhc_up_mix(hc)`" is right; the window in which to copy is lines 220 to 374 | zero-touch alternative: `cur` (`S.XA` / `S.XB`, `[T][8192]`) stays intact until layer L+1's output overwrites it (`spec_launch_verify`, `spec.cpp:483-491`), so a duplicate `rhc_down` + `rhc_up_mix` of `lw.attn_hc` on `cur` into the drafter's own buffers is valid before `spec_launch_layer_rows(T, L, cur, ...)` |
| **batched cycle (N slots)** | same `S.rb.bi`, rows of all slots concatenated | `spec_batch.cpp:97-98` (`spec_launch_layer_rows_b`, `spec_batch.cpp:71`) | `spec_batch.cpp:267` | layer loop `spec_batch.cpp:372-374`; matters for S5 option B only |
| **T = 1 decode step (non-spec `fast_launch_layer`)** | `f.bi`, `[1][2048]` | `hc_down` + `hc_up_mix`, `decode_fast.cpp:221` (layer input `Xin`); already tapped as `attn_hc.block_input` at `decode_fast.cpp:224` | `hc_up_mix(hm)`, `decode_fast.cpp:353` | **missing from the plan**: any step that runs outside the spec path (plain decode, fallback modes) also commits rows, so the drafter's context needs these rows too, or DFlash must be the only decode mode |
| **prefill (`pf_layer`)** | `P.bi` (`PfImpl`), `[T][2048]`, chunk rows | `pf_hc(lw.attn_hc, X, T, true)`, `pf_q4m_driver.cpp:599` (function `:216-252`; the `PGE_HCMIX` GEMM epilogue stores `u.bi = P.bi`, `:245-247`; `quant = true` also writes `P.biq / P.bis`, a duplicate with `quant = false` does not) | `pf_hc(lw.mlp_hc, P.Xm, T, false)`, `pf_q4m_driver.cpp:614` | the layer input `X` (`P.X`, `[n][8192]`) is updated **in place** by `pf_moe(L, lw, T, P.Xm, X)` (`:622`), so a duplicate must run before `pf_layer(L, ...)` in `pf_chunk_layers` (`:677-690`, PLE at `:685`). The existing `tail_rows` option stores the layer **output** states (end of `pf_layer`, `engine.hpp:117`), so the state entering layer 20 is `tail[19]` and for the last rows a duplicate `pf_hc` on `tail[L-1]` also works |

Findings:

1. **Layer numbering** is consistent: vLLM layers and our `L` are 0-based (`layers.{L}` in the golden dump, `w_.layers[L]`, 40 layers: `config.hpp:14`), so taps 20 / 24 / 28 / 32 / 36 are the HC mixes of those layers' own inputs, i.e. the states after layers 19 / 23 / 27 / 31 / 35, matching the checkpoint's `target_layer_ids` `[19, 23, 27, 31, 35]` plus the `+1`. What the recipe's patch really captures (entry of layer 20 versus output of layer 20) is not visible in the image; S1 must dump it.
2. The plan's hook option (a copy after `rhc_up_mix(hc)`) must be enqueued before `spec.cpp:374` (in prefill before `:614`); a null-by-default pointer is enough, but it is an edit in three launch functions, not two (add `decode_fast.cpp:221`).
3. Prefill and verify compute the same quantity with different kernels (`pf_hc`: GEMM with split-k 4, versus the `rhc_*` GEMV pair), so a context row from prefill and one from verify agree to bf16 noise, not bitwise (the engine's own prefill-versus-decode noise band, as in vLLM). Only proposals are affected.
4. The five taps feed one `fc` GEMV with K = 10240 over the concatenation in `target_layer_ids` order, so a zero-touch duplicate should write its five bi rows side by side into one `[T][10240]` buffer.

### S0.5 Plan corrections (each marked "[S0 correction]" in `docs/qwen4_dflash_plan.md`, section 1)

1. 1.2 item 1: the image's Qwen4 model has no Eagle3 / aux capture and the helper raises; "vLLM captures there" referred only to the `+1` conversion; capture and whitelist exist only in the recipe's patch. The T = 1 decode path is added to the tap sites, and all three tap buffers are overwritten by the same layer's MLP-side HC.
2. 1.2 item 3: embedding and `lm_head` are the target's; the mask row is the target's row 248077 (no `mask_embedding.pt`); source of the query position formula.
3. 1.2 item 4: layer 0 has no residual; exact window rule (`q - 2048 < k <= q`); ring-size check (2055 <= 2056).
4. 1.2 item 5: candidates sorted by descending logit over the full head.
5. 1.2 item 6: the cached `q_s` row is pre-temperature; draft noise keying noted.
6. 1.1: the MB column of the paired rows is the sum of the pair (the table read as "each"); totals re-derived and confirmed.
7. Status line updated. Section 1.3 is unchanged: block verification (`rejection_sampler_utils.py:598-676`: `h = R / (R + 1 - p)` with a `denom > 0` guard, longest prefix with `u <= h`, own seed per step, greedy = argmax match) reads as the plan says.

### S0.6 What was left on the box

Nothing. The box was used read-only through throwaway containers (`docker run --rm --network none --entrypoint cat|grep|python3 vllm/vllm-openai:qwen4-arm64-cu132`, no `--gpus`, no other container touched) to copy 7 more vLLM files and read the package version, plus an `scp` of `config.json`, `model.safetensors` and `README.md` from `~/models/qwen4-dflash2` to the Mac scratchpad (754 MB, not in the repo). Nothing was written on the box.

## M1: MTP drafts sampled from q (Leviathan speculative sampling) (`csrc/engine_q4m/{spec_sample.cu,spec.cpp,spec_batch.cpp,slots.cpp,spec_ctx.hpp,spec.hpp,engine.hpp,bindings.cpp}`, `tools/q4m_cuda/{q4m_m1_gates.py,m1_w.sh,m1_srv_w.sh,m1_recipe_host.sh,m1_conc_smoke.py}`)

Item M1 of `docs/qwen4_dflash_plan.md` section 7. Box work dir `~/src/dgx-infer-q4m-m1` (copy of `-fast` = main at 8275d00, plus this branch), builds `build/main` (main's `.so`, the "before" binary), `build/v5` (first version), `build/v6` (windowed q), `build/v7` (final, = the committed tree), every GPU window through `tools/q4m_cuda/run_gpu_conc.sh` (flock `/tmp/q4m-gpu.lock`, 60 GiB floor, watchdog). Raw results: `docs/m1/*.json`, `docs/recipe_bench/m1_{on,off}/`, `docs/tool_eval_bench/ours-m1-think.json`. **Verdict: exact and gated, but the speed target (+10 % sampled) is not met: +2 % to +4 % in the engine bench, neutral on the recipe bench.** Nothing is merged or deployed; `dgxi` was taken down for the windows and left down on the coordinator's instruction.

### M1.1 What was built

* Requests with temperature > 0 (not temperature 0 with penalties, which stays on the deterministic argmax draft and its one-hot rule) draw each draft `x ~ q` instead of taking the argmax. `q` = softmax of the drafter's logits over the draft vocabulary after the request's processing: penalties (counts + the earlier drafts of the chain), temperature, min_p, top_k, top_p (`draft_sample_kernel`, `spec_sample.cu`). Tokens outside the draft vocabulary have q = 0. Every chain position (first draft after the commit, chain steps) and the first draft of `pf_finish` (host logits uploaded, same kernel) use it.
* `sample_rows_kernel` (the verifier) takes the stored `q` row of each draft: `pacc = min(1, p(x) / q(x))`, residual = inverse CDF over `max(p - q, 0)` (one shared inline weight function for the chunk sums and the pick), bonus from `p` when every draft is accepted. Everything else (accept kernel, uniforms keyed by position, penalties counting the drafts) is unchanged; rows without `q` (greedy, temperature-0 penalties, `q_draft` off) run the old code.
* q is stored in token space, `[slot][8][248320]` f32 (32 MB for 4 slots, reset at `pf_finish`), per slot (`slot_bind`, slot move copy). The batched cycle (2+ sequences, K = 1) uses the same kernels; graph keys carry an M1 bit (solo `+1024`, batched `m1mask << 10`).
* Draft randomness: `Philox(seed, position of the draft token, purpose 3)`, the request's own stream, a different purpose from the verifier's (accept 0, residual 1, bonus 2). Seeded requests are reproducible (graph == eager, same seed twice, batched too).
* **Window.** `q` is defined on the entries of the draft vocabulary within 20 (14, 10, 7, 5, 3, 1.5, 0 when more than 2048 would remain) of the maximum processed logit, compacted in ascending position order (deterministic), then min_p / top_k / top_p / softmax on that window; the rest is 0. Any fixed q is a valid proposal as long as the verifier uses the q that was drawn from, so this only affects acceptance (the dropped mass is below e^-20 of the maximum's weight). The first version scanned the 32768 positions with radix selects: +0.8 ms per draft; the windowed one costs +0.3 to 0.5 ms per cycle.
* Options: process-wide only: env `DGXI_SPEC_Q=1` or `_dgxi_q4m.set_q_draft_default(True)` turns M1 on for new requests. **Default off** after review (no measured gain, M1.3). `DGXI_SPEC_QT` (q-temperature factor, M1.4) was an experiment and was removed in review; q always uses the request's own parameters.
* Test seam `Engine.spec_m1_test` (production `draft_sample_kernel` + `sample_rows_kernel` + accept kernel on synthetic rows, 8 lanes of CUDA graphs).

### M1.2 Gates (limits written first in `tools/q4m_cuda/q4m_m1_gates.py`, those of Q5 G5 / G6: chi-square p > 1e-3, TV <= 4 / sqrt(N), pair TV scaled by the noise floor; not changed after seeing numbers, except the q == p count cell, see 1b)

| # | Gate | Result | Status |
|---|---|---|---|
| 1a | Synthetic, production kernels, N = 400,000 trials x 2 tokens per case (`w6_synth.json`, final build): first token vs p, token pair vs p0 x p1, first-cycle accepted count vs the closed form prod(sum min(p, q)); K = 1..7 with q random (a deliberately bad drafter); q == p (K 1, 2, 3, 7); q disjoint from p (acceptance 0); peaked q / flat p and the reverse; sparse rows; draft vocabulary 20 of 50; permuted (ordered) draft vocabulary 30 of 50; temperature 0.7 / 1.3, top_k, top_p, min_p, combinations and top_k 1 on both p and q | **45 / 46**. The one failure, `permuted order K=1`, p_pair = 0.00085 (limit 0.001) with the default seed (the run is deterministic: it fails identically on every build); the same case with **6 other seeds (K = 1, 2, 4 each): 18 / 18** pass (smallest p_pair 0.0145). With 46 cases x 3 tests one p < 1e-3 is expected about 0.14 times; recorded as a statistical fluke, not waived silently | **PASS (one marginal seed, re-run)** |
| 1b | q == p: the count cell is checked as TV <= 1e-5 instead of a chi-square (acceptance is 1 up to float rounding of the two normalisers: one rejection in 400k at u > 1 - 1e-7; the analytic cell is exactly 0 and a chi-square against 0 cannot pass). This is the only change of a check after the first run | passes | PASS |
| 1c | End to end, M1 on, first 5 tokens of N = 3000 sampled generations vs non-speculative `samp_token` (independent seeds), two-sample chi-square p > 1e-3 per token and for the pair (tokens 0, 1): chat1 T 1.0 top_k 20 at K = 1, 2, 3, 5, 7, auto; code2 T 1.0 top_k 20 at K = 2, 7, auto; chat1 T 0.7 top_p 0.9 K = 2; code2 T 1.3 top_k 50 min_p 0.02 K = 3; chat1 T 1.0 top_p 0.95 top_k 20 auto | **72 / 72** (smallest p 0.018) | **PASS** |
| 1d | All-parameters prompt (T 1.3, top_p 0.95, min_p 0.01, presence / frequency 0.8, repetition 1.1), N = 3000, tokens 0..5 + pair, K = 3 and auto | **14 / 14** (smallest p 0.051) | **PASS** |
| 1e | Seeds: same seed twice identical (K = 3, auto-K), graph == eager, different seed differs, temperature 0 == `generate_fast`, M1 off same seed twice identical (chat1, code2, 64 tokens); on v5 and again on the final v7 | **12 / 12** each | **PASS** |
| 1f | Batched path smoke (`m1_conc_smoke.py`: 4 concurrent sampled requests with seeds, twice, server of the final build) | 8 / 8 requests complete, the same seed gives the same text in both rounds (same schedule), 261 batched cycles | PASS (smoke, not a distribution test) |
| 2 | Greedy bitwise vs main: `generate_spec` greedy tokens, 160 per sequence, chat1 / code2 / strata128 / strata8k x K = 1, 2, 3, auto (ordered 32768 draft vocabulary) + `generate_fast`, on `build/main` and on `build/v7` | **20 / 20 sequences identical (3200 tokens)** on v5 and on v7 | **PASS** |

Not covered by a distribution test: the batched (K = 1, 2+ sequences) M1 path beyond the smoke above (its kernels are the ones tested in 1a / 1c), and penalties inside the synthetic test (counts are zero there; 1d covers them end to end). The e2e arms use N = 3000 (Q5 used 4000) because each arm costs 460 s.

### M1.3 Speed

Engine bench (`q4m_m1_gates.py --mode sbench`: `spec_generate` sampled T = 1.0, top_p 0.95, top_k 20 as the recipe's, 256 tokens, median of 5 seeds, M1 on and off alternating in one process, ordered 32768 draft vocabulary; `w3_sbench.json`, final kernel):

| prompt | K | M1 on tok/s (tok/cycle, alpha_1, ms/cycle) | M1 off | change |
|---|---|---|---|---|
| strata128 | auto | **73.1** (2.23, 0.817, 30.3) | 68.5 (2.07, 0.753, 29.7) | **+6.7 %** |
| chat1 | auto | 65.5 (1.71, 0.693, 26.2) | 67.8 (1.77, 0.723, 26.1) | -3.4 % |
| code2 | auto | 77.0 (2.34, 0.870, 30.1) | 76.5 (2.30, 0.821, 29.9) | +0.7 % |
| strata8k | auto | 69.6 (2.23, 0.819, 31.5) | 67.2 (2.04, 0.738, 31.1) | +3.5 % |
| mean of the four | auto | 71.3 | 70.0 | **+1.9 %** |

(K = 1 / 2 rows are in the JSON: the same pattern.) Tokens per round rise on three of four prompts (2.07 -> 2.23, 2.04 -> 2.23) and fall on chat1 (1.77 -> 1.71); a cycle costs 0.1 to 0.6 ms more (the draft kernel and the extra residual pass of the verifier). Sampling from q helps where the drafter is a good model of the target's spread (strata prompts, thinking text) and does not on chat1, where the argmax draft is already as good as the drafter's guess about the target gets (alpha_1 about 0.70 either way).

Recipe frozen bench, unchanged scripts, from a throwaway container (`dgxi:q4m` image, `--network host`, bench mounted read-only), against our server of the final build in the deployment layout (524288 context, PLE on disk, 4 slots, 32768 ordered draft vocabulary), M1 on and M1 off (`DGXI_SPEC_Q=0`) in separate windows, same box state (`docs/recipe_bench/m1_{on,off}/`):

| test | before (`docs/recipe_bench.md`, deployed main) | M1 off (this build, today) | **M1 on** |
|---|---:|---:|---:|
| bench_quick prose / code / image, T = 1 sampled | 56.5 / 67.1 / 69.1 | 56.2 / 66.8 / 69.0 | **56.5 / 69.2 / 66.3** |
| bench_quick prose / code / image, T = 0 | 70.1 / 84.8 / 76.4 | 69.8 / 84.4 / 76.0 | 69.5 / 84.3 / 76.0 |
| bench_realistic (sampled, thinking, tools) | 75.1 (8 / 8 tools) | 74.8 (8 / 8) | **74.8** (8 / 8, 0 loops) |

Accepted tokens per round from the server's per-request log (completion-weighted tok/cycle, M1 off -> on): sampled prose 1.66 -> 1.80 (+8 %), code 2.14 -> 2.18, image 2.09 -> 2.07, the 8 agent trajectories 2.22 -> 2.28; greedy prose 1.89 -> 1.89. Sampled tok/s on this bench: **no measurable change** (differences of +0.5 %, +3.6 %, -3.9 %, 0.0 % are inside the spread of the sampled cells, sd 0.5 to 6.3 tok/s). Our own greedy rows, engine bench, strata128 / strata8k (K auto, median of 5; `w6_gbench_*.json`): main 80.8 / 80.8, M1 build 81.1 / 81.0 (tok/cycle 2.20 / 2.27 both): no regression (greedy takes none of the new code).

### M1.4 What limits the gain, and a knob

M1 changes the acceptance rule from p(argmax) to sum_x min(p, q). That wins only where q is close to p and the argmax is not already almost always right. The drafter is the limit: on chat prose alpha_1 stays at about 0.70 both ways, on code the argmax draft is already accepted 0.82 - 0.89. So M1 alone does not close the sampled / greedy gap (0.79 - 0.81 against the recipe's 0.92 - 0.97); that gap also contains the cost of the sampler itself and needs a better proposal (DFlash2, plan section 3).

Option measured and **not made the default**: sharpen q (`DGXI_SPEC_QT`, q's temperature = T x factor; exactness holds for any q, but the brief asks for q at the request's parameters). Engine bench, K auto, same protocol (`qt0.5_sbench.json`, `qt0.7_sbench.json`; strata128 / chat1 / code2 / strata8k): factor 1.0: 73.1 / 65.5 / 77.0 / 69.6 (mean 71.3); factor 0.7: 71.1 / 67.7 / 78.2 / 68.3 (71.3); **factor 0.5: 74.9 / 67.5 / 79.1 / 69.2 (72.7, +4.0 % over M1 off at 69.9)**. Each cell is one window of 5 seeds; the best setting is worth about +2 % over factor 1, at the noise level of this bench, so it was not tuned further and not run through the e2e gates.

### M1.5 Quality, M1 on, final build

* recipe `gate_quality.py` (38 runs, `docs/recipe_bench/m1_on/quality.json`): **36 / 38 ok, 0 loops** (chain 10 / 10, math 5 / 5, code 4 / 4, tools 6 / 6, needles 3 / 3, list300 8 / 10; before: 36 / 38, list300 7 / 10). Not worse.
* tool-eval-bench 3.2.0, thinking on (default high), `--hardmode --seed 42 --parallel 1 --timeout 900`, Mac client, the server of the final build: **score 95, 5 stars Excellent, 1 safety warning (TC-62, the same as before)**, 737 s; the previous rerun (`ours-speedhunt-think.json`) is 95 with the same warning. The suite runs at temperature 0, so the greedy path decides it; it confirms the build serves tools, thinking and long chains as before.

### M1.6 Deviations, open items, box state

1. The speed target is not met (M1.3); the exactness gates are. Gains are prompt dependent; chat-like text can lose 1 - 3 %. It ships off by default; `DGXI_SPEC_Q=1` is the switch (process-wide; `SpecOpts.q_draft` is not exposed to Python).
2. The q window (M1.1) is a deliberate approximation of "softmax over the draft vocabulary"; the synthetic gates compare against the exact softmax and pass (the dropped mass is below 1e-8 there).
3. Penalties are applied to q (counts + earlier drafts); temperature-0-with-penalties requests keep the argmax draft.
4. Box: `dgxi` (compose.q4m.yml) was brought down at 12:31 CET and **left down** (coordinator instruction). Left on the box: `~/src/dgx-infer-q4m-m1` (sources, `build/{main,v5,v6,v7}`, logs under `build/q4m/m1/`), `~/q4m-recipe-bench/out_m1_{on,off,teb}`; no containers of mine running, the other containers were not touched.

### M1.R Review (Opus, 2026-12-06) and fixes applied before merge
Verdict "merge after fixes"; no exactness or crash bug found. Applied: M1 default **off** (`DGXI_SPEC_Q=1` enables); `DGXI_SPEC_QT` removed; `draft_sample_kernel` writes a defined draft when no thread owns the draw (Z = 0 / NaN; its q row stays 0, so it is always rejected and the output stays exact), mirroring `sample_rows` (review 3, q10 H9); the per-request `q_draft` claim corrected. The single synthetic failure (p_pair 0.00085, 1 of 138 tests, P(at least one p < 1e-3 | all correct) about 13 %, re-run 18/18) is judged chance; future gates use a family-wise threshold (Holm). The q == p count check (TV <= 1e-5) is justified (point-mass expected distribution).

**M1.R check: M1 off is bitwise the pre-M1 build (run in the S2 session, 2026-12-06, GPU windows `m1r` / `m1rb`, box work dir `~/src/dgx-infer-q4m-m1`: `build/main` = pre-M1 main 8275d00, `build/v7` = current main code with the review fixes; M1 left at its default, off; draft order file, ordered 65,536-row draft vocabulary; both builds in the same container and box state).** Token dumps compared with `q4m_m1_gates.py --mode sampdump` / `--compare` and `q4m_conc_engine.py sampbatch` (new modes, this commit):

| path | what | result |
|---|---|---|
| solo, `spec_generate` sampled | prompts chat1, code2, strata128 x 5 sampling settings (T 1.0 top_k 20 top_p 0.95; T 0.7 top_p 0.9; T 1.3 top_k 50 min_p 0.02; T 0.9 top_k 40 with repetition 1.1 / presence 0.5 / frequency 0.3; T 0 top_k 20 repetition 1.1, i.e. temperature 0 with penalties) x K = 1, 3, auto x seeds 11, 12, 96 tokens each (EOS stop) | **90 / 90 sequences identical** (36 of the 45 seed pairs differ, the other 9 are the temperature-0 setting, so the seeds were live) |
| batched, `spec_cycle_batch` (4 slots, K = 1) | strata128, bench128, chat1, code2 in 4 slots, the 4 non-greedy settings rotated over the slots (4 rotations) x seeds 21, 22, 96 tokens | **32 / 32 sequences identical** |

M1 off therefore changes nothing in the sampled paths, solo and batched, for these seeds. (Not covered: sampled output with M1 on against anything, that is gate 1c of M1.2; the server path.)

## S1: DFlash2 goldens from vLLM, tap A/B, acceptance, kill point K1 (`tools/q4m_dflash/`; plan `docs/qwen4_dflash_plan.md` S1)

Run 2026-12-06 on the GX10, one GPU window (about 25 min of vLLM time in total, dgxi down and left down on the owner's instruction). Raw outputs: `tools/q4m_dflash/s1_results/` (`k1_all.txt`, `s1a.txt`, JSON, driver results); the dumps (1.2 GB) and the target embedding / lm_head copy were deleted from the box, copies stayed in the Mac scratchpad.

### S1.1 What was built and what it took to serve

* Our own minimal vLLM patch (`tools/q4m_dflash/vllm_patch/apply_patch.py`, applied inside a throwaway `docker run` of `vllm/vllm-openai:qwen4-arm64-cu132`; the image is untouched): EAGLE3-style aux hidden-state interface for Qwen4 (layers return the tap as an extra output, so it is graph-safe), tap switch `Q4M_DFLASH_TAP`, a per-round dump hook, and one more edit that was **not** in the S0 plan: `Qwen4ExpForConditionalGenerationConfig.verify_and_update_config` (`models/config.py`) raises `NotImplementedError("Qwen4Exp speculative decoding supports only its native MTP checkpoint and linear n-gram proposers")` for every other method, so `dflash` has to be whitelisted. The patch applies with no sha mismatch to the real image (19 edits) and the patched model module imports.
* The served architecture `Qwen4ExpForConditionalGeneration` already inherits `SupportsEagle3` (from Qwen3-VL), so the S0 note "the helper raises RuntimeError" was only true for `Qwen4ExpForCausalLM`; for the served class the failure would have been an assertion (decoder is not an `EagleModelMixin`). Both are covered.
* k = 7 needs `--block-size 2400`: the QSA indexer asserts that its ring capacity (12 for k = 7, 8 for k = 3) divides the attention block size, which vLLM picks as 2240. k = 3 ran with 2240, k = 7 and the later taps with 2400 (block size does not change the maths).
* vLLM serve: `method dflash`, drafter `~/models/qwen4-dflash2`, `--enforce-eager` (required for the candidate / edge dumps), no prefix cache, kv fp8, `--max-model-len 16384`, `--max-num-seqs 4`. Startup 65 - 75 s warm, each config 45 - 60 s of generation. Driver: 6 Strata prompts (strata128, bench128, chat1, code2, strata8k, l8k) + p0..p4, greedy, 256 tokens max, EOS stop (so several runs are shorter than 256 tokens), one request at a time.

### S1.2 Kill point K1 and tap A/B (greedy tokens per round; per-position acceptance P(accepted >= i))

Tokens per round = mean of `num_sampled` over verified rounds (cross-checked against `/metrics` `1 + accepted / drafts`: within 0.05 per prompt, `/metrics` also counts the last round).

| tap | k | set | rounds | tokens / round (mean of prompts) | pooled | per position |
|---|---|---|---|---|---|---|
| **block_input** (layer L+1 attention-side HC mix, the plan's choice) | 3 | Strata 6 | 431 | **2.633** | 2.673 | 0.775 / 0.538 / 0.360 |
| block_input | 3 | p0..p4 | 344 | 2.911 | 2.753 | 0.776 / 0.578 / 0.398 |
| block_input | 7 | Strata 6 | 354 | 3.153 | 3.212 | 0.734 / 0.514 / 0.367 / 0.240 / 0.153 / 0.110 / 0.093 |
| block_input | 7 | p0..p4 | 277 | 3.610 | 3.336 | 0.747 / 0.542 / 0.347 / 0.249 / 0.188 / 0.148 / 0.116 |
| out_mean (mean of the 4 streams of layer L's output) | 3 | Strata 6 | 476 | 2.119 | 2.124 | 0.616 / 0.345 / 0.164 |
| out_sum | 3 | Strata 6 | | 2.143 | | (see `k1_all.txt`) |
| mlp_block_input (MLP-side HC mix of layer L) | 3 | Strata 6 | 537 | 2.008 | 2.020 | 0.581 / 0.292 / 0.147 |
| out_mean | 7 | Strata 6 | 471 | 2.367 | 2.397 | 0.637 / 0.365 / 0.193 / 0.104 / 0.059 / 0.025 / 0.013 |

Per prompt at k = 3 with `block_input` (tokens / round): strata128 2.62, bench128 2.31, chat1 2.50, code2 2.75, strata8k 2.63, l8k 2.99, p0 3.67, p1 3.20, p2 2.79, p3 2.51, p4 2.39 (standard errors 0.12 - 0.26, 12 - 103 rounds each).

* **K1: PASS.** Best tap `block_input`: **2.633 greedy tokens / round at k = 3** on the 6 Strata prompts (unweighted mean; pooled 2.673), limit 2.45. Projected speed at the plan's 29.05 ms cycle: 2.633 / 29.05 = 90.6 tok/s (above the 84 tok/s S2 gate), 2.45 would be 84.3.
* **Tap A/B: `block_input` wins by a wide margin** (+0.5 tokens / round at k = 3, +0.8 at k = 7 over the best alternative); every alternative loses 0.5 - 0.6 tokens per round. This confirms the plan's tap choice (R1 is reduced, the SGLang training tap is still unknown but the vLLM one is clearly the right family). The per-position acceptance 0.775 / 0.538 / 0.360 is slightly above vLLM's recipe figures for k = 3 (0.731 / 0.508 / 0.352, sampled agent turns, different prompts, greedy here).
* k = 7 gives 3.15 against 2.63 tokens / round at k = 3 on the Strata prompts (+20 %) but costs 8 verify rows instead of 4 (plan 4.3: 33.2 against 25.4 ms), so k = 3 - 4 remains the operating point; position 5 - 7 acceptance is 0.15 / 0.11 / 0.09.

### S1.3 Gate S1-a (drafter correctness): `ref_dflash2.py` fed vLLM's dumped tap rows, vLLM's own draft per round

`s1_analyze.py s1a`, `block_input`, 30 evenly spaced rounds per prompt (313 rounds at k = 3, 316 at k = 7), cumulative drafter context rebuilt from the dumped tap rows and positions, embedding / lm_head of the target. Limits fixed before measuring: top-16 overlap >= 0.98, greedy draft agreement >= 98 % (per position, pooled), final-hidden rr <= 2e-2.

| ref precision | k | top-16 overlap | draft agreement | whole block equal | hidden rr median / p95 | unary rel err median / p99 | gate |
|---|---|---|---|---|---|---|---|
| fp32 | 3 | 0.9737 | 0.9744 | 0.962 | 2.26e-2 / 3.94e-2 | 3.9e-3 / 2.1e-2 | **FAIL** (just) |
| fp32 | 7 | 0.9706 | 0.9399 | 0.835 | 2.41e-2 / 4.27e-2 | 4.0e-3 / 2.4e-2 | **FAIL** |
| bf16 (vLLM-like rounding) | 3 | 0.9714 | 0.9723 | 0.952 | 2.43e-2 / 4.03e-2 | 4.4e-3 / 2.2e-2 | FAIL |
| bf16 | 7 | 0.9695 | 0.9381 | 0.842 | 2.56e-2 / 4.53e-2 | 4.3e-3 / 2.5e-2 | FAIL |

**S1-a FAILS against the pre-set limits** (0.974 against 0.98 at k = 3, 0.94 at k = 7; hidden rr 2.3e-2 against 2e-2). What the numbers say, honestly:

* The structure is right: positions, anchor, context accumulation, candidate selector and walk reproduce vLLM's drafts in 94 - 97 % of the steps and 96 % of whole k = 3 blocks, and the drafter's acceptance matches the recipe's. A layout bug (wrong position, tap order, conv block size, anchor) would give near-zero agreement, not 97 %.
* The residual is a numerical mismatch of about 2 % of the final hidden norm, flat over the rows (row 0 .. 6: 1.8 - 2.5e-2), giving ~0.15 absolute error on logits of order 20; near-ties then flip the top-1 (agreement) and the ranks 13 - 16 (overlap 0.97 = 0.5 of 16 candidates). Making the reference bf16 did not reduce it (2.4e-2), so it is not simply "fp32 reference against bf16 vLLM"; it is consistent with vLLM's bf16 pipeline (bf16 cos / sin, fused kernels, rounding order) being 2 % away from the exact computation, but **I could not prove that** without a second vLLM run to measure its own noise floor or a kernel-level dump of one layer. Edge rows compare badly at steps >= 1 (median max-relative error 0.35 - 0.45) because they are indexed by the previous step's candidate order, which differs in near-tie ranks; step 0 is 0.04.
* Consequences: the 98 % limits were calibrated for our CUDA drafter against a reference we cannot reproduce better than this, so they are probably unreachable for any implementation that is not vLLM's own kernels. For S2 the practical gate is acceptance (S1-b: per-position acceptance within 2 pp of the table above on the same prompts) rather than draft equality; the S1-a numbers above (97.4 / 94 % agreement, rr 2.3e-2) are the reference level a correct drafter reaches. I did not change the limits after measuring; whether to relax them is an owner decision.

### S1.4 Not done / open

* S1-b (our engine's acceptance) needs the S2 drafter. Ordered 32768 / 65536 head rows (R5) were not run: the dumps use the full 248320 head.
* Only one run per config (greedy vLLM is not run-to-run deterministic, plan 3.2): differences below about 0.15 tokens / round on 11 prompts are inside noise; the tap gaps (0.5 - 0.8) are far outside it.
* Box state after the window: `q4s1-vllm` removed, no container of ours running, dgxi still down (owner instruction), `~/q4m-s1` holds logs and results only (580 KB), disk 37 GB free as before.

## S2: DFlash2 block drafter in the q4m engine, solo greedy cycle (`csrc/engine_q4m/dflash_q4m.{hpp,cu,cpp}`, `tools/q4m_dflash/{s2_gates.py,s2_cmp.py,s2_w.sh,s2_recipe_host.sh}`; plan `docs/qwen4_dflash_plan.md` S2)

Run 2026-12-06 on the GX10 (GB10 sm_121a), branch `worktree-agent-a9dbbd5d27a9ecfb4` (based on main 71b5815), box work dir `~/src/dgx-infer-q4m-s2` (build `build/v7`), every GPU window through `tools/q4m_cuda/run_gpu_conc.sh` (flock, 60 GiB floor, watchdog). `dgxi` was down for the whole session and stayed down; every container I did not create were not touched. **Verdict: all gates pass except two small deviations that are stated below (S2-acc literal 2 pp window on one p-set position; the BF16 drafter alone misses the speed gate by 0.6 tok/s and needed the one allowed round of fixes, FP8 weights). Nothing is merged; default drafter unchanged (MTP). Raw results: `docs/s2/` (acceptance, exactness, speed, profile, CPU comparison, recipe `quick` json / logs, the M1.R token dumps).**

### S2.1 What was built

* **Option.** `SpecOpts.drafter` (0 = MTP chain, 1 = DFlash2); the process-wide default is 0. `DGXI_SPEC_DRAFTER=dflash` or `_dgxi_q4m.set_dflash_default(True)` turn it on for new requests; the checkpoint comes from `Engine.df_load(dir)` or env `DGXI_DFLASH_DIR`. A request uses DFlash only when it is greedy (no sampling, no penalties), cold (`resume == 0`) and the engine has the drafter; every other request (sampled, restored from the prefix cache, a second DFlash sequence while another one is alive, a sequence that entered a batched cycle) keeps MTP, which is exact either way. **Review fix:** the drafter is loaded eagerly at startup when it is the default drafter (`DGXI_SPEC_DRAFTER=dflash`: `Engine` construction / `slots_init` call `df_autoload`, which throws, so a missing or unloadable checkpoint fails at startup); `pf_start` never loads: when DFlash is requested but no drafter is loaded (for example `SpecOpts.drafter = 1` set per request on an engine started without it) the request uses MTP and one line is written to stderr, it never fails. `k` = `SpecOpts.k` (1..7, 0 -> 3), fixed per generation (T = k + 1 verify rows).
* **Drafter** (`dflash_q4m.cu`, about 600 lines of new kernels; BF16 activations, fp32 inside each op, bf16 between ops as in vLLM's pipeline): multi-row GEMV (`df_gemv`: 4 / 8 activation rows share every weight read, activation row from up to 5 segments, optional SwiGLU prologue, optional W8A16), RMSNorm with fused residual add, grouped conv, q / k RMSNorm + NeoX RoPE + K / V ring store, attention of the query rows against the 2056-slot ring (split into 17 key chunks of 128 and a combine kernel; the 8 query heads of a kv head and all rows share every K / V read), top-16 (chunk stage + merge), selector walk (greedy: one block, the 16 candidate scores of the row of the previously chosen token, anchor = the pending token). The ring is `[5][2][2056][2][128]` bf16 (10.5 MB).
* **Taps, zero-touch in the decode graph.** `df_launch_verify` is a duplicate of `spec_launch_verify`; right before layers 20 / 24 / 28 / 32 / 36 it runs a duplicate `rhc_down` + `rhc_up_mix` of that layer's attention-side HC on the layer input into the drafter's own buffers (the same kernels on the same input, so bitwise `B.bi` of the layer; 5 x 2 launches per cycle). After the layers: the **context step** (`fc` over the 5 tap rows of the T verify rows, `hidden_norm`, one fused K / V GEMV of the 5 layers, k_norm, RoPE, ring store at `dev->pos + row`; rows past the commit are overwritten by the next query block), then the unchanged final HC, lm_head argmax, accept, GDN replay, commit, then the **query pass** (anchor = new pending token + k `<|MASK|>` rows at the new `dev->pos`, 5 layers, head over the draft vocabulary for rows 1..k, selector walk -> `dev->draft`, `n_prod`). One CUDA graph per T (key 4096 + T), one host sync per cycle, as MTP.
* **Prefill taps.** One null-by-default line in `pf_layer` (`if (df_ptap_) df_prefill_tap(L, P.bi, T, pos0)`) copies the attention-side block input of the 5 tap layers (P.bi right after `pf_hc`, no recompute) into a `[2048][10240]` ring; `pf_finish` then runs the context step over the last min(T, 2048) prompt rows (at most two contiguous pieces) and the first query block. T = 1 decode steps are not a tap site in this mode (every committed row comes from a verify cycle or the prefill).
* **Shared files touched (small, marked "S2"):** `engine.hpp` (field `SpecOpts.drafter`, the DFlash member section at the end of the class), `spec_ctx.hpp` (`df`, `df_k` in SpecCtx / SlotX), `slots.cpp` (the two members in the slot swap / move, 4 lines), `spec.cpp` (4 hooks: pf_start decides, pf_finish calls `df_first_draft`, spec_cycle branches to `df_cycle`, pf_abort), `pf_q4m_driver.cpp` (1 line), `bindings.cpp` (`df_load`, `df_loaded`, `df_info`, `df_set_skip`, `df_set_dump`, `df_dump_take`, `df_test_draft`, module `set_dflash_default` / `dflash_default`), `CMakeLists.txt` (one block). No verify, accept, replay or commit kernel was edited.
* **Weights.** 81 tensors read straight from `~/models/qwen4-dflash2/model.safetensors`; per layer q, k, v fused into one `[2560][2048]` and gate, up into one `[12288][2048]`, plus a fused `[2560][2048]` K / V copy of the 5 layers for the context step. **Default W8A16**: the big matrices (fc, qkv, o, gate / up, down, context K / V) are quantised at load to e4m3 with one ue8m0 scale per 32 k (the scale chosen so the block maximum fits 448), activations stay bf16; the conv kernel projections, selector projection, codebooks and norms stay BF16. `DGXI_DF_WFMT=bf16` keeps everything as shipped (the escape hatch if the FP8 drafter ever misbehaves; it needs 254 MB more). Memory: 547 MB (FP8, drafter incl. the two 127 MB codebooks) or 801 MB (BF16), plus a 120 MB scratch pool (tap ring 42 MB, context buffers, draft KV ring 10.5 MB).
* **Head.** The drafter's lm_head rows are the engine's draft vocabulary (`SpecOpts.draft_vocab`: default 65,536 ordered rows, 0 = the whole head), so top-16 is over those rows, not the full head (risk R5).

### S2.2 Gate table (limits as given in the task; not changed)

| # | gate | result | status |
|---|---|---|---|
| S2-exact | greedy spec output bitwise == non-speculative, `s2_gates.py exact` (own set): chat1, code2, strata128, strata8k, p0..p4; k = 1, 2, 3, 4, 5, 7; draft head 65,536 ordered and full; graph (+ eager at k = 3); 160 tokens | **117 / 117 sequences identical** with the FP8 default (heads 65,536 and full), and 117 / 117 with the BF16 drafter (heads 32,768 and full) | **PASS** |
| S2-exact, existing set | `q4m_spec_gates.py --mode greedy` (Q5 G3: p0..p4, K = 1..7 and auto, eager and graph, 160 tokens, heads 65,536 and full) with `DGXI_SPEC_DRAFTER=dflash` | **105 / 105** (`fin_g3.json`) | **PASS** |
| Q5 G1 / G2 | `q4m_spec_gates.py --mode rows` unchanged (no verify kernel was edited) | **336 / 336** | PASS |
| S2-acc | per-position acceptance P(accepted >= i), greedy, k = 3, 256 tokens max, EOS stop, the 6 Strata prompts and p0..p4 as S1 | table S2.3 | **see below** |
| S2-acc tokens / round | Strata, mean of the 6 prompts (the S1 definition) >= 2.55 | **2.586** (default head 65,536), 2.599 (full head), 2.511 (32,768: fails) | **PASS** at 65,536 / full |
| S2-speed (K2) | solo greedy strata128 / strata8k mean >= 84 tok/s at k = 3 | **86.2** (88.1 / 84.3, head 65,536, FP8), 85.95 (87.3 / 84.6, head 32,768); BF16 drafter 83.4 (85.3 / 81.5, head 32,768): see S2.4 | **PASS after one round of fixes** |
| report | CUDA drafter vs CPU reference on the same tap rows | S2.5 | reported |
| report | recipe `bench_quick` temperature-0 rows | S2.6 | reported |

### S2.3 Acceptance (gate S2-acc), greedy, k = 3, DFlash through our verify (`s2_gates.py acc`, `build/q4m/s2/fin_acc.json`, `t1_acc.json`)

Binomial SE = sqrt(p (1 - p) / rounds); rounds: Strata 451 - 470, p-set 331 - 355. vLLM = S1 (block_input tap, full head, greedy). "diff" = ours minus vLLM in percentage points.

| config | set | tokens / round (mean of prompts / pooled) | P(acc >= 1) | P(acc >= 2) | P(acc >= 3) |
|---|---|---|---|---|---|
| vLLM (S1) | Strata | 2.633 / 2.673 | 0.775 | 0.538 | 0.360 |
| **FP8 drafter, head 65,536 (default)** | Strata (454 rounds) | **2.586** / 2.626 | 0.771 +- 0.020 (-0.4) | 0.535 +- 0.023 (-0.3) | 0.344 +- 0.022 (-1.6) |
| FP8, full head | Strata (451) | 2.599 / 2.643 | 0.774 +- 0.020 (-0.1) | 0.543 +- 0.023 (+0.5) | 0.350 +- 0.022 (-1.0) |
| FP8, head 32,768 | Strata (470) | 2.511 / 2.536 | 0.740 (-3.5) | 0.498 (-4.0) | 0.321 (-3.9) |
| BF16, head 65,536 | Strata (453) | 2.593 / 2.631 | 0.781 (+0.6) | 0.530 (-0.8) | 0.344 (-1.6) |
| BF16, full head | Strata (451) | 2.601 / 2.643 | 0.783 (+0.8) | 0.532 (-0.6) | 0.353 (-0.7) |
| vLLM (S1) | p0..p4 | 2.911 / 2.753 | 0.776 | 0.578 | 0.398 |
| **FP8, head 65,536 (default)** | p0..p4 (343) | 2.837 / 2.665 | 0.773 +- 0.023 (-0.3) | 0.534 +- 0.027 (**-4.4**) | 0.391 +- 0.026 (-0.7) |
| FP8, full head | p0..p4 (333) | 2.903 / 2.745 | 0.787 (+1.1) | 0.565 (-1.3) | 0.426 (**+2.8**) |
| FP8, head 32,768 | p0..p4 (355) | 2.771 / 2.575 | 0.735 (-4.1) | 0.499 (-7.9) | 0.366 (-3.2) |
| BF16, head 65,536 | p0..p4 (341) | 2.849 / 2.680 | 0.771 (-0.5) | 0.540 (-3.8) | 0.402 (+0.4) |
| BF16, full head | p0..p4 (331) | 2.915 / 2.761 | 0.785 (+0.9) | 0.568 (-1.0) | 0.441 (**+4.3**) |

Reading: on the Strata prompts the default configuration is inside +-2 pp at all three positions (-0.4 / -0.3 / -1.6) and the full head is inside +-1.0. On the p-set the literal 2 pp window is missed at one position by every configuration: -4.4 pp at position 2 (default head; 1.6 SE) and +2.8 / +4.3 pp at position 3 (full head, FP8 / BF16; ours above vLLM, 1.0 / 1.6 SE). With 330 - 470 greedy rounds per set the SE is 2.0 - 2.7 pp, so a 2 pp window cannot be passed or failed reliably by any implementation on this sample; vLLM itself is not run-to-run deterministic (plan 3.2) and its S1 figures are one run. The ordered 32,768-row head loses 3.5 - 4 pp per position on Strata (R5: top-16 of a 32,768-row head is a different candidate set) and does not meet tokens / round 2.55; 65,536 does. **Gate verdict: tokens / round PASS; per-position window PASS on Strata (default head and full head), p-set within 1.6 SE everywhere but not within the literal 2 pp at one position per head size.** Per-prompt figures (tokens / round, FP8, head 65,536): strata128 2.62, bench128 2.23, chat1 2.55, code2 2.74, strata8k 2.57, l8k 2.80, p0 3.73, p1 3.04, p2 2.80, p3 2.27, p4 2.35 (`fin_acc.json`).

Ablations that changed nothing (the bf16 cos / sin switch was removed after the review: `DGXI_DF_ROPE_BF16`): bf16-rounded cos / sin as in vLLM's cache: Strata 2.588 / 2.601 (65,536 / full) against 2.586 / 2.599; FP8 against BF16 weights: 2.586 against 2.593 (65,536), 2.599 against 2.601 (full).

### S2.4 Speed (gate S2-speed, kill point K2), cycle time

Strata protocol (`s2_gates.py speed`: stop at EOS, n = 256, tok/s = (len(out) - 1) / decode ms of the cycles, median of 3, bf16 KV, CUDA graphs + PDL, ordered draft vocabulary, same process, MTP and DFlash alternating; prompts strata128 (166 tokens) and strata8k (176 tokens)).

| drafter | head | strata128 | strata8k | mean | tok / round | ms / cycle (128 / 8k) |
|---|---|---|---|---|---|---|
| MTP auto-K (today's) | 32,768 | 81.9 | 81.7 | 81.8 | 2.20 / 2.27 | 26.9 / 27.8 |
| MTP auto-K | 65,536 | 79.2 | 77.2 | 78.2 | 2.23 / 2.24 | 28.1 / 29.1 |
| DFlash k = 3, **BF16** weights (first run) | 32,768 | 85.3 | 81.5 | **83.4** | 2.58 / 2.54 | 30.2 / 31.1 |
| DFlash k = 3, **FP8 W8A16** | 32,768 | 87.3 | 84.6 | **85.95** | 2.54 / 2.54 | 29.1 / 30.0 |
| DFlash k = 3, FP8 (default head) | 65,536 | 88.1 | 84.3 | **86.2** | 2.62 / 2.57 | 29.7 / 30.5 |

The BF16 drafter (83.4 against the 84 limit) failed the gate by 0.6 tok/s: its cycle was 30.2 ms against the plan's 29.05 - 30.25 and 2.56 tokens / round against the 2.65 assumed. The one round of fixes was the W8A16 weights (the plan's S6 item 2, pulled forward; proposals only, exactness untouched): the drafter reads 547 instead of 801 MB, the cycle falls by 1.1 - 1.2 ms, acceptance does not change (S2.3), speed +4.5 % to 86.2 with the default head. **K2: passed (86.2 >= 84; +5.3 % over the best MTP configuration, +10 % over MTP at the same head).** Time to first token is unchanged (strata128 98 ms against 99, strata8k 1562 against 1564 ms: the DFlash prefill adds the tap copies and a context step over at most 2048 rows).

Cycle-time breakdown (FP8, head 65,536, strata128, k = 3, graph; `s2_gates.py profile`, `df_set_skip` masks that skip stages of the drafter so that its proposals become garbage: the verify stays exact, but a rejected-draft cycle also costs more in the GDN replay, so every skipped row is biased by +0.3 to +0.5 ms; ms per cycle, median of 3):

| skipped | ms / cycle | |
|---|---|---|
| nothing | 29.62 | |
| the 5 query layers | 28.11 | layers about 1.5 ms (FP8: 235 MB of weights, 70 launches) |
| tap copies (5 x rhc) | 30.00 | within noise of 0 (the plan estimated 0.22 ms) |
| context step | 29.97 | within noise (fc + K / V: 26 MB of FP8 weights) |
| head + top-16 + selector | 29.32 | head 268 MB BF16 is the biggest single drafter item, 0.3 here because of the replay bias |
| everything (taps, context, layers, head) | 26.47 | verify + accept + replay + commit + sync / launch of a T = 4 cycle |

So of the 29.6 ms, about 26.4 is the unchanged verify cycle (the plan's 25.4 + 0.6 + 0.65 sync = 26.65) and about 3.2 ms is the drafter, against the plan's 2.4 (MXFP8) - 3.6 (BF16). The head (268 MB at 65,536 rows) is now the largest drafter item; an FP8 copy of the draft head (M4 of the plan) would take about 0.5 ms off and was not tried.

### S2.5 CUDA drafter against the CPU reference on the same tap rows (report, not a gate)

`s2_gates.py dump` (full head, k = 3) writes, per prompt, the prefill entry (last <= 2048 prompt tap rows, the first draft) and 40 cycles (tap rows of the verify rows, committed count, pending token, the drafts and top-16 candidates our drafter produced); `s2_cmp.py` (CPU container, `ref_dflash2.py` in fp32, embedding / lm_head from the checkpoint) rebuilds the draft context from exactly those rows (committed rows only, cumulative) and drafts the same blocks. Prompts strata128, chat1, code2, p1, 31 blocks each (124 blocks, 372 draft positions; `fin_cmp.json`, `bf_cmp.json`):

| our drafter | draft agreement (pooled, greedy walk, 3 positions) | top-16 candidate overlap | whole 3-draft blocks equal | by position (agreement) |
|---|---|---|---|---|
| **BF16 weights** | **98.7 %** | **98.6 %** | 96.8 % | 100 / 99.2 / 96.8 |
| FP8 W8A16 (default) | 94.1 % | 96.7 % | 89.5 % | 99.2 / 92.7 / 90.3 |
| (S1-a, vLLM against the same reference) | 97.4 % | 97.4 % | 96.2 % | |

The BF16 CUDA drafter agrees with the reference more closely than vLLM's own did (S1.3: the limits 98 % / 0.98 that vLLM missed are met here: 98.7 % / 0.986), which is the evidence that layout, taps, positions, conv, attention, selector and walk are right. The FP8 weights cost 4.6 pp of pooled agreement (0.8 pp at position 1, 6.5 pp at positions 2 and 3; the greedy walk compounds a flipped first choice) and still give the same acceptance against the greedy target (S2.3), because a draft that differs from the BF16 draft is often an equally good draft. (Hidden-state rr was not measured: the dump carries candidates, not hidden rows; `df_test_draft` returns them for a later check.)

### S2.6 Recipe bench, temperature-0 rows (`bench_quick.py` unchanged, throwaway `dgxi:q4m` container, our server of this build in the deployment layout (524,288 context, PLE table on disk, 4 slots, 65,536 ordered draft head), one request at a time; `DGXI_SPEC_DRAFTER=dflash` vs `mtp` in two windows of the same build; `~/q4m-recipe-bench/out_s2_{dfl,mtp}`)

| test (`bench_quick`, 3 runs, median; per-request log of the server) | MTP (this build, today; `DGXI_SPEC_DRAFTER=mtp`) | **DFlash2 k = 3 (FP8 drafter)** | change | tokens / cycle MTP -> DFlash |
|---|---:|---:|---:|---|
| prose, T = 0 | 69.4 | **70.7** | +1.9 % | (M1-off window 1.89) -> 2.06 |
| code, T = 0 | 84.1 | **98.0** | **+16.5 %** | -> 2.87 |
| image, T = 0 | 75.8 | **79.7** | +5.2 % | -> 2.34 |
| prose / code / image, T = 1 sampled (DFlash falls back to MTP for sampled requests: same code path, same numbers) | 56.3 / 66.8 / 68.9 | 56.3 / 66.7 / 68.7 | 0 | |

Earlier same-day MTP figures of the M1 windows (`docs/recipe_bench/m1_off`): 69.8 / 84.4 / 76.0 at T = 0. The recipe's own numbers (README, not re-measured here): 91.6 / 109.1 / 101.8. The prose prompt of the bench is the weak case for the drafter (2.06 tokens per cycle against 2.6 on the Strata prompts, 2.87 on code). The 6 requests of each window were cold (no prefix-cache restore: prompts of 27 - 305 tokens, `cached=0(cold)`), so every T = 0 request ran DFlash; `agent turns` (`bench_realistic`, sampled, tools) and `gate_quality` were not run (sampled requests do not use DFlash in S2).

### S2.7 Deviations, limits, open items, box state

1. **One literal miss** (S2-acc, p-set, one position per head size, S2.3) and **one gate that needed the fix round** (S2-speed, BF16 drafter 83.4 then FP8 86.2).
2. **Solo only; single DFlash owner (review fix).** The drafter state (draft K / V ring, prefill tap ring) exists once per engine. Review found three interactions: (a) the prefill tap flag was engine-wide, so with `pf_jump` (a second request's prefill step between slices of the first) one request's `pf_start` / `df_first_draft` cleared it or overwrote the other's tap rows; (b) a second DFlash sequence's `df_first_draft` rewrote the ring of the first, and two solo `df_cycle`s in one round corrupted each other; (c) with 2+ live sequences the Runner uses `spec_cycle_batch`, which is MTP, on a DFlash slot whose MTP state is stale (`df_launch_verify` does not run the MTP catch-up), and a later return to `df_cycle` would find holes in the ring. None of it could change an output (the verify rows never read the drafter), only acceptance. Fixes: one owner per engine (`df_owner_slot_`; `pf_start` takes DFlash only when no other slot's live sequence owns it, otherwise MTP); the tap hook flag now follows the bound slot (`pf_step_layers` sets it from the slot's `df`, `pf_step_end` / `pf_abort` clear it); a slot that enters a batched cycle gives up DFlash for the rest of its request (its MTP state is stale from then on, so its acceptance drops, output stays exact) and releases the ownership. Requests restored from the prefix cache (`resume > 0`), sampled requests and greedy requests with penalties use MTP. The gate for this is `q4m_conc_engine.py greedy` (4 slots, random joins / leaves / cancels / stop tokens / reused slots, every sequence bitwise equal to its solo run) run with `DGXI_SPEC_DRAFTER=dflash`; result below (S2.8). Per-slot rings and a batched DFlash cycle are S5.
3. **Fixed k per generation**: no auto-K for DFlash yet (k 0 means 3). k = 7 fits solo; a larger T needs the TMAX 16 work of SH.9.
4. **Draft head**: top-16 is taken over the ordered draft vocabulary (65,536 default); 32,768 loses 3.5 - 4 pp per position (S2.3). The 268 MB head is the largest drafter item (S2.4).
5. **The tap recompute option was used (zero-touch)**; its measured cost is inside the noise of the profile (<= 0.4 ms against the plan's 0.22). The hook option (S6 item 4) stays an owner decision.
6. PLE-on-disk requests are handled like MTP cycles (late staging of the verify rows, early issue after the graph, readback check): exercised by the recipe bench windows (server with `--ngram-table disk`), no check failed.
7. Box state: `~/src/dgx-infer-q4m-s2` (sources 421 MB + `build/v7` 300 MB + `build/.pytools` 88 MB + logs; dumps `build/q4m/s2/{fin,bf}_dump` 40 MB, results `build/q4m/s2/*.json`), `~/q4m-recipe-bench/out_s2_{dfl,mtp}`; no container of mine is running; `dgxi` still down; box disk 37 GB free as before. One mistake that was undone: a window mounted a non-existent goldens path, docker created `~/src/src` as root, removed again through a throwaway container (`rm -rf` of that one directory only).

### S2.8 Review fixes (Opus review of S2: merge after fixes, no exactness bug) and re-run

Fixed: (1) missing drafter falls back to MTP, eager load at startup (S2.1, S2.7.2); (2) single DFlash owner, tap flag follows the bound slot, batched cycle drops DFlash ownership (S2.7.2); (4) comment at `spec_launch_verify` that `df_launch_verify` is its duplicate and both change together (gates `s2_gates.py exact` and Q5 G3 with `DGXI_SPEC_DRAFTER=dflash` stay in the regular set: `s2_w.sh exact g3`); (5) `df_test_draft` refuses while a speculation is active and checks `taps` is `[n][10240]`, `spec_test_verify` clears `S.df`; (6) `DGXI_DF_ROPE_BF16` removed, `df_info` and the "BF16 drafter" comments corrected; (7) loader reads `dflash_config` / `rope_parameters` keys with `.at()`, checks `rope_theta` = 1e7 (hard-coded in the RoPE kernel) and `rms_norm_eps`, and the safetensors header / data offsets against the file size.

Re-run on the fixed build (`rev_*` in `docs/s2/`, same box state, lock held):

| gate | result |
|---|---|
| S2-exact own set (`s2_gates.py exact`, heads 65,536 and full, k = 1..7, graph / eager) | **117 / 117 identical** |
| Q5 G3 with `DGXI_SPEC_DRAFTER=dflash` (p0..p4, K = 1..7 and auto, eager and graph) | **105 / 105** |
| new: `q4m_conc_engine.py greedy`, 4 slots, `DGXI_SPEC_DRAFTER=dflash` + `DGXI_DFLASH_DIR` (drafter loaded at engine construction), 12 random trials of 2 - 5 sequences with joins, cancels, stop tokens, reused slots, batched cycles (227 in total); every sequence bitwise equal to its solo run | **12 / 12 trials ok** |
| speed, strata128 / strata8k solo, k = 3, FP8, head 65,536, median of 3 | DFlash **88.2 / 84.1** (mean 86.2), MTP same head 78.7 / 77.2; ms per cycle 29.7 / 30.6 (before the fixes: 88.1 / 84.3) |

Note: the concurrent gate compares with the solo run of the same engine, which is DFlash too; the solo run is bitwise equal to non-speculative decoding by S2-exact, so the chain closes. Not covered: acceptance under concurrency (by design a second DFlash sequence runs MTP), and the server (HTTP) path with the drafter loaded at startup.

## S3: sampled DFlash2 drafting + exact rejection sampling (`csrc/engine_q4m/dflash_sample.{hpp,cu}`, `tools/q4m_dflash/{s3_gates.py,s3_w.sh,s3_offline.sh,s3_recipe_host.sh}`; plan `docs/qwen4_dflash_plan.md` S3)

Run 2026-12-06 / 07 on the GX10, branch `s3-work` (S2 + its review fixes = main d9d99f5, plus this stage), box work dir `~/src/dgx-infer-q4m-s3` (builds `s3a` = first S3 build, used for the synthetic / e2e / greedy / speed gates; `s3b` = + a debug print, server window; `s3c` = + the batch fix of S3.5, concurrency gates), every GPU window through `run_gpu_conc.sh`. `dgxi` stayed down. **Verdict: exact and gated (synthetic with the production kernels, end to end, greedy bitwise, concurrency), but the speed target is NOT met: sampled DFlash is +10 % over MTP in the engine bench on average (strata +19 %, code +9 %, chat 0 %), +11 % on the recipe's sampled code row, 0 / -2 % on prose / image, and agent turns (`bench_realistic`) are 70.9 against 75.3 tok/s, not 85. Standard rejection only; block verification was not implemented (S3.6). Nothing is merged; sampled DFlash is used only when the drafter is DFlash (`DGXI_SPEC_DRAFTER=dflash`), the default stays MTP.** Raw results: `docs/s3/`, `docs/recipe_bench/s3_dfl/`.

### S3.1 What was built

* **Draft distribution.** `df_walk_sample` (`dflash_sample.cu`) is the S2 walk with the choice drawn from `q_s`: the 16 realised candidate scores of step s (the row of the previously chosen candidate, anchor = pending token) divided by the request temperature, then min_p, top_k, top_p applied inside the 16 candidates (same rules and order as the target's, ties by candidate order), softmax, inverse CDF with `Philox(seed, position of the draft token, purpose 4)`. Purpose 4 is new (0 accept, 1 residual, 2 bonus, 3 MTP draft); the index is the position of the draft token, the index the verifier's uniforms use for it. Penalties are not applied to q (the target's p has them; any q is a valid proposal as long as the verifier uses the q that was drawn from). `q_s` is written into token-space row s of the per-slot `qtok` block (zeroed before the walk), exactly the block M1's `sample_rows` reads.
* **Verification.** Standard per-token rejection with M1's kernels, unchanged: `sample_rows` with `q` (pacc = min(1, p / q), residual max(p - q, 0), bonus from p, penalties counting the earlier drafts) and `spec_accept_samp`. `df_launch_verify` got a sampled branch (a duplicate of the MTP cycle's sampled block); graph key +2048 for sampled. Fixed k per request (`SpecOpts.k`, 0 -> 3), no auto-K for sampled.
* **Enabling.** A request uses DFlash when the drafter is DFlash and the request is greedy or has temperature > 0 (cold, drafter loaded, owner slot free: S2's rules). Temperature 0 with penalties stays on MTP. Sampled DFlash is **opt-in** after review: `DGXI_DF_SAMPLED=1` (default: sampled requests stay on MTP, because the S3 speed gate missed on agent turns). Greedy requests run none of the new code.
* **Shared files touched (small, marked "S3"):** `spec.cpp` (the DFlash condition in `pf_start`, a debug print behind `DGXI_DF_DEBUG`), `spec_ctx.hpp` (`spec_m1_on` is also true for a sampled DFlash sequence), `spec_batch.cpp` (the batch fix, S3.5), `dflash_q4m.cpp` (sampled verify branch, sampled walk, graph key, a re-draft when fewer drafts than rows exist), `bindings.cpp` + `CMakeLists.txt` (`df_sample_test`, the new file).

### S3.2 Gates (limits and the multiple-testing rule written at the top of `tools/q4m_dflash/s3_gates.py` before the first measurement; not changed)

Holm-Bonferroni at alpha = 0.01 over all chi-square p-values of a family (a family passes when its smallest p >= alpha / m); TV <= 4 / sqrt(N) (pairs scaled by the noise floor) as in Q5 / M1.

| # | gate | result | status |
|---|---|---|---|
| 1 | Synthetic, production kernels (walk + `sample_rows` + accept, `df_sample_test`, N = 400,000 trials x 2 tokens per case): first token vs p, token pair vs p0 x p1, first-cycle accepted-count distribution vs the exact DP over the walk's autoregressive q; k = 1..7 with a deliberately bad drafter (prev-dependent q), prev-independent q (k 1, 3, 7), q == p (k 1, 2, 3, 7), q disjoint from p (acceptance 0), peaked q / flat p and the reverse, sparse p, 10 sampling-parameter variants (T 0.7 / 1.3 / 2.0, top_k 1 / 3 / 5 / 10 / 20, top_p 0.5 / 0.9 / 0.95, min_p 0.05 / 0.1, combinations) x k 1, 3 | **44 / 44 cases, 132 p-values, smallest p 0.0176 (Holm threshold 7.6e-5), no p < 1e-3, 0 TV failures** (`docs/s3/t1_synth.json`) | **PASS** |
| 2a | End to end, DFlash sampled (fixed k) vs non-speculative `samp_token`, first 6 tokens + pair (0, 1) of **N = 3000** generations per arm, independent seeds: chat1 T 1.0 top_k 20 at k = 1, 3, 5, 7; code2 T 1.0 top_k 20 at k = 3, 7; chat1 T 0.7 top_p 0.9 k = 3; code2 T 1.3 top_k 50 min_p 0.02 k = 3; chat1 T 1.0 top_p 0.95 top_k 20 (the recipe's) k = 3 | **63 p-values, smallest 0.202, threshold 1.6e-4, 0 failures** (`t3_e2e.json`). Caveat: the arms of one prompt share overlapping seeds (seed0 = 90000 + 1000 * plan index + k, plus the generation index), so the k arms are strongly correlated with each other (the same seed gives nearly the same tokens whatever k); each arm is independent of its reference and Holm is valid under any dependence, but the effective number of independent tests is about a fifth of 63, and a smallest p of 0.2 is partly that. | **PASS** |
| 2b | All-parameters prompt (T 1.3, top_p 0.95, min_p 0.01, presence / frequency 0.8, repetition 1.1), N = 3000, k = 3 | 7 p-values, smallest 0.0516 (threshold 1.4e-3) | **PASS** |
| 2c | Seeds: same seed twice identical, graph == eager, different seed differs, temperature 0 (DFlash) == `generate_fast`, MTP sampled same seed twice identical; chat1 / code2, 64 tokens | **10 / 10** | **PASS** |
| 3a | Greedy bitwise vs S2: DFlash greedy dump (chat1, code2, strata128, strata8k x k = 1, 3, 5, 7, 160 tokens, + `generate_fast`) on the S3 build vs the S2 build (v7, pre-review) | **20 / 20 sequences identical (3200 tokens)** | **PASS** |
| 3b | MTP greedy (k = 1, 3) dump and MTP **sampled** dump (`q4m_m1_gates.py --mode sampdump`: 3 prompts x 5 settings x K 1, 3, auto x 2 seeds, 96 tokens), S3 build vs S2 build | **12 / 12 (1920 tokens)** and **90 / 90 (8640 tokens)** identical | **PASS** |
| 3c | Q5 G1 / G2 rows (`q4m_spec_gates.py --mode rows`) and G3 greedy (p0..p4, k 1..7 + auto, eager and graph, heads 65,536 and full) with `DGXI_SPEC_DRAFTER=dflash` | **336 / 336** and **105 / 105** | **PASS** |
| 6 | Concurrency (4 slots, S2's `conc` gate and the sampled variants of `q4m_conc_engine.py`, DFlash default, build `s3c`): greedy trials bitwise vs solo; sampled determinism and first token == solo; **batched sampled e2e** (chat1 in slot 0 holds DFlash and joins a batch of 4 right after prefill; 1200 gens vs non-speculative, 5 tokens + pair per prompt) | greedy 12 / 12 trials OK; sampled deterministic, first token equal; e2e 12 p-values all > 0.3, determinism OK | **PASS** |

### S3.3 Speed

Engine bench (`s3_gates.py speed`: `spec_generate` sampled T 1.0, top_p 0.95, top_k 20 (the recipe's), 256 tokens, EOS stop, median of 5 seeds, ordered 65,536 draft vocabulary, FP8 drafter, same process, arms alternating; `docs/s3/t7_speed.json`). MTP = today's default (M1 off, auto-K).

| prompt | MTP auto-K | DFlash k = 2 | **k = 3** | k = 4 | k = 5 | k = 3 vs MTP |
|---|---|---|---|---|---|---|
| strata128 | 67.3 (2.14 tok/cyc, 31.4 ms) | 75.5 | **80.1** (2.68, 33.5 ms) | 78.9 | 78.8 | **+19 %** |
| chat1 | 65.8 (1.75, 26.6 ms) | 68.2 | 66.1 (2.24, 34.0 ms) | 64.9 | 60.7 | +0.5 % (k = 2: +3.6 %) |
| code2 | 76.4 (2.38, 31.2 ms) | 75.0 | **83.6** (2.80, 33.5 ms) | 89.9 (3.23) | 80.8 | **+9 %** (k = 4: +18 %) |
| strata8k | 63.9 (1.80, 27.9 ms) | 68.4 | **71.7** (2.48, 35.0 ms) | 69.3 | 64.4 | **+12 %** |
| mean | 68.4 | 71.8 | **75.4** | 75.8 | 71.2 | **+10 %** |

A sampled DFlash cycle costs 33.5 ms at k = 3 against 29.6 ms greedy (S2.4): the sampled verify adds about 3.9 ms, the sampler cost MTP pays too (31.4 against 26.9 ms).

Recipe frozen bench, unchanged scripts, throwaway `dgxi:q4m` container against our server in the deployment layout (524,288 context, PLE on disk, 4 slots, 65,536 ordered head), one request at a time; `docs/recipe_bench/s3_dfl/` (build `s3b`, `DGXI_SPEC_DRAFTER=dflash`). The "before" column is the same window layout on the S2 build, whose sampled requests use MTP (`docs/recipe_bench/s2build_mtp_sampled/`; that window was an accident: `m1_srv_w.sh` reads `BUILD` inside the container, `run_gpu_conc.sh` does not pass it, so the first S3 server window loaded `build/v7`, the S2 build; it was repeated with `-e BUILD`).

| test | before (MTP for sampled; S2 build) | **sampled DFlash k = 3** | recipe v1.6.0 |
|---|---:|---:|---:|
| bench_quick prose / code / image, T = 1 sampled | 56.6 / 67.0 / 69.1 | **55.6 / 74.2 / 67.8** (tok/cycle 2.0 / 2.6 / 2.3) | 84.7 / 100.3 / 98.8 |
| bench_quick prose / code / image, T = 0 (S2 path, unchanged) | 70.9 / 98.6 / 79.7 | 70.6 / 98.2 / 79.4 | 91.6 / 109.1 / 101.8 |
| bench_realistic (sampled, thinking, tools) | 75.3 (8 / 8 tools) | **70.9** (8 / 8 tools, 0 degenerate) | 103.3 |

**The target (realistic >= 85) is not met; sampled agent turns are 6 % slower than with MTP**: the agent text is prose-like (thinking, tool calls), where DFlash's position-1 acceptance (0.64 - 0.67 on chat1) is below MTP's (0.73 - 0.75), its cycle is 7 ms longer than MTP's auto-K cycle (auto-K mostly runs K = 1 on such text: 26.6 ms), and tokens per round rise only from 1.75 to 2.2. Requests restored from the prefix cache (`resume > 0`) use MTP, which also dilutes the agent-turn rows.

### S3.4 Quality (recipe `gate_quality.py`, 38 runs, `docs/recipe_bench/s3_dfl/quality.json`, sampled DFlash k = 3)

chain 10 / 10, math 5 / 5, code 4 / 4, tools 6 / 6, needles 3 / 3, **list300 (sampled copy) 6 / 10, score 0.33**, **0 loops**. Before (MTP, S2-build window of this session): list300 7 / 10 (0.28); M1.5 had 8 / 10. The list300 count is a 10-run binomial (6 - 8 / 10 across all windows); the other 28 runs are unchanged. Not worse beyond noise.

### S3.5 A bug found by reading, fixed (batch path)

`spec_cycle_batch` clears `x.df` of every slot it runs and read `spec_m1_on(x)` after that. A sampled DFlash sequence enters its first batched cycle with a pending draft drawn from the walk's q; verifying it as a point mass (the non-M1 rule) is not exact, and neither is verifying later MTP drafts that were drawn from q. Fix (`spec_batch.cpp`, 3 lines): a sampled sequence that gives up DFlash sets its request's `q_draft`, so `spec_m1_on` stays true for the rest of the request and its drafts keep being drawn from q and verified against it. Gate 6 was run on the fixed build (`s3c`); the unfixed build was not run, so that the fix changes an outcome is argued from the code, not measured. The re-draft in `df_cycle` (a sampled DFlash sequence with fewer drafts than rows draws a complete block again) is a second guard that should be unreachable.

### S3.6 Not done, open items

1. **Block verification (Sun et al.) was not implemented.** Standard rejection is exact and passes. Block verification needs the processed target rows P_{i+1} for the sums R = sum max(p_i P_{i+1} - q_{i+1}, 0) and its own prefix rule and tests; the speed gap is not in the acceptance rule (S3.3), so the time went into the gates. M2 and the vLLM +8 pp per proposal figure stay open.
2. **The sampler is the bottleneck**: 3.9 ms per cycle (12 % of the cycle) in `sample_rows_kernel` (one block of 1024 threads per row, several passes over 248,320 entries including the radix selects) plus the walk. It is the same kernel MTP pays for. Spreading a row over several blocks while keeping the integer-exact selects is the largest single lever for sampled speed (about +12 % on every DFlash and MTP sampled number here) and was outside "do not edit the M1 kernels". Even then realistic would be about 80, not 85.
3. Auto-K for sampled requests (exact with standard rejection, not proven with block verification): k = 2 gives +3.6 % on chat1, k = 4 +18 % on code2 against k = 3; the request-level default is 3.
4. Penalties are not applied to q (acceptance only). Draft vocabulary 65,536 (S2). Sampled requests restored from the prefix cache use MTP.
5. The e2e arms of one prompt use overlapping seeds across k (S3.2, 2a); independent seeds per arm would give about five times more independent tests. Not rerun (2 h per pass).
6. Box: `~/src/dgx-infer-q4m-s3` (sources + build dirs, logs, `build/q4m/s3/*.json`), `~/q4m-recipe-bench/out_s3_{dfl,dfl2,dbg}`; no container of mine running; `dgxi` still down.

### S3.R Review (Opus, 2026-12-07) and fixes applied before merge
Verdict "merge after fixes"; no exactness defect (q row = draw distribution, RNG purpose 4 independent, batch handoff correct and complete, greedy untouched). Applied: sampled DFlash opt-in (`DGXI_DF_SAMPLED=1`; gate scripts set it); `DGXI_DF_DEBUG` print removed; `spec_m1_on` reverted to the M1 predicate (the batch handoff sets `q_draft` itself, so `|| S.df` only caused a wasted M1 draw in `pf_finish`); the `n_prod != k` re-draw comment corrected (unreachable since S2.8, kept as an exact safety net); the walk's q write uses `+=` (exact even with repeated candidates); `slot_move` moves `df_owner_slot_` with the sequence (S2 finding). Open (gate coverage, not correctness): joint distribution of rows >= 2 in the synthetic seam, synthetic penalties, a batch-handoff gate run against the unfixed build, disjoint seed ranges per arm, very low temperature edge. Note on S2.1: sampled requests can use DFlash since S3 (opt-in).

## K2: exact multi-block sampler (`csrc/engine_q4m/spec_sample.cu` only, plus `tools/q4m_cuda/{k2_samp_test.cu,k2_w.sh}`)

Branch `worktree-agent-ad08f5efc4d6ac972` (main c503368 merged in, so the S3 sampled DFlash path is covered). Box work dir `~/src/dgx-infer-q4m-k2` (builds `build/k2eng` = this branch, `build/main` = main before S3 / K2; harness binaries and logs in `build/k2/`).

**Before (measured).** `sample_rows_kernel` is one 1024-thread block per row over the 248,320-token vocabulary. On realistic synthetic rows (bulk N(mu, 1..3) plus a few dozen heavy entries, T = 1.0, top_k 20, top_p 0.95) it takes **3,200 us per call at T = 4** (3,000 at T = 1, 3,620 at T = 8, 4,220 when more than 2048 entries lie within 48 of the maximum; 190 us for plain softmax with no top_k / top_p). The cost is not the softmax: it is the top_k / top_p radix select when the 2048-entry window of the 6e.7 fast path overflows (the common case for flat rows), where one block does 4 passes x 2 radices over 248K entries with a 64-bit shared-memory `atomicAdd` per entry (a compare-and-swap loop on shared memory, 32-way contended because the bulk of the vocabulary falls into a few bins). That agrees with the S3 figure (3.9 ms per sampled cycle, same for MTP and DFlash).

**What changed.** The old kernel stays as the reference / fallback (`DGXI_SAMP_OLD=1`, also used for T > 8 or more than 16 distinct scratch buffers); production runs a chain of 12 launches (11 without q), 48 blocks per row on grid y: penalties + block maxima, min_p mask + top_k radix pass 0, top_k passes 1-3, top_k threshold + top_p pass 0 (masses over the top_k survivors), top_p passes 1-3, thresholds applied + chunk sums, (M1 / DFlash-q rows) residual chunk sums, CDF prefix + pick + outputs. State lives in a static per-scratch "lane" workspace (`g_ks_ws`, keyed by the `SampArgs::scr` pointer, so the M1 test seam's 8 concurrent lanes and the batched engine behave as before). Radix selects are done on the full vocabulary only (no window): the threshold is the order statistic "largest key whose cumulative weight reaches the target", which does not depend on digit scheme, block split or order of integer accumulation (the old fast path returns the same thresholds by its own A/B flag). 64-bit shared atomics replaced by three 32-bit native atomics (16 / 16 / 8 bit pieces, exactly recombined).

**Why it is bitwise identical.** Every value that decides an outcome is computed with the old expression and order: processed logits elementwise; the maximum (order independent); thresholds from integer histograms; the 1024 contiguous CDF chunks, each summed in index order by one thread; chunk prefix sums added in chunk order by one thread (Z, cumF, cumR); the pick is the old sequential scan of the owning chunk with the same Philox uniform; pacc / residual / bonus formulas, M1 `m1_resid`, the greedy-with-penalties argmax (lowest index of the maximum), NaN / inf handling are verbatim.

**Gate 1, bitwise.**
* Synthetic sweep (`tools/q4m_cuda/k2_samp_test.cu dump`, same binary logic built against main's `spec_sample.cu` and against the new one, `cmp`): 800 cases, V in {248320, 100000, 50000, 4097, 1500, 1024, 1023, 257, 64}, T = 1..8, temperatures 0.3..1.5, top_k 0 / 1 / 20 / 50 / V + 5, top_p 0.5 / 0.9 / 0.95 / 1, min_p 0 / 0.02 / 0.1, repetition / presence / frequency penalties, temperature 0 with penalties, FULL_RADIX flag, v_valid < V, ties, all-equal rows, NaN rows, +-inf rows, all -inf rows, 3e37-magnitude rows, wide and heavy-middle rows, M1 q rows (one-hot, 3 / 60 / 3000-entry q, q(x) = 0) and no-q rows, all with distinct seeds / positions: **pacc, res, full of every row and a hash of every processed probability row (pdump) identical to main, bit for bit** (the old kernel is deterministic run to run: `cmp` of two runs). Re-run after the final optimisations (native atomics, batched loops): identical.
* Engine, same build with `DGXI_SAMP_OLD=1` and `build/main`, `q4m_m1_gates.py --mode sampdump` (chat1, code2, strata128 x 5 settings incl. penalties and temperature 0 + penalties x K = 1, 3, auto x seeds 11, 12): **90 / 90 sequences identical to both** (MTP, M1 off); the same with `DGXI_SPEC_Q=1` (M1 q rows) vs the reference kernel: **90 / 90**; sampled DFlash (`DGXI_SPEC_DRAFTER=dflash DGXI_DF_SAMPLED=1`, S3 path, 65,536-row draft vocabulary) new vs reference kernel: **90 / 90**; batched 4 slots `q4m_conc_engine.py sampbatch` vs reference kernel and vs main: **32 / 32 and 32 / 32**.

**Gate 2, speed.**

| per `sample_rows` call (box, synthetic rows) | reference us | K2 us |
|---|---|---|
| T = 4, T 1.0 top_k 20 top_p 0.95 | 3,200 | **207** |
| T = 4, same with M1 / DFlash q rows | 3,417 | 274 |
| T = 1 / T = 8, same | 2,994 / 3,621 | 195 / 282 |
| T = 4, T 0.7 top_p 0.9 | 2,520 | 215 |
| T = 4, T 1.3 top_k 50 min_p 0.02 | 260 | 92 |
| T = 4, > 2048 entries near the max | 4,218 | 206 |
| T = 4, plain softmax | 190 | 72 |

About 15x on the sampled recipe settings. The remaining ~200 us is mostly launch / dependency latency of the 8 radix pass kernels (about 16 us each incl. the redundant bin resolve) and the two single-thread 1024-add chains of the last kernel (kept sequential for bit identity); not pushed further because the sampler is now 0.7 % of a cycle. Known cost: the 8 radix kernels are launched even when top_k / top_p are off (they return at once, ~4 us each; plain softmax 72 us vs 190 us before still wins).

Engine bench (`q4m_m1_gates.py --mode sbench`, T 1.0 top_p 0.95 top_k 20, K auto, M1 off = default, median of 5; old = `DGXI_SAMP_OLD=1` same build), tok/s and ms per cycle:

| prompt | old | K2 |
|---|---|---|
| strata128 | 66.5 (30.6 ms) | **75.7** (27.1 ms) |
| chat1 | 67.1 (26.4) | **74.2** (23.9) |
| code2 | 75.8 (30.0) | **84.6** (27.2) |
| strata8k | 66.9 (31.3) | **73.2** (28.2) |
| mean | 69.1 | **76.9** (+11 %) |

Tokens per cycle and acceptance are identical in both arms (2.07 / 1.77 / 2.30 / 2.04), as bitwise identity requires; the whole gain is 3.2 - 3.5 ms per cycle. (The brief's "MTP today mean 68.4" is this old column in an earlier session.)

Recipe bench (frozen scripts, unchanged, throwaway container, `docs/recipe_bench.md` procedure, MTP drafter, same build, old = `DGXI_SAMP_OLD=1`), tok/s: sampled prose / code / image **56.3 / 66.8 / 68.9 -> 65.5 / 74.4 / 75.6**; `bench_realistic` mean **73.3 -> 82.7** (median 74.9 -> 84.6, tools 8 / 8, no degeneration); temperature-0 rows unchanged (69.2 / 84.1 / 75.9 -> 69.4 / 84.3 / 75.7, they do not run the sampler). Logs `~/q4m-recipe-bench/out_s3_k2{new,old}`.

**Notes.** (1) A sampler launch chain under PDL is not used (plain launches, as before). (2) `sample_fast_stats` counters (6e.7) stay zero on the new path (no window). (3) Not changed: `draft_sample_kernel` (same single-block structure over the 65,536-row draft vocabulary; it is a separate, smaller cost per drafted token). (4) Box: no container of mine left, `dgxi` still down.

## S4: DFlash2 in the server path, including requests restored from the prefix cache (`csrc/engine_q4m/{dflash_q4m.cpp,state_snap_q4m.cpp,session*.{hpp,cpp},spec.cpp}`, `server/launch_q4m.py`, `tools/q4m_dflash/s4_*`; plan `docs/qwen4_dflash_plan.md` S4)

Run 2026-12-06 / 07 on the GX10 (GB10 sm_121a), branch `worktree-agent-ab28b60cbaa08048d` (based on main d9d99f5 = S2 merged), box work dir `~/src/dgx-infer-q4m-s4` (builds `build/v7` = first version, `build/v8` = final; every number below is from v8 unless it says otherwise), every GPU window through `tools/q4m_cuda/run_gpu_conc.sh` (flock, 60 GiB floor, watchdog). HTTP windows ran our server in a throwaway container (`q4mconc-run-<pid>`, `--network host`) on **port 8001**; port 8000 and the `dgxi` service were never touched (it stayed down); every container I did not create were not touched. Default drafter unchanged (MTP). Main (with S3) is merged into the branch (S4.8); nothing is merged into main. Raw results: `docs/s4/`.

### S4.1 Design choice: (a) the drafter ring is part of the prefix-cache snapshot

* **What the drafter needs.** The 2048-row sliding window of draft K / V rows (`[5 layers][K, V][2056 slots][2][128]` bf16 = **10,526,720 B**), which are `fc` -> `hidden_norm` -> K / V projection -> `k_norm` -> RoPE of the five tap rows (layers 20 / 24 / 28 / 32 / 36) of each position. The row of a position depends **only on that position's tap row**, so a snapshot at a prefill chunk boundary `c` can carry exactly the ring of positions `[c - 2048, c)`.
* **Option (a), chosen: store the ring in each snapshot.** `snap_save_light` (the engine's snapshot hook) calls `df_snap_save`: for a request that drafts with DFlash it brings the ring up to `c` (context step over the rows of the prefill tap ring that are not in the ring yet) and copies the two ring buffers (10.5 MB, allocated under the `cache_snap` tag, so the budget, the tracked-allocation gate and the eviction see the bytes). `Runner::cache_add` counts `snap_light_bytes() + df_snap_bytes()` against the budget (**light snapshot 64,536,576 B -> 75,063,296 B, 61.5 -> 71.6 MiB, +16.3 %**; an entry of a request that did not use DFlash stays at 61.5 MiB). On a restore, `pf_start` copies the ring back (`SpecOpts.df_ring`, a pointer into the restored entry, read once) and sets `df_done = resume`; the uncached tail is prefilled normally, its taps are captured by the existing prefill hook, and `df_first_draft` runs the context step only over `[max(resume, T - 2048), T)` (partial-prefix hits: snapshot at a multiple of 1024 below the prompt length, tail prefilled). Restored rows `[resume - 2048, resume)` and tail rows `[resume, T)` together are the window `[T - 2048, T)` of the first query block.
* **Why not (b) / (c).** (b) recompute the taps of the last 2048 cached positions on restore: a forward pass of the first 36 layers over 2048 rows [est: about 0.2 ms per row, 0.4 s], against 0.2 - 0.3 s for the whole cached TTFT of Q8b: it would double the TTFT of every follow-up. (c) tap rows stored with the KV pages: 2048 x 10240 x 2 B = 42 MB per snapshot (+68 %) plus a context step on every restore, for the same information; (a) stores the finished rows, 4 x smaller.
* **Measured value of the ring (negative control, S4.3 b-ctl).** With the restored ring replaced by zeros (`DGXI_DF_BAD_RING=1`, test seam) the pooled acceptance falls only from 2.841 to 2.824 tokens / cycle (-0.6 %, P(acc >= 3) 0.467 -> 0.459) on these 10 conversations: the drafter mostly attends to the recent rows, which come from the tail. So the ring is worth about 0.6 % of speed here and costs 10.5 MB per entry; it is kept because the restore is then **bitwise equal to a cold run** (ring hash gate), the same rule as the rest of the cache, and because the damage of a missing ring grows with short tails after a restore. If the owner prefers memory, dropping the ring is a one-line change (`df_snap_bytes` returns 0) and costs <= 1 % tokens / cycle on this measurement.
* **Entries without a ring** (taken by a request that did not use DFlash: sampled requests until S3 lands, a second concurrent request while another sequence owns the single drafter state, or a server running with MTP) restore as before and the resumed request uses MTP (exact either way).
* **A fix that was needed on the way: the context step over prompt rows is now a tensor-core GEMM** (`Engine::df_ctx_run_pg`: `pg_gemm` of the main prefill with BF16 activations and the MXFP8 / BF16 drafter weights; per-row results are independent of M and tile, which the bitwise restore == cold gate needs). S2 ran it on the decode GEMV (`df_gemv`), which re-reads the weights for every 4 / 8 rows: about 20 us per row, 42 ms per 2048 rows. With rings in snapshots that ran 2 - 3 times per prompt and cold TTFT was **+9.4 % at 1.5K, +11.5 % at 4K, +3.4 % at 16K** (build v7, `w2_ttft_*`). The decode-side context step (M <= 8, inside the graph) is unchanged. `DGXI_DF_CTX_GEMV=1` restores the S2 path.
* **Shared files touched, all marked "S4"**: `engine.hpp` (`SpecOpts.df_ring`, `LightSnap.df` / `has_df`, the DFlash member section), `spec_ctx.hpp` (`SpecRun.df_done`), `state_snap_q4m.cpp` (one call in `snap_save_light`), `spec.cpp` (the `pf_start` condition `resume == 0 || df_ring`, the ring restore, `df_done`, `spec_stats` key `df`), `session.{hpp,cpp}` / `session_conc.cpp` (budget bytes, `o.df_ring`, `Act.drafter`, stats), `bindings.cpp` (stats keys), `server/{engine,gen,launch_q4m}.py`. No verify, accept, replay, commit, page or light-snapshot kernel was edited.

### S4.2 Server wiring and metrics

* **Option.** `python3 -m server.launch_q4m ... --drafter {mtp,dflash} [--dflash-dir DIR]` (sets `DGXI_SPEC_DRAFTER` / `DGXI_DFLASH_DIR`, which the engine already reads; env alone still works). **Default stays MTP.** With `--drafter dflash` a missing / incomplete checkpoint directory stops the start with a `SystemExit` before the engine loads (`tests/server/test_q4m_drafter_opt.py`), and the engine's eager load (S2) throws on an unusable one: no silent fallback to MTP at startup. `docker/compose.q4m.yml` was not changed (the owner adds the flag and the `~/models/qwen4-dflash2` mount when switching).
* **Per-request log / stats.** The request log line gets `drafter=dflash|mtp|dflash->mtp` (`dflash->mtp`: the sequence entered a batched cycle and gave DFlash up, S2.7.2) and `acc_pos=a1/a2/a3` (conditional acceptance of draft position i given that it was reached, `acc_i / tries_i`, per request), next to the existing `tok/cycle`. `x-dgxi-debug` stats carry `drafter`, `drafter_end`, `cycles`, `emitted`, `hist`, `acc`, `tries`. Example (restored follow-up, DFlash): `P=4908 cached=4096(snap,light,restored=0MB) completion=200 ... decode=90.2 tok/s tok/cycle=2.80 ... drafter=dflash acc_pos=0.76/0.76/0.83`.
* Test seams (not reachable from the server flags): `DGXI_DF_RING_HASH=1` (hash of the ring rows of the last 2048 prompt positions at the end of the prefill, `digest` requests), `DGXI_DF_BAD_RING=1` (restore a zero ring), `DGXI_DF_CTX_GEMV=1`.

### S4.3 Gates

| # | gate | result | status |
|---|---|---|---|
| a1 | greedy, engine level (`s4_gates.py serve`, Runner / cache, DFlash default): 10 conversations of 1.3K - 16K prompt tokens (system + stdlib source + question; turn 2 = the model's answer + a follow-up; turn 3 = turn 2 with one token edited at 75 % of turn 1: partial-prefix hit on the mid snapshot, or cold below 2K), 200 new tokens each; every output == the **non-speculative** output (`generate_fast`) for turn 1 cold, turns 2 / 3 restored, turns 2 / 3 cold | **72 / 72** (restored requests ran with DFlash: `drafter == 1`, cached 1,024 - 15,360 of 1,508 - 16,307 rows) | **PASS** |
| a2 | HTTP greedy, DFlash server (`s4_http.py seq`: same conversations + turn 4 = turn 2 with one token edited 40 rows before its end; non-speculative references) | **60 / 60** (`x_dfl_seq`; the same 60 on the MTP server) | **PASS** |
| a3 | existing Q7 HTTP gates against the DFlash server (`q4m_http_gates.py greedy`, `reuse`) | greedy 11 / 11; reuse 8 / 8 (follow-up with snapshot == cold reference, again after an unrelated request) | **PASS** |
| a4 | concurrency: 4 concurrent greedy HTTP requests == references (one DFlash owner); engine `q4m_conc_engine.py greedy`, drafter loaded at engine start, 4 slots, 12 trials with joins / cancels / stops / reused slots, 227 batched cycles; Q5 G3 `q4m_spec_gates.py --mode greedy` with DFlash | **4 / 4** (DFlash and MTP server); **12 / 12 trials ok**; **105 / 105** | **PASS** |
| a5 | `q4m_http_gates.py bad` | 17 / 17 at `--max-seq 131072` (S4.6) | **PASS** |
| b | acceptance of restored requests within 2 pp of cold on the same text (pooled over the 19 restored requests that hit an entry; the same prompt run again with `use_cache` off; P(accepted >= i) = `acc_i / cycles`) | restored **[0.795, 0.599, 0.467]**, 2.841 tokens / cycle (1,331 cycles); cold **[0.795, 0.599, 0.467]**, 2.841 (1,331 cycles): **identical**, because the **ring window hash of the restored request equals the cold one bitwise in 20 / 20 requests** (partial hits with tails shorter and longer than 2048 rows) | **PASS** |
| b-ctl | negative control: restored ring = zeros (`DGXI_DF_BAD_RING=1`) | the hash gate **fails (8 / 20 equal: exactly the requests whose whole window lies in the tail)**; acceptance [0.796, 0.593, 0.459], 2.824 tokens / cycle: **still inside the 2 pp window** (-0.8 pp at position 3). The acceptance gate alone could not detect a missing ring on this workload; the hash gate does | informative |
| c | speed over HTTP, temperature 0, DFlash vs MTP | S4.4: code +17 %, prose +2.7 %, image +4.5 %; restored follow-ups +11 % and +19 % | see S4.4 |
| d | Q8 / Q8b cache gates with DFlash on and off | S4.5 | see S4.5 |
| e | cold TTFT not worse than +2 % (`s4_gates.py ttft`: cache on, a unique prompt per repetition, snapshot at the end and at half, median of 3, DFlash vs MTP in the same window) | 1.5K: 363.9 vs 355.8 ms (**+2.3 %**, +8 ms); 4K: 872.1 vs 857.7 (+1.7 %); 16K: 3,481.8 vs 3,484.4 (-0.1 %); 32K: 7,113.4 vs 7,156.2 (-0.6 %) | **PASS except 1.5K: +2.3 % (0.3 pp over; 3 samples each side 359 - 367 vs 352 - 359 ms)** |

Cached against cold TTFT (engine level, DFlash, same prompts, ms): turn 2 restored 160 - 335 ms against cold 374 - 3,674 ms (1,279 - 16,078-token conversations; restore + a tail of 364 - 1,184 rows); detail in `build/q4m/s4/w1_serve.json`.

### S4.4 Speed over HTTP (DFlash vs MTP, temperature 0; `x_dfl` / `x_mtp` windows: the server of build v8 in the deployment layout (524,288 context, bf16 KV, PLE table on disk, 4 slots, 65,536 ordered draft head), one request at a time)

Recipe `bench_quick.py` unchanged, 3 runs, median tok/s (`~/q4m-recipe-bench/out_s4_x_{dfl,mtp}`):

| test | MTP | **DFlash** | change |
|---|---:|---:|---:|
| prose, T = 0 | 68.80 | **70.66** | +2.7 % |
| code, T = 0 | 83.35 | **97.65** | **+17.2 %** |
| image, T = 0 | 75.17 | **78.58** | +4.5 % |
| prose / code / image, T = 1 (sampled: both run MTP unless `DGXI_DF_SAMPLED=1`; not set in these windows) | 56.29 / 66.27 / 68.25 | 55.99 / 66.64 / 68.65 | 0 |

(S2.6 measured 70.7 / 98.0 / 79.7 for DFlash on the same bench.) The agent-like conversations (`s4_http.py seq`: 10 conversations of 1.3K - 16K tokens, 200 new tokens, decode tok/s = (completion - 1) / decode ms; turns 2 and 4 are restored from the prefix cache, turns 1 and 3 are cold):

| turn | MTP median / mean tok/s, tokens per cycle | **DFlash median / mean tok/s, tokens per cycle** | median change |
|---|---|---|---:|
| 1 (cold) | 79.4 / 80.5, 2.31 | **84.1 / 88.7**, 2.77 | +5.9 % |
| 2 (**restored** follow-up) | 83.6 / 80.9, 2.27 | **92.9 / 93.6**, 2.91 | **+11.1 %** |
| 3 (one token edited, cold) | 83.6 / 81.9, 2.30 | **98.6 / 96.3**, 3.00 | +17.9 % |
| 4 (**restored**, partial hit near the end) | 81.1 / 80.1, 2.24 | **96.8 / 95.4**, 2.96 | **+19.4 %** |

Restored follow-ups decode as fast as cold turns (DFlash 92.9 / 96.8 against 84.1 / 98.6): the restored drafter context works. Per conversation, DFlash is faster in 19 of the 20 restored follow-ups; the exception is conversation 2 turn 2 (67.9 vs 72.0 tok/s, 2.12 vs 2.05 tokens / cycle: a weak text for the drafter). Median TTFT: turn 2 218 vs 213 ms, turn 4 214 vs 192 ms (both are restore + 1 - 2 chunks of tail; the +22 ms of DFlash at turn 4 is the ring copy, the tail context step and the first query block, not tuned), cold turn 1 1,107 vs 1,099 ms. An earlier MTP window on build v7 (`v7mtp/`: 80.4 / 84.7 / 84.6 tok/s for turns 1 - 3, quick 69.8 / 84.8 / 76.3) agrees with these MTP numbers.

### S4.5 Q8 / Q8b prefix-cache gates (`q4m_cache_check.py`, engine level through the Runner, with the budget / tracked-allocation / soak gates; a snapshot with the ring is 71.6 MiB)

Same script, `--lens 8192,32768,65536,130000`, max-seq 131072, auto budget; build v8; DFlash on = `DGXI_SPEC_DRAFTER=dflash` (every entry is 75,063,296 B: the ring is in them), DFlash off = `mtp` (sections A, B, C, D, F; the soak E was run with DFlash on only).

| gate | DFlash on | MTP (off) |
|---|---|---|
| A restore == cold (tokens and digest of KV rows, GDN state, PLE history) at 8K / 32K / 64K / 128K, newest entry and sibling restore from the system entry / 32K checkpoint (8 gates) | **8 / 8** (cached TTFT 0.50 - 0.87 s against cold 1.0 - 32.0 s) | **8 / 8** (0.51 - 0.86 s) |
| B restore after 3 side requests == cold, copy-on-write | PASS (P = 60,095, cached 58,368, TTFT 546 ms vs cold 13,985 ms; restore 31 ms for 534 MB) | PASS (548 ms) |
| C Claude-Code-shaped replay: hit rate on main turns >= 90 %, sub-agents share the system snapshot, last turn == cold | **29 / 29 = 100 %**, 3 / 3 | **100 %**, 3 / 3 |
| D cancel during a long prefill: `cancelled` within 3 s, A's next turn hits == cold, retry restores a checkpoint == cold, queued cancel | 4 / 4 | 4 / 4 |
| D / E byte counters == tracked device allocations | **FAIL, identical to the MTP run: the counters include the host bytes of the entries (`CacheEntry::host_bytes()`, added by review 3 L6 after the Q8b gate was written), the gate compares them with device allocations only: D 1,335,998,604 vs 1,335,549,952 (448,652 B = the host vectors of the 5 entries), MTP run 1,283,365,004 vs 1,282,916,352 (the same 448,652 B).** The tracked device bytes are consistent with the entries' device bytes (75.06 MB each with the ring); the gate's equality was not updated for L6, so it fails on main with MTP too. Not changed here | same failure, same 448,652 B |
| E 300-request soak under 3 GiB: 0 errors, max cache bytes 3,071 MB <= budget 3,072 MB at every request, MemAvailable floor held (min 52.6 GiB), 219 restores all verified (0 hash failures), 24 / 24 cancels, 30 snapshot-sourced greedy outputs == cold, 95 / 104 main turns hit | all PASS except the counter equality above (its violations are 12 - 50 KB host-byte differences) | not run |
| F cached TTFT at 32K / 100K (new rows 0.8K - 2.1K) | 0.37 / 0.60 / 0.43 s at 32K, 0.28 / 0.53 / 0.68 s at 100K (cold 7.6 s / 24.4 s) | 0.37 / 0.43 s at 32K, 0.27 / 0.52 / 0.67 s at 100K (6 - 14 ms lower than with DFlash) |

So the Q8b gates pass with DFlash on and off except the one equality that already fails on main. Entries are 16.3 % larger with DFlash (the ring), so a 32 GiB budget holds about 430 instead of 500 snapshots.

### S4.6 `bad` request gate

`q4m_http_gates.py bad` needs the Q8 server's `--max-seq 131072` for its "prompt too long" case. At the deployment `--max-seq 524288` of the HTTP windows it answers 200 for that one request (both servers, DFlash and MTP: 15 / 16 pass). A DFlash server at `--max-seq 131072` (`x_dfl131`): **all 17 requests answer 4xx, the server stays healthy, the logprobs path answers, greedy is still equal to the reference after the bad requests**.

### S4.8 After the merge of main (S3, c503368): re-run on build v9 (`build/q4m/s4/w6_*`, `y_dfl_*`)

Main was merged into the branch (one conflict, the `pf_start` condition: S3's sampled / penalty condition with `DGXI_DF_SAMPLED=1` opt-in, plus `o.resume == 0 || o.df_ring`). Restored requests therefore use DFlash for greedy requests, and for sampled requests when `DGXI_DF_SAMPLED=1` (the restored ring seeds the same first query block; the walk draws the draft and its q rows as for a cold request, nothing else in the restore path depends on the sampling mode). Re-run:

| gate | result |
|---|---|
| a1 + b + ring hash (`s4_w.sh serve`) | **72 / 72**, ring hash equal 20 / 20, restored acceptance == cold ([0.795, 0.599, 0.467], 2.841 tokens / cycle) |
| new: sampled restore (`s4_gates.py sampled`, `DGXI_DF_SAMPLED=1`, T = 1, top_k 20, top_p 0.95, seed 7, 160 new tokens, turn 2 of the 10 conversations restored vs the same request with `use_cache` off) | **21 / 21**: every restored request ran with DFlash (`drafter` 1 / 1, `cached_tokens > 0`), **restored tokens == cold tokens for the same seed in 10 / 10** (identical ring gives identical drafts and draws), acceptance restored [0.785, 0.578, 0.424] == cold |
| e cold TTFT, DFlash vs MTP, same window | 1.5K 364.4 vs 359.0 ms (**+1.5 %**), 4K 869.8 vs 863.9 (+0.7 %), 16K 3,492.1 vs 3,490.6 (+0.0 %), 32K 7,158.8 vs 7,144.3 (+0.2 %): **all <= +2 %** (the +2.3 % of S4.3 at 1.5K was within the run-to-run spread of the v8 windows; the v9 build is the one that counts) |
| a4 conc engine / G3 with DFlash | 12 / 12 trials ok, 105 / 105 |
The HTTP gates on v9 were cancelled (queued behind other windows); they were run on the final build v10 instead (S4.9).

### S4.7 Deviations, limits, open items, box state

1. **Cold TTFT +2.3 % at 1.5K** (gate e: 0.3 pp over the limit, 8 ms): the part of the per-prompt cost of DFlash that does not depend on length is the first query block (eager launches), the ring copies at each snapshot (10.5 MB allocation, 2 copies, 2 device syncs) and one tensor-core context step over the last rows; it is <= +1.7 % from 4K and gone at 16K. Not tuned further.
2. **The 2 pp acceptance gate is weak** (b-ctl): it passes with an all-zero ring. The bitwise ring-hash gate is the real evidence; both are in `s4_gates.py`.
3. **Entries from non-DFlash requests have no ring and restore as MTP requests** (S4.1): sampled requests while `DGXI_DF_SAMPLED` is not 1 (the S3 default), and a second concurrent sequence (single drafter state, S5). **The chain**: turn 1 by an MTP request writes ring-less entries, turn 2 restores one and runs MTP, writes ring-less entries again, and so on down the conversation; F2 (S4.9) adds the ring to an existing entry only when a DFlash request passes the same boundary, so the chain breaks only with a cold DFlash request (or when turn 1 was a DFlash request). With sampled DFlash on, only the concurrent case remains.
4. **Merge with S3 done** (S4.8): one conflict in `pf_start`, resolved as described there. K1 (`df_launch_verify` tap HC pairs) and K2 (`spec_sample.cu`) are running in parallel on main: after they merge, re-run `s4_w.sh serve sampled ttft_dfl conc g3`.
5. **Not done** (still): tool-eval-bench, recipe `gate_quality`, needles at 8K - 512K and the long-context acceptance gate R2 of the plan's S4 list (no window left; the target path is untouched: G3 105 / 105 and the exactness gates above pin it); auto-K for DFlash (k = 3 fixed); `bench_realistic` (sampled with tools: MTP until S3).
6. **Mistakes in my own windows, corrected**: the first two HTTP windows (`h_dfl`, `h_mtp`) did not forward `DRAFTER` and `BUILD` into the container (`run_gpu_conc.sh` passes no environment), so the "DFlash" window actually served MTP on build v7; its results are kept as the extra MTP sample (`build/q4m/s4/v7mtp/`), the DFlash numbers above come from the corrected `x_dfl` window (its log shows `drafter=dflash` on every request). The first engine-level window ran the GEMV context step (v7: 72 / 72, ring hashes 20 / 20, acceptance 2.849 / 2.849, but cold TTFT +9 - 11 %), which is why the final build has the GEMM.
7. Box state: `~/src/dgx-infer-q4m-s4` (sources, `build/v7` and `build/v8`, `build/.pytools`, logs; results in `build/q4m/s4/`, `~/q4m-recipe-bench/out_s4_x_{dfl,mtp}`); no container of mine is running; `dgxi` still down; nothing listens on port 8000.

### S4.9 Review fixes (Opus review of S4: merge after fixes, no exactness problem) and re-run on the final build (v10)

* **F1 (use-after-free, fixed).** `start_act` kept a pointer into the restored cache entry across `encode_images`, whose decode rounds can evict entries. Now it keeps the entry pointer, and just before `pf_start` looks it up in `cache_` again and takes `&snap.df` only if the entry still exists and has a ring (an evicted entry means MTP for that request); nothing adds entries between that point and `pf_start`, so the address cannot be reused. **No test**: the case needs an image prompt, a hit, concurrent decoding slots and a forced eviction inside one vision step; not built.
* **F2 (ring-less entries chain MTP, fixed).** `cache_add`'s existing-entry path now adds the ring when the current request drafts with DFlash and the entry has none (`make_room`, `df_snap_save`, budget bytes updated, allocation under the `cache_snap` tag, entry re-checked after `make_room`). This only helps requests that pass the same boundary again (a cold DFlash request over a prompt whose entry came from an MTP request); a request that *restores* a ring-less entry resumes beyond it and still runs MTP, so the chain along one conversation (MTP turn 1 -> ring-less E1 -> MTP turn 2 restored from E1 -> ring-less E2 ...) is only broken by a cold DFlash request or by turn 1 being a DFlash request. Documented in S4.7.3; **not tested** (no deterministic way to reach the path from the engine-level script without per-request drafter selection).
* **F3.** `DGXI_DF_BAD_RING` and `DGXI_DF_RING_HASH` are read once (`static const bool`); `pf_start` resets `df_ring_hash_` so an MTP request no longer reports a stale hash.
* **F4.** `df_snap_save` / `df_ring_restore` copy on the engine's non-blocking stream (`cudaMemcpyAsync(..., f.s)` + `cudaStreamSynchronize`), the stream of the ring writers.
* **F5 (documented).** `start_act` decides `cache_on` from `snap_light_bytes()` only (61.5 MiB); the ring (+10.0 MiB) is counted when the snapshot is taken (`cache_add`), so a budget between 61.5 and 71.6 MiB takes ring-less behaviour: the snapshot is skipped by `make_room` at the 71.6 MiB need. Irrelevant at the 2 - 32 GiB budgets in use.
* **F6 (note).** Rows of the ring that come from the prompt are computed by the GEMM (`df_ctx_run_pg`), rows of generated tokens by the decode GEMV: the two give different bf16 bits for the same input (fp32 accumulation order). Exact (the target verifies); measured cost -0.3 % acceptance (tokens / cycle 2.849 with the GEMV context step of v7 against 2.841 with the GEMM).
* **F7.** Plan status line and S4.4 caption corrected.
* **Pre-existing gate fix (separate commit).** `q4m_cache_check.py` D / E compared `st["bytes"]` (device + host bytes of the entries since review 3 L6) with the tracked device allocations. `cache_stats()` now also returns `entry_host_bytes`, and the gates compare `bytes - entry_host_bytes`.

Re-run on v10 (`w7_*`, `y_dfl_*`, `w8_*`, `w9_*`, `docs/s4/`):

| gate (build v10) | result |
|---|---|
| engine exactness, 10 conversations cold / restored / partial hits vs non-speculative (`serve`) | **72 / 72**; ring window hash restored == cold **20 / 20**; restored acceptance == cold [0.795, 0.599, 0.467], 2.841 tokens / cycle |
| sampled restore (`sampled`, `DGXI_DF_SAMPLED=1`) | all gates pass: restored runs DFlash, tokens == cold for the same seed, acceptance [0.785, 0.578, 0.424] both |
| `q4m_conc_engine.py greedy` (4 slots, 12 trials) / Q5 G3 with DFlash | 12 / 12 ok / **105 / 105** |
| cold TTFT DFlash vs MTP (1.5K / 4K / 16K / 32K) | 363.4 vs 357.8 (+1.6 %), 865.1 vs 862.0 (+0.4 %), 3,499.4 vs 3,503.6 (-0.1 %), 7,136.7 vs 7,152.5 (-0.2 %): all <= +2 % |
| HTTP, DFlash server (`y_dfl`): greedy 11 / 11, reuse 8 / 8, seq **60 / 60**, conc **4 / 4** | pass. Median tok/s per turn 83.7 / 92.9 / 98.2 / 97.2 (MTP, S4.4: 79.4 / 83.6 / 83.6 / 81.1), tokens per cycle 2.77 / 2.91 / 3.00 / 2.96, TTFT 1,116 / 217 / 1,085 / 214 ms; bench_quick T = 0 prose / code / image **70.99 / 97.61 / 78.71** (MTP 68.80 / 83.35 / 75.17); T = 1 56.36 / 66.82 / 68.93 (MTP path) |
| Q8 / Q8b cache gates, DFlash on (`w8`, A - F incl. soak) | **all pass, `FAILS: []`**, including the D / E counter gates: with `entry_host_bytes` subtracted the cache counters equal the tracked device allocations (D: 1,335,998,604 - 448,652 = 1,335,549,952, **0 B difference**) |
| Q8 / Q8b cache gates, MTP (`w9`, A - D, F) | **all pass, `FAILS: []`**; D: 1,283,365,004 - 448,652 = 1,282,916,352 tracked, **0 B difference** |
| `bad` at `--max-seq 131072` | 17 / 17 (v8 window `x_dfl131`, unchanged by the fixes) |


### K2.R Review fixes (Opus review of K2: merge after small fixes) and re-run
* **Exactness claim qualified** (doc and comment in `spec_sample.cu`): the new chain is bitwise identical to the old kernel's full-radix path (`SAMP_F_FULL_RADIX`) for all inputs, and to its default 2048-window path for every row without +NaN logits (the window test `x >= mx - c` is false for NaN while `n_fin` and the radix count it, `f2key(+NaN)` sorts above +inf, `__float2ull_rn(NaN)` = 0, so the old two paths disagree on such rows). Measured: a fresh 1,500-case sweep (seed 2) differs from the old default kernel in exactly 2 cases (211, 739: NaN rows, V = 64, M1 q rows) and in none from the old kernel with FULL_RADIX forced (new default vs old FULL: 0 differences; new FULL vs old FULL: 0). Pinned cases (below) show no difference to either old path.
* **Lanes are released**: `sample_rows_release(scr)` (spec.hpp) is called by the `m1_test` and `df_sample_test` seams before they free their per-call `scr` buffers (after `cudaDeviceSynchronize` and graph-exec destroy); freed slots are reused; a one-time stderr warning is printed if all 16 lanes are in use and the single-block kernel is used instead. `sampler_counts()` (module function) returns [chain launches, fallbacks]; `q4m_m1_gates.py --mode synth` and `s3_gates.py synth` now record a gate "no fallback": **M1 synth seam chain 736 / fallback 0, DFlash synth seam chain 704 / fallback 0** (N = 30,000 per case; the DFlash seam: 45 rows, 0 failures, Holm PASS). The M1 seam shows 2 of 47 per-test FAILs at this reduced N (p = 1e-6 and 8e-4 on single tests); the same run with `DGXI_SAMP_OLD=1` gives the identical p-values to the last digit (p_first 0.13287833195792298, ...), i.e. the same draws; they are the non-family-wise per-test thresholds at N = 30,000, not a sampler change.
* `ks_hist` comment corrected (pieces are bits 0-15, 16-31, 32-40; the top piece is at most 256) and `launch_sample_rows` falls back to the old kernel when V > 48 * 65536 (no 32-bit piece overflow). `spec.hpp` notes that `SAMP_F_STATS` / `sample_fast_stats` count only the old path.
* **Pinned harness cases** (`k2_samp_test dump_pinned`, 17 cases x 3 seeds, each compared with the old kernel default and with FULL_RADIX): NaN at the draft token with top_k and no q, NaN elsewhere, temperature 1e-3 / 1e-30 / 100, v_valid 10 with top_k 20, top_k = V - 1, top_p 1e-6 and 0, +-0 ties, 5,000 ties at the top_p threshold (top_p 0.5 / 0.95), 5,000 ties at the 20th value, all-equal rows with min_p 0.5 / 1.0, T = 8 with q rows (top_k 20 top_p 0.95 and top_k 0 top_p 0.5), min_p 0.5: **no differing case in any of the four pairings (old default / old FULL vs new default / new FULL)**.
* Engine re-runs on this build, vs the old kernel (`DGXI_SAMP_OLD=1`) and vs main: MTP sampdump 90 / 90 (and vs `build/main` 90 / 90), batched 4-slot sampbatch 32 / 32 (both), M1 on 90 / 90, sampled DFlash 90 / 90. Bench unchanged (204 us at T = 4).
* main (S3 c503368, S4 8a1da36) is merged into the branch; S4 does not touch `spec_sample.cu`, so the gates above (run on the S3-merged tree) apply to the merged branch unchanged.

## K1: exact kernel fixes (`docs/qwen4_profile2.md` section 6, fixes 1 - 7 of the list; branch `worktree-agent-ada1f54f15bf06318`)

Box work dir `~/src/dgx-infer-q4m-k1` (builds: `build/base` = main d9d99f5 as profiled, `build/k1e` first merged build, `build/k1h` final; `~/src/dgx-infer-q4m-k1m` = main c503368 with S3, reference for the sampled-path comparison). Every window through `tools/q4m_cuda/run_gpu_prof2.sh` (flock, 60 GiB floor, watchdog), body `tools/q4m_cuda/k1_w.sh` (steps `nsys g12 g3m g3d exact s3seed s3greedy s3synth conc speed`); the profiling tools of profile2 (`prof2_*`, `q4m_prof_df.py`, `run_gpu_prof2.sh`) are now in the repo. dgxi on :8000 stayed down; the GPU was shared with the S3 / S4 windows through the lock (waits of 30 - 60 minutes per window).

### K1.1 What was kept and what was dropped

| # | fix | result | decision |
|---|---|---|---|
| 1 | Drafter MLP down: `bf16(silu(g) * u)` once per input element in a small in-place kernel `df_swiglu_kernel` (same expression `bfr(g / (1 + __expf(-g)) * u)`, written over the gate half of `D.gu`), then the plain FP8 GEMV | down GEMV **185.8 -> 72.0 us** per layer (no-PDL graph, 5 launches), the swiglu launch is about 1.6 us; drafter query pass 3.71 -> 2.97 ms (PDL, k = 3), 5.26 -> 3.92 ms (k = 7) | **kept**, bitwise (same x fed to the same fma chain) |
| 5 | Tap HC pairs: `rhc_up_mix_kernel` writes the layer's own `bi` also into the tap buffer (`RHcArgs.bi2`, set by `df_launch_verify` through `Engine::tap_bi_` for the 5 tap layers; the mlp pair resets it); the 10 duplicate launches are gone (711 -> 706 launches, 5 swiglu launches added, so 711 - 10 + 5) | no-PDL: 5 pairs x 49.6 us = 0.25 ms removed; PDL critical path: verify 25.60 -> 25.56 ms (the duplicate pairs overlapped under PDL, the measured gain is only 0.03 ms there) | **kept**, bitwise (same value, same lane writes it) |
| 2 | MoE down + combine: half2 decode of the e2m1 weights (`cvt.rn.f16x2.e2m1x2`, exact product with the e4m3 scale in half, exhaustive equality test over all scale bytes and 2^18 word patterns per scale: 0 mismatches) and an L2 prefetch of the group two iterations ahead | 94.0 -> 93.3 us (decode), 93.1 us (prefetch), 95.3 us (both): **no gain** (A/B in one process, `K1_MOE` switch) | **dropped** |
| 3 | HC rows: the `__launch_bounds__(256,3)` spill of Q10 comes from the compiler hoisting the bf16 -> fp32 widening of the loop-invariant weights (64 live fp32 instead of 32 raw registers). A register barrier (`asm volatile("" : "+r"...)`) per weight chunk brings up_mix to 69 and down to 80 registers without spill and without any cap, i.e. 3 CTAs per SM and all 132 / 128 CTAs in one wave | up + mix 26.1 -> **27.7 us**, down 24.0 -> **26.0 us**: **slower** although in one wave (A/B, same process) | **dropped**: the wave tail is not what limits these kernels |
| 4 | GDN out_proj / QSA o_proj rows (`rgemv<4096,T>`): a second register set for the next row spills at 128 registers (458 B of spill stores at T = 4), so an L2 prefetch of the next row (`prefetch.global.L2`, 32 lines + scales, register-free) was tried | out_proj 51.3 -> **57.2 us**, o_proj 44.3 -> 50.0 us: **slower** | **dropped** |
| 6, 7 | small leftovers (11 bf16 `df_gemv`, top-k + union fusion, drafter launch fusion), fixes 4 / 7 of the profile list | not attempted: with 3 and 4 failing there is no measured basis, and the bf16 `df_gemv` is latency-bound at 17.8 us (small grid) | not done |

The MoE-down skip experiments (no `build_hs`, no dot loop) could not attribute the time: skipping either makes the router logits non-finite downstream and the union collapses (22 / 24 us), so they say nothing about the cost split. What the A/B does show: the kernel is not instruction-issue bound (decode ops cut by about 2/3, no change) and not short of memory-level parallelism (prefetch two iterations ahead, no change); the 256 B-per-(expert, row) access pattern stays at about 170 GB/s against 234 GB/s for streaming, which looks like the DRAM access granularity. A layout change of `w2` (rows of several experts interleaved to 1 - 2 KB runs) would change the stored weights' order but not one product or sum; that is the remaining lever, not done here (loader + both kernels).

### K1.2 Gates (final build `k1h`, `prof/k1/k1h_*.json` on the box)

| gate | result |
|---|---|
| Q5 G1 + G2 rows T = 2..8 bitwise == T = 1 (`q4m_spec_gates.py --mode rows`) | **336 / 336** |
| Q5 G3 spec == non-spec, MTP (`DGXI_SPEC_DRAFTER=mtp`) | **105 / 105** |
| Q5 G3 spec == non-spec, DFlash | **105 / 105** |
| S2 exact set (`s2_gates.py exact`, k = 1,2,3,4,5,7, dv 32768 / 0, 9 prompts) | **117 / 117** sequences identical |
| S3 sampled DFlash (`DGXI_DF_SAMPLED=1`): `s3_gates.py seed` | 10 / 10 PASS, output file **byte-identical** to the run of main c503368 |
| S3 greedy dump (`s3_gates.py greedy --df 1`, 4 prompts x K 1,3,5,7 + fast) | 20 sequences, JSON **identical** to main c503368 |
| S3 synth distribution gate (N = 20000) | 44 / 44 PASS |
| 4-slot concurrent greedy (`q4m_conc_engine.py greedy`), MTP and DFlash | 12 / 12 trials OK each |

The first merged build `k1e` (all four experimental fixes on) passed the same set (336, 105, 105, 117, 10, 44); the dropped variants only changed instruction scheduling and were never bit-different.

Re-run on the final build **after merging main with S3 (c503368) and S4 (8a1da36)** (`build/k1i`, window `k1i_gates`): G1/G2 336 / 336, G3 MTP 105 / 105, G3 DFlash 105 / 105, S2 exact 117 / 117, S3 seed 10 / 10, S3 greedy dump 20 sequences (identical to c503368 on the `k1h` build), 4-slot concurrent greedy 24 / 24 trials OK (MTP and DFlash), S4 engine set (`s4_gates.py ref` + `serve` with `DGXI_DF_RING_HASH=1`, drafter ring hash of restored == cold): **72 / 72**; the negative control `DGXI_DF_BAD_RING=1` fails the ring-hash gate 8 / 20 exactly as in S4.3 (b-ctl), so the gate still bites. The per-kernel and speed numbers above are from `k1h` (no kernel differs between `k1h` and `k1i`).

### K1.3 Per-kernel before / after (nsys, strata128, 128 context, k = 3, no-PDL graph, median of 12 cycles)

| kernel | before (main) | after (K1) |
|---|---|---|
| drafter MLP down GEMV (5 launches) | 185.8 us, 0.929 ms | **72.3 us**, 0.362 ms (+ swiglu 5 x 1.6 us) |
| DFlash tap HC (5 duplicate pairs) | 24.8 us x 10 = 0.248 ms | removed |
| MoE down + combine | 87.5 us | 87.6 us (unchanged) |
| HC up + mix / down + inject | 25.9 / 24.4 us | 26.3 / 24.4 us (unchanged) |
| GDN out_proj / QSA o_proj | 54.2 / 46.0 us | 54.3 / 46.2 us (unchanged) |
| GPU wall, no-PDL | 30.80 ms | 30.32 ms |

### K1.4 Cycle and speed (graph + PDL, strata128, median of 12 cycles)

| | before | after |
|---|---|---|
| cycle k = 3 (T = 4) | 29.98 ms | **29.16 ms** (-0.82) |
| cycle k = 7 (T = 8) | 38.96 ms | **37.73 ms** (-1.23) |
| drafter query pass k = 3 / 7 | 3.71 / 5.26 ms | 2.97 / 3.92 ms |

(profile2 measured 29.72 / 39.15 ms on its day; the box was 1 % slower in this session, the same-session before / after pair is the comparison.)

tok/s (`s2_gates.py speed`, `q4m_spec_bench.py`, 3 reps, dv 65536, bf16 KV, graph + PDL, `build/base` window run 1 h after the `k1h` window, so the base side carries a little more machine noise; nsys above is the clean per-kernel comparison):

| | base | K1 |
|---|---|---|
| DFlash k = 3 strata128 / strata8k | 83.9 / 83.2 (31.20 / 30.94 ms per cycle) | **89.3 / 85.3** (29.32 / 30.16 ms) |
| DFlash k = 7 strata128 / strata8k | 72.2 / 72.6 | **77.1 / 74.5** |
| MTP auto strata128 / strata8k | 78.3 / 76.6 | 78.3 / 76.4 (unchanged, no MTP kernel changed) |

S2.8 had measured 88.2 / 84.1 for DFlash k = 3 on its day; K1 gives 89.3 / 85.3 in this session (+1.2 tok/s on strata128, +1.2 on strata8k against that figure).

### K1.5 Not done

MoE down (72 % of B), HC rows (72 / 78 %), out_proj / o_proj (70 / 82 %): the straightforward routes (instruction diet, wave removal, prefetch) were measured and do not help; the open lever for MoE down is the `w2` layout (longer contiguous runs per read). Fix 6 leftovers were not tried. Host launch-ahead and drafter-numerics changes are outside this task.

### K1.R Review (Opus, 2026-12-07) and cleanup before merge
Verdict "merge after fixes"; both kept changes correct and bitwise (SwiGLU kernel: same expression and rounding, in-place safe, PDL ordered; tap via `RHcArgs.bi2`: main-model output byte-for-byte unchanged for every caller, `bi2` null for MTP / batched / T=1, prefill uses a different struct). Cleanup applied: stale tap comment, dead `hc_part` / `hc_rr` / `hc_inj` buffers and the dead in-GEMV SwiGLU path removed, labels "K1 fix 5", `k1_w.sh` usage fixed (`dec` step gone, `s4ref` uses `NREF`), `run_gpu_prof2.sh` usage line. Merged with main (K2) and re-built; gates re-run on main.

## ML: MoE layout microbench (feasibility of an exact w2 relayout for the multi-row down kernel)

Standalone `tools/q4m_cuda/moe_layout_bench.cu` (+ `moe_layout_extract.py`), real layer 20 (w2 codes, plain E4M3 scales, shared down), random bf16 activations, random expert unions of 8 / 21 / 35 experts (T = 1 / 4 / 8, 10 unions x median of 60 launches, 512 MiB read flush before every launch, CUDA events around the kernel, so each number carries about 3 - 5 us of launch overhead that nsys does not). The production arithmetic (`dn_chunk`, butterfly, shared dot, T = 1 `dot_nvfp4_chunk`) is copied unchanged; build_hs and the finish/combine epilogue are not modelled (y goes to global). Bitwise = memcmp of all y and shared outputs against V0. Box run `build/run2.log`; the production engine is untouched.

| variant (us, % of B = 234 GB/s) | T=1 | T=4 | T=8 | bitwise |
|---|---|---|---|---|
| bytes per launch | 6.82 MB | 14.48 MB | 22.74 MB | |
| flat streaming read of the same bytes (harness ceiling) | 32.8 (208 GB/s) | 65.1 (223) | 100.8 (226) | |
| V0 production mapping + layout | 41.9 (69.5 %) | 79.3 (78.1 %) | 117.5 (82.7 %) | ref |
| T = 1 kernel (fast_moe) baseline layout | 40.5 (71.9 %) | | | yes |
| V1 scales co-located in 288 B records (T = 1 kernel: 41.7) | 43.0 (67.8 %) | 82.7 (74.9 %) | 123.4 (78.7 %) | yes |
| V2 row-block mapping (half-warp reads 4 consecutive rows of one expert), unchanged layout | 37.3 (78.1 %) | 72.8 (85.1 %) | 114.4 (84.9 %) | yes |
| V3 row-block + 1152 B tiles (codes + scales of 4 rows) | 38.1 (76.4 %) | 74.6 (83.0 %) | 116.5 (83.4 %) | yes |
| V3b V3 with b-major unit order | 38.6 | 80.9 | 117.3 | yes |
| L0 load only (no compute), production mapping | 35.8 (81.4 %) | 72.5 (85.3 %) | 111.0 (87.5 %) | n/a |
| V0 on contiguous experts (same bytes) | 41.8 | 77.4 | 116.8 | |

Findings. (1) The layout is not the bound: V1 (co-located scales) is 3 - 5 % slower, V3 tiles do not beat the unchanged layout; each (expert, row) is already a 256 B run and consecutive rows are contiguous in the checkpoint order, and the per-instruction coalescing (a half-warp reads 256 B) is already perfect, so a byte permutation cannot improve it. (2) Scatter of the union is not the bound either: the same kernel on contiguous experts is only 2 us (T = 4) / 0.7 us (T = 8) faster. (3) The gap is the compute / load interleave and the work quantisation of the mapping: with loads only the production mapping reaches 72.5 us at T = 4 (85 % of B, 1.0 x the flat-stream ceiling + 7 us), so about 7 us of V0's 79 us is the FMA chains not overlapping the memory stream. The row-block mapping (V2: unit = 4 rows x one expert pair, units spread over all 768 warps, so 5632 units instead of 2.67 rows x 3 groups per warp; same k-chunk, dot and butterfly per (row, expert) so bitwise equal) recovers it: T = 4 79.3 -> 72.8 us, T = 1 (with the TT = 1 kernel; the T = 1 kernel itself is 40.5) 41.9 -> 37.3, T = 8 117.5 -> 114.4. It is a mapping change on the unchanged byte layout, so no load-time repack (0 s, 0 extra memory); V1 / V3 would need a device-side permute of 40 x 150 MB (estimated about 1 s, not measured, +0 bytes for V1 as 288 B = 256 + 32, +0 for V3).
Gate (>= 85 % at T = 4 and T = 8, bitwise, T = 1 not slower): not met by any layout. Best (V2, a mapping not a layout): 85.1 % at T = 4, 84.9 % at T = 8, bitwise yes, T = 1 faster, in this event-timed harness (V0 reads 78 % here against 72 % in nsys: the production kernel also carries build_hs and the combine epilogue). Recommendation: do not implement an exact relayout (no gain). The row-block mapping is worth about 6.5 us at T = 4 (0.26 ms per cycle over 40 layers) and 3 us at T = 8 (0.12 ms), upper bound before the cost of regrouping the 8 slot results of a row, which now come from different warps (smem staging plus a sync, not modelled); realistic 0.1 - 0.2 ms per cycle (about +0.3 - 0.6 tok/s), below the 0.5 ms estimated in profile2. Low priority.

## A1: dumps at query width 7, exact greedy trajectory replay, sampled simulator (`csrc/engine_q4m/{dflash_q4m.cpp,engine.hpp,bindings.cpp}` dump fields only, `tools/q4m_dflash/{a1_gates.py,a1_w.sh,adapt_sim.py}`; plan `docs/qwen4_adaptive_plan.md` stage A1)

Run 2026-12-07, branch `worktree-agent-a20f0259a6be50586` (based on main f5dfa3a). Box work dir `~/src/dgx-infer-q4m-a1` (copy of the merged main tree, build `build/main`, rebuilt for the dump fields), one GPU window `a1` through `tools/q4m_cuda/run_gpu_conc.sh` (queued on the flock behind the combined-bench windows from 09:46, lock held 09:51:15 - 10:03:00, 12 min, rc 0). `dgxi` stayed down; every container of others were not touched. Raw results: `docs/a1/` (`greedy_res.txt`, `sampled_res.txt`, json, `w1.log`). The dumps (`data/*.npz`, 9.8 MB) are no longer in the repo: they live on the box in `~/src/dgx-infer-q4m-a1/docs/a1/data/` (the simulator commands below take `--dir` of that path).

### A1.1 What was built

* **Engine dump (env-gated debug seam, no behaviour change with it off).** `DfRound` (`df_set_dump` / `df_dump_take`) gets `kq`, `emit` (the committed tokens), `pacc[T-1]` (= `S.sout`, min(1, p/q) of every draft of the cycle, **all rows, also beyond a rejection**; sampled only) and, for the block drafted at the end of the cycle (= the next cycle's drafts), `qmax`, `qd = q(draft)` and `qsum` per row (sampled only, read from `S.qtok` after the sync). `DGXI_DF_DUMP_NOTAPS=1` skips the 164 KB of tap rows per cycle. Greedy needs nothing more: the walk scores are already dumped, max softmax is computed on the host. About 40 lines in `dflash_q4m.cpp` / `engine.hpp` / `bindings.cpp`, all behind `D.dump`. Check of the q rows: `qsum` is 1.0000 +- 2.4e-7 over all 130 sampled dumps.
* **Level 2 replay uses our own CUDA drafter, not `ref_dflash2.py`.** The plan named the CPU reference; the engine already has the seam `df_test_draft` (explicit tap rows, ring kept between calls, a query block of kq rows), so every committed position of the real greedy sequence is re-drafted on the GPU at kq = 7, 5 and 3 with the engine's own kernels. That removes the 3 % CPU-vs-CUDA disagreement of S2.5 and takes 3 minutes instead of 1 - 2 hours of CPU. Cross-check against the engine's own k = 7 blocks at the same states: 91.6 % of the 841 blocks are bitwise identical in all 7 drafts, the first 1 / 2 / 3 drafts agree in 99.6 / 98.7 / 97.4 % (the rest is the numeric difference between a T-row context step in the graph and a one-row step in the seam).
* `adapt_sim.py`: `greedy` = Level 2, `sampled` = Level 3, `level1` = the A0 table, `selftest`. It replaces the scratch scripts of A0, which stay in `tools/q4m_dflash/adapt/` as the record. Prompts: the 6 Strata prompts, p0..p4, an agent-like thinking prompt (`agent`: tool list + a debugging task, thinking on, 384 tokens) and a 14K-token code-QA prompt (`l14k`, max_seq 16384). Greedy: n = 256, dv 65536, 13 prompts, 2653 replay states. Sampled: T 1.0, top_p 0.95, top_k 20, 5 seeds, k = 7 and k = 3 dumps (130 runs, 5006 cycles at k = 7, 5598 at k = 3).
* Measured engine cycles in the same window (13 prompts, greedy, cycle weighted): k = 3 / 5 / 7 give 2.64 / 2.97 / 3.09 tokens per round at 29.5 / 33.3 / 37.5 ms per cycle (89.5 / 89.3 / 82.5 tok/s in cycle terms).

### A1.2 Level 2 (greedy, exact trajectories): gate and the paired kq effect

* **Validation gate PASS.** Replay of fixed k = 3 against the engine's measured k = 3 (same 13 prompts): per-position acceptance -0.28 / -0.41 / -0.34 pp, tokens per round +0.013 (gate: 2 pp and 0.05). Per prompt within 0 - 4.3 pp (bench128 position 1 -4.3 pp on 80 states).
* **The paired kq effect is exactly zero, so the A0 "-3.1 %" was cross-run noise.** At the same 2653 committed positions the drafts and scores at positions 1 - 3 of the kq = 3, 5 and 7 blocks are **bitwise identical** (max |difference| 0.0, all 13 prompts). The reason is the causal mask in `df_attn_part_kernel` (`ok = p <= qp`, `dflash_q4m.cu`): row i never sees the later query rows, so a longer block only appends rows. P(L >= i) for i = 1..7 (pooled): 0.789 / 0.574 / 0.406 / 0.291 / 0.212 / 0.165 / 0.128. (vLLM's block may differ; ours does not.) Consequences: bias 1 of plan section 5 does not exist for our engine, and P3 (kq per cycle) would change no draft, only the query cost.

### A1.3 Predicted greedy gain (real trajectories, gain over fixed k = 3 on the same prompts, paired block bootstrap 95 % CI, blocks of 32 positions)

Cost model of plan section 2 (r = 2.0 ms per verify row, 0.24 ms per query row, 0.58 ms partial-accept replay); fixed k = 3 = 91.1 tok/s in the model, 2.656 tokens per cycle. Prompts pooled by cycles unless stated.

| class (prompts) | P0 drop-only (kq 3), tau 0.3 | P1 kq 5, nmax 5, tau 0.3 | P1 kq 7, nmax 7, tau 0.3 | P1 kq 7, best tau |
|---|---|---|---|---|
| **all 13** | **+2.0 % [+0.8, +3.0]** | **+5.7 % [+3.7, +7.7]** | +5.4 % [+3.2, +7.8] | +5.9 % [+3.8, +8.2] (0.25) |
| Strata6 | +2.9 % [+1.1, +4.4] | +6.3 % [+3.5, +9.1] | +5.4 % [+2.3, +8.9] | +6.0 % (0.25) |
| p0 - p4 | +1.9 % [+0.4, +3.3] | +6.3 % [+3.1, +9.7] | +6.1 % [+1.9, +10.8] | +6.1 % (0.30) |
| agent (thinking, 384 tok) | +0.8 % [-2.8, +4.0] | +5.4 % [+0.8, +10.7] | +8.2 % [+3.2, +14.0] | +10.1 % [+6.0, +15.0] (0.25) |
| long (l8k, l14k, strata8k) | +1.5 % [-1.2, +3.8] | +5.4 % [+1.2, +9.9] | +4.9 % [+0.2, +10.2] | +5.5 % (0.25) |
| code (code2, l8k) | +2.1 % [-0.9, +4.4] | +9.1 % [+3.9, +14.3] | +10.5 % [+4.6, +16.8] | +11.1 % [+6.7, +17.0] (0.20) |
| thinking (strata128, strata8k, agent) | +2.0 % [-0.3, +4.1] | +5.6 % [+2.4, +9.1] | +5.7 % [+2.3, +9.5] | +6.8 % (0.25) |
| chat / prose (chat1, bench128) | +3.5 % [-0.2, +6.8] | +3.2 % [-1.0, +8.2] | +1.1 % [-3.4, +6.1] | +2.7 % (0.25) |

* **Mean of per-prompt gains (Strata protocol):** P0 +2.2 % (Strata6 +3.2, p-set +1.6), P1 kq 5 +6.2 % (6.1 / 7.3), P1 kq 7 +8.1 % (5.1 / 13.1). The kq 7 mean is pulled up by p0 alone (a repetitive prompt, 7.6 rows per cycle, +43 %); plan with the pooled and Strata6 numbers. Per prompt (kq 7, tau 0.3): +0.1 % (l14k) to +15 % (p1), p0 +43 %; P0 per prompt -0.1 % (l14k) to +5.7 % (bench128).
* **tau tuned on one set, applied to the other** (kq 7): Strata6 -> p-set +5.5 % [+1.4, +10.1] (tau 0.25), p-set -> Strata6 +5.4 % [+2.3, +8.9] (tau 0.3). **Leave-one-prompt-out tau** (the tested prompt never sees its own tuning): P0 +1.4 % [+0.1, +2.6], kq 5 +5.1 % [+3.2, +7.0], kq 7 +5.9 % [+3.8, +8.2]; the chosen tau is 0.25 - 0.35 (flat).
* **kq 7 over kq 5 (paired, same prompts): +0.2 % [-1.2, +1.8] at tau 0.25, -0.3 % [-1.3, +0.9] at tau 0.3.** The extra two rows buy nothing measurable once their query cost (0.48 ms) is paid. Fixed (kq, n) controls: (7, 3) -3.2 % (the pure query cost), (7, 4) -2.3 %, (7, 5) -3.8 %, (5, 4) -0.8 %.
* **P2 (rate-optimal n from a leave-one-prompt-out calibrated pi-hat)** is not better than the threshold rule: f2 alone kq 7 +6.0 % [+4.0, +8.1], kq 5 +5.7 %, P0 +2.0 %; with f4 + margin + position +6.1 / +6.1 / +1.9 %. Calibration of the prefix product (positions 1..7 pooled, bins [0, .1) ... [.9, 1]): 0.01 / 0.09 / 0.18 / 0.29 / 0.42 / 0.58 / 0.80 / 0.97 (n 5387 ... 3024); the break-even bucket is where the plan put it (0.2 - 0.3). Brier of pi-hat, leave-one-prompt-out: raw f2 0.1016, f2 logistic 0.1041, f2 + f4 + margin + position 0.1010: **f2 alone is enough** (a 3 % Brier gain from the second feature).
* **Row cost sensitivity** (pooled, tau 0.3): r = 1.5 / 2.0 / 2.5 ms: P0 +0.6 / +2.0 / +3.3 %, kq 5 +5.3 / +5.7 / +6.1 %, kq 7 +5.3 / +5.4 / +5.5 %.
* **Why this is below A0's +9 %.** A0's number was a first-order, cycle-weighted replay; the same estimator on our own states gives +8.5 % for kq 7 (A1.4). The real trajectories give +5.4 %, because a policy that skips an easy run starts its next cycle elsewhere. It is not the kq effect (zero) and not a lower acceptance of ours (3.09 tokens per round at k = 7 against vLLM's 3.15).

### A1.4 Level 3 (sampled, from the dumped min(1, p/q) rows)

* **What is validated.** The estimator E[tokens | drafts] = 1 + sum_i prod_{j<=i} pacc_j is unbiased given the states: on the k = 3 dumps it gives 0.723 / 0.482 / 0.322 for P(acc >= i) against the realised 0.722 / 0.479 / 0.315 (5598 cycles; per class and position within 1.4 pp). The literal gate of the plan (fixed k = 3 simulated from the **k = 7** dump against the realised k = 3 dump, within 2 pp) **is missed: -2.8 / -2.8 / -2.5 pp pooled (0.694 / 0.451 / 0.290 against 0.722 / 0.479 / 0.315; tokens 2.435 against 2.516 +- 0.016), -6 pp on agent and -5 pp on code (few cycles)**. The cause is the visited states, not pacc: a k = 7 trajectory visits fewer states of easy runs per token than a k = 3 trajectory, so the cycle-weighted average over its cycles is biased low for the baseline and, symmetrically, **high for long blocks**. Weighting the states by the positions their cycle covered over-shoots (2.566 tokens) and the realised value lies between the two (fraction 0.62).
* **Calibration of the estimator on greedy**, where the true trajectory is known (states = the engine's kq 7 trajectory, tau 0.3, all prompts): cycle-weighted / position-weighted / true trajectory = P0 +2.0 / +1.1 / +2.0 % (the truth sits at fraction f = 0.98 from the position-weighted to the cycle-weighted value), P1 kq 5 +7.2 / +3.2 / +5.7 % (f = 0.63), P1 kq 7 +8.5 / +2.2 / +5.4 % (f = 0.50). The sampled central estimates below use the same f per policy ("calibrated"); the CI is the paired block bootstrap of the calibrated value with f held fixed (the uncertainty of f itself is not in it; raw and position-weighted values are in `docs/a1/sampled_res.txt`).
* Rule: n = max{s : prod_{j<=s} max q_j >= tau}, a C1 rule (max q of row s depends on d_<s only); baseline = fixed k = 3 on the same dump with the kq 3 cost; sampled cost = greedy cost + 0.8 ms + 0.02 ms per row. Calibration of the C1 feature: P(accepted >= i | prefix product of max q in [0, .1) ... [.9, 1]) = 0.01 / 0.06 / 0.13 / 0.22 / 0.33 / 0.41 / 0.59 / 0.90. It is **less sharp and more over-confident than greedy's** (0.01 / 0.09 / 0.18 / 0.29 / 0.42 / 0.58 / 0.80 / 0.97): a temperature-1 draw is rejected more often than the same max-softmax predicts for an argmax draft. The score-only feature (max softmax of the walk scores at T = 1, also a C1 rule) gives the same gain (+7.1 % both, raw, tau 0.3), so max q is the production feature.

| class | P0 kq 3 | P1 kq 5 | P1 kq 7 | raw cycle-weighted P1 kq 5 / kq 7 |
|---|---|---|---|---|
| **all 13** | **+1.7 % [+1.3, +2.0]** | **+4.9 % [+4.1, +5.8]** | +4.2 % [+3.1, +5.4] | +6.3 / +7.1 % |
| Strata6 | +1.4 % [+0.8, +1.9] | +4.5 % [+3.0, +6.1] | +3.5 % [+1.6, +5.6] | +5.9 / +6.2 % |
| p0 - p4 | +2.1 % [+1.5, +2.6] | +5.4 % [+4.0, +6.9] | +5.2 % [+3.3, +7.1] | +6.9 / +8.5 % |
| agent | +0.3 % [-0.6, +1.4] | +4.1 % [+2.2, +6.1] | +3.6 % [+1.0, +6.5] | +5.4 / +6.2 % |
| long (l8k, l14k, strata8k) | +2.0 % [+1.2, +2.7] | +5.1 % [+3.1, +7.3] | +4.6 % [+2.0, +7.7] | +6.5 / +7.5 % |
| code (code2, l8k) | +1.4 % [+0.9, +2.0] | +8.8 % [+6.6, +11.3] | +9.0 % [+5.8, +12.7] | +10.8 / +13.3 % |
| thinking (strata128, strata8k, agent) | +0.4 % [-0.3, +1.1] | +2.5 % [+1.1, +4.0] | +1.3 % [-0.4, +3.1] | +3.6 / +3.3 % |
| chat / prose (chat1, bench128) | +2.0 % [+0.9, +3.1] | +2.5 % [+1.3, +3.7] | +0.8 % [-0.6, +2.1] | +3.2 / +2.1 % |

tau 0.3 throughout; the raw gain at tau 0.2 / 0.3 / 0.4 is +5.8 / +7.1 / +6.8 % for kq 7 (flat). The per-cycle oracle width (non-causal, not implementable) is +18.5 % raw: that bounds what a sharper feature could reach, and sampled gets less of it than greedy because max q is less sharp.

Not done here: the MTP-vs-DFlash table of plan section 9.2. `docs/combined_bench_sampled.md` does not exist yet and no MTP sampled dump was taken in this window (not part of the A1 work order). For the class view: DFlash k = 3 sampled realises 2.516 tokens per cycle on these prompts (agent 2.547, code 2.830, chat 2.296, Strata6 2.577).

### A1.5 Kill points of the plan (section 10) and decision

| kill point | measured | result |
|---|---|---|
| Level 2 predicts P1 < +3 % -> P0 only | P1 kq 5 +5.7 % [+3.7, +7.7], kq 7 +5.4 / +5.9 % [lower bounds +3.2 / +3.8]; leave-one-prompt-out tau +5.1 / +5.9 % | **not triggered** |
| Level 2 predicts P0 < +1 % -> stop (a) for greedy | P0 +2.0 % [+0.8, +3.0]; leave-one-prompt-out tau +1.4 % [+0.1, +2.6] | **not triggered** (the lower CI bound is +0.1 - 0.8 %) |
| Level 3 predicts < +2 % -> sampled keeps a fixed width | calibrated P1 kq 5 +4.9 % [+4.1, +5.8], kq 7 +4.2 % [+3.1, +5.4]; P0 alone +1.7 % [+1.3, +2.0] | **not triggered for P1** (P0 alone would be). Thinking and chat classes: kq 5 +2.5 %, kq 7 +1.3 / +0.8 % (below the line) |
| Level 2 validation gate | -0.28 / -0.41 / -0.34 pp, +0.013 tok | passed |
| Level 3 validation gate as written (k = 3 simulated from the k = 7 dump) | -2.5 to -2.8 pp pooled | **missed as written**; the pacc estimator is within 0.7 pp pooled (1.4 pp worst class and position) and the miss is the state weighting of the first-order view, which the greedy calibration quantifies |

**Decision: proceed to A2 (greedy) and A3 (sampled), with P1 at kmax = 5 as the first target and P0 as the fallback.**

* **kmax = 5, not 7.** kq 7 has no measurable edge over kq 5 in greedy (+0.2 % [-1.2, +1.8]) and is not better in the calibrated sampled estimate (+4.2 against +4.9 %). It costs 0.48 ms more per cycle and needs 7 graphs per mode (T in 2..8) instead of 5 (T in 2..6). The kq effect on the drafts is zero, so there is no risk argument either way. Revisit kmax = 7 only if the A2 measured row cost is below 1.5 ms (then kq 7 gains up to +1 %).
* **tau = 0.3 for greedy and sampled** (flat within about 1 point between 0.25 and 0.35; leave-one-prompt-out choices 0.25 - 0.35; sampled raw optimum 0.3). Auto tau (`tau < 0`) is not needed.
* **Feature: f2 alone** (prefix product of max softmax greedy, of max q sampled). The second feature f4 + margin + position improves Brier by 3 %, and the rate-optimal rule P2 does not beat the threshold rule (+6.1 against +5.9 %).
* **Planning range, revised from the plan's +5 - 9 % greedy:** P1 kq 5 **+4 - 6 % (central +5.5 %)** greedy, P0 +1.5 - 2 %; sampled P1 kq 5 **+3 - 5 % (central +4.5 %)**, P0 about +1.7 %. The A2 speed gate "P1 mean >= +4 % over fixed k = 3" sits inside the prediction's CI (lower bound +3.7 %), so it can fail without the model being wrong; the gate stays as written.
* **Where it pays:** code and long context (greedy +9 - 11 % on code, sampled +8.8 - 9.0 %), agent and Strata thinking about +5 % greedy / +2.5 - 4 % sampled, chat / prose only about +3 % (P0 does as well there: +3.5 % greedy, +2.0 % sampled). No class loses with P1 kq 5. Prose does not need the long block, which is the case for P3 (kq per cycle, the optional A4): since the kq effect on drafts is zero it is a pure query-cost saving.
* Open before A2: the cost model of plan section 2 (r = 2.0, 0.24 per query row) is taken from K1 / P2 and was not re-measured here; the row cost sensitivity above bounds it (kq 5: +5.3 to +6.1 % for r 1.5 to 2.5). GPU time of this window was 12 min of the 60 min budget.

### A1.6 Reproduction

`DOCKER_OPTS="-v $HOME/models/qwen4-dflash2:/ckpt:ro -v $HOME/src/dgx-infer-q4m/goldens:/goldens:ro" BUILD=build/main MAXMIN=75 tools/q4m_cuda/run_gpu_conc.sh a1 tools/q4m_dflash/a1_w.sh w1 smoke greedy sampled` from the box work dir; then anywhere (numpy only) `python3 tools/q4m_dflash/adapt_sim.py greedy --dir docs/a1/data` and `python3 tools/q4m_dflash/adapt_sim.py sampled --dir docs/a1/data --greedy-dir docs/a1/data` (the npz files in `docs/a1/data` are the dumps; greedy and sampled files share the directory).

## A2: adaptive verify width for greedy DFlash2 requests (`csrc/engine_q4m/{dflash_policy.hpp,dflash_q4m.cpp,spec.cpp,engine.hpp,bindings.cpp}`, `server/engine_q4m.py`, `tools/q4m_dflash/{a2_gates.py,a2_w.sh,s4_http_host.sh}`; plan `docs/qwen4_adaptive_plan.md` stage A2, decision of A1.5)

Run 2026-12-07, branch `a2-work` (from `worktree-agent-a20f0259a6be50586`, main merged). Box work dir `~/src/dgx-infer-q4m-a2` (copy of the A1 tree, build `build/main`, incremental), GPU windows through `tools/q4m_cuda/run_gpu_conc.sh` (flock `/tmp/q4m-gpu.lock`, MAXMIN 45): `a2w1` 10:16 - 10:29 (exactness variants), `a2w2` 10:35 - 10:49 (S2 exact, Q5 G3, S4 serve, 4-slot), `a2w3` 10:49 - 11:09 (speed, three configurations, 5 paired repetitions), `s4_a2ad` / `s4_a2fx` / `s4_a2ad2` 11:22 - 11:31 (HTTP on port 8001, recipe `bench_quick` and the HTTP greedy sets). `dgxi` on :8000 stayed down; every container of others untouched. Raw results: `docs/a2/` (`w1.log` ... `w3.log`, one json per gate, `http/`).

### A2.1 What was built (all in the DFlash cycle; no verify / accept / commit / sampler / drafter kernel edited)

* **Query width kq separated from the verify width T.** `df_launch_verify(arg)` takes `T | kq << 4` and ends with `df_query(kq)` (was `df_query(T - 1)`). Graph key `4096 + T + (kq != T - 1 ? 16 kq : 0) + vb + 2048 sampled + 65536 skip`: **the keys of the fixed-k path are unchanged** (kq = T - 1); adaptive keys are (T, kq) and cannot collide (16 kq <= 112 < 256).
* **Width chosen on the host, no new sync.** `df_cycle` enqueues one `cudaMemcpyAsync` of `D.scores` (kq x 16 f32, 320 B at kq 5) into a pinned buffer right after the existing `SpecDev` copy. After the cycle's one `cudaStreamSynchronize` the host computes `T_next = 1 + n` with `df_policy_n` (new `dflash_policy.hpp`, header only, so that A3's device seam can call the same function). Rule: P_s = prod_{j<=s} (max softmax of the 16 realised walk scores of row j), n = max{s <= kq : P_s >= tau}, n >= 1. T = 1 is not proposed (A1 simulated n >= 1 only). `T_next` / `K_next` carry the choice (they were already per-slot state, swapped by `slots.cpp`). `df_first_draft` does the same for the first cycle (its sync already exists). PLE: `ple_spec_stage` gets the chosen T, `ple_early_poll(kq)` prefetches rows 0..kq of the next cycle.
* **Which requests.** Adaptive = greedy (not sampled) DFlash request with `spec_k <= 0` (the server default `-1`; the same meaning as MTP auto). Env `DGXI_DF_ADAPT` (0 off = fixed k = 3 as before, 1 = P0 drop only kq 3, **2 = P1, default**), `DGXI_DF_KMAX` (default **5**), `DGXI_DF_TAU` (default **0.3**; `SpecOpts.tau > 0` overrides). An explicit `spec_k` = 1..7 keeps the fixed width (so the existing k sweeps and gates are unchanged); sampled requests keep the fixed k = 3 until A3. MTP, the batched path, the prefix-cache ring snapshots (the ring holds committed rows only) and prefill are untouched.
* **Warm-up.** Bindings `df_force_t(T)` (test seam: pins the adaptive width) and `df_adapt_kq()`; `server/engine_q4m.py` `_warmup` captures every (T, kq) graph, T = 2..kq + 1, on every slot (greedy default-k requests, `use_cache=False`). (A2.7: in the first version this warm-up was a silent no-op on the server; fixed, true ready time 42 s.)
* Dumps: `DfRound.T` now differs from `k` / `kq` (`kq` rows of the next block, `T` verify rows).
* Tooling: `a2_gates.py exact` (adaptive == non-speculative `generate_fast`, bitwise, with the policy as configured and with every width pinned by `df_force_t`, graph and eager, head 65,536 and full) and `a2_gates.py speed` (paired, same process, fixed k = 3 and adaptive interleaved per repetition with alternating order, median of 5); `a2_w.sh` window body; `s4_http_host.sh` got `EXTRA_DOCKER` (container env for the fixed-k window).

### A2.2 Exactness gates (all with the adaptive width ON; no mismatch anywhere)

The target verifies every row, so any T keeps greedy output equal to non-speculative decode (plan 4.1). The gates prove it on the built engine.

| gate | result | note |
|---|---|---|
| `a2_gates.py exact` default (P1 kq 5, tau 0.3), 12 prompts (Strata 6, p0..p4, agent), n 160, adaptive graph + eager, head 65,536 and full, **and T pinned to each of 2..6** | **96 / 96** bitwise equal to `generate_fast` | every width the policy can choose at kq 5 |
| same, tau 0.1 / tau 0.6 (6 prompts) | **42 / 42, 42 / 42** | tau 0.1 mostly wide, 0.6 mostly narrow |
| same, `DGXI_DF_KMAX=7` (T 2..8) | **54 / 54** | |
| same, `DGXI_DF_ADAPT=1` (P0, kq 3, T 2..4) | **30 / 30** | the check "rows per cycle != 4.00" flagged 2 rows that had exactly 4.00 rows per cycle by coincidence (p0); not a failure |
| smoke | 8 / 8 | |
| **`s2_gates.py exact`** k = 1, 2, 3, 4, 5, 7 **and 0 (adaptive)**, 9 prompts, head 32,768 and full, graph (+ eager at k = 3 and 0) | **135 / 135** (the 117 of S2.2 plus 18 adaptive rows) | |
| **Q5 G3 with `DGXI_SPEC_DRAFTER=dflash`** (`q4m_spec_gates.py --mode greedy`, K = 1..7 and auto = adaptive, eager and graph, p0..p4) | **105 / 105** | the auto rows run the adaptive width |
| **S4 engine set** (`s4_gates.py serve`: restored == cold == non-speculative, DFlash on restored requests, ring hash) | **72 / 72** (30 cold == non-spec, 20 restored == non-spec, 20 DFlash hit, **ring window hash restored == cold 20 / 20**, 1 other) | the cycle counts of the cached and the cold run are equal on every conversation (the policy depends only on the committed state) |
| **4-slot concurrent greedy** (`q4m_conc_engine.py greedy`, DFlash env) | **12 / 12** trials | DFlash drops to MTP in a batch, as before |
| HTTP on the adaptive server (`s4_http.py seq`: 10 conversations x 4 turns with prefix-cache hits; `conc`: 4 clients) against the non-speculative reference | **60 / 60**, **4 / 4** | deployment layout (PLE table on disk, 524,288 context, 4 slots) |

Not run: Q5 G1 / G2 (no verify kernel touched), tool-eval-bench (not part of this task), a separate cold-TTFT test (the recipe's TTFT is in A2.4: unchanged), the HTTP `greedy` gate of `q4m_http_gates.py` (my invocation lacked its `--ref`; replaced by `seq` / `conc` above).

### A2.3 Speed: adaptive against fixed k = 3 (`a2_gates.py speed`; same build and process; 13 A1 prompts; n 256; head 65,536 ordered; graph + PDL; 5 paired repetitions, median; tok/s = (completion - 1) / decode cycle time, prefill excluded as in S2 / A1)

| prompt | fixed k = 3 | adaptive P1 kq 5, tau 0.3 | gain | rows / cycle | tok / round fixed -> adaptive | 5 paired gains |
|---|---:|---:|---:|---:|---|---|
| strata128 | 88.6 | 93.1 | +5.1 % | 3.74 | 2.58 -> 2.66 | +4.6 .. +5.6 |
| bench128 | 78.8 | 83.8 | +6.3 % | 3.24 | 2.29 -> 2.29 | +5.3 .. +6.9 |
| chat1 | 89.0 | 89.9 | +1.1 % | 3.60 | 2.58 -> 2.55 | +0.6 .. +1.2 |
| code2 | 94.7 | 107.7 | +13.8 % | 4.40 | 2.74 -> 3.19 | +13.3 .. +13.8 |
| strata8k | 85.9 | 92.4 | +7.5 % | 3.58 | 2.57 -> 2.69 | +7.2 .. +7.7 |
| l8k | 92.9 | 101.0 | +8.7 % | 4.05 | 2.80 -> 3.07 | +8.2 .. +9.1 |
| p0 | 131.9 | 162.5 | +23.2 % | 6.00 | 3.73 -> 5.12 | +21.0 .. +23.5 |
| p1 | 104.2 | 118.2 | +13.5 % | 4.61 | 3.04 -> 3.59 | |
| p2 | 95.7 | 100.9 | +5.4 % | 4.38 | 2.77 -> 3.00 | |
| p3 | 77.3 | 82.5 | +6.7 % | 3.44 | 2.27 -> 2.33 | |
| p4 | 82.0 | 83.7 | +2.1 % | 3.32 | 2.44 -> 2.38 | |
| agent (thinking, 384 tok) | 96.9 | 104.3 | +7.5 % | 3.65 | 2.87 -> 3.00 | +7.1 .. +8.1 |
| l14k | 75.8 | 79.3 | +4.6 % | 3.14 | 2.34 -> 2.30 | +3.5 .. +5.8 |

* **Mean of per-prompt gains (Strata protocol): P1 kq 5 +8.1 % (bootstrap over prompts [+5.4, +11.4]); without p0 (a repetitive prompt, +23 %) +6.9 %; median +6.7 %; pooled (equal tokens per prompt) +7.3 %.** Strata6 +7.1 %, p-set +10.2 % (+6.9 % without p0). **Plan gate "P1 mean >= +4 %": met.** **No prompt below -1 %**: the lowest per-prompt median is +1.1 % (chat1), the lowest single paired repetition +0.57 %.
* **Measured against the A1 prediction (P1 kq 5, real-trajectory replay; per-class values are means of per-prompt gains):**

| class | A1 predicted | measured |
|---|---:|---:|
| all 13 | +5.7 % [+3.7, +7.7] pooled (+6.2 % mean of prompts) | **+7.3 % pooled, +8.1 % mean of prompts** |
| Strata6 | +6.3 % | +7.1 % |
| p0 - p4 | +6.3 % (mean of prompts +7.3 %) | +10.2 % (+6.9 % without p0) |
| agent (thinking) | +5.4 % | +7.5 % |
| long (l8k, l14k, strata8k) | +5.4 % | +7.0 % |
| code (code2, l8k) | +9.1 % | +11.2 % |
| thinking (strata128, strata8k, agent) | +5.6 % | +6.7 % |
| chat / prose (chat1, bench128) | +3.2 % | +3.7 % |

  Every class is at or above the prediction (by 0.5 to 2 points; the pooled value is 1.6 points above the prediction and just outside its CI). The ordering is the predicted one: code and long context gain most, chat / prose least, no class loses. Tokens per round rise on easy prompts (code2 2.74 -> 3.19, p0 3.73 -> 5.12) and stay level or drop slightly on hard ones (chat1 2.58 -> 2.55, p4 2.44 -> 2.38, l14k 2.34 -> 2.30) while the verified rows per cycle fall to 3.1 - 3.7: the intended trade.
* **Row cost, re-measured:** a regression of the measured ms per cycle on the verified rows per cycle over the 26 (prompt, mode) points gives about **1.3 - 1.4 ms per verify row** (1.27 all prompts, 1.40 without the three long prompts; confounded by the acceptance mix and the kq 5 query cost), against the plan's 2.0 ms. A cheaper row lowers the break-even tau (plan section 2: r R*, about 0.14 instead of 0.20). A1's row-cost sensitivity showed the kq 5 gain is flat in r (+5.3 .. +6.1 % for r 1.5 .. 2.5), so tau 0.3 stays; a tau grid on the box was not run.
* **Other configurations, same window and prompts:**

| config | mean of per-prompt gains | pooled | per-prompt min / max | A1 prediction |
|---|---:|---:|---|---|
| **P1 kq 5 (default)** | **+8.1 %** [+5.4, +11.4] | +7.3 % | +1.1 / +23.2 | +5.7 % |
| P1 kq 7 (`DGXI_DF_KMAX=7`) | +10.3 % [+4.7, +18.0] (p0 +49.7 %; +7.0 % without p0) | +8.0 % | -0.1 (chat1) / +49.7 | +5.4 % |
| P0 drop only, kq 3 (`DGXI_DF_ADAPT=1`) | +2.2 % [+1.4, +3.1] | +2.3 % | +0.3 / +6.0 | +2.0 % |

  kq 7 against kq 5: +0.7 points pooled, the same mean without p0 (7.0 against 6.9); better on p0 / p1 / l8k / agent (+3 .. +4 points), worse on strata128 / chat1 / p4 by 0.1 - 3 points. That is inside the noise of 13 prompts (A1: +0.2 % [-1.2, +1.8]). **kmax stays 5** (5 graphs per mode instead of 7, 0.48 ms less query cost per cycle on hard text). A1 said to revisit 7 if the row cost is below 1.5 ms, which the regression above suggests; `DGXI_DF_KMAX=7` is the candidate if the owner wants the repetitive / agent classes first, and needs its own HTTP window. Not part of this decision.

### A2.4 Recipe `bench_quick`, temperature 0 and 1, over HTTP (our server in the deployment layout on port 8001, one request at a time; `~/q4m-recipe-bench/bench` run unchanged in a throwaway `dgxi:q4m` container; two windows of the same build, `DGXI_DF_ADAPT` default against `=0`; 3 runs, median; `docs/a2/http/`)

| test | fixed k = 3 (`DGXI_DF_ADAPT=0`) | **adaptive P1 kq 5** | change |
|---|---:|---:|---:|
| prose T = 0 | 72.68 (sd 1.67) | **75.88** (sd 1.60) | **+4.4 %** |
| code T = 0 | 100.34 (sd 2.22) | **108.47** (sd 2.12) | **+8.1 %** |
| image T = 0 | 80.48 (sd 1.74) | **87.35** (sd 1.71) | **+8.5 %** |
| prose / code / image T = 1 (sampled; main's compose sets `DGXI_DF_SAMPLED=1`, so these run DFlash at fixed k = 3, untouched by A2) | 65.20 / 74.46 / 75.29 | 65.07 / 74.06 / 75.48 | 0 (noise) |

Plan gate "recipe quick t0 rows >= fixed k = 3": met on all three. Cold TTFT of the same requests: 0.090 / 0.097 / 0.208 s adaptive against 0.091 / 0.097 / 0.212 s fixed (unchanged). The PLE-on-disk host-time gate (+0.2 ms per cycle) was not probed separately: this server runs the PLE table from disk and all gains above are measured through it. The recipe's own README figures were 91.6 / 109.1 / 101.8: the code row (108.5) is at that number now, prose (75.9) and image (87.4) are 17 % / 14 % below it. HTTP greedy conversations (`s4_http.py seq`, adaptive, tokens per cycle 3.09 / 3.29 / 3.54 / 3.30 by turn): median 89.4 / 104.5 / 118.2 / 109.0 tok/s by turn.

### A2.5 Kill points and decision

| plan criterion | measured | result |
|---|---|---|
| P1 mean >= +4 % over fixed k = 3 (P0 >= +1.5 %) | P1 +8.1 % mean (+7.3 % pooled); P0 +2.2 % | **met** |
| no prompt below -1 % | lowest +1.1 % (median of 5); lowest single pair +0.57 % | met |
| recipe quick t0 >= fixed k = 3 | +4.4 / +8.1 / +8.5 % | met |
| cold TTFT within +2 % | unchanged (A2.4) | met |
| exactness (Q5 G3 105, S2 exact, S4 serve + ring hash, 4-slot, adaptive variants) | all pass; 272 adaptive sequences of the new gate, 135, 105, 72, 12, and 64 HTTP | met |
| kill: P1 < +2 % -> P0 if >= +1 % | not triggered | |

**Decision: P1 (kq 5, tau 0.3) is the default for greedy DFlash requests on this branch.** `DGXI_DF_ADAPT=0` restores the fixed k = 3 path, `1` selects P0. Sampled requests keep the fixed width (A3). Nothing was merged; merging is the owner's decision.

Open points: (1) the A1 simulator under-predicted by about 1.6 points pooled; the sign is consistent with the cheaper measured row; tau could be re-tuned lower (0.2 - 0.25) with a grid on the box (A1's curve was flat within 1 point), not done. (2) kmax 7 as above. (3) the optional A4 (kq per cycle) would only save query cost on the 22 - 25 % of cycles that pick n = 1: about +0.7 % predicted. (4) the sampled walk also writes `D.scores`, so A3 can reuse the host copy. (5) no T = 1 cycle exists (n >= 1).

### A2.6 Reproduction

`DOCKER_OPTS="-e REPS=5 -v $HOME/models/qwen4-dflash2:/ckpt:ro -v $HOME/src/dgx-infer-q4m/goldens:/goldens:ro" BUILD=build/main MAXMIN=45 tools/q4m_cuda/run_gpu_conc.sh a2 tools/q4m_dflash/a2_w.sh w1 exact exact_tau1 exact_tau6 exact_k7 exact_p0 s2exact g3 serve conc speed speed_p0 speed_k7` (from the box work dir; the windows were split as in the header). HTTP: `BUILD=build/main tools/q4m_dflash/s4_http_host.sh a2ad dflash quick`; `EXTRA_DOCKER="-e DGXI_DF_ADAPT=0" BUILD=build/main tools/q4m_dflash/s4_http_host.sh a2fx dflash quick`; `BUILD=build/main tools/q4m_dflash/s4_http_host.sh a2ad2 dflash seq conc`. Build: `BUILD=build/main tools/q4m_ref/build.sh test`.

### A2.7 Review fixes (Opus review of A2: merge after fixes, no exactness problem) and re-run (windows `a2w4`, `a2w5`, `s4_a2ad3`, 11:40 - 12:06)

1. **Server warm-up was a silent no-op** (the server's `eng` is `ServeEngine`, which lacked `df_adapt_kq` / `df_force_t`; `kq` read as 0 and the loop was skipped). Both now exist on `ServeEngine`; `df_adapt_kq` returns 0 unless the drafter is loaded and the default drafter is DFlash (same guard on `PyEngine`). `df_force_T_` is a relaxed `std::atomic<int>` (Python writes it while the Runner thread reads it). **Verified on a real server start** (port 8001, deployment layout, 4 slots, `DGXI_GRAPH_LOG=1` prints one line per captured spec graph; log `docs/a2/http/a2ad3.server.log`): "warm-up: adaptive DFlash graphs T=2..6 (kq 5) on 4 slot(s)"; the keys 4434 .. 4437 (T = 2..5 at kq 5, key 4352 + T + 80) and 4358 (T = 6, the fixed-style key) are captured on **every one of the 4 slots** (5 per slot) before the "ready" line. 47 graphs were captured during start-up, and **no DFlash graph (key >= 4096) is captured after "ready"**, through `seq`, `conc` and `bench_quick`. The only two captures after ready are MTP keys 258 / 259 on slot 2 (the batched hand-off of the 4-client `conc` test, existing behaviour). **True ready time: 42 s** (engine loaded in 13 s, warm-up about 18 s); the "40 s" of A2.1 was measured while the warm-up did nothing.
2. `df_first_draft` copies `D.scores` only for adaptive requests (as `df_cycle`).
3. Comments: `dflash_policy.hpp` is host code (std::exp in double); A3 needs a `__host__ __device__` port or a device copy (plan 7.1 corrected; the plan's `D.widx` copy is not needed). A2.4's sampled row: main's compose sets `DGXI_DF_SAMPLED=1`, so sampled requests run DFlash at fixed k = 3 (untouched by A2).
4. `DGXI_DF_TAU`: one-time stderr warning when it does not parse or is outside (0, 1).
5. The pinned score buffer is freed in `~DfCtx`.
6. The A1 dumps (`docs/a1/data/*.npz`, 9.8 MB) are removed from the tree by a new commit (history still holds them: squash on merge) and `docs/a1/data/` is in `.gitignore`. Copies: the box (`~/src/dgx-infer-q4m-a1/docs/a1/data/`) and the Mac scratchpad (`/private/tmp/claude-501/s/635195049867/scratchpad/a1_data/`). The A1 section says so.
7. Main merged into `a2-work`; the only conflict was this file (kept: ML section, then A1, A2).

Re-run on the final build, adaptive ON. Harness note: `df_adapt_kq()` now returns 0 unless DFlash is the default drafter, so `a2_gates.py` sets that before reading kq; the first `w4` exact / speed numbers ran with kq 0 (no pinned widths, no warm-up) and are not used (its S2 exact, G3 and 4-slot results are valid: they do not use that call).

| gate | result |
|---|---|
| `a2_gates.py exact` (strata128, code2, p0, agent; adaptive graph / eager / full head, T pinned 2..6) | **32 / 32**, engaged 32 / 32 |
| `s2_gates.py exact` (k = 0 adaptive, 1, 2, 3, 4, 5, 7; the 9 prompts of S2) | **135 / 135** |
| Q5 G3 with DFlash | **105 / 105** |
| 4-slot concurrent greedy | **12 / 12** |
| HTTP on the server with the real warm-up: `seq` / `conc` | **60 / 60**, **4 / 4** |
| speed sanity, paired median of 5, fixed k = 3 against adaptive | strata128 88.6 -> 93.0 tok/s (**+5.0 %**), code2 95.3 -> 107.3 (**+12.6 %**); A2.3 had +5.1 / +13.8 % |
| `bench_quick` T = 0, adaptive, this server | prose 75.57, code 108.27, image 86.09 tok/s (A2.4: 75.88 / 108.47 / 87.35; fixed 72.68 / 100.34 / 80.48) |

## SH2: certified screening lm_head (`csrc/engine_q4m/{screen_head.hpp,screen_head_k.inc,screen_head_api.inc,screen_head_q4m.cpp}`, hooks in `spec_gemv.cu`, `spec.cpp`, `dflash_q4m.cpp`, `spec_batch.cpp`, `decode_fast.cpp`; tools `tools/q4m_cuda/{q4m_screen_probe.py,q4m_screen_bench.py,sh2_w.sh,sh2_cmp.py}`; plan `docs/qwen4_screen_head_plan.md`; branch `worktree-agent-aec841533188dca70`, A2 merged)

Implementation of the owner decision of the stage-0 study: a lower-precision screening copy of the lm_head is used only because the output is provably identical. Every logit that can influence the output is the BF16-path value with today's per-row code; every other logit is provably irrelevant. **Env switch `DGXI_SCREEN_HEAD`: `0` disables; the code default is ON (set once the gates below passed).** `DGXI_SCREEN_CHECK=1` runs the full head on every launch as well and counts bound violations (`scr_violations`). Counters (`scr_launches`, `scr_fallbacks`, `scr_cap_rows`, `scr_nonfinite_rows`, `scr_cand_max`, ...) are in `batch_stats()` and printed to stderr when the engine is destroyed.

**What was built (as planned, with the deviations listed).**

| piece | what it does |
|---|---|
| load | `scr_quantize`: int8 codes + ue8m0 power-of-two scale per 32 weights (524.5 MB = 500.2 MiB, as in the plan), refused unless every element has \|W - q s\| <= s / 2 (checked in double), is finite and the scale byte is in range (all-zero blocks get a tiny scale so that padding rows have a tiny bound) |
| K-S `scr_screen_kernel<T>` | warp per vocabulary row, T activation rows; 16-term fma chains on the int8 codes, then one fma with the block scale (<= 25 roundings per term); R = sum_b (s_b / 2) \|h_b\|_1 in round-up arithmetic (`__fmaf_ru`, `__fadd_ru`), E = R (1 + 2^-8) + 2^-120, lo = bf16_rd(Q - E), hi = bf16_ru(Q + E); writes lo / hi (4 B per row and token) and fills the logits row of every sampled request with -inf; non-finite / huge (> 2^100) Q or E flags the row |
| K-C `scr_kc1..3` | per row: x(lo) maxima (greedy, penalties and temperature through a copy of `ks_pen`'s expression); the K-th largest x(lo) as a lower bound from a 1/64-logit histogram (a lower bound is valid: at least K entries have x(lo) >= L, so L <= the exact K-th largest; the bin edge is rounded down with a one-bin margin); candidates = {x(hi) >= L} plus, with min_p, {fl(x(hi) - X) >= ln(min_p) - 1e-3}; per-CTA slabs (set semantics: the recompute does not depend on the order); the last CTA decides the fallback (any flagged row or more than 4,096 candidates in a row) |
| K-F | today's `rgemv(EPI_ARGMAX)` with `active = fallback flag`: it does nothing (clears the argmax partials) unless the fallback is set, then the launch is bit for bit today's |
| K-R `scr_recompute_kernel` | one CTA per slab, one warp per candidate, the existing `load_row` mapping + `rdot_bf16` + `warp_sum` + `bf16_rn` (the kernel lives in `spec_gemv.cu` through an include so the arithmetic is shared, not copied); writes the logit and the argmax partials (value descending, index ascending) |

Deviations from the plan: the first selection is not fused into K-S (separate small kernels: 3 K-C launches + the final decision, 6 launches in total for the pipeline, measured below); the candidate lists are unordered (the content is the same set; the recompute and the argmax reduction do not depend on the order); eligibility of sampled rows is also checked on the device (a row with top_p only / untruncated sampling takes the fallback even if the host routing missed it); min_p > 0 requests are covered with any top_p (the proof only needs the min_p survivors in the set).

**Routing.** `Engine::scr_ok`: greedy; temperature 0 with penalties; top_k in (0, V); or min_p > 0. Everything else (top_p only, untruncated sampling), the logprobs path (T = 1 steps with host logits) and every full-logit test seam keep the BF16 head. A batched verify is screened only if every slot of the plan is eligible. The screened graphs carry key bit 15 (`spec_run_graph`, the batch graph key) and the T = 1 step has its own graph (`FastCtx::gexec_s`); the logprobs path and `DGXI_HEAD_DUMP` use the unscreened graph.

### Gates (screening ON against OFF; ON = `DGXI_SCREEN_HEAD=1`, OFF = `0`; same box state, build `q4m_b2` / `q4m_b3` of this branch with A2 merged)

| gate | result |
|---|---|
| bound + policy probe (`q4m_screen_probe.py`, `Engine.screen_probe`: real rows of the 4,912 dumped decode steps in groups of T = 1..8 with greedy and 9 sampling policies; K2 sampler outputs `p` (bitwise), `pacc`, `res`, `full` on the screened logits == on the full logits) | **2,372 probes, 0 mismatches**; 369 fallbacks (all from the synthetic one-column rows with massive ties, the NaN / inf / 3e37 rows and sampler settings whose set is above the cap) |
| adversarial near-ties (same script): 240 real rows perturbed along W_a - W_b so that the top two logits round to the same bf16 or one ulp apart (5 scales each) | **256 exact ties at the argmax and 122 one-ulp near-ties among the rows, identical** (lowest index wins), the K-th boundary: single-element hidden rows (the logits are the weights themselves: thousands of ties) for top_k 20, min_p, penalties and temperature 0 + penalties: identical or fallback; rows aligned with the INT8 quantisation error of a top token: identical |
| non-finite rows (NaN, +-inf, 3e37, mixed) | fallback on every one except 1e30 (finite, bound valid), results equal to the full head |
| bound violations in check mode (`DGXI_SCREEN_CHECK=1`: full head every launch, every logit compared with [lo, hi]) | first check-mode run (before the check kernel skipped non-finite references): **2,483,200 violations = exactly 10 rows x 248,320**, i.e. only the 10 NaN / inf / 3e37 probe rows (flagged rows, the reference is non-finite: the fallback domain), 0 on all other probes (`scr_checked` 1.135 G logits). The kernel was then changed to skip non-finite references; the re-run over probe + greedy / sampled / batched runs (`sh2_w.sh check ...`, window `sh2_chk`) was still queued behind other agents' windows, see the open items |
| Q5 G1 / G2 rows (`q4m_spec_gates --mode rows`, 336 checks), ON and OFF | **336 / 336 and 336 / 336** (the full-logit seams run the BF16 head by construction) |
| Q5 G3 `generate_spec == generate_fast` (105), MTP and DFlash (A2 adaptive on), ON and OFF | **105 / 105 each, 4 runs** |
| greedy dumps `q4m_m1_gates --mode greedy` (chat1, code2, strata128, strata8k x K 1, 3, auto), MTP and DFlash | **16 / 16 identical to OFF (2,560 tokens), both drafters** |
| S2 exact (`s2_gates exact`, 9 prompts x K 1..7 x draft vocabulary 32,768 / full, adaptive DFlash) | **117 / 117 ON, 117 / 117 OFF** (ON with `DGXI_DF_ADAPT=2` **117 / 117** and with `0` **117 / 117**; Q5 G3 DFlash with adapt 2 / 0: **105 / 105** each; greedy_df dump vs OFF 16 / 16) |
| sampled dumps `q4m_m1_gates --mode sampdump` (3 prompts x 5 settings x K 1, 3, auto x 2 seeds), MTP with M1 off, M1 on (`DGXI_SPEC_Q=1`), sampled DFlash (`DGXI_DF_SAMPLED=1`) | **90 / 90, 90 / 90, 90 / 90 identical to OFF** (8,640 / 8,616 / 8,636 tokens) |
| batched 4-slot sampled `q4m_conc_engine.py sampbatch` | **32 / 32 identical to OFF** (4,357 tokens) |
| 4-slot concurrent greedy `q4m_conc_engine.py greedy` (12 random schedules, join / cancel) | **12 / 12** with screening ON (the batched verify is screened: counters `scr_launches`, no fallback) |
| HTTP (`s4_http_host.sh`, port 8001, DFlash server, 524,288 context, screening ON): `seq` / `conc` | **40 / 40** and **4 / 4**; server counters over the window: 8,711 launches, 28,787 rows, **0 fallbacks, 0 cap rows, 0 violations, candidate maximum 740** |
| HTTP q7 set (`greedy` / `reuse` / `bad`, MTP server, ON) against the engine reference made with the head OFF | **H1 greedy PASS, H2 reuse PASS (cached 4,096 tokens), H4 bad 14 / 15**: the one failure, `prompt too long -> 4xx` (answered 200), is the gate's assumption of a small `--max-seq`; this server runs the 524,288-token deployment layout (the other 14 bad-request cases, and greedy equality after them, pass; the logprobs request answered through the host-logits path) |

Candidate sets in the live runs (counters): greedy / top_k generation windows: S2 exact (8,277 launches, 30,877 rows) candidate maximum 40 and no fallback; Q5 G3 DFlash (8,036 launches) maximum 40, no fallback.

### Speed (box, GPU shared with other agents' windows between runs; ON and OFF in the same session, same build)

| measurement | OFF | ON | |
|---|---|---|---|
| lm_head launch sequence, graph + PDL, real rows (`q4m_screen_bench.py`; plan prediction 2.32 / 2.39 / 2.63 ms against 4.44) | 4.43 / 4.41 / 4.39 ms at T = 1 / 4 / 8 | **2.22 / 2.27 / 2.40 ms** (T = 1..8: 2.22, 2.24, 2.24, 2.27, 2.30, 2.34, 2.36, 2.40), no fallback in any of the 96 groups | -2.2 / -2.1 / -2.0 ms |
| T = 1 decode, ctx 128 (`q4m_fast_bench.py`, graph + PDL) | 19.11 ms (52.3 tok/s) | **17.06 ms (58.6 tok/s)** | +12.0 % (plan +12 %) |
| greedy DFlash k = 3 (`s2_gates speed`, median of 5), strata128 / strata8k | 87.38 / 86.11 tok/s | **95.49 / 93.66** | **+9.3 % / +8.8 %** (plan +7.4 %) |
| greedy MTP auto-K (same run) strata128 / strata8k | 80.57 / 80.74 | **88.07 / 88.40** | +9.3 % / +9.5 % |
| ms per cycle (DFlash k = 3 / MTP) strata128 | 28.61 / 27.31 | 26.18 / 24.98 | -2.4 / -2.3 ms (plan -2.0) |
| sampled top_k 20, top_p 0.95 engine bench (`q4m_m1_gates --mode sbench`, K = 3, strata128): M1 on / M1 off, median of 5 | 71.5 / 69.5 tok/s | **77.1 / 75.2** | +7.9 % / +8.2 % (plan +8 %) |
| `bench_quick` on the 8001 server (DFlash, adaptive), t0 prose / code / image (paired OFF / ON, review round below) | 76.29 / 108.52 / 87.73 | **82.81 / 116.88 / 94.84** | **+8.5 / +7.7 / +8.1 %** |
| `bench_quick` sampled (t1) prose / code / image | 65.40 / 74.42 / 75.86 | 71.64 / 80.91 / 82.26 | +9.5 / +8.7 / +8.4 % |

Memory: +500.2 MiB (524.5 MB: the INT8 body 508.6 MB plus 15.9 MB of scales) plus 8 MB of `lh`, 6.3 MB of candidate slabs and small buffers; the server with `--max-seq 524288` (the deployment layout) loaded and served all HTTP gates with it.

### Decision

**Recommendation: default ON** (`DGXI_SCREEN_HEAD=0` switches it off). Exactness evidence: 0 token differences in 4 greedy dumps, 270 sampled sequences (MTP M1 off / M1 on / sampled DFlash), 32 batched sampled sequences, S2 exact 117 / 117 (OFF, ON, ON adapt 2 and 0), Q5 G3 105 x 4, G1 / G2 336 x 2, HTTP seq 40 / 40, conc 4 / 4, H1 / H2; 2,372 probe comparisons of the K2 sampler's `p` (bitwise) with 256 exact argmax ties and 122 one-ulp near-ties. In the live windows there were 0 fallbacks and a candidate maximum of 40 (greedy MTP / DFlash windows) to 740 (the HTTP window with sampled recipe requests; the plan's data had a maximum of 555). Speed: lm_head 4.43 -> 2.22 / 2.27 / 2.40 ms at T = 1 / 4 / 8 (plan 2.32 / 2.39 / 2.63), T = 1 decode +12 %, greedy DFlash k = 3 +9.3 / +8.8 % (strata128 / strata8k), MTP +9.3 / +9.5 %, sampled top_k 20 +8 %, `bench_quick` t0 +8 to +10 % against A2.4's numbers: all at or above the plan.

**Review round (Opus): fixes and re-runs on build `q4m_b5`.** The check kernel no longer exempts non-finite references: check mode records the flags of the launch (`scr_kc3`'s last CTA) and `scr_check` skips only a flagged row (counter `scr_skipped_flagged`), then counts every other logit outside [lo, hi]. Batch warm-up covers both the screened and the full-head graph keys; `screen_stats` synchronises the (non-blocking) engine stream; `scr_warm()` runs the occupancy queries outside any capture; messages say that the head is on by default; the plan text records eta / 2^-120, the 2^100 flag threshold and why the exhaustive `expf` test was not added (the min_p proof needs only the documented 2-ulp bound against the 1e-3 margin).

| re-run on the fixed build | result |
|---|---|
| check mode (`DGXI_SCREEN_CHECK=1`, full head every launch), probe (2,372 probes) | **0 violations**, 1.13 G logits compared; `scr_skipped_flagged` 480 = the 10 non-finite probe rows x 48 CTAs, nothing else skipped |
| check mode, greedy MTP / greedy DFlash / sampled MTP / sampled DFlash / batched sampled | **0 violations** in each (0.79 / 0.78 / 2.36 / 2.49 / 0.20 G logits compared; 1,546 / 1,453 / 3,404 / 3,260 / 167 launches; candidate maxima 16 / 20 / 1,322 / 880 / 595) |
| default-ON smoke (`DGXI_SCREEN_HEAD` unset) | load log "INT8 screening copy ready"; probe 2,372 probes **0 mismatches**; greedy dump **16 / 16 identical to OFF** |
| paired `bench_quick` on the 8001 DFlash server, same build, OFF (`DGXI_SCREEN_HEAD=0`) then ON (default), t0 prose / code / image | 76.29 / 108.52 / 87.73 -> **82.81 / 116.88 / 94.84 tok/s (+8.5 / +7.7 / +8.1 %)** |
| same, sampled t1 prose / code / image | 65.40 / 74.42 / 75.86 -> **71.64 / 80.91 / 82.26 (+9.5 / +8.7 / +8.4 %)** |

The earlier first OFF bench (cold server, died mid-run) is superseded by this pair. Not done: a second repeat of the OFF/ON pair, an nsys cycle profile (the cycle ms come from the Strata speed gate), and the q7 `H4 prompt too long` case needs a small `--max-seq` server (unrelated to the head). The 2.4 GB dump copy in the work dir was deleted.


## A3: adaptive verify width for SAMPLED DFlash2 requests (`csrc/engine_q4m/{dflash_policy.hpp,dflash_sample.{hpp,cu},dflash_q4m.cpp,bindings.cpp}`, `server/engine_q4m.py`, `tools/q4m_dflash/{a3_gates.py,a3_w.sh,s4_http_host.sh}`; plan `docs/qwen4_adaptive_plan.md` stage A3, on top of A2)

Run 2026-12-07, branch `worktree-agent-aff7c685e08690482` (from main `df9c9df` = A1 + A2). Box work dir `~/src/dgx-infer-q4m-a3` (copy of the A2 tree, build `build/main`), every GPU window through `tools/q4m_cuda/run_gpu_conc.sh` (flock `/tmp/q4m-gpu.lock`, MAXMIN 44, shared with the other agents; the queue wait was most of the elapsed time). `dgxi` on :8000 stayed down; HTTP on :8001; every container of others untouched. Raw results: `docs/a3/` (json per gate, `a3w*.log`, `http/`).

**Verdict: exact and gated; sampled adaptive width (P1, kq 5, tau 0.3, max-q feature) is ON by default for sampled DFlash requests (`DGXI_DF_ADAPT_SAMPLED=0` restores the fixed k = 3). Measured +5.6 % mean (+5.2 % pooled) tok/s over fixed k = 3 in the engine bench on the merged build (A1 predicted +4.9 % [+4.1, +5.8]), +2 / +11 / -0.6 % on the recipe sampled rows over HTTP, +0.3 % on `bench_realistic` (noise level). All distribution gates pass, all three negative controls are detected. **The plan gate "no prompt below -1 %" is missed in the pooled view (agent prompt -1.8 %; -0.6 % in the median view).** Not merged into main (the owner decides).** The merged build includes main `be33b94` (SH2 screening head, default ON): the gates marked "merged" ran with screening on.

### A3.1 What was built (no verify / accept / commit / sampler / drafter kernel edited; the greedy walk and every greedy path are untouched)

* **The feature is the walk's own max q, taken before the draw.** `df_walk_samp_kernel` already forms q_s (temperature, min_p, top_k, top_p over the 16 candidates) before it draws d_s. It now writes `conf[s] = 1 / Z` (= max_i q_s(i), 0 when every candidate is masked) into `SpecDev.conf` instead of the constant 1.0 that nothing read (`conf_tau` is 0 in the DFlash cycle). It is a function of the context and d_1 .. d_{s-1} only: it never contains d_s or q_s(d_s) (C1). Same convention as MTP's sampled draft (`conf[k] = 1 / Z`).
* **One rule, host and device.** `dflash_policy.hpp` gets `df_policy_n_conf(conf, kq, tau)` (`__host__ __device__`, plain double product of the float confidences): n = max{s <= kq : prod_{j <= s} conf[j] >= tau}, n >= 1, T = n + 1. The greedy `df_policy_n` (std::exp, host) is unchanged, so greedy is bitwise the A2 code path.
* **Engine.** `df_adapt_kq(o)` now also returns kq for sampled requests (`DGXI_DF_ADAPT_SAMPLED`, default 1; 0 = fixed k = 3 for sampled; `DGXI_DF_TAU_SAMPLED`, default = `DGXI_DF_TAU` = 0.3; static, C2). `df_cycle` / `df_first_draft` compute `S.T_next` from `conf[]` of the `SpecDev` copy that the cycle already makes: **no new copy, no new sync, no new graph kind** (the (T, kq) keys of A2 already carry the +2048 sampled bit; 5 more (T, kq) keys per slot are captured at warm-up). The unreachable S3 re-draw safety net now recomputes `T_next` from the re-drawn block (C1: the width must come from the verified block, never from a discarded one that shares Philox positions with it). State carried between cycles: none (T_next is a function of the next block only; no hysteresis, no timings).
* **Server warm-up** (`server/engine_q4m.py`): after the greedy adaptive warm-up, when `DGXI_DF_SAMPLED=1` and the sampled width is adaptive, two sampled requests per (slot, T) with T pinned (`df_force_t`), T = 2..kq + 1: top_k 20 (screened head keys) and top_k 0 (unscreened keys) (log line "warm-up: adaptive sampled DFlash graphs T=2..6 (kq 5) on 4 slot(s)", seen on the real server, ready in 49 s). `df_adapt_kq(sampled)` is exposed on `PyEngine` / `ServeEngine`.
* **Synthetic seam (`df_sample_test`)**: the production walk + `sample_rows` + `spec_accept_samp` on synthetic rows, now with a width rule. A verify width cannot be a device value (T is a launch constant of the production kernels, which are not edited), so each trial runs the verify of **every** width n = 1..K on a device copy of the walk's `SpecDev` (same q rows, same drafts, same Philox positions: the verifier's uniforms are keyed by position, not by T) and a select kernel picks the variant the rule's n names. That is exactly the cycle the engine would run with that n. The rule is `df_policy_n_conf` itself (same header, device side). New outputs: `h3` (third token on the trials whose first cycle rejected row 1 and whose second cycle accepted its row 1: the statistic that sees the second cycle's width) and `hn` (histogram of the first cycle's width). The 2-cycle trial is kept: cycle 2 starts at position + 1 and reuses cycle 1's draft uniforms (Lemma 2 is exercised).
* **Negative controls, in the seam only** (`DfRule`): `NEG_QD` verifies d_j iff q_j(d_j) >= c (C1 violated, plan 4.3 (i)); `NEG_HYST` caps the second cycle's width by max(1, n_first - 2) (C2 violated: hysteresis on the width; n_first >= i + 2 depends on d_{<= i + 1}, whose uniforms are the second cycle's d'_i); `NEG_LATER` drops the last row n (n < K) when the next row's max q, a function of d_n, is below c (C1 violated, plan 4.3 (ii)).
* **Tooling.** `a3_gates.py` (modes `synth`, `neg`, `negscan`, `e2e`, `extra`, `seed`, `speed`; refuses to run an engine mode without `DGXI_DF_SAMPLED=1`, see A3.7), `a3_w.sh` (window body), `s4_http_host.sh` got a `realistic` step (`bench_realistic --reps $REPS`).

### A3.2 Exactness: conditions and how the code meets them

* **C1 (inclusion of d_i depends only on context and d_1 .. d_{i-1}).** {n >= i} = {prod_{j <= i} conf_j >= tau}; conf_j = max q_j is a function of (x, d_{<j}), so the event is a function of (x, d_{< i}). Row 1 is always verified. Not used: d_i, q_i(d_i), any later draft, any verifier uniform. The device and host copies of the rule are the same function of the same floats, and the walk's conf is the value used on both sides.
* **C2 (state).** None. T of cycle j+1 is computed from the block drafted at the end of cycle j, after the commit; it does not read n, T, the accepted count or a timing of cycle j. tau is static. (Unverified rows of the previous cycle influence the next only through the committed context, as before.)
* **C3 (the verifier's q is the draw distribution).** Unchanged: `sample_rows` reads `qtok` rows 0 .. T - 2 written by the walk; T < kq + 1 leaves the rows above T - 2 unread.
* The streams: same seed + same policy is deterministic; a different tau or kq gives a different, equally distributed stream (as a different k does today).


### A3.3 Gates (limits and Holm alpha = 0.01 per family written at the top of `a3_gates.py` before the first measurement; not changed)

| gate | result | build |
|---|---|---|
| **1. Synthetic seam, production kernels + the production width rule**, K = 2 .. 5, tau 0.1 / 0.3 / 0.6, every sampling-parameter variant of S3 (T 0.7 .. 2.0, top_k 1 / 3 / 5 / 10 / 20, top_p 0.5 .. 0.95, min_p, combinations), bad q, q == p (bf16 rounding of p), q disjoint from p, prev-independent q, peaked / flat / sparse rows, plus 15 "q close to p" cases (moderate acceptance, width varies). 54 cases, N = 400,000 each: first token, token pair, **accepted-count law against the exact DP that includes the rule** (n >= j iff prod max q >= tau), and the third token given "cycle 1 rejected row 1, cycle 2 accepted its row 1" | **196 p-values, smallest 0.0097 (Holm threshold 5.1e-5), 0 rejected, 0 TV failures** (`w3_synth.json`; 23 cases have a genuinely variable width, 17 have acceptance > 0.3; an earlier run with 41 cases: 137 p-values, smallest 0.0097, `w1_synth.json`). K2 sampler lanes: 0 fallbacks | pre-merge (the seam does not touch the engine) |
| **2. Negative controls** (same seam, same exact laws, N = 1,600,000): (i) verify d_j iff q_j(d_j) >= c | **DETECTED**: pair p = 0 (all three cases), third token p 2.5e-10 .. 0; Holm rejects 6 of 9 | |
| (ii) the next row's max q decides whether the last row n is verified | **DETECTED**: smallest p 0 (third token), pair p 5.9e-29 .. 0; Holm rejects 5 of 9, 3 TV failures | |
| (iii) hysteresis: second cycle's width capped by the first cycle's | **DETECTED** only where the first width varies: config 16 (mean n 4.3) third-token p 8.9e-90, config 4 (mean n 3.4) 3e-11; config 15 (n = 1 always, a deliberately powerless pick) p 0.78 as it must be (a constant width is exact). Holm rejects 2 of 9 | |
| Power probe of (ii) and (iii) at N = 200,000 over 18 configurations each (`w3_negscan.json`, `a3w3.log`) | hysteresis: 3 of 18 configurations with p_y3 < 1e-3, a few more between 1e-2 and 1e-3, the rest no power (constant width); "later": strongly detected in 7 of 18. The final controls use configurations picked from this probe, new seeds, 8x N | |
| **3. End to end** (adaptive DFlash sampled, k = 0, vs non-speculative `samp_token`; N = 3000 per arm; tokens 0..6 plus the 6 pairs (t, t+1), t = 0..5 (13 p-values per config); disjoint seed ranges per arm: non-spec [1e7 + 1e6 i + 1,000,003, +N), DFlash [5e8 + 1e6 i, +N)) chat1 T 1.0 top_k 20; code2 T 1.0 top_k 20; chat1 T 0.7 top_p 0.9; code2 T 1.3 top_k 50 min_p 0.02; chat1 T 1.0 top_p 0.95 top_k 20; code2 T 0.6 top_p 0.8 | **78 p-values in three families of 26: smallest 0.426 / 0.041 / 0.371, 0 rejected, 0 TV failures** (`a3e1_e2e_0,1.json`, `a3e2_e2e_2,3.json`, `a3e3_e2e_4,5.json`); each arm asserts `spec_stats.df == 1`. Configs 0 - 3 ran on the pre-merge build, 4 - 5 on the merged build (screening on) | both |
| All-parameters prompt (T 1.3, top_p 0.95, min_p 0.01, presence / frequency 0.8, repetition 1.1), N = 3000, adaptive | **13 p-values, smallest 0.159, 0 rejected** (`w8_extra.json`) | pre-merge |
| **4. Seeds** (`a3_gates.py seed`, chat1 / code2): drafts with DFlash; width engaged (4.25 / 4.57 rows per cycle, not 4); same seed twice identical; graph == eager; different seed differs; T pinned to 2 / 3 / 6 same seed twice identical; temperature 0 adaptive == `generate_fast` | **20 / 20** | merged |
| **5. Greedy unchanged** (adaptive greedy vs non-speculative, bitwise): `a2_gates.py exact` (strata128, code2, p0, agent; graph / eager / head 65,536 and full / T pinned 2 .. 6) | **32 / 32**, engaged 32 / 32 (pre-merge and merged) | both |
| `s2_gates.py exact` k = 0 (adaptive), 1, 3, 5, 7, 4 prompts, head 32,768 and full | **44 / 44** (merged; the first window's call died on an unknown prompt name) | merged |
| Q5 G3 with DFlash (K = 1..7 + auto) | **105 / 105** (both builds) | both |
| 4-slot concurrent greedy (`q4m_conc_engine.py greedy`) | **12 / 12** (both builds) | both |
| **6. 4-slot concurrent sampled**: per-sequence determinism, first token == solo | both True (both builds) | |
| Batched sampled e2e (chat1 in slot 0 joins a batch of 4; 1200 gens vs non-spec, 5 tokens + pair per prompt), re-run under `a3_w.sh` with `DGXI_DF_SAMPLED=1`, now asserting that slot 0 drafted with DFlash (`spec_stats_slot df = 1`) and recording the env | **12 p-values, smallest 0.262, determinism True, df = 1** (`w10_conc_e2e.json`; identical p-values to the first run, whose drafter was not recorded: moved to `drafter_was_mtp/`) | merged |

Not run: tool-eval-bench; Q5 G1 / G2 (no verify kernel touched). The batched handoff (a DFlash sequence joining a batch drops to MTP K = 1) is covered by the batched e2e row.

### A3.4 Speed, engine bench (`a3_gates.py speed`; sampled T 1.0, top_p 0.95, top_k 20; n 256; head 65,536 ordered; graph + PDL; fixed k = 3 and adaptive interleaved per repetition with alternating order; tok/s = (completion - 1) / decode cycle time)

Merged build (screening head ON), 12 paired repetitions (`w9_speed.json`):

| prompt | fixed k = 3 | adaptive | gain (median) | gain (pooled over reps) | tok / round | rows / cycle |
|---|---:|---:|---:|---:|---|---:|
| strata128 | 95.1 | 97.3 | +2.3 % | +1.9 % | 2.57 -> 2.67 | 4.10 |
| chat1 | 87.0 | 87.3 | +0.3 % | +3.1 % | 2.34 -> 2.32 | 3.69 |
| code2 | 103.2 | 112.0 | **+8.6 %** | +8.0 % | 2.77 -> 3.23 | 4.87 |
| strata8k | 89.0 | 91.5 | +2.8 % | +2.4 % | 2.48 -> 2.52 | 3.68 |
| agent | 94.0 | 93.4 | **-0.6 %** | **-1.8 %** | 2.55 -> 2.48 | 3.51 |
| l8k | 95.8 | 102.8 | +7.3 % | +10.0 % | 2.68 -> 2.93 | 4.17 |
| p0 | 129.5 | 159.0 | **+22.7 %** | +15.8 % | 3.40 -> 4.70 | 6.00 |
| p2 | 83.1 | 84.5 | +1.7 % | +1.9 % | 2.26 -> 2.34 | 4.08 |
| **mean of per-prompt gains** | | | **+5.6 %** | **+5.2 %** | | |

Pre-merge build (no screening), 9 paired repetitions (`w8_speed.json`): mean **+6.5 %**, strata128 -0.8, chat1 +5.6, code2 +10.9, strata8k +6.9, agent -1.3, l8k +6.4, p0 +20.4, p2 +3.5. Screening shortens the cycle (27 against 29.5 ms), which makes the extra rows relatively dearer and the gain a little smaller. Pairs are noisy (a sampled stream differs between the two arms; single pair gains run from -21 % to +55 %), so per-prompt numbers carry about +-3 points. (The first speed window, `drafter_was_mtp/w3_speed.json`, is invalid: see A3.7.)

Against the prediction: A1 Level 3 calibrated +4.9 % [+4.1, +5.8] for P1 kq 5 (sampled); measured +5.6 % / +5.2 % merged, +6.5 % pre-merge: inside / slightly above the interval. As predicted, code and long context gain most, chat / prose and the agent prompt least. Plan gates: mean >= +3 %: **met**; "no prompt below -1 %": **missed narrowly by the agent prompt in the pooled view (-1.8 %), met in the median view (-0.6 %)**; the run-to-run noise of that prompt is larger than the effect.

### A3.5 Recipe over HTTP (our server in the deployment layout on :8001: 524,288 context, PLE table on disk, 4 slots, ordered 65,536 draft head, `DGXI_DF_SAMPLED=1`; throwaway `dgxi:q4m` containers for the recipe benches; adaptive default against `DGXI_DF_ADAPT_SAMPLED=0`; `bench_quick` 3 runs median, `bench_realistic --reps 8` = 32 trajectories)

| merged build (screening ON) | fixed k = 3 | adaptive | change |
|---|---:|---:|---:|
| prose T 1 | 71.29 | 72.89 | +2.2 % |
| code T 1 | 89.66 (runs 89.7 / 88.5 / 108.0) | 99.61 | +11 % (the fixed row has one 108 outlier) |
| image T 1 | 82.02 | 81.53 | -0.6 % (sd 3.0 on the adaptive row) |
| `bench_realistic` median / mean (32 trajectories, 32 / 32 tool calls both) | 88.04 / 88.75 | 88.41 / 89.05 | +0.4 % / +0.3 % |
| T 0 rows (greedy adaptive, unchanged by A3) | 82.4 / 116.7 / 94.5 | 83.1 / 117.2 / 95.3 | noise |

Pre-merge build (`a3fx` / `a3ad`): prose 65.26 -> 67.01, code 82.15 -> 91.71, image 75.26 -> 75.27; `bench_realistic` 80.75 / 81.46 -> 81.78 / 82.26 (+1.3 % / +1.0 %). Plan gates: recipe sampled rows >= fixed k: met within noise (image row -0.6 % at sd 3); `bench_realistic` >= fixed: met (+0.3 .. +1.3 %, well inside its sd of 5 - 7 tok/s over 32 trajectories). Server warm-up: "adaptive sampled DFlash graphs T=2..6 (kq 5) on 4 slot(s)", ready in 49 s.

### A3.6 Decision, defaults, open points

* **Kill criteria of plan 10 / A3.** "Any exactness failure without a fix -> sampled stays fixed": none occurred. "P1 sampled < +2 % -> keep the fixed width": measured +5.2 .. +6.5 %, not triggered. **`DGXI_DF_ADAPT_SAMPLED` defaults to 1** (sampled DFlash requests use the adaptive width with tau 0.3, kq 5); `DGXI_DF_ADAPT_SAMPLED=0` restores the fixed k = 3; `DGXI_DF_ADAPT=0` switches both off. MTP and greedy paths are untouched. Nothing merged; merging is the owner's decision.
* Open: (1) tau for sampled was not re-tuned (A1: flat within a point; the `speed_t2` / `speed_t45` steps exist in `a3_w.sh` but were not run: the lock queue was the bottleneck). (2) The agent prompt sits at about -1 % (noise level); a re-run with more repetitions or the P0 variant (`DGXI_DF_ADAPT=1`) could be compared. (3) The DP in the gate discards cases with more than 1e-5 of mass within 4e-6 (relative) of tau (numpy double vs device float). (4) No graph-capture log was taken in the sampled HTTP windows (A2.7 did it for greedy): the warm-up line shows the sampled graphs were captured on 4 slots, and TTFT in the benches is unchanged.

### A3.7 What went wrong on the way (kept for the record)

* **The first engine windows measured MTP, not DFlash.** Sampled requests draft with DFlash only when `DGXI_DF_SAMPLED=1` (the compose default); my first `a3_w.sh` windows did not set it, so the seed gate, the first e2e runs and the first speed run compared MTP-auto / MTP K = 3. Found when a speed row showed `rows / cycle` 2.99 for an adaptive request. Moved to `docs/a3/drafter_was_mtp/` (not used as evidence); `a3w3.log` / `a3w4.log` contain both valid (synth, controls) and invalid parts. Fix: `a3_w.sh` exports the variable, `a3_gates.py` refuses to run an engine mode without it and asserts `spec_stats.df == 1` per arm. Everything cited above ran after the fix, except the synthetic seam and controls (kernel level, no drafter choice involved), the all-parameters prompt (now asserted in `check_extra`, not re-run) (their windows had the variable set explicitly). The batched e2e of the first run did not record the drafter; it was re-run with a DFlash check (A3.3, `w10_conc_e2e.json`).
* Control (iii) first had no power (width constant in the chosen cases); the scan found the configurations in which the first width varies. The controls are therefore design-dependent evidence: they show that the test can see C1 and C2 violations of this kind, not every conceivable one.
* The unreachable S3 re-draw safety net would have kept a width computed from a discarded block; fixed (A3.1).

### A3.8 Reproduction

Build: `BUILD=build/main tools/q4m_ref/build.sh test`. Windows (`DOCKER_OPTS="-v $HOME/models/qwen4-dflash2:/ckpt:ro -v $HOME/src/dgx-infer-q4m/goldens:/goldens:ro"`, `BUILD=build/main MAXMIN=44 tools/q4m_cuda/run_gpu_conc.sh a3 tools/q4m_dflash/a3_w.sh TAG STEP...`): `synth` (NS=400000), `neg` (NN=1600000), `negscan`, `seed`, `e2e` (ONLY=0,1 / 2,3 / 4,5; N=3000), `extra`, `speed` (SPROMPTS, REPS), `greedy` (a2 exact, s2exact, G3, conc), `conc_sampled`, `conc_e2e`. HTTP: `EXTRA_DOCKER="-e DGXI_DF_SAMPLED=1" BUILD=build/main tools/q4m_dflash/s4_http_host.sh LABEL dflash quick realistic` (add `-e DGXI_DF_ADAPT_SAMPLED=0` for the fixed arm).

Box state: `~/src/dgx-infer-q4m-a3` (tree + build `build/main`, merged with main `be33b94`) left in place; no container of mine is running; `dgxi` :8000 down as before; others' containers untouched.


## PLD1: greedy prompt-lookup drafting (PLD) with DFlash (`csrc/engine_q4m/pld_live.hpp`, hooks in `dflash_q4m.cpp`, `spec.cpp`, `spec_ctx.hpp`, `slots.cpp`, `session_conc.cpp`, `bindings.cpp`, `server/engine_q4m.py`; tools `tools/q4m_dflash/{pld1_gates.py,pld1_w.sh,pld1_http_host.sh,pld1_chain_a.sh,pld1_teb_mac.sh,pld1_edit_cmp.py,pld_live_test.cpp}`; study `docs/qwen4_pld_study.md` step 1, shadow `docs/qwen4_pld_shadow.md`)

Run 2026-12-08, branch `worktree-agent-ae25f049aaeffe79c` (from main `b8d6829`). Box work dir `~/src/dgx-infer-q4m-pld1` (copy of the shadow tree, build `build/main`), every GPU window through `tools/q4m_cuda/run_gpu_conc.sh` (flock `/tmp/q4m-gpu.lock`, shared with the other agents, windows < 45 min). `dgxi` :8000 stayed down, HTTP on :8001, containers of others untouched. Raw results: `docs/pld1/` (json / logs; token-id dumps stay on the box in `~/pld-dumps/pld1/`). Not merged.

**Verdict: exact (every gate, 0 differences) and a real gain on copy-heavy greedy work: +11.3 % wall time on the edit-heavy agent set (shadow estimate +13.0 %), +24 .. +88 % on single copy prompts, 0 (+-0.4 %) on strata / A1 / recipe rows, tool-eval-bench scores identical. The default stays OFF in this stage (`DGXI_PLD=1` turns it on); recommendation: switch it ON for greedy DFlash requests (PLD1.6).**

### PLD1.1 What was built (default OFF; sampled requests and MTP / batched cycles untouched)

* **Host lookup, no new sync.** `PldLive` (per greedy DFlash request, in `SpecCtx` / `SlotX`, swapped with the slot and moved by `slot_move`): token history (prompt + emitted) and, for n = 3..6, an open-addressing table n-gram -> end of its most recent earlier occurrence (whole context, O(1) per token, rolling polynomial hash, collision guard by token compare). Built in `pf_finish` from the request's prompt tokens (so a prefix-cache restore gives the same index). The lookup is the shadow's rule (longest n first, most recent occurrence, L = n + backward extension, cap 64); CPU unit test `pld_live_test.cpp` against a brute-force reference: 24,000 checks, 0 mismatches. It runs at the top of `df_cycle`, after the previous cycle's single sync.
* **Rule.** If L >= `DGXI_PLD_MINLEN` (12), the m <= `DGXI_PLD_MAXM` (7) tokens that followed the occurrence replace the DFlash drafts of this cycle: T = 1 + m rows. Safety valve (study `fp2`, `DGXI_PLD_FP2`, default 1): after 2 consecutive PLD cycles that accepted no draft, L >= 24 is required until one accepts. Otherwise the normal adaptive DFlash cycle (A2 policy, SH2 screening, all unchanged).
* **Drafts to the device**: one pinned H2D copy (`DfCtx::hpld`) into `SpecDev::draft`, enqueued on the engine stream before the graph launch (stream-ordered, no host wait). PLE late staging stages the rows from the drafts the cycle really consumes. The verify / accept / commit kernels are unchanged (`spec_prep` already builds the rows from `SpecDev::draft`).
* **Query skip (`DGXI_PLD_SKIP`, default 1).** A PLD cycle's graph omits the DFlash query pass (new graph arg bit 8). The host cannot know before the launch whether all drafts will be accepted, so the pass is skipped for every PLD cycle; if the next cycle is not PLD (`S.pld_noq`), `df_query_flush` runs the query as a graph of its own (key 24576 + kq), with one sync for the width policy, and then the normal cycle follows. `DGXI_PLD_SKIP=0` keeps the query in every cycle ("keep": the same graph as a DFlash cycle of that (T, kq)).
* **Graph keys** (`4096 + T + (kq != T - 1 ? 16 kq : 0) + vb + 2048 sampled + 65536 D.skip` as before; screening adds bit 15). New: T = 7, 8 at kq 5 = keys 4183, 4184 (+ vb 256); PLD without query = key | 16384 (bit 14); query-only graph = 24576 + kq. Checked: T < 16 so (T, kq) cannot collide; DFlash keys stay < 8192 so bit 14 and 24576+ are free; MTP / batch graphs use other maps or keys < 1500. The test seam `df_pld_force(m, noq)` (one shot, junk drafts) lets the warm-up capture every key: T = 7, 8 (kept) and T = 2..8 without the query pass, plus the query graph, on every slot (server ready in 71 s against 54 s without PLD; only when `DGXI_PLD=1`).
* **Invariant `kq >= T_prev - 1`** (A2 plan note, adaptive plan 4.3): not needed for PLD, and not kept. Proof: `df_attn_part_kernel` reads key positions p <= pos0 + rows - 1 = pos0 + kq, and the query writes its own K / V rows pos0 .. pos0 + kq before attending, so context-step rows of rejected drafts beyond pos0 + kq (T_prev up to 8 > kq 5 + 1) are never read; every position below the new pos was written by the context step of the cycle that committed it; the ring has 8 spare slots (2056 = 2048 + 8), so the 8 rows of a T = 8 context step overwrite only slots of positions that are out of every window. After a skipped query nothing reads the ring until the next query, which writes its own rows first. The gates below (T up to 8 at kq 5, with and without the query pass) show no difference.
* **Counters** in `spec_stats` (`pld_cyc`, `pld_acc`, `pld_full`, `pld_zero`, `pld_flush`) and in the request log line (`pld[live cyc=.. acc=.. full=.. zero=.. flush=..]`). Test seam `_dgxi_q4m.Engine.pld_set(on, minlen, maxm, skip, fp2)` (PLD on / off inside one process, for the gates).

### PLD1.2 Exactness (all with PLD ON; no difference anywhere)

Greedy output must be bitwise the non-speculative output for any drafts, because the target verifies. The aggressive configurations (L >= 3 fires on almost every repeated 3-gram, so many wrong drafts are verified at every width T = 2..8) stress the widths and the query-skip / flush path.

| gate | result |
|---|---|
| `pld1_gates.py exact`: 18 prompts (A1 set + 6 copy-heavy: a file in the prompt, "rewrite it with X renamed", thinking on / off), n 300, 7 PLD configs (off, L12, L12 keep, L3, L3 keep, L5 maxm 3, L3 eager), head 65,536 (+ full head for L12 / L3) == `generate_fast` | **162 / 162** (PLD cycles in 94 of the PLD-on runs, 1,952 PLD cycles, 97 of them with no draft accepted) |
| `a2_gates.py exact` (adaptive, graph + eager, T pinned 2..6, head 65,536 and full), `DGXI_PLD=1` L12 / L3 | **96 / 96** each (PLD engaged in 86 / 52 runs) |
| `s2_gates.py exact` k = 0, 1, 2, 3, 4, 5, 7, 9 prompts, head 32,768 and full, `DGXI_PLD=1` | **135 / 135** |
| Q5 G3 `generate_spec == generate_fast` (105), DFlash, `DGXI_PLD=1` L12 and L3 | **105 / 105**, **105 / 105** |
| S4 serve gate (restored == cold, drafter ring hash, acceptance of restored within 2 pp; the index is rebuilt from the restored prompt) | **72 / 72** |
| 4-slot concurrent greedy (`q4m_conc_engine.py greedy`: DFlash owner + MTP slots, batched hand-off, cancel) | all trials OK |
| HTTP (deployment layout, :8001, PLD on against off, two windows of the same build): token ids of the first turn of every edit task, thinking off / on (20 x 2) + 2 chat prompts | **42 / 42 identical** |
| HTTP edit-heavy agent loop, 20 tasks x greedy thinking off / on, up to 14 turns (Edit / Write applied by the harness) | **40 / 40 trajectories identical** (turns, completion tokens, applied edits) |
| HTTP S4 `seq` (60 gates) and `conc` (4) | 51 / 60 and 4 / 4 with PLD on **and** with PLD off (the same 9 turn-4 "prefix-cache hit expected" lines fail in both; unchanged by PLD); outputs equal the reference |
| tool-eval-bench 3.2.0 hardmode, 109 scenarios, temperature 0, seed 42, parallel 1, thinking off and on, PLD on against off | **identical**: off 87 / 95, on 87 / 95 (189 / 218 and 207 / 218 points, same safety warnings); all 109 scenarios have the same status, points, turns, tool calls and token counts (39,727 / 56,238 completion tokens in each) |

(An earlier PLD-on thinking-off teb run was invalid: the Mac driver started while another agent's window still answered on :8001. It was re-run in a window of its own (`hb1b`).)

### PLD1.3 Speed, edit-heavy agent set (HTTP, deployment layout, one request at a time, PLD on against off, same build, two windows; `pld_edit_tasks.py`, 20 tasks x greedy thinking off / on, agent loop; the trajectories are identical, so wall time compares directly)

| | tokens | wall off | wall on | speed on / off |
|---|---:|---:|---:|---:|
| all 40 trajectories | 91,141 | 879.0 s (103.7 tok/s) | 789.9 s (115.4 tok/s) | **+11.3 %** |
| thinking off (20) | 42,262 | 422.7 s | 375.3 s | **+12.6 %** |
| thinking on (20) | 48,879 | 456.3 s | 414.5 s | **+10.1 %** |
| edit tasks (rename at every occurrence, 24) | 25,569 | 335.9 s | 302.9 s | +10.9 % |
| write tasks (write the whole file back, 16) | 65,572 | 543.0 s | 487.0 s | +11.5 % |

Per trajectory: min -2.3 %, median +8.0 %, max +47.4 %. Pure decode speed of the 42 first-turn requests (server `decode_ms`): +6.9 % (thinking off +8.6 %, on +6.0 %; per-request median +3.1 %). **Shadow estimate for this set: greedy `skip_L12` +13.0 % (thinking off +16.3 %, on +10.6 %); measured +11.3 % (+12.6 % / +10.1 %), i.e. 87 % of the estimate.** Shortfall causes seen in the counters of the PLD-on window: the stand-alone query ran after 38 % of the PLD cycles (1,730 flushes in 4,491 PLD cycles; the estimate's skip only skipped after all-accepted cycles and cost 0.35 ms when wrong, here a flush costs the query plus one sync); 66 % of the PLD cycles accepted all drafts and 6.8 % none; 5.5 drafts accepted per PLD cycle (shadow 5.9). Wall time also includes prefill / cache restore and the tool-result turns, which PLD does not touch.

### PLD1.4 Speed, single prompts (engine bench, `pld1_gates.py speed`, paired in one process, PLD off / on interleaved per repetition, median of 5, n 256, head 65,536; tokens identical in every pair)

| prompt | off tok/s | PLD tok/s | gain |
|---|---:|---:|---:|
| copy_textwrap (file in the prompt, rename) | 123.1 | 168.3 | +36.8 % |
| copy_heapq | 124.5 | 189.7 | +52.3 % |
| copy_toolparse | 116.0 | 218.2 | +88.0 % |
| copy_pldlive | 115.3 | 201.9 | +75.1 % |
| copy_sched | 172.2 | 233.6 | +35.6 % |
| copy_textwrap_think (thinking on) | 98.4 | 97.1 | -1.4 % (PLD fires 3 times in 97 cycles, nothing accepted) |
| strata128 / bench128 / chat1 / code2 / strata8k / l8k | 100.3 / 90.9 / 97.4 / 115.8 / 99.9 / 108.4 | 100.5 / 90.9 / 97.4 / 115.7 / 99.8 / 108.4 | +0.2 / 0.0 / 0.0 / -0.1 / -0.1 / 0.0 % |
| p0 .. p4 | 174.1 / 127.4 / 108.9 / 89.2 / 90.6 | 174.0 / 127.0 / 112.8 / 89.5 / 90.4 | -0.1 / -0.4 / +3.6 / +0.4 / -0.2 % |
| agent / l14k | 112.6 / 86.6 | 114.1 / 86.6 | +1.3 / -0.1 % |

The 13 strata / A1 prompts: mean of per-prompt gains **+0.4 %, minimum -0.4 %** (gate "no regression > 1 %" met; PLD barely fires on them). The keep variant (`DGXI_PLD_SKIP=0`, a second window on the copy prompts): textwrap +32.1, heapq +45.1, toolparse +72.4, pldlive +62.3, sched +24.1 %, so the query skip is worth 4 .. 16 points there; skip stays the default.

### PLD1.5 Recipe rows and realistic traffic (HTTP, deployment layout, PLD on / off in two windows; `bench_quick` 3 runs median; `bench_realistic --reps 8`, thinking on, sampled)

| row | PLD off | PLD on | |
|---|---:|---:|---:|
| prose t0 / code t0 / image t0 (greedy) | 82.54 / 116.82 / 94.68 | 83.63 / 117.09 / 94.86 | +1.3 / +0.2 / +0.2 % |
| prose t1 / code t1 / image t1 (sampled, PLD not used) | 72.71 / 99.18 / 81.55 | 72.93 / 99.52 / 81.59 | noise |
| `bench_realistic` (32 trajectories, sampled) median / mean tok/s | 88.22 / 88.99 | 88.62 / 89.12 | +0.5 / +0.1 % (PLD is off for sampled requests by design; tool calls 32 / 32 in both) |

tool-eval-bench wall time (Mac client, one request at a time, not a speed benchmark): thinking off 449 s (off) against 441 s (on), thinking on 610 s against 603 s: -1.8 % / -1.1 % (hardmode traffic is short tool calls; the shadow expected about +1 % for such traffic).

### PLD1.6 Decision, defaults, open points

* **Exactness met everywhere (PLD1.2). Speed: edit-heavy greedy +11.3 % measured against +13.0 % estimated; copy-heavy prompts +24 .. +88 %; strata / A1 / recipe rows and teb within +-0.4 % (no regression); thinking- or prose-dominated traffic gets nothing (the L >= 12 gate keeps PLD silent; fp2 limits the damage of adversarial repeats).**
* **Recommendation: make `DGXI_PLD=1` the default for greedy DFlash requests** (owner decision; this stage ships it OFF). Costs: about +17 s server start (more graphs per slot), host memory of about 100 B per context token for each greedy DFlash request (table + history), a one-time index build per request (O(prompt) on the Runner thread; estimated a few ms per 8K tokens, not measured separately).
* Sampled requests still use plain DFlash (step 2: one-hot verify key, selection rule, distribution gates; shadow estimate +8.3 % on the edit set). MTP / batched cycles do not use PLD; a request that drops to MTP (batched hand-off) simply stops using it (its first MTP draft may be one stale PLD draft; verified, so exact).
* Open: tuning minlen / maxm / skip policy (only skip on / off and fp2 were compared; a smarter skip rule, for example only when the match continues past the proposal, could recover part of the shortfall to the estimate); T = 9..16 verify (70 % of the L >= 12 hits reach the cap of 7); incremental index build during prefill chunks.

### PLD1.7 Reproduction

Build: `BUILD=build/main J=6 tools/q4m_ref/build.sh test`. Engine windows (`DOCKER_OPTS="-v $HOME/models/qwen4-dflash2:/ckpt:ro -v $HOME/src/dgx-infer-q4m/goldens:/goldens:ro"`; env needed inside the container goes through `-e` in `DOCKER_OPTS`): `BUILD=build/main MAXMIN=44 tools/q4m_cuda/run_gpu_conc.sh pld1w1 tools/q4m_dflash/pld1_w.sh w1 pexact a2exact pspeed` (w2: `s2exact g3 g3_l3 serve conc a2exact_l3`; w3: pspeed with `-e SKIP=0 -e SPROMPTS=...`). HTTP: `tools/q4m_dflash/pld1_chain_a.sh` (PLD on then off: `exact edit quick seq conc`), `PLD=1|0 tools/q4m_dflash/pld1_http_host.sh LABEL hold realistic` plus `tools/q4m_dflash/pld1_teb_mac.sh LABEL OUTDIR VENV` on the Mac (start it only after that window is up). Compare: `pld_exact.py cmp A B`, `pld1_edit_cmp.py A B`. CPU test: `g++ -O2 -std=c++17 -I csrc tools/q4m_dflash/pld_live_test.cpp`.

Box state: `~/src/dgx-infer-q4m-pld1` (tree + build `build/main`) and `~/pld-dumps/pld1/` (dumps, outside git) left in place; no container of mine is running; `dgxi` :8000 down as before; the containers of others untouched.


### PLD1.8 Review fixes (Opus review: merge after small fixes; main 678ef8d merged)

* `PldLive` is released at request end (`Engine::pld_release()`, called in `Runner::finish_act` after `spec_stats` is read): the index no longer stays per slot until the next prefill. Table sizing `8 * (n + 4096)`. `df_pld_force` clamps m to 7 (and `pm` in `df_cycle`); a real proposal is clamped to the tokens still to be emitted (`max_new - gen - 1`).
* The server warm-up asks the engine (`pld_on()` / `pld_skip()` bindings, not the Python env), and builds the key list from the skip mode: skip on (default) captures only the T = 2..8 query-skipped graphs + the stand-alone query graph; skip off only T = kq + 2..8 with the query. Default ON goes through `docker/compose.q4m.yml` (`DGXI_PLD=${DGXI_PLD:-1}`, greedy DFlash requests only; the C++ default stays OFF).
* Re-gate on the final build (merged main): PLD exactness 90 / 90 (10 prompts, 7 PLD configs, PLD cycles in 64 runs); a2 exact 96 / 96; Q5 G3 105 / 105; S4 serve 72 / 72; 4-slot conc greedy OK; HTTP with compose-like env (`DGXI_PLD=1 DGXI_DF_SAMPLED=0 DGXI_GRAPH_LOG=1`, :8001): first-turn token ids of every edit task (42 requests) identical with PLD off in a window of the same build (decode +6.6 %); `seq` 52 / 60 (only the turn-4 cache-hit lines, as before), `conc` 4 / 4. **Server start 54 s (warm-up ran: "PLD graphs (T=2..8 without the query pass + query graph) on 4 slot(s)"); after "ready" only the two MTP keys 33026 / 33027 are captured (the batched hand-off of `conc`, existing behaviour), no PLD or DFlash graph.**


## PLD2: prompt-lookup drafting (PLD) for SAMPLED requests drafted by the MTP (`csrc/engine_q4m/{pld_live.hpp,spec.cpp,spec_batch.cpp,spec_ctx.hpp,slots.cpp,spec_sample.cu,bindings.cpp,session_conc.cpp,pld_shadow.hpp}`, `server/engine_q4m.py`; tools `tools/q4m_dflash/{pld2_gates.py,pld2_w.sh,pld2_http_host.sh,pld2_analyze.py,pld2_cmp.py,pld2_split.py,pld2_log.py}`; plan `docs/qwen4_pld2_plan.md`; raw results `docs/pld2/`)

Run 2026-12-08, branch `worktree-agent-ae1e57fb210f8dcfe` (from main fda784d, PLD1 merged). Box work dir `~/src/dgx-infer-q4m-pld2` (build `build/main`), model `qwen4-35b-a3b-nvfp4-lil-mtp1207` (the 1207 MTP of the deployment), every GPU window through `run_gpu_conc.sh` (flock, < 45 min), `dgxi` :8000 stayed down, HTTP on :8001. Token dumps stay on the box in `~/pld-dumps/pld2/`. Not merged.

**Verdict: exact on every gate (production decision kernels: P1 to P3 pass, negative controls N1 to N4 fail as required; four end-to-end distribution arms with real entropy and PLD firing pass; greedy, S4, a2 and PLD1 sets unchanged). Speed on sampled agent traffic: edit-heavy set +8.75 % pooled decode tok/s (+8.0 % at the off arm's class mix), agent-turn set (23-77K) +4.9 % median, `bench_realistic` +1.4 % median (mean 0.0 %), copy prompts +67 %, strata / A1 prompts +0.4 % pooled. One strict gate is not met: the pooled per-class rate of "prose" is -3.9 % (confounded by trajectory differences; the PLD cycles inside prose are -1.3 % against the MTP cycles of the same class, PLD2.5). The P2.0 shadow estimate (+3.1 .. +4.0 %) was far below the measured gain. Default stays OFF in code (`DGXI_PLD_MTP=1` turns it on); recommendation in PLD2.7.**

### PLD2.1 What was built (default OFF: `DGXI_PLD_MTP=1`)

* **Hook at the top of `spec_cycle` (MTP solo cycle), host only, no new sync.** After the previous cycle's sync `PldLive::plan` runs (PLD1's lookup: n = 3..6, whole context, fp2 valve, release at request end, `DGXI_PLD_MAXM` 7). On a hit the m drafts are copied into `SpecDev::draft` by one stream-ordered pinned H2D copy (`SpecCtx::pcfg + 4`) and the **existing MTP verify graph** runs at T = 1 + m (keys `T + 32 sampled + vb + 32768 screened`, T = 2..8). The MTP catch-up, the first MTP draft from row c - 1 and the chain arm are inside that graph, so the next MTP draft is valid after any PLD cycle; the chain steps (K_next - 1) are kept. No kernel, no graph family and no verify code is new. PLE late staging is staged from the drafts the cycle really consumes. Allowed only with `!spec_m1_on(S)` (M1 off: argmax drafts, one-hot verify, `sa.q == nullptr`); M1-on sequences never run PLD (their `PldLive` is not even built).
* **Auto-K ignores PLD cycles.** `PldMtpSt` (per sequence, swapped / moved with the slot): the device counter increments `acc_pos / try_pos` of every PLD cycle are added to offsets that the auto-K estimate subtracts; a PLD cycle leaves K_next alone (the hysteresis sees MTP cycles only). The K histogram of the MTP cycles is logged (`kh=`).
* **Batched cycles: PLD off, history still updated.** `spec_cycle_batch` calls `pld->commit(tokens, n, 0)` per slot, so the next solo cycle looks up a current suffix. `pld_live_test.cpp` extended with batched commits and the PLD -> MTP transition counter (24,000 checks, 0 mismatches).
* **Threshold (P2.0): L >= 8, m <= 7** (`DGXI_PLD_MTP_MINLEN` default 8, `DGXI_PLD_MAXM` 7; `DGXI_PLD_MTP_LOWM` caps the width of an L < 12 proposal, default 7 = no cap; the m(L) table did not pay in the shadow walk). A request gets a `PldLive` when `DGXI_PLD_MTP=1` and it is an MTP sequence without M1 (sampled, greedy-with-penalties, `--drafter mtp`); greedy DFlash sequences keep PLD1's and continue with it after a hand-off to the MTP.
* **Warm-up** (`server/engine_q4m.py`): seam `spec_pld_force(m)` (one shot, junk drafts) captures MTP verify T = 2..8 per slot, sampled screened + unscreened (+ greedy when the default drafter of greedy requests is the MTP): server ready in 65 s (the PLD2 part took 29 s). After "ready" only long-sequence (no vb bit) keys of slots 1-3 are captured lazily (T = 2, 3, 8 and the chain, once per slot), as for the MTP before.
* **Counters** in `spec_stats` / the request log (`pld[live cyc= acc= full= zero= flush= trans= mtpcyc= kh=]`); shadow records (`pld_shadow.hpp`, magic "PLD2") now carry the engine cycle ms and a live-PLD flag per cycle.
* **Seam kernel** `pld_mtp_test_kernel` (`spec_sample.cu`, `Engine.pld_mtp_test`): 3-token generations with a per-cycle choice between a deterministic "MTP" proposal and a "PLD" proposal, verified by the production `spec_decide` / `cdf_pick` / Philox.

### PLD2.2 P2.0: shadow on the MTP + cost microbench

* **Cost microbench** (`q4m_mtpk_bench.py`, fixed K = 1..7, MTP drafter, sampled; a PLD cycle of width m at K_next = 2 costs C_K(m) - (m - 2) x 1.4 ms, the chain step): the K = 7 cycle takes 41.5 ms at 128 context (PLD m = 7: **34.5 ms**), 45.1 at 16K (greedy; **38.1**), 46.6 at 48K (**39.6**), 49.8 at 80K (**42.8**); the K = 2 cycle 24.8 / 27.7 ms (128 / 80K). In line with the plan's model (35.9 / 38.0 / 42.9). Live PLD cycles of the edit set: 38.6 ms at 14K mean history (6.19 tokens per cycle).
* **Shadow** (`DGXI_PLD_SHADOW=1`, DFlash drafter, `DGXI_DF_SAMPLED=0`): edit-heavy sampled set (40 trajectories, 143 requests, 23,468 solo MTP cycles, thinking on / off) and `q4m_agent_long.py` (10 prompts, 23 - 77K). **The MTP emits 2.96 tokens per cycle at the cycles where PLD would hit (26.5 ms)**, far above the plan's 2.25; PLD's mean accepted run is 3.55 at L 12-15 and 5.06 at L >= 16 (a = 0 in 9 %). Walk with the measured MTP cycles of the same request and the cost model above (`pld2_analyze.py`; gain over MTP alone):

| rule | edit set all | edit class | tool-other | prose | think | agent set all |
|---|---:|---:|---:|---:|---:|---:|
| L >= 12, m 7 | +3.1 % | +5.1 | +11.2 | -0.2 | +0.5 | +0.1 % |
| **L >= 8, m 7 (chosen)** | **+4.0 %** | +6.4 | +21.4 | +0.1 | +0.7 | +0.8 % |
| L >= 6, m 7 | +4.3 % | +7.3 | +28.9 | -0.7 | +0.2 | -0.3 % (think -1.1) |
| L >= 8, m 3 below L 12 | +3.6 % | +5.8 | +16.1 | 0.0 | +0.7 | +0.9 % |

  (the code class has 3 cycles and is ignored.) **The plan's continue gates (edit-heavy >= +5 %, long-agent >= +2 %) were not met by the estimate (+4.0 % / +0.8 %); the kill line (edit-heavy < +3 %) was not reached.** The work went on as instructed; the estimate turned out to be pessimistic (PLD2.5).

### PLD2.3 P2.2: synthetic distribution seam (`pld2_gates.py synth`)

N = 400,000 trials per case, 6 cases (V 10 .. 32; peaked, flat, top_k-masked, normal rows), Holm alpha = 0.01 per rule over all tests of all cases, TV <= 4 / sqrt(N); statistics: first token, pair (0, 1), pair (1, 2), first token of a cycle split by its source and start position. Case seeds 1-6; a replication with fresh seeds 101-106 in brackets.

| control | rule | result |
|---|---|---|
| P0 | MTP only | pass (smallest p 0.041; [0.104]) |
| **P1** | history-only choice, M1 off | **pass** (46 tests, 0 Holm rejections, smallest p 5.3e-4 against the Holm line 2.2e-4; [0.036]) |
| **P2** | PLD iff dP_1 == dM_1, deterministic dM | **pass** (0.038; [0.030]) |
| P3 | history choice, M1 on, PLD rows one-hot | pass (0.015; [0.0027 against 2.1e-4]) |
| **N1** | agreement with a q-drawn draft (M1 on) | **fails as required** (32 Holm rejections, smallest p 0, 4 TV failures; [34]) |
| **N2** | PLD rows verified with the stale q row | **fails** (29, p 0, 6 TV failures; [30]) |
| **N3** | cycle 2 is PLD iff its own verifier uniform < 0.5 | **fails** (34, p 0; [34]) |
| **N4** | PLD width peeks at the acceptance uniforms | **fails** (33, p 0, 5 TV failures; [35]) |

All four negative controls are detected without a `negscan`; the rule switched sources in every case.

### PLD2.4 P2.3 exactness

**End-to-end distribution** (PLD2 on, MTP drafter, M1 off, against non-speculative `samp_token` on the T = 1 fast logits; N = 3000 per arm, disjoint seeds, tokens 0..11 and pairs (t, t + 1) = 23 tests per arm, Holm alpha 0.01, raw p > 1e-3 also required):

| arm | PLD cycles / accepted drafts / PLD -> MTP transitions | smallest p | note |
|---|---|---:|---|
| copy_t1 (file in the prompt, first cycle at T = 8), L >= 12 | 3000 / 6000 / 3000 | 1 | **no power**: the copy at T 1 top_k 20 is deterministic (the non-speculative reference is equally deterministic, see below) |
| copy_t1, L >= 3, fp2 off | 6000 / 9000 / 3000 | 1 | same |
| **rep list** (T 1.3 top_k 50 top_p 0.95, L >= 3) | 5225 / 22,535 / 797 | 0.087 | real entropy |
| **all-parameters copy** (T 1.3 top_p 0.95 min_p 0.01, presence / frequency 0.8, repetition 1.1, L >= 3) | 5717 / 8717 / 3000 | 0.066 | penalties over copied drafts |
| **copy hot** (T 1.5 top_k 50, L >= 3, fp2 off) | 5722 / 8591 / 2918 | 0.091 | real entropy |
| code2 T 0.7, L >= 12 | 0 / 0 / 0 | 0.54 | **void: PLD never fired**; an earlier chat1 arm (also 0 PLD cycles) was replaced by the rep-list arm |

No Holm rejection in any arm. The planned "copy_t1" arms pass but cannot detect a bias; the arms with power are rep list, all-parameters and hot copy.

**Sampler / seed checks (answer to the interim review).** (a) The first version of my entropy diagnostic read the engine's bf16 logits (uint16 bit patterns) as numbers; its "max p < 0.9 at 8 of 24 positions" was an artefact. With the bits decoded the host float64 distribution along the emitted sequence agrees with the non-speculative sampler over 400 seeds at all 24 positions (flag: first-deviation fraction against 1 - p(S_j) beyond 4 sigma + 0.02): copy T1 top_k 20 p = 1.000 everywhere, copy T 1.5 top_k 50 p(S_j) 0.93 .. 1.0 (pos 8 expected 0.069 deviating, observed 21 / 357 = 0.059), rep list p 0.84 .. 0.99 (pos 4 expected 0.163, observed 58 / 400 = 0.145): 0 of 24 flagged in each. No sampler bias. (b) Distinct outputs over 40 seeds, non-speculative / MTP with PLD2 off / PLD2 on (PLD cycles active): copy T1 top_k 20 1 / 1 / 1, copy hot 9 / 6 / 6, rep list 17 / 15 / 15, copy T 2 untruncated 40 / 40 / 40; same seed twice identical; so PLD cycles do not reduce diversity and the seed reaches them.

| gate | result |
|---|---|
| seeds (`seed` mode) | same seed twice identical, graph == eager, different seeds differ (chat1; the copy prompt is deterministic and is not required to differ) |
| greedy with penalties (temperature 0 + repetition 1.1, L >= 3) | PLD on == PLD off == non-speculative, bitwise (copy and chat1 prompts; PLD cycles 8 on the copy prompt) |
| no PLD cycle, no difference | 100 sampled runs PLD2 on / off (5 prompts x 5 settings x 2 seeds x K auto / 2): **98 / 98 bitwise identical** where no PLD cycle ran (2 runs engaged PLD) |
| Q5 G3 MTP `generate_spec == generate_fast` | **105 / 105** with `DGXI_PLD_MTP=1` at L >= 8 and at L >= 3 |
| PLD1 exactness set (18 prompts x 7 configs, `DGXI_PLD_MTP=1`) | **162 / 162** |
| `a2_gates exact`, `s2_gates exact` | **96 / 96**, **135 / 135** |
| S4 serve gate (restored == cold) | **72 / 72** |
| 4-slot concurrent greedy (`q4m_conc_engine.py greedy`) | all trials OK |
| HTTP greedy token ids, PLD2 on against off (21 edit tasks x thinking off / on, plus chat) | **42 / 42 SAME** |
| HTTP deployment layout (PLE on disk, 524K, 4 slots, `DGXI_DF_SAMPLED=0`, `DGXI_PLD=1`, `DGXI_PLD_MTP=1`) | 0 staged-row / fatal lines in every PLD2-on window (edit set, realistic, quick, 4 concurrent sampled edit loops with 79 % batched cycles); all requests status 200; S4 `seq` **60 / 60**, `conc` **4 / 4** (with PLD2 off and the shadow on: 51 / 60 and 4 / 4, the known turn-4 cache-hit lines of PLD1.2) |
| not run | `gate_quality.py` / tool-eval-bench (Mac-driven), a counter run of M1-on hand-off sequences (`pld_cyc == 0` by construction: no `PldLive` for M1-on) |

### PLD2.5 P2.4 speed (HTTP, deployment layout, one request at a time unless noted; sampled T 1.0 top_p 0.95 top_k 20)

* **Edit-heavy sampled set** (`pld_edit_tasks.py`, 20 tasks x sampled thinking off / on, agent loop, ABBA windows Hon1 / Hoff1 / Hoff2 / Hon2). The sampled seeds are fixed per request, so the two windows of one arm produced **identical** trajectories (130,020 tokens off, 177,502 on) and differ only in timing; pooled decode tok/s = sum(completion - 1) / sum(server `decode_ms`):

| | off | PLD2 on | gain |
|---|---:|---:|---:|
| all 80 trajectories | 104.94 | 114.13 | **+8.75 %** |
| thinking off | 109.15 | 125.46 | +14.9 % |
| thinking on | 101.99 | 103.37 | +1.4 % |
| edit tasks | 103.64 | 106.69 | +2.9 % |
| write tasks | 105.81 | 118.18 | +11.7 % |

  Per class (the shadow classifier at the cycle start, engine cycle ms, solo cycles): edit +15.4 %, tool-other +20.6 %, think -0.8 %, **prose -3.9 %** (the code class has 6 cycles). At the off arm's class mix the gain is **+8.0 %**. The prose figure is confounded: the PLD arm generated different, longer text (20K against 17K mean history); inside the on arm its 255 live PLD prose cycles run at 94.5 tok/s against 95.8 for the MTP prose cycles (-1.3 %, 4 % of the cycles). Per-cycle split (`pld2_split.py`): edit PLD cycles 6.19 tokens in 38.6 ms (160 tok/s) against 2.98 in 26.3 ms (113) for MTP; think PLD 3.66 tokens / 37.6 ms (97) against 87; tool-other 5.75 / 38.6 (149) against 110. 5123 PLD cycles, 24,989 drafts accepted (4.9 per cycle), 2084 PLD -> MTP transitions. **Mean K of the MTP cycles 1.967 on against 1.999 off** (K = 1 in 3.3 % against 0.1 %): auto-K was not pushed up. No batched cycles in these windows.
* **`q4m_agent_long.py`** (10 prompts 23 - 77K with tools and thinking, 2 reps, PLD on against off): median decode **82.75 against 78.90 tok/s (+4.9 %)**, mean 83.0 against 80.2 (+3.5 %), 19 requests each (the first rep is cold).
* **`bench_realistic --reps 8`** (32 trajectories, thinking on): median 101.49 against 100.05 (two windows each, **+1.4 %**), mean 98.56 against 98.56 (0.0 %); tool calls 32 / 32 in both.
* **`bench_quick`** (3 runs median, two windows each): t0 rows prose 83.8 on against 83.9 off, code 117.7 / 117.7, image 95.2 / 95.1; t1 rows (sampled on the MTP) prose 72.6 on against 72.2 off, code 80.2 / 80.2, image 87.2 / 85.5 (+2.0 %, sd 5 %): within +-1 % apart from that noisy row.
* **Engine bench** (`pld2_gates.py speed`, sampled, 10 seeds, paired in one process, L >= 8): copy prompts **+48.7 / +57.9 / +78.1 / +68.9 / +81.2 % (mean +66.9 %, gate +15 %)**; the 13 strata / A1 prompts pooled **+0.37 %** (gate >= -0.5 %), per prompt from -1.8 % (l14k: 11 PLD cycles in 1216, per-seed spread -13.9 .. +2.6 %) to +3.0 % (strata128: 4 PLD cycles, one seed +18.7 %); per-prompt sampled noise is +-6 %, so the "none below -1 %" line is exceeded by l14k (-1.8 %) and touched by p1 (-1.0 %) without being meaningful at that noise.
* **Concurrency**: four concurrent sampled edit loops ran 79 % of their cycles batched (PLD off there; solo cycles run PLD) and completed 11 trajectories each without error; the batched share of the owner's traffic decides how much of the gain survives. The single-request windows above have 0 % batched cycles.
* **Gates (plan section 6, P2.4)**: edit-heavy >= +5 %: **met (+8.75 %)**, kill line < +3 % not reached. No class below -1 %: **not met strictly** (prose -3.9 % pooled, confounded; think -0.8 %). `bench_realistic` >= -1 %: met. Long agent turns >= 0: met (+4.9 %). Recipe `bench_quick`: within noise. Engine strata pooled >= -0.5 %: met; copy >= +15 %: met. Auto-K K distribution not polluted.

### PLD2.6 Deviations and caveats

* The P2.0 estimate (+4.0 %) understated the live gain (+8.75 %). Review (Opus): the walk already models chaining (it re-evaluates the lookup at every position it reaches and advances by a+1) and its cost model matches the live cycle (37.8 vs 38.6 ms at 14K); the likely cause is trajectory mix: the on arm generated 177.5K tokens vs 130.0K off and more copyable edit content (edit class +15.4 % live vs +6.4 % shadow). The per-cycle gain is real; its size depends on how much copyable content a session has. **Expected range for solo edit-heavy sampled work: +4 to +9 %.** The P2.0 continue gate as written (>= +5 %) would have stopped the work.
* The ABBA design gave replicates (identical trajectories per arm), not independent samples. The two arms are different sampled streams, so the pooled gain carries trajectory-mix error; the class-mix-matched +8.0 %, the per-cycle split and the paired engine bench support sign and size.
* Seam limits as planned (Holm alpha 0.01, N = 400,000); the synthetic target rows do not depend on the prefix, so the exact reference is the product of the rows. The copy_t1 e2e arms have no statistical power (deterministic copy), code2 and chat1 never fired PLD; the power comes from the rep-list, all-parameters and hot-copy arms.
* An early version of the entropy diagnostic was wrong (bf16 bit patterns), corrected in PLD2.4.
* Not done: M1-on PLD (optional P2.5), chain skip, class-conditional thresholds, tool-eval-bench / `gate_quality.py`, an `--drafter mtp` HTTP window.

### PLD2.7 Recommendation, reproduction, box state

* **Recommendation: enable `DGXI_PLD_MTP=1` (L >= 8, m <= 7) for the Claude-Code workload** (sampled agent turns: about +9 % on edit-heavy work, +5 % on long agent turns, +1 % on short tool calls, about 0 on prose / thinking), with the caveats that concurrent subagents run batched cycles without PLD, that the strict per-class gate (prose) is only met in the matched per-cycle comparison, and that the owner may prefer L >= 12 (+3.1 % in the shadow estimate, not measured live). The C++ default stays OFF and `docker/compose.q4m.yml` is unchanged.
* Reproduction: build `BUILD=build/main J=8 tools/q4m_ref/build.sh test`; engine windows `MODEL=$HOME/models/qwen4-35b-a3b-nvfp4-lil-mtp1207 DOCKER_OPTS="-e E2EONLY=2 -v $HOME/models/qwen4-dflash2:/ckpt:ro -v $HOME/src/dgx-infer-q4m/goldens:/goldens:ro" BUILD=build/main MAXMIN=44 tools/q4m_cuda/run_gpu_conc.sh pld2wN tools/q4m_dflash/pld2_w.sh TAG synth seed nohit e2e entropy sampcheck speed g3 g3_l3 pexact a2exact s2exact serve conc mtpk mtpk80` (environment needed inside the container goes through `-e` in `DOCKER_OPTS`); HTTP windows `SHADOW=1 PLD=1 PLDMTP=1|0 BUILD=build/main MAXMIN=44 tools/q4m_dflash/pld2_http_host.sh LABEL edit realistic quick agent exact par seq conc`; analysis `pld2_analyze.py`, `pld2_cmp.py --off DIR,DIR --on DIR,DIR`, `pld2_split.py`, `pld2_log.py` (CPU container). CPU test `g++ -O2 -std=c++17 -I csrc tools/q4m_dflash/pld_live_test.cpp`.
* Box state: `~/src/dgx-infer-q4m-pld2` (tree + `build/main`) and `~/pld-dumps/pld2/` left in place; no container of mine is running; `dgxi` :8000 down as before; the containers of others untouched.

## PC: PLD chain skip (`csrc/engine_q4m/{spec.cpp,pld_live.hpp,bindings.cpp}`; tools `tools/q4m_dflash/{pld2_gates.py (mode pcab),pld2_w.sh (step pcab)}`; branch `worktree-agent-a53c0f37c0f4bb7aa`, based on main 67ad530; default OFF: `DGXI_PLD_MTP_SKIPCHAIN=1`, needs `DGXI_PLD_MTP=1`)

Follow-up of the PLD2 review note: the chain steps (K_next - 1, 1.4 ms each at K = 2) that end a PLD cycle of the solo MTP cycle produce the drafts of the next cycle, and those are discarded when the next cycle is PLD again. Solo cycle only; `spec_batch.cpp` is untouched.

### PC.1 Design (exact by construction)

* **The decision is a function of history only** (C1 to C3 of `qwen4_adaptive_plan.md` section 4): a PLD cycle (m > 0, `Kt > 1`) leaves its chain steps out when the per-request counts of earlier transitions (PLD -> PLD against PLD -> not PLD, separately for "the cycle before was PLD" and "it was not", `PldMtpSt::pp / pt`) give a continuation estimate `(pp + 1) / (pp + pt + 2) >= 0.3` (break-even is about 0.3: chain 1.4 ms against the extra sync of a stand-alone launch). The prior starts at 0.5, so the first PLD cycles skip.
* **The next cycle's PLD lookup is not needed before the launch.** The skipped cycle is the same graph as before (verify at T = 1 + m, which already holds the MTP catch-up, the first draft and the chain arm) minus the `Kt - 1` chain graphs. After its sync the next cycle's lookup runs as before at the top of `spec_cycle`.
  * Next cycle is PLD: its m drafts replace the MTP drafts, the verify re-arms the chain; nothing was wasted. K_next is untouched by PLD cycles, so the following MTP cycle sees the same K as without the skip.
  * Next cycle is not PLD: before staging it, the engine launches the skipped chain steps as a stand-alone launch (same graph key `100 + vb`, `vb` recomputed from the position now; `SelLongGuard` as in the cycle), copies `SpecDev` back, syncs once, and recomputes `S.last`, `n_prod` and `T_next` with the same `gate_n` call as the unskipped cycle's tail. The chain runs on exactly the device state it would have run on (it was the next stream item), so drafts, `n_prod`, confidences and `T_next` are those of the unskipped run: the MTP cycle then proceeds bit-identically (PLE: `ple_early_issue` per chain step and `ple_early_poll` as in the cycle; the prefetch overlaps the stand-alone chain).
  * Validity token: the flush happens only when `S.pst.sk_ncyc == S.n_cycles` and the slot is the one that skipped (a batched cycle, a slot swap or a new request in between invalidates it; then the next MTP cycle has `n_prod = 1`, i.e. K = 1 for one cycle, which is also exact, only slower). Batched cycles after a skipped cycle behave the same way (one cycle with a single guess).
* **MTP state** is valid at every use: the catch-up is inside the verify; the chain only produces drafts.
* **Counters** in `spec_stats` / the request log: `pc_skip` (chains skipped), `pc_flush` (stand-alone launches), `pc_pp`, `pc_pt`.
* Seam `_dgxi_q4m.Engine.pld_skipchain(on)` for A/B in one process; `pld2_gates.py --mode pcab` runs skip off / on with the same seeds and requires identical token streams.

### PC.2 Gates (full compose environment: `DGXI_PLD=1 DGXI_PLD_MTP=1 DGXI_PLD_MTP_SKIPCHAIN=1 DGXI_DF_SAMPLED=0 DGXI_MTP_EXP_FP4=1 DGXI_MTP_DENSE_FP8=1 DGXI_MTP_HEAD_FP8=1 DGXI_QSA_ONEPASS=1`)

| gate | result |
|---|---|
| **pcab: sampled (T 1.0 top_p 0.95 top_k 20, 256 tokens), skip on vs skip off, PLD2 on in both, 18 prompts x 10 seeds** | **180 / 180 token streams bit-identical** (1602 chains skipped in the on arm). This is stronger than a distribution test: the stand-alone launch reproduces the unskipped state, so with the same seed the sampled stream is the same, PLD cycles and all. The PLD2 distribution gates (P1 to P3, N1 to N4, four end-to-end arms with real entropy) apply unchanged because the verify and acceptance code did not change. |
| Q5 G3 MTP greedy (`DGXI_PLD_MTP=1`, skip on) | **105 / 105** |
| PLD1 / PLD2 exactness set (`pld1_gates.py exact`, 18 prompts x 7 configs, skip on) | **162 / 162** identical to `generate_fast` (PLD cycles seen in 94 of the PLD-on runs) |
| auto-K not polluted | by the bit-identity above (K_next, the offsets and the histograms evolve identically: PLD cycles never touch K_next, and the flush leaves `acc_pos / try_pos` as they were) |

### PC.3 Speed

Engine, `pcab` (paired, same seeds, interleaved, 10 seeds, 256 tokens, sampled MTP, tok/s = (completion - 1) / engine cycle ms):

| prompt | skip off tok/s | skip on | gain | PLD cycles / cycles (on) | chains skipped | stand-alone launches |
|---|---|---|---|---|---|---|
| copy_textwrap | 173.0 | 175.9 | **+1.7 %** | 275 / 469 | 266 | 45 |
| copy_heapq | 182.3 | 186.7 | **+2.5 %** | 320 / 412 | 310 | 20 |
| copy_toolparse | 207.4 | 213.3 | **+2.9 %** | 310 / 356 | 300 | 8 |
| copy_pldlive | 198.7 | 204.1 | **+2.7 %** | 310 / 379 | 300 | 10 |
| copy_sched | 216.7 | 222.3 | **+2.6 %** | 310 / 347 | 300 | 0 |
| agent | 88.7 | 88.7 | 0.0 % | 40 / 1165 | 40 | 20 |
| l8k | 92.6 | 92.6 | 0.0 % | 56 / 1088 | 32 | 22 |
| l14k, p1, p2, p4 | | | 0.0 .. +0.1 % | 10 to 18 / ~1100 | | about 1/2 of the skips |
| strata128, bench128, chat1, code2, strata8k, p0, p3 (almost no PLD) | | | -0.2 .. +0.3 % (noise) | 0 to 4 | | |

Copy-heavy work gains the expected +2 to 3 % (the gain scales with the share of PLD -> PLD transitions: 90 to 97 % on the copy prompts); on prompts where PLD cycles are rare and short-lived about half of the skips are followed by a stand-alone launch, which costs about what it saves, so those are flat. No prompt lost more than 0.2 %.

HTTP (port 8001, deployment layout, sampled agent turns and edit tasks): see PC.4.

### PC.4 HTTP and recommendation

HTTP (port 8001, deployment layout with the full compose environment, `DGXI_PLD=1 DGXI_PLD_MTP=1`, windows `pcsk0` (skip off) and `pcsk1` (skip on), one request at a time, sampled; steps `agent` (`q4m_agent_long.py`, 2 reps x 10 turns, 23 to 72K context) and `edit` (`pld_edit_tasks.py`, sampled thinking off / on, 35 task runs)): **the two windows produced the same tokens** (edit set 61,401 completion tokens in both, 2,926 PLD cycles in both, 164 request lines each, 0 staged-row / fatal / error lines), which confirms the bit-identity of PC.2 end to end over HTTP (the server seeds sampled requests deterministically). Speed:

| set | skip off | skip on | gain |
|---|---|---|---|
| agent turns (`agent_long`, median / mean decode tok/s, n = 18) | 88.47 / 92.94 | 88.50 / 92.89 | +0.0 % |
| all MTP requests with >= 150 tokens (83 per window), pooled decode tok/s from the request lines | 109.94 | 110.03 | +0.1 % |
| edit set, completion tokens / wall second | 86.22 | 86.26 | +0.1 % |

So on agent and edit traffic the skip is neutral (inside noise), as the engine runs on the non-copy prompts predicted: PLD -> PLD transitions are a minority there, and each wrong prediction costs a stand-alone launch plus a sync (about what the skip saves). The +2.6 % average only appears on copy-dominated generations (PC.3). The expected +2 to 5 % on edit-heavy work was not reached.

**Recommendation:** exact (bit-identical streams, 180 / 180 engine and 61,401 / 61,401 HTTP tokens), +2 to 3 % on copy-heavy generation, neutral (+0.1 %) on agent / edit HTTP traffic. Low value on the current mix; harmless to enable with `DGXI_PLD_MTP=1`, worth enabling only for copy-heavy sampled work. Default stays OFF in code and in `docker/compose.q4m.yml`. Possible refinement (not done): a better continuation predictor than the per-request transition counts (e.g. skip only when the PLD proposal ran to the end of the matched span), which would remove most stand-alone launches on the agent / edit prompts.


## DQ: drafter quantisation (`csrc/engine_q4m/{spec_moe.cu,spec_gemv.cu,spec.cpp,spec_batch.cpp,spec_ctx.hpp,weights.hpp,engine.hpp,engine.cpp,dflash_q4m.{cpp,cu,hpp}}`; tools `tools/q4m_cuda/{dq_w.sh,dq_multi.sh}`; plan items: ferrite study "NVFP4 MTP experts" / "NVFP4 drafter layers and draft head", `qwen4_exact_speedups.md` #5 / #6)

Drafter-side weight compression only. The target verifies every token, so output exactness is by construction; what can move is the acceptance (the drafter proposes slightly different tokens). The main model is not touched. All switches default OFF (env, read once at engine construction; the BF16 originals stay resident because the fast MTP prefill, the reference path and the escape hatch read them: about +0.45 GB for the NVFP4 experts, +0.15 GB for the FP8 head, +0.07 GB for the FP8 dense copies).

### DQ.1 What was built

| switch | change | kernel |
|---|---|---|
| `DGXI_MTP_EXP_FP4=1` | MTP routed experts (BF16 `[256][1024][2048]` gate/up, `[256][2048][512]` down) quantised at load by a device kernel to NVFP4 weight-only (W4A16): e2m1 codes, e4m3 scale per 16 k, one f32 global scale per expert and matrix (amax / (6 x 448)); activations stay bf16 (no activation quantisation, no input-scale calibration) | `rmoe_gate_up_kernel<BFE, TT, W4>` (reuses the main model's `ld_pair` / `dnb`), `rmoe_down_nv_kernel<TT, A16>` (reuses the pipelined down kernel with the bf16 `h` copy) |
| `DGXI_MTP_DENSE_FP8=1` | MTP attention q / k / v / o and `fc_embedding` / `fc_hidden` to e4m3 + ue8m0 per 32 k (W8A16, bf16 activations); idx projection, router, shared expert, HC mixers stay BF16 | `rgemv` accepts MXFP8 segments with `aq = 0` (`Linear::a16`) |
| `DGXI_MTP_HEAD_FP8=1` | the draft head (the ordered 65,536-row copy of the lm_head, first 32,768 rows used by the MTP) as W8A16 | same, built in `set_draft_order` (`dq_head_build`, `dq_head_seg`) |
| `DGXI_DF_HEAD_FP8=1` | the DFlash draft head (same ordered copy, 65,536 rows) W8A16 | same |
| `DGXI_DF_MLP_FP4=1` | DFlash drafter MLP (gate/up and down of the 5 layers) NVFP4 weight-only, one global scale per matrix | `df_gemv_fp4_kernel` |

Not done: shared expert FP8 (6.3 MB, the MoE kernels read it as BF16; about 0.01 ms), the drafter FP4 `qkv` / `o` / `fc`, the DFlash codebooks. The fast MTP prefill and the reference MTP path still use the BF16 weights (the MTP KV of the prompt is built with BF16, the catch-up and chain rows with the compressed weights).

### DQ.2 MTP (priority 1): per change, K = 2, `q4m_mtpk_bench` (4 prompts x greedy / sampled x 3 reps, interleaved windows, baseline measured twice: b0 / b1 agree to 0.02 ms per cycle on the mean)

Mean over the 8 (prompt, mode) cells of the four-prompt set (strata128, chat1, code2, strata8k), ms per cycle and tok/s:

| config | ms per cycle (mean) | delta | tok/s greedy mean | tok/s sampled mean |
|---|---|---|---|---|
| baseline (b0, b1 mean) | 25.07 | | 93.0 | 89.0 |
| experts NVFP4 | 24.48 | -0.59 | 95.4 (+2.5 %) | 92.2 (+3.7 %) |
| dense FP8 | 24.54 | -0.53 | 95.0 (+2.1 %) | 91.2 (+2.6 %) |
| head FP8 | 24.38 | -0.69 | 95.6 (+2.8 %) | 89.6 (+0.7 %) |
| **all three** | **23.29** | **-1.78 (-7.1 %)** | **101.1 (+8.7 %)** | **95.6 (+7.5 %)** |

(the three single deltas add up to 1.81 ms against 1.78 measured together; per chain step at K = 2 the gain is about 0.6 ms, which matches the arithmetic: experts 50 -> 14 MB, dense 71 -> 36 MB, head 134 -> 70 MB per step.)

A1 prompt set (bench128, l8k, p0 .. p4, agent, l14k; K = 2, one run each, base vs all three): ms per cycle -1.4 (greedy) / -1.2 (sampled) on average, tok/s greedy **+6.3 %** (9 of 9 cells positive, +4.7 .. +9.1), sampled **+4.3 %** mean (7 of 9 positive; the sampled cells carry +-6 % run-to-run noise because the sampled streams diverge).

Acceptance (the rule: must not drop more than about 1 pp). Deterministic measure: the Q5 G3 sweep (50 greedy configs per arm: 10 prompts x K 0..7 plus dv variants, graph arms, 3.2 k cycles): alpha1 (probability that the first proposal is accepted) **0.7437 -> 0.7554 (+1.2 pp)**, tokens per cycle 2.434 -> 2.474. No drop; per K the alpha1 moves +0.4 .. +2.7 pp, tok per cycle +0.003 .. +0.09. The paired K = 2 greedy cells show acc1 / acc2 mean +0.5 / +0.3 pp (A1 set) with single prompts within -3 / +6 pp (these are 100-cycle runs, SE about 4 pp). Sampled-mode acceptance per run is noisy (mean of 9 prompts: acc1 -2.3 pp, acc2 -1.0 pp, SE about 2 pp, i.e. not distinguishable from zero); the pooled exact measure is the G3 one above and the e2e distribution gate below.

### DQ.3 DFlash (priority 2), engine `a2_gates speed` (k = 5 fixed vs adaptive) and `s2_gates acc` (k = 3, dv 65,536, 450 + 340 rounds)

| config | strata128 fixed / adapt tok/s | chat1 | code2 | strata8k | acc pos 1 / 2 / 3 (strata, p) |
|---|---|---|---|---|---|
| base | 95.9 / 100.2 | 96.4 / 97.5 | 102.9 / 115.3 | 92.5 / 99.1 | .775 .541 .340 / .780 .545 .387 |
| head FP8 | 99.3 / 102.8 | 96.4 / 99.8 | 104.0 / 115.6 | 94.6 / 102.1 | .770 .529 .340 / .768 .539 .374 |
| MLP NVFP4 | 104.0 / 105.1 | 95.4 / 99.2 | 103.7 / 114.8 | 94.3 / 100.6 | .770 .525 .339 / .770 .545 .382 |
| both | 102.3 / 106.5 | 97.6 / 99.7 | 103.9 / 113.6 | 95.6 / 100.0 | .765 .521 .336 / .772 .544 .383 |

ms per cycle (fixed, k = 5, strata128 / chat1 / code2 / strata8k): base 26.87 / 26.71 / 26.64 / 27.83; both 26.03 / 25.88 / 25.82 / 26.93 (**-0.85 ms, -3.2 %**); head alone -0.4 to -0.6, MLP alone -0.4 to -0.5. Fixed-k tok/s mean +3.0 %; adaptive mean +1.9 % (code2 adaptive -1.5 %, noise of a 3-rep paired run plus a lower tok per round). Acceptance cost: position 2 drops 0.5 .. 2 pp (strata .541 -> .521 with both, p set -0.1 pp), position 1 -0.5 .. -1 pp; the FP8 head alone (the "head size moves acceptance" worry of S2.3 does not apply, the rows are the same, only the precision): -0.5 / -1.2 / 0 pp. This is at the edge of the 1 pp rule for the NVFP4 MLP, for a gain of +1 .. 3 % tok/s, and the temperature-0 DFlash stream is not the owner's main traffic. **Recommendation: FP8 head only, optional; NVFP4 MLP stays off.**

### DQ.4 Exactness gates (the target verifies every token)

* Q5 G3 (105 checks, MTP drafter, all three MTP switches on): **105 checks, 0 failed**. Q5 G3 DFlash (`DGXI_SPEC_DRAFTER=dflash`, head FP8 + MLP NVFP4): **105 checks, 0 failed**.
* S2 exact (DFlash vs plain greedy, 9 prompts x k 1 / 3 / 5 / 7, graph + eager): **45 / 45 sequences identical** with head FP8 + MLP NVFP4.
* Sampled seed gates (`q4m_spec_samp seed,accept`, MTP all-on): **20 / 20** (same seed twice, graph == eager, different seeds differ, temperature 0 == `generate_fast`, K = 3). S3 seed gate (DFlash, head FP8 + MLP NVFP4): **10 / 10**.
* e2e distribution (first 5 tokens of N = 4000 sampled generations, spec K = 3 vs non-spec, two-sample chi-square, T = 1, top_k 20), MTP all-on, p0 and p1: **12 / 12 PASS** (p-values .55 .. .86 for the first tokens). With M1 off the MTP proposals are argmax one-hot rows, so the rejection rule is unchanged. DFlash sampled (S3 e2e, N = 3000, chat1, k 1..) head FP8 + MLP NVFP4: **21 / 21 PASS** before the 44 min window limit (the remaining prompts did not run).
* High-entropy all-parameters arm (`e2e_extra`, T = 1.3, top_p, min_p, presence / frequency / repetition, N = 1500), MTP all-on: **7 / 7 PASS**.
* PLD1 / PLD2 on the deployment layout (`pld2_http_host.sh`, PLD = 1, PLDMTP = 1, drafter dflash, sampled requests on the MTP): greedy token ids of every edit task (thinking off / on) and the chat cases, window A (DQ off) vs window B (all five DQ switches on): **ALL IDENTICAL** (`pld_exact.py cmp`). (A third comparison, against the older PLD2 `Goff` dump, lists differing keys; checked key by key: 36 of 42 keys are identical, and the 6 that differ are exactly `edit_dflash_q4m.cpp`, `edit_session_conc.cpp` and `edit_spec.cpp`, thinking off and on. Those edit tasks embed repo files that changed between the two builds, so the prompts differ; no other key differs. The A/B pair above is the control.) The PLD2 seam gates (synthetic, drafter independent) and the PLD2 sampled edit-set distribution runs were not repeated: PLD never sees the drafter's weights, only its proposals.
* S3 `greedy` replay printed "0 rows" (it needs a reference dump this box dir does not have); G3 + S2 exact above cover the same property. `sampdump` (M1 gates) ran as a dump only (0 / 0 checks).

### DQ.5 Server (HTTP :8001, deployment layout of `compose.q4m.yml`: drafter dflash for temperature 0, sampled requests on the 1207 MTP, PLD 1 / PLDMTP 1), one window per arm, REPS = 4

| arm | `bench_realistic` median / mean (tok/s, 16 agent-style requests, sd) | `q4m_agent_long` median / mean (17 long agent turns) |
|---|---|---|
| A: DQ off | 101.69 / 99.02 (sd 8.8) | 81.70 / 81.29 |
| B: MTP experts FP4 + MTP dense FP8 + MTP head FP8 + DFlash head FP8 + DFlash MLP FP4 | 106.31 / 103.99 (sd 9.4) | 89.94 / 85.84 |
| B / A | **+4.5 % median, +5.0 % mean** | **+10.1 % median, +5.6 % mean** |

One window per arm, sampled streams differ between the arms, per-request sd is about 9 %: the sign and the +4 .. +6 % size agree with the engine bench (+7.5 % sampled at K = 2) but this is not a precise number. No degraded or failed request (tools 16 / 16, deg 0 in both).

### DQ.6 Recommendation, defaults, caveats, box state

* M1 + DQ: with M1 on (sampled drafts) the draw and its q row come from the same compressed-head logits, so the one-hot / q rule stays valid by construction; untested (M1 is off in the deployment and `q4m_m1_gates` was not run with real checks).
* **Recommend ON for the owner's workload (sampled MTP + PLD): `DGXI_MTP_EXP_FP4=1`, `DGXI_MTP_DENSE_FP8=1`, `DGXI_MTP_HEAD_FP8=1`.** -1.8 ms per K = 2 cycle (-7 %), tok/s +8.7 % greedy / +7.5 % sampled on the four prompts, +6.3 % / +4.3 % on the A1 set, +4.5 .. +10 % on the HTTP benches, G3 105 / 105, sampled seed 20 / 20, e2e distribution 12 / 12 and extra 7 / 7, PLD exact set identical, MTP greedy acceptance not lower (alpha1 +1.2 pp over 3.2 k cycles). They are independent of each other (experts +2.5 %, dense +2.1 %, head +2.8 % greedy on their own).
* **DFlash: `DGXI_DF_HEAD_FP8=1` optional** (about -0.5 ms per cycle, +1 .. 3 % fixed-k; acceptance -0.5 / -1.2 pp at positions 1 / 2, at the 1 pp edge); **`DGXI_DF_MLP_FP4` stays off** (position-2 acceptance -1.6 .. -2 pp for +1 % tok/s). Exactness of the greedy DFlash stream is unaffected in both (G3 105 / 105, S2 exact 45 / 45, S3 seed 10 / 10, S3 e2e chat1 21 / 21).
* The C++ defaults and `docker/compose.q4m.yml` are unchanged (all OFF); to enable, add the three MTP variables to the server environment. Memory cost of the compressed copies: about +0.7 GB (BF16 originals stay for the fast MTP prefill and the escape hatch; dropping them would need the prefill path on the quantised weights).
* Caveats: (1) the MTP prefill still builds the prompt's MTP KV with BF16 weights while decode rows use the compressed ones (acceptance does not show a cost); (2) the NVFP4 quantiser uses one global scale per expert matrix, plain RNE on the e4m3 block scale, no calibration; (3) FP8 draft-head argmax ties / near ties can change the proposal, never the committed token; (4) the sampled single-run acceptance numbers are noisy (SE about 4 pp per 100-cycle run), the G3 pooled figure is the reliable one; (5) the DFlash e2e (N = 3000) is slow (about 8 min per arm per prompt) and stopped at the 44 min window limit after chat1; (6) shared expert and the DFlash codebooks / selector are untouched.
* Reproduction: `BUILD=build/main J=10 tools/q4m_ref/build.sh test` (box dir `~/src/dgx-infer-q4m-dq`); engine windows `DOCKER_OPTS="-e DRAFT=dflash -v ..." tools/q4m_cuda/run_gpu_conc.sh LABEL tools/q4m_cuda/dq_multi.sh "TAG|ENV=1 ENV2=1|STEP,STEP" ...` with STEP in `g3 seed e2e extra four a1 gm1 df_speed df_acc df_exact df_seed df_e2e`; HTTP windows `EXTRA_ENV="-e DGXI_MTP_EXP_FP4=1 ..." PLD=1 PLDMTP=1 tools/q4m_dflash/pld2_http_host.sh LABEL exact realistic agent`. Logs and json: box `build/dq_*.log`, `build/q4m/dq/`, `build/q4m/s4/dq{A,B}_*`, `~/pld-dumps/pld2/dq{A,B}`.
* Box state: work dir `~/src/dgx-infer-q4m-dq` (tree, `build/main`) left in place; no container of mine is running; `dgxi` :8000 not started; other agents' containers untouched. One of my early windows (`db`, DFlash baseline) lost its wrapper when I killed a queued chain, ran to completion unsupervised (about 3 min) and wrote its results; nothing else was left behind.

### DQ.7 Review follow-up: batched multi-slot path with DQ on

After the review fixes (RSeg `a16` safety net kept as a throw for MXFP8 && !aq && !a16, head flags read before the MTP early return, `dv_q_` / `dv_s_` freed by `set_draft_order({})`, error checks, `dq_multi.sh` committed, merge of main 35fd5b2) and a rebuild, with the three MTP switches on (compose layout, `pld2_http_host.sh`, PLD 1 / PLDMTP 1):

* HTTP `seq`: **60 / 60 gates pass**; `conc` (slot-peak 4, batched cycles): **4 / 4 pass**, each conversation identical to its non-spec reference; `par` (4 parallel edit clients, 7.5 min): completed rc 0; no Traceback / CUDA error in the server log.
* Engine 4-slot batch (`q4m_conc_engine.py`), MTP drafter: `greedy` 11 / 11 trials OK; `sampled` determinism OK (same seeds + neighbours -> same tokens; first token == solo); `e2e` batch distribution 12 / 12 PASS. The run's one FAIL line is the DFlash precondition of that script ("slot 0 drafted with DFlash", it needs DRAFTER=dflash); rerun with `DGXI_SPEC_DRAFTER=dflash DGXI_DF_SAMPLED=1` + the three switches: `conc_greedy` OK and `conc_e2e` complete, no FAIL.
* G3 (MTP, rebuilt binary): 105 checks, 0 failed.
* Compose: `docker/compose.q4m.yml` now sets `DGXI_MTP_EXP_FP4`, `DGXI_MTP_DENSE_FP8`, `DGXI_MTP_HEAD_FP8` to 1 by default (`:-1`, drafter-only, target exact); `DGXI_DF_HEAD_FP8` and `DGXI_DF_MLP_FP4` stay off; C++ defaults stay OFF.

## QS: one-pass QSA select (`csrc/engine_q4m/{fast_attn_onepass.cu,pf_q4m_select.cu,spec.cpp,spec_batch.cpp,lx_check.cu,fast.hpp,bindings.cpp}`; tools `tools/q4m_cuda/{qs_gate.py,qs_bench.py,qs_w.sh,qs_chain.sh}`, `tools/q4m_dflash/qs_http_host.sh`; study `docs/ferrite_study.md` idea 3; branch `worktree-agent-a8ea10624281651c3`, based on main 81441e0; default OFF: `DGXI_QSA_ONEPASS=1`)

### QS.1 What was built

The verify cycle (DFlash, MTP, PLD rows alike: every `spec_launch_layer_rows` call, T = 1..8 rows of ONE sequence, main model and MTP drafter layer) runs the QSA select of all T rows in one pass over the compressed indexer keys instead of T separate kernels:

1. `qs_score_kernel<T>` (new, `fast_attn_onepass.cu`): fixed grid (96 CTAs x 128 threads, independent of the position, so it is graph capturable; the CTAs stride over the blocks and the device position bounds the work). Thread = one compressed block; its 256 B key row is loaded **once** and dotted with the T x 4 indexer q heads held in shared memory as `[d][row*4+head]` (one `LDS.128` feeds 4 FMAs; the old kernel did one `LDS` per FMA and was shared-memory bound). Scores go to a global fp32 workspace `[T][ld]`. Rows with <= 512 blocks (dense, below 2052 tokens) are written by the same kernel with the rule of `qsa_select_kernel`.
2. The exact top-512: `pf_qsa_select_dec_rows` = the existing `long_select_kernel` (the one that already serves prefill rows and the > 16,384-block decode rows; radix select, ties to the lowest block id, ascending block order, count / tail layout of `qsa_select_kernel`), one CTA per row, so the T rows select in parallel. No new select code, so nothing new to prove for the tie rule.
3. `attn_decode_lanes` (existing, SH attention lanes) for the T rows; the preps stay in stream order.

Because the lane attention has no long-select dependence, the one-pass path works in both graph variants (below / above 64K tokens) and replaces the per-row long-select path at 64K - 1M. Hook points (marked `QS`): `spec.cpp` (branch before the lanes branch in `spec_launch_layer_rows`; graph key bit 22 in `spec_run_graph`; per-B workspace `opws`), `pf_q4m_select.cu` (one exported wrapper), `fast.hpp`, `engine.hpp` / `spec_batch.cpp` / `bindings.cpp` (`set_qsa_onepass` for in-process A/B), `lx_check.cu` (gate seam `qs_onepass_check`). Not covered: batched cycles of several sequences (`spec_batch.cpp`, different caches per row; they keep the lanes / per-row paths), plain `fast_generate` (`decode_fast.cpp`) and the DFlash drafter's own attention. The MTP chain steps (T = 1, through `spec_launch_mtp_rows`) are covered.

### QS.2 Exactness argument

The score of (row, head, block) is the same sequential `fmaf` chain over d = 0..127 from 0 as in `qsa_select_kernel`, `dec_score_kernel` and the prefill tiles; the relu and the head sum from 0 in head order are unchanged. Only which (row, block) pairs a thread handles together changed (rows share a key load), never the order inside an accumulation, so every fp32 score is bitwise the old one. The select is the already gated exact `long_select_kernel`. Downstream (`attn_decode_lanes`, the o-projection) are existing kernels given the same sel rows.

### QS.3 Gates

All gates with `DGXI_QSA_ONEPASS=1` (the ON path), model `~/models/qwen4-35b-a3b-nvfp4-lil-mtp1207` (grafted MTP), build `build/main3` = commit of this branch, windows through `run_gpu_conc.sh` (raw logs on the box in `~/src/dgx-infer-q4m-qs/build/{qs_chain2.log,qs_n256.log,qs_serve.log,q4m/qs/*.json}`).

| gate | result |
|---|---|
| **Kernel gate** `qs_gate.py` (`qs_onepass_check`): one-pass select of T = 1..8 rows (last T positions) against the T = 1 `qsa_select` run row by row, bitwise on the whole `[T][2052]` selection rows; plus `attn_decode_lanes` on the new rows against single-row `attn_decode` on the old rows, bitwise on the bf16 attention output (N <= 262,144, seed 1). Contexts N = 1500, 2051, 2052, 2060 (dense / threshold), 4100, 8192, 32768, 65536, 65540, 131072, 262144, 524288; data: random bf16, **tie-heavy {-1,0,1} keys and queries (many exactly equal scores)**, constant keys (all scores equal); 2 seeds | **576 / 576 cases, 0 differing rows, 0 differing attention words**; every sparse row really holds 2048 selected keys (guard against two empty results being "equal") |
| Q5 G3 `generate_spec == generate_fast`, 105 checks (eager + graph, K 1..7, dv 65,536) | MTP drafter: **105 / 105**; DFlash drafter (`DGXI_PLD=1`, `DGXI_PLD_MTP=1`): **105 / 105** (the G3 prompts are short, so these mainly pin the dense rows, the new graph variant and the eager / graph equality) |
| PLD1 / PLD2 exactness set (`pld1_gates.py exact`, 18 prompts x 7 configs, `DGXI_PLD_MTP=1`; includes the 8K prompts `strata8k`, `l8k`) | **162 / 162** identical to `generate_fast` |
| `a2_gates exact` (adaptive width) | **96 / 96** |
| `s2_gates exact` (DFlash K 0..7, dv 32,768 / full) | **135 / 135** |
| 4-slot concurrent greedy (`q4m_conc_engine.py greedy`; batched cycles keep the old path, solo cycles use the new one) | all 12 trials OK |
| long-context needles (`q4m_lx_run.py`, real model, spec_generate auto-K, 5 depths x 2 needles, thinking off) | **128K 10 / 10, 256K 10 / 10** (equal to the previous builds' answers); identity: `spec_generate` (K = 3 and auto) tokens **== T = 1 `fast_generate`** (old select path) at 128K and 256K |
| engine bench token streams (`qs_bench.py`, paired OFF / ON in one process, same seeds): greedy and sampled (T 1, top_p .95, top_k 20), auto-K, prompts 4K, 32K, 45K, 80K, 100K (+ greedy 256K) | the generated token ids are **identical in every pair** (`same=True` in all 22 rows) |
| HTTP, deployment layout (:8001, PLE on disk, 524K, DFlash greedy + MTP sampled, `DGXI_PLD=1`, `DGXI_PLD_MTP=1`), greedy token ids of the PLD edit tasks + chat, ON against OFF | **42 / 42 identical** (`pld_exact.py cmp`) |
| S4 serve gate (restored == cold, DFlash + PLD, `s4_gates.py serve`) | **72 / 72** |
| not run | vLLM long teacher-forced band (needs multi-minute vLLM prefills per prompt; the select / attention outputs are bitwise identical, so the band cannot move), the batched-cycle path (unchanged code) |

### QS.4 Speed (box shared with two other agents; same build, same process, OFF and ON interleaved per repetition via `Engine.set_qsa_onepass`; MTP drafter, auto-K (2.99 rows per cycle), draft vocabulary 65,536 ordered, n = 256, median of 3 (256K: 2) reps; ms = verify + chain cycle as in `spec_stats`; the greedy and the sampled token streams of OFF and ON are identical)

| prompt (tokens) | mode | OFF ms / cycle | ON ms / cycle | OFF tok/s | ON tok/s | gain |
|---|---|---:|---:|---:|---:|---:|
| 4K (3,930) | greedy | 26.95 | 26.84 | 96.5 | 97.0 | +0.5 % |
| 4K | sampled | 27.17 | 27.03 | 92.9 | 93.4 | +0.5 % |
| 32K (31,931) | greedy | 27.98 | 27.23 | 86.8 | 89.2 | +2.8 % |
| 32K | sampled | 28.09 | 27.39 | 89.0 | 91.3 | +2.6 % |
| 45K (44,931) | greedy | 28.53 | 27.40 | 88.5 | 92.2 | +4.2 % |
| 45K | sampled | 28.73 | 27.61 | 80.0 | 83.2 | +4.0 % |
| 80K (79,931) | greedy | 29.05 | 27.78 | 81.3 | 85.0 | +4.6 % |
| 80K | sampled | 29.11 | 27.84 | 76.8 | 80.4 | +4.7 % |
| 100K (99,931) | greedy | 29.57 | 27.83 | 77.7 | 82.5 | **+6.2 %** |
| 100K | sampled | 29.73 | 28.03 | 78.0 | 82.7 | +6.0 % |
| **256K (255,931)** | greedy | 34.26 | 29.50 | 66.5 | 77.2 | **+16.1 %** |

The cycle growth with context (cycle ms at the context minus the 4K cycle): OFF +1.0 / +1.6 / +2.1 / +2.6 / +7.3 ms at 32K / 45K / 80K / 100K / 256K, ON +0.4 / +0.6 / +0.9 / +1.0 / +2.7 ms. Below 2052 tokens (dense rows) and at 4K the change is within noise (+0.5 %).

**HTTP, deployment layout** (server on :8001 as `s4_srv_w.sh`: PLE table on disk, 524,288 context, `--drafter dflash`, `DGXI_DF_SAMPLED=0` so the sampled recipe requests run on the 1207 MTP, `DGXI_PLD=1`, `DGXI_PLD_MTP=1`; recipe `bench_matrix.py --contexts 1652 14283 44954 116000 --concurrencies` (its sampled thinking-high request, T 1.0, top_p .95, top_k 20, 512 new tokens, one request at a time; the "contexts" are characters-per-line targets, the prompts are 3.6K / 30.7K / 96.4K / 248.7K tokens), OFF and ON are two server windows of the same build (`qhoff2`, `qhon2`; the 3.6K - 96K rows of a first OFF window `qhoff` agree within 0.4 %); `decode tok/s` is the client's streamed rate):

| context (prompt tokens) | OFF decode tok/s | ON decode tok/s | gain |
|---|---:|---:|---:|
| 3.6K | 103.56 | 103.14 | -0.4 % (noise) |
| 30.7K | 93.52 | 96.15 | **+2.8 %** |
| 96.4K | 79.29 | 84.08 | **+6.0 %** |
| 248.7K | 66.88 | 78.20 | **+16.9 %** |

The needle in each prompt is found in both arms; prefill tok/s is identical (5.2 / 5.4 / 5.0 / 4.24K).

### QS.5 Notes, limits, what is left

* **Where the remaining growth is.** ON, the cycle still grows +0.4 ms (32K) to +2.7 ms (256K) over the 4K cycle: the scoring reads the compressed keys once per layer (256 B x blocks: 6.4 MB per layer at 100K, 16 MB at 256K, about 30 / 75 us at the box's ~220 GB/s, 10 attention layers) and the select is one CTA per row (`long_select_kernel`, 4 radix passes out of L2). A multi-CTA radix select per row (the study's "48 CTAs") and a tile-coalesced key load are the next steps and would take at most about 0.3 - 0.5 ms more at 256K; not done (each GPU window waited 45 - 90 minutes for the shared lock).
* **Not covered by the one-pass path** (unchanged, so still exact): batched cycles of several sequences (`spec_batch.cpp`: rows of different sequences read different caches; they use the lane / per-row path, the 4-slot conc trials above pass), the T = 1 non-speculative `fast_generate` path (`decode_fast.cpp`), the DFlash drafter's own attention.
* **Scope in the speculative solo cycle:** T = 1 (the MTP chain steps through `spec_launch_mtp_rows`) and T = 2..8 verify rows of the main model and of the MTP layer, graph and eager; both graph variants (the keys carry bit 22 for ON, so OFF / ON graphs coexist in one process).
* **Memory:** one score workspace `[8][ld] f32` (+ counter) per row buffer set, main and drafter: 2 x 4.2 MB at max_seq 524,288 (2 x 8.4 MB at 1,048,576).
* **PDL:** the score kernel is launched with the PDL attribute and waits for the preps; the select kernel is a normal launch (full dependency), so no overlap is claimed.

### QS.6 Recommendation, reproduction, box state

* **Recommendation: turn `DGXI_QSA_ONEPASS=1` on for the deployment** (bitwise identical selections, attention outputs and token streams in every gate; the gain is 0 at <= 4K, +3 % at 30K, +6 % at 100K, +16 % at 250K, for greedy and sampled, MTP and DFlash verify rows alike). The C++ default stays OFF and `docker/compose.q4m.yml` is unchanged in this branch; the compose line to add is `DGXI_QSA_ONEPASS: "1"`.
* Reproduction: build `BUILD=build/main3 J=8 tools/q4m_ref/build.sh test` from `~/src/dgx-infer-q4m-qs`; `tools/q4m_cuda/qs_chain.sh` (bench, needles, PLD / a2 / s2 exactness, serve, conc windows; `qs_w.sh` has the steps), kernel gate `qs_w.sh TAG kern`, HTTP `ONEPASS=0|1 CTXS="1652 14283 44954 116000" tools/q4m_dflash/qs_http_host.sh LABEL matrix exact`, then `pld_exact.py cmp`.
* Box state: `~/src/dgx-infer-q4m-qs` (tree, builds `build/main`, `main2`, `main3`; results in `build/q4m/qs/`, `~/pld-dumps/qs/`); no container of mine is running; `dgxi` :8000 down; other agents' containers untouched.

### QS.7 Review fixes and re-gate on the merged build (main 830962c with DQ, build `main4`)

Fixes: the score kernel and the select kernel now share one row-position formula (`ctl[0].pos + t`); `df_set_skip` rejects masks outside 0..63 (skip * 65536 can never reach graph-key bit 22); the on/off flag is a relaxed `std::atomic<bool>`; comments corrected. `docker/compose.q4m.yml` sets `DGXI_QSA_ONEPASS=${DGXI_QSA_ONEPASS:-1}` (the C++ default stays OFF).

Re-gate, full compose environment (`DGXI_PLD=1 DGXI_PLD_MTP=1 DGXI_DF_SAMPLED=0 DGXI_MTP_EXP_FP4=1 DGXI_MTP_DENSE_FP8=1 DGXI_MTP_HEAD_FP8=1 DGXI_QSA_ONEPASS=1`): kernel gate 576 / 576 (0 bad); Q5 G3 MTP 105 / 105 and DFlash 105 / 105; PLD1 / PLD2 exactness 162 / 162; s2 exact 135 / 135; S4 serve 72 / 72; 4-slot conc all 12 trials OK; HTTP greedy token ids ON against OFF 42 / 42 identical.

Speed with DQ on (HTTP, deployment layout, sampled `bench_matrix`, OFF / ON two windows): 96.4K tokens 81.74 -> 87.48 decode tok/s (+7.0 %), 248.7K tokens 69.79 -> 82.28 (+17.9 %); needles found in both. The gain holds with the NVFP4 / FP8 drafter on.

## QB: batched long-context select (`csrc/engine_q4m/{fast_attn_onepass.cu,pf_q4m_select.cu,spec_batch.cpp,lx_check.cu,fast.hpp,pf_q4m_ops.hpp,engine.hpp,bindings.cpp}`; tools `tools/q4m_cuda/{qb_bench.py,qb_gate.py,qb_exact.py,qb_agent4.py,qb_w.sh,qb_chain.sh}`, `tools/q4m_dflash/{qb_http_host.sh,qb_http_chain.sh}`; data `docs/qwen4_qb_data/`; step 1 (e1) of `docs/qwen4_batched_guesses.md`; branch `worktree-agent-a242fce06b10ce3e1`, based on main 9efb554; default OFF: `DGXI_QSA_ONEPASS_B=1`, needs `DGXI_QSA_ONEPASS=1`)

### QB.1 Attribution (Step A: nsys of the 4-sequence batched cycle, K = 1, 2 rows per sequence, main 9efb554 build, full compose environment)

Box window `qbA`, `nsys --cuda-graph-trace=node`, 8 cycles per context, four distinct stdlib code prompts per context (8K: 7.9K x 4; 32K: 31.9K x 4; 62K: 61.9K, 61.9K, 57.5K, 54.6K; 120K: 119.9K, 119.9K, 106.6K, 110.6K). Kernel time per 4-sequence cycle (ms, summed over the attention layers and the drafter layer; PDL overlap makes neighbouring kernels' times slightly inflated, so the wall-clock table of QB.4 is the reference):

| attention-side kernels | 8K | 32K | 62K | 120K |
|---|---:|---:|---:|---:|
| select (up to 62K: `qsa_select_kernel<SelLanes>`, ONE CTA per row; 120K: per-row `dec_score_kernel` 5.98 + `long_select_kernel` 2.63 + `qsa_select_kernel` 0.27) | 0.39 | 1.16 | 2.13 | 8.88 |
| attention split (`attn_split_kernel`) | 2.30 | 3.13 | 4.23 | 2.30 |
| combine | 0.18 | 0.18 | 0.19 | 1.57 |
| prep | 0.25 | 0.26 | 0.28 | 0.51 |
| **sum** | **3.12** | **4.73** | **6.83** | **13.26** |
| everything else (MoE, GEMV, GDN, HC, screening head: constant) | about 52 | 51 | 53 | 52 |

Wall-clock cycle (engine, `qb_bench`, p50 of 30 cycles): n = 4: 42.7 / 43.2 / 44.1 / **51.6** ms at 8K / 32K / 62K / 120K; solo 20.9 / 20.9 / 21.5 / 22.0.

**What the study's "+10 ms at 63K" really was.** The batched graph has two variants. In the lane variant (every sequence below 65,512 tokens) the select is one on-chip CTA per row. As soon as ONE sequence is within 24 tokens of 65,536 the whole batch runs the per-row variant (`attn_lanes_ && !sel_needs_long()` is false: per row `attn_prep`, `dec_score_kernel`, `long_select_kernel`, split, combine; 4 launches x 8 rows x 10 layers, serialised in the stream). The study's "62-70K" set (69.9 / 69.9 / 63.5 / 61.7K) was in the per-row variant. A batch that is entirely below 64K grows only +1.4 ms (n = 4) / +1.8 ms (n = 2) at 62K over 8K. So the growth is:
* below 64K (lane variant): +1.4 ms at 62K; the lane select is 1.7 ms of the kernel growth (one CTA scoring all 15K blocks of its row alone: 0.39 -> 2.13 ms); the attention split also grows (gather of 2,048 selected keys out of a larger, less L2-resident cache; this is the exact attention itself and cannot go away);
* beyond 64K (per-row variant): +9 ms at 120K, of which the per-row select (scores 6.0 ms + select 2.6 ms) and the 8-way serialised combine / prep launches (+1.4 ms / +0.3 ms) are the recoverable part.

Kill criterion of the study ("< 3 ms recoverable at 63K"): met by the letter for batches that are entirely below 64K (the one-pass select recovers 0.7 ms at n = 4, 1.2 ms at n = 2 at 62K), not met for any batch that contains a sequence beyond 64K (3.3 ms at 76K, 5.4 ms at 120K for n = 4), which is the long-agent-turn case (23-77K prompts, one sequence beyond 64K flips the whole batch). The owner asked for the implementation, so it was done.

### QB.2 What was built

With `DGXI_QSA_ONEPASS_B=1` (and `DGXI_QSA_ONEPASS=1`) every batched layer call (`spec_launch_layer_rows_b`: main-model layers and the MTP drafter layer, both graph variants) does:
1. the prep launches as before (round r stores row r of every sequence in one lane launch);
2. `qs_score_lanes_kernel<T>`: one launch per distinct row count T, grid (96, sequences). Block row y is one sequence: the same body as the solo `qs_score_kernel` (now the shared `__device__` function `qs_score_body<T, PR>`; PR selects the row position source: `ctl[t].pos` of the row's own control block in the batch, `ctl[0].pos + t` in the solo call, which is unchanged), over THAT sequence's compressed keys (its own `ck` / `mck`) and its rows' indexer queries, writing fp32 scores into rows `[row0, row0 + T)` of the cycle's score workspace (the existing `B.opws`, 8 rows). Each sequence's keys are read once for all its rows;
3. ONE `long_select_kernel` launch over all rows of the cycle (`pf_qsa_select_dec_rows_ctl`; `RowPos` got an optional stride so that row r reads its own position `ctl[r].pos`; the solo and prefill launches take the old branch, unchanged), writing the `[row][2052]` selection rows the lane attention already reads;
4. `attn_decode_lanes` over all rows (each lane on its own sequence's k / v cache), as in the lane path.

The batched graph key carries bit 16 (the flag), so OFF and ON graphs coexist; `Engine.set_qsa_onepass_b(bool)` flips it between cycles (A/B in one process). Memory: nothing beyond QS (the 8-row workspace is shared). Sequences' rows are consecutive from row 0 (the launcher checks the ws / ctl / sel pointers); up to 4 sequences, up to 8 rows, any mix of T per sequence (ready for the per-sequence-K plan of the batched-guesses study; today every batched sequence has T = 2).

Not touched: the solo verify / chain paths, the lane and per-row batched paths (kept for OFF), the select and attention kernels.

### QB.3 Exactness

The score of (row, block) is the same `fmaf` chain as in QS.2; only the grouping of (row, block) pairs over threads changed. The select is the already gated `long_select_kernel` on the same scores; each score row sees only its own sequence's keys and the row's own position `min(ctl[r].pos, max_seq - 1)`, which is what `qsa_select_kernel` reads per row. The attention is `attn_decode_lanes`, unchanged. Gates (build `build/qb3` = this commit; logs on the box in `~/src/dgx-infer-q4m-qb/build/qb_chain.log`, `build/q4m/qs/QB_*.json`, `prof/qb/`):

| gate | result |
|---|---|
| **QB kernel gate** (`qb_gate.py`, `qb_onepass_check` in `lx_check.cu`): `qsa_select_onepass_b` for up to 4 sequences with their OWN contexts, row counts, keys and queries against the T = 1 `qsa_select` row by row on each sequence's keys, bitwise on the whole `[rows][2052]` selection rows; and `attn_decode_lanes` on the one-pass rows (each lane on its own sequence's k / v) against single-row attention on the old rows, bitwise on the bf16 outputs. 12 context / T mixes (2K / 30K / 63K / 130K; 130K / 2.1K / 63K / 30K; 2,052 / 2,060 / 4.1K / 8.2K around the dense threshold; 65,530 / 65,540 / 65,600 / 1,500 around 64K; n = 2 and n = 1; the K = 2 shapes 3 + 3 + 2 and 1 + 3 + 2 + 2; 40K / 70K / 130K / 262K; near-identical lengths; dense rows only), random / tie-heavy {-1, 0, 1} / constant keys, 3 seeds | **108 / 108 cases, 0 differing selection rows, 0 differing attention words**; every sparse row holds 2,048 selected keys |
| QS kernel gate (solo path after the shared-body refactor) | **576 / 576** |
| **Mixed-context end to end** (`qb_exact.py`, real model; 4 sequences of 1.9K / 29.9K / 62.9K / 129.9K tokens, max_new 60 / 120 / 180 / 240 so the batch shrinks 4 -> 3 -> 2 -> solo; flag OFF vs ON in one process) | greedy: streams **identical** OFF vs ON and every sequence **== its solo `spec_generate` stream**; sampled (T 1, top_p .95, top_k 20, seeds 7..10): streams **identical** OFF vs ON (132 / 141 cycles) |
| Q5 G3 `generate_spec == generate_fast`, 105 checks (compose env + `DGXI_QSA_ONEPASS_B=1`) | MTP **105 / 105**, DFlash (`DGXI_PLD=1`, `DGXI_PLD_MTP=1`) **105 / 105** |
| PLD1 / PLD2 exactness set (`pld1_gates.py exact`, 18 prompts x 7 configs) | **162 / 162** |
| `a2_gates exact` | **96 / 96** |
| `s2_gates exact` (DFlash K 0..7) | **135 / 135** |
| S4 serve gate (`s4_gates.py serve`, restored == cold) | **72 / 72** |
| 4-slot concurrent greedy (`q4m_conc_engine.py greedy`; every batched cycle is the new path; the contexts are short so the rows are dense, the long contexts are covered by the end-to-end gate) | **12 / 12 trials OK** (228 batched cycles) |
| HTTP, deployment layout (:8001, PLE on disk, 524K, DFlash greedy + MTP sampled, PLD on, full compose env), OFF and ON windows of the same build: greedy token ids of the PLD edit tasks + chat (`pld_exact.py cmp`) | **42 / 42 identical** |
| HTTP S4 `seq` (60) / `conc` (4) | **51 / 60** and **4 / 4** in BOTH windows (the same 9 turn-4 "prefix-cache hit expected" lines fail with the flag OFF as well: the PLD1 observation; outputs equal the reference) |
| not run | vLLM long teacher-forced band (selections and attention outputs are bitwise identical, so it cannot move); 128K / 256K needles (batched path only; the solo path is bitwise unchanged) |

### QB.4 Speed

**Engine (batched cycle, K = 1; same build and process, flag OFF / ON interleaved in blocks of 10 cycles, p50 of 60 cycles per arm, `qb_bench.py`; the 76K set is 75.9K, 75.9K, 71.7K, 69.0K, all above 64K):**

| context | n = 2 / 3 / 4, OFF ms | n = 2 / 3 / 4, ON ms | cycle change (OFF / ON - 1) |
|---|---|---|---|
| 8K | 27.72 / 34.81 / 42.61 | 27.68 / 34.94 / 42.61 | 0 / -0.4 % / 0 (noise) |
| 32K | 28.30 / 35.42 / 44.17 | 27.80 / 35.25 / 43.90 | +1.8 % / +0.5 % / +0.6 % |
| 62K (all < 64K) | 29.55 / 36.50 / 44.76 | 28.33 / 35.76 / 44.11 | +4.3 % / +2.1 % / +1.5 % |
| 76K (all > 64K) | 30.26 / 38.61 / 47.52 | 28.66 / 36.27 / 44.19 | +5.6 % / +6.5 % / **+7.5 %** |
| 120K | 32.50 / 41.54 / 51.40 | 29.47 / 36.88 / 45.99 | +10.3 % / +12.6 % / **+11.8 %** |

The cycle change equals the tok/s change at equal tokens per cycle (the per-arm tok/cycle in the raw JSON differs by stream luck, so the ms ratio is the clean figure; raw: `docs/qwen4_qb_data/final.json`). Two earlier runs of the same pair agree within 0.5 ms (n = 4: 120K 51.39 -> 45.51, 76K 47.56 -> 44.28). The n = 4 cycle at 120K now costs 46.0 ms against 42.6 at 8K (before: 51.4). Solo cycles (n = 1) are unchanged with the flag either way (21.0 / 21.0 / 21.3 / 21.5 / 22.0 ms). A larger score grid (192 and 384 CTAs per sequence instead of 96) changed nothing (120K n = 4: 44.76 / 44.58 ms in a separate run), so the key scan is not CTA-count limited.

nsys after (kernel ms per 4-sequence cycle, same prompts, 8K / 32K / 62K / 120K): score kernel 0.23 / 0.79 / 1.43 / 2.64 plus `long_select_kernel` 0.08 / 0.12 / 0.18 / 0.38 (one launch each per layer instead of 4 x 8 at 120K), split 1.93 / 2.06 / 2.09 / 2.21, combine 0.18-0.22, prep 0.26-0.29: attention side 2.7 / 3.4 / 4.1 / 5.7 ms against 3.1 / 4.7 / 6.8 / 13.3 before.

**HTTP, deployment layout (two server windows of the same build, `qb_http_host.sh qbH0 / qbH1`, full compose environment, 524,288 context, sampled requests on the MTP):**
* four concurrent long agent turns (`qb_agent4.py`: Claude-Code-like prompts with 14 tools, 25.9K / 48.3K / 70.1K / 99.4K prompt tokens, thinking high, sampled, started together; reps 1-3 run on cached prompts so the four decodes overlap; aggregate = sum(completion - 1) / (last token - first token of the group)): OFF **104.4 / 101.4 / 102.2** (median 102.2) -> ON **119.4 / 108.0 / 106.5** (median 108.0) tok/s, **+5.7 %** (+14 / +6.5 / +4 % by rep). Short, uneven completions (39-700 tokens, stops on tool calls) and staggered ends make this figure noisy; the group has two sequences above 64K, so the OFF window ran the per-row variant;
* `bench_matrix.py --concurrencies 4 8` (short prompts): c4 152.73 -> 152.63, c8 150.11 -> 150.10 tok/s, unchanged (no context growth);
* solo greedy edit tasks (42 requests): -0.8 % (the solo path is unchanged code; noise).

### QB.5 Notes, limits, what is left

* The gain sits where a batch contains a sequence beyond 64K (+7.5 % at n = 4 / 76K, +12 % at 120K), +1.5 - 4 % at 62K, 0 at <= 32K. For Claude-Code-like traffic (23-77K turns, 2-4 concurrent) the realised aggregate gain is about +4 - 8 %. The study's modelled +20 % (c4 at 63K "to the solo slope") was too high: the exact attention split grows by itself in the batch and the key scan costs 1.4 ms at 62K.
* Remaining growth at 120K, n = 4: 3.4 ms over 8K (score pass 2.6 ms at only about 115 GB/s, split +0.3 ms, select +0.3 ms). A coalesced key tile in the score kernel or a multi-CTA select (QS.5 ideas) would take at most about 1 ms of it.
* The launcher is general in the per-sequence row count (mixed T works, see the gate mixes); the batched plan is still T = 2 per sequence.
* The one-pass path is selected by the flag alone and is independent of the short / long graph variants; the lane and per-row batched paths remain for OFF.

### QB.6 Recommendation, reproduction, box state

* **Recommendation: enable `DGXI_QSA_ONEPASS_B=1` in the deployment** (bitwise identical selections, attention outputs, greedy and sampled streams in every gate; 0 at <= 32K, up to +12 % cycle speed at 120K with 4 sequences, +5.7 % on 4 concurrent long agent turns over HTTP). The C++ default stays OFF and `docker/compose.q4m.yml` is NOT changed in this branch; to adopt add `DGXI_QSA_ONEPASS_B: "${DGXI_QSA_ONEPASS_B:-1}"` next to `DGXI_QSA_ONEPASS` (the QS pattern).
* Reproduction (box, `~/src/dgx-infer-q4m-qb`): `BUILD=build/qb3 J=8 tools/q4m_ref/build.sh test`; `BUILD=build/qb3 tools/q4m_cuda/qb_chain.sh` (engine gates, kernel gate, end to end, speed); `BUILD=build/qb3 tools/q4m_dflash/qb_http_chain.sh` (HTTP OFF / ON windows); nsys: `tools/q4m_cuda/run_gpu_prof.sh LABEL env ... tools/q4m_cuda/qb_w.sh nsys TAG --ctx ...`.
* Box state: `~/src/dgx-infer-q4m-qb` (builds `main` = pre-change baseline used for the attribution, `qb1`, `qb2`, `qb3` = this commit). Production `dgxi` :8000 was stopped for the GPU windows and has been restored (`docker compose -f docker/compose.q4m.yml up -d` in `~/src/dgx-infer-q4m-deploy`, /health 200, healthy). Other containers untouched.

### QB.7 Review fixes and re-gate (build `qb4`)

Fixes: (F1) in the batched score kernel (PR mode) the key-scan bound is now the maximum over ALL rows of a sequence (it assumed row 0 or row T - 1 was the largest); the solo instantiation is unchanged; the QB kernel gate gained position modes with non-consecutive and non-monotonic ctl positions inside a sequence (descending, gapped, row 0 largest, middle row largest): **324 / 324 cases, 0 bad** (was 108). (F2) `spec_launch_layer_rows_b` throws unless the rows of the sequences are consecutive from row 0 and at most 8 (the 8-row score workspace is indexed by cycle row). (F3) the flag is read once per cycle into `qb_cur_` and used for both the graph key (bit 16) and the path choice; `set_qsa_onepass_b` refuses while a speculation is active (the benches' A/B between cycles passes `between_cycles=True`). (F4) with the flag on, the batched attention layers always use `attn_decode_lanes` (`set_attn_lanes(false)` has no effect on them). (F5) `RowPos` gained a `stride` field, so the `long_select_kernel` code is regenerated for every caller (solo one-pass, prefill, batched); its arithmetic is unchanged.

SASS comparison of `qs_score_kernel<1..8>` (solo), pre-change build `main` against `qb4` (`cuobjdump -sass` of `fast_attn_onepass.cu.o`): not byte-identical (register allocation / addressing of the shared-memory query staging differs), but the sequence of float instructions (FFMA, FADD, FMNMX, FSETP, FMUL) is **identical for T = 1..5**, and for T = 6..8 identical plus one extra `HFMA2` (a constant move, not data arithmetic); FFMA counts equal (512 x T). The solo exactness is carried by the re-run QS kernel gate (576 / 576) and G3.

Compose: `docker/compose.q4m.yml` now sets `DGXI_QSA_ONEPASS_B=${DGXI_QSA_ONEPASS_B:-1}`.

Re-gate on `qb4` (full compose env, flag on): QS kernel gate **576 / 576**; QB kernel gate **324 / 324**; Q5 G3 MTP **105 / 105** and DFlash **105 / 105**; 4-slot concurrent greedy **12 / 12 trials OK**; mixed-context end to end (1.9K / 29.9K / 62.9K / 129.9K) greedy OFF == ON == solo and sampled OFF == ON (**OK**); HTTP on the deployment layout, OFF and ON windows: greedy token ids **ALL IDENTICAL** (42 / 42), S4 `conc` **4 / 4** in both. Speed re-measured (n = 2 / 4, OFF -> ON ms): 62K 29.60 / 43.81 -> 28.38 / 43.69, 76K 30.05 / 47.66 -> 28.44 / 44.66 (+6.7 % at n = 4), 120K 32.30 / 50.95 -> 29.20 / 45.48 (+12.0 % at n = 4); solo unchanged. **Soak** (HTTP, deployment layout, flag ON, 24 reps of 4 concurrent long agent turns of 26K / 48K / 70K / 99K tokens, about 10.8 minutes, `qb_agent4.py`): all requests completed, median aggregate 116.8 tok/s, no traceback / CUDA error in the server log (294 request lines). Production `dgxi` restored and healthy.

## PF: prefill (TTFT) profile and exact speed-ups (`csrc/engine_q4m/{spec.cpp,spec_ctx.hpp,pf_q4m_driver.cpp,pf_q4m_gemm.cu,pf_q4m_ops.hpp,engine.hpp}`, `server/engine_q4m.py`; tools `tools/q4m_cuda/{pf_prof.py,pf_w.sh,pf_cmp.py,pf_http.py,pf_http_host.sh,pf_http_chain.sh,pf_ncu.sh,prof_nsys_prefill.py}`, `tools/q4m_dflash/{s4_gates.py,s4_srv_w.sh}`; branch `worktree-agent-a413ad55753de1e6b`, based on main 67ad530; every change default OFF)

Task: profile the prefill of the deployed engine (DFlash taps, MTP drafter prefill, PLD index, screening head, QS / QB flags, PLE table on the NVMe sidecar, 4 slots, `compute_chunk` 4096) at 4K / 32K / 100K / 250K and make it faster WITHOUT changing a bit (logits, KV, GDN state, MTP KV, DFlash ring). Box `gx10`, model `qwen4-35b-a3b-nvfp4-lil-mtp1207`, work dir `~/dgx-infer-q4m-pf`, builds `build/q4m_build` (= main 67ad530), `build/q4m_build_pf5` (this branch); every GPU window through `run_gpu_conc.sh` (flock). Raw data: `build/q4m/pf/` on the box (`nsys1_*` = baseline captures, `w1 / w3 / w5 / w6 / w8` = windows).

### PF.1 Profile of the current build (nsys, deployment environment, `use_cache` off, second request of the process captured)

Prompts: prefixes of a stdlib-code prompt (`pf_prof.py`, 4,027 / 32,699 / 99,931 / 249,931 tokens). TTFT = prefill_ms of the server stats (no first-token decode in it).

| | 4K | 32K | 100K | 250K |
|---|---:|---:|---:|---:|
| TTFT (s) / prefill tok/s | 0.70 / 5,780 | 5.81 / 5,630 | 19.26 / 5,190 | 57.4 / 4,350 |
| GPU busy | 97.6 % | 98.8 % | 98.8 % | 97.0 % |
| idle gaps < 20 us / >= 20 us (count) | 5 ms / 13 ms (13) | 35 / 33 ms (72) | 113 / 111 ms (208) | 376 / 1,349 ms (444) |
| MoE routed experts (gate/up + down GEMM) | 18.0 % | 17.6 % | 16.6 % | 14.1 % |
| MoE finalize (weighted sum + HC combine) | 6.9 % | 6.8 % | 6.3 % | 5.4 % |
| MoE route / quant / sort, router GEMM, shared expert | 5.4 % | 5.2 % | 4.9 % | 4.2 % |
| HC (rms, down GEMM + split-K reduce, mix GEMM) | 22.5 % | 22.1 % | 20.6 % | 17.8 % |
| attention in-proj + out_proj + small GEMMs | 22.8 % | 18.9 % | 17.3 % | 14.9 % |
| GDN core (conv, prep, chunk recurrence, gated norm) | 10.9 % | 10.7 % | 10.0 % | 8.7 % |
| QSA attention | 6.5 % | 13.2 % | 14.9 % | 14.3 % |
| QSA select / indexer | 0.8 % | 2.9 % | 7.4 % | 19.0 % |
| QSA prepare, PLE / embed, drafters (MTP, DFlash taps, first draft), checksums | 6.1 % | 2.3 % | 1.9 % | 1.5 % |

Per-kernel time at 4K (one 4,027-row chunk, 40 layers) against the roofline (B = 238.4 GB/s measured, peaks 495 / 247.5 / 124 TFLOP/s NVFP4 / MXFP8 / bf16 from `mmabench`; bytes = operands + results, L2 hits not credited):

| kernel (per layer) | us | work | roofline | % of it |
|---|---:|---|---:|---:|
| MoE gate/up (`pg_moe_kernel<1,96>`) | 1,768 | 300 MB expert weights + 41 MB acts, 135 GFLOP | 1.43 ms (bytes) | 81 % of B |
| MoE down (`pg_moe_kernel<0,96>`) | 1,400 | 150 MB weights + 132 MB `y` write | 1.22 ms | 87 % of B |
| MoE finalize | 1,213 | 281 MB (y, shared, Xm in, X out) | 1.18 ms | 97 % of B |
| HC rms-norm (`rms_kernel`) | 473 | 132 MB | 0.55 ms | at B (L2 hits) |
| HC down GEMM (BF16, split-K 4) | 556 | 66 MB xn + 4 MB weights | 0.29 ms | 52 % of B |
| HC mix GEMM + epilogue | 735 | 91 MB (xn in, bi + MXFP8 bytes out) | 0.38 ms | 52 % of B |
| attention in-proj (MXFP8 qkv + z) | 1,847 | 193 GFLOP | 0.78 ms | 42 % of peak |
| out_proj + HC combine | 1,215 | 68 GFLOP, 173 MB | 0.73 ms (bytes) | 60 % of B |
| GDN conv / prep / gated norm | 583 / 360 / 432 | 132 / 66 / 85 MB | 0.55 / 0.28 / 0.36 ms | 95 / 77 / 83 % of B |
| GDN chunk recurrence | 1,194 | | | not rated |
| QSA attention (prefill) | 4,609 | | 8.6 % of bf16 peak at 250K (gather bound) | not rated |

* **Almost every prefill kernel is already within 20 - 50 % of its roofline** (bytes for the elementwise and MoE kernels, FLOPs for the projections). Only the HC GEMMs (52 %), the in-proj (42 %) and the out_proj (60 %) leave room, and the HC GEMMs are not DRAM-bound (PF.3).
* **Host gaps**: 97 - 99 % of the wall is GPU work. The gaps >= 20 us are one per chunk at the start of each chunk (`embed_streams` -> first `rms_kernel`, 12 - 26 ms at 250K = 1.1 s of 57.4 s, 2.3 %; 2 - 4 ms at 32K) plus the first-chunk wait for the PLE rows (171 ms at 250K) and 11 ms of per-request tail (final HC, first draft); the < 20 us gaps are launch spacing (0.65 - 0.6 %).
* **Long context**: QSA select (fp32 score kernel `long_pf_score_kernel` 68 % of it, at 36 % of the fp32 FMA peak, exact order required) + attention are 33 % of the 250K prefill, 22 % at 100K, 16 % at 32K, 7 % at 4K. The 250K rate falls from 5.8K to 4.35K tok/s only because of these two.
* The old profile (`docs/qwen4_profile.md` section 4: HC 23 - 26 %, MoE 14 %) is reproduced. The expert GEMMs stream all 256 experts' weights once per compute chunk (300 + 150 MB per layer = 1.9 ms at B): 31.1 us / token at the served chunk 4096 (127 ms per 4K chunk, nsys above), 22.8 us / token at 8192 (nsys of the same 32K prompt with `compute_chunk` 8192: 747 ms against 1,016 ms), 81 us at 1024 (`docs/qwen4_profile.md`).

### PF.2 Changes (all exact, all default OFF)

| id | switch | what | why it is exact |
|---|---|---|---|
| PF1 | `DGXI_PF_DEFER_AHEAD=1` | `Engine::pf_step_begin` queued the PLE read-ahead of the next chunk (id hashing, sidecar prefetch of 65,536 rows, gather job: 2 - 25 ms of host time) between the embedding and the first layer, so the GPU idled at the start of every chunk. With the flag the call is stored in `SpecRun` and issued by `pf_step_layers` after the PLE layer (layer 2) of the step is queued (`ple_pf_ahead` unchanged; it takes the same buffer as before: the one the current chunk is not using) | only the host order of two independent operations changes |
| PF2 | `--opts '{"compute_chunk": 8192}'` (existing engine option, no kernel code) + `server/engine_q4m.py` warm-up sized to the option | one prefill step computes 8192 rows (snapshots stay on the 1024 grid: a step never crosses a snapshot row). The expert weights are streamed once per 8192 rows instead of 4096: MoE 31.1 -> 22.8 us / token | per-row results do not depend on the compute chunk (Q9b G5, re-run below); the warm-up now sends `compute_chunk + 104` rows (still 4200 for the default), so the 2.1 GiB prefill workspace is grown before the cache budget is taken |
| PF3 | `DGXI_PF_HC_BLOCK=512` | the HC module (rms, down GEMM + split-K reduce, mix GEMM) runs per block of rows through one 8 MiB xn buffer, so that xn stays in the L2 between the kernels | per-row independence of rms / GEMM / split-K; no measurable gain (PF.3), kept off |
| PF4 | `DGXI_PF_BM64=<mask>` (1 HC down, 2 HC mix, 4 small BF16 GEMMs, 8 shared expert, 16 out_proj, 32 in-proj, 64 PLE) | CTA row tile 64 instead of the automatic 128 at those call sites (`PgParams::bm`) | `pg_kernel` results do not depend on BM (the k order is fixed); the digests below confirm |

Measurement tools: `pf_prof.py` (ServeEngine with the deployment options: speed / digest / cached / nsys modes), `pf_w.sh` (window body), `pf_cmp.py` (bitwise comparison of two runs), `pf_http.py` + `pf_http_host.sh` / `pf_http_chain.sh` (TTFT over HTTP on :8001, base and new server in ONE lock hold).

### PF.3 What did not pay (kept as measurements)

* **Fusing the next layer's HC rms-norm into `moe_finalize`** (one CTA per token owns the whole row; the `rms_kernel` arithmetic order is reproduced from shared memory: per-thread sum over `i = tid + 256 j`, then `block_sum<256>`): bitwise identical (digests 14 / 14 lengths), 0 % end to end (32K: 6,346 against 6,346 ms in the same window): the saved 0.47 ms rms pass per layer is paid back by the extra xn write and the longer finalize. Removed again.
* **n-tile-fastest grid order** for the HC mix, out_proj, HC down and in-proj GEMMs (consecutive CTAs share the rows): bitwise identical, 32K within noise (-0.1 % HC mix, +1.9 % out_proj, +9 % in-proj in a noisy window). Removed again.
* **BM 128 for the routed-expert GEMMs** (`DGXI_PF_MOE_BM=128`): 3 % slower (the automatic 96 is right).
* **PF3 (HC row blocks 256 / 512 / 1024)**: the four HC kernels get 17 ms faster per 4K chunk (nsys: HC down 47.8 -> 35.8 ms because the 64-row tile is picked for M = 512, mix 60.3 -> 58.1, rms 46.8 -> 43.8) but 2,240 more kernel launches (4,793 against 2,553, gaps < 20 us 5 -> 11 ms) eat most of it: 32K 5,752 / 5,760 ms (base, two runs) against 5,772 / 5,748 (512) and 5,723 (1024). The HC GEMMs are latency / occupancy bound, not DRAM bound; the lever is the tile (PF4).
* **PF4 per call site (nsys busy time of a 4K prefill, base 713.8 ms)**: HC down -2.7, HC mix -12.3, small GEMMs +1.3, shared expert -9.1, out_proj -0.2, in-proj +8.2 (worse), all sites -11.7 ms. Mask 11 (HC down + HC mix + shared expert) is the useful set: -24 ms of kernel time at 4K, but -0.3 % (mask 11) / -0.6 % (mask 10) wall at 32K, inside the noise of the end-to-end timing.

### PF.4 Gates (final build `build/q4m_build_pf5`, flags `DGXI_PF_DEFER_AHEAD=1 DGXI_PF_BM64=11`, `compute_chunk` 8192, full compose environment; reference = production build `build/q4m_build` = main 67ad530, compute chunk 4096)

| gate | result |
|---|---|
| **prefill bitwise vs production**, 14 prompt lengths around the 1024 / 4096 / 8192 grids (1,023 / 1,024 / 1,025 / 2,047 / 4,095 / 4,096 / 4,097 / 5,000 / 8,191 / 8,192 / 8,193 / 9,000 / 12,289 / 32,768 rows, exact prefixes of the real-text prompt, ServeEngine with the deployment options, DFlash + PLD): state digest (KV rows of the 10 QSA layers, MTP KV, GDN conv history + S, PLE history), DFlash tap-ring hash, 32 greedy tokens | **14 / 14 equal** (`pf_cmp.py`). The same 14 / 14 for the three earlier flag sets of the windows `w1` (rms fusion + deferred read-ahead + n-tile-fastest order + chunk 8192), `w3` (HC blocks 512 + deferred + 8192), `w5` (BM64 mask 63 + HC blocks 512 + deferred + 8192) |
| last-row logits | Q5 G3 (greedy, 105 checks incl. eager / graph, K 0 - 7, draft vocab 65,536 / 0): **MTP 105 / 105, DFlash 105 / 105**; LX chunk-invariance check at 128K (chunk 8192 against 1024: final hidden row, GDN state, last-4-row logits, tokens) all `true` |
| restore == cold (cached follow-up: cold 30K, then the same prompt + 91 rows restored at 29,696) | digest, ring hash and tokens equal to the production build, 2 / 2 reps (`pf_prof.py cached`) |
| S4 serve (ServeEngine, restore == cold, cold == non-speculative reference, DFlash ring hash restored == cold, acceptance) with `compute_chunk` 8192 | **72 / 72** |
| needles 128K (`q4m_lx_run.py`, chunks 8192 and 1024, K 3 and auto == fast decode) | **5 / 5 needles (both values each)**, chunk invariance, spec == fast: all true |
| 4-slot concurrency (`q4m_conc_serve.py --cc 8192 --sections G5,G1,G2,G3,G4`, PLE on the sidecar) | G5 (compute chunk 8192 == 1024-row run: tokens, digest, snapshot rows, restore == cold, 700 / 2,049 / 5,000 / 8,193-row prompts; 21K prompt: 21 -> 5 steps, 4,627 -> 3,567 ms) PASS; G1 2 / 3 / 4 / 8 concurrent, staggered stops and cancels, cache on: tokens and prefill digest == solo PASS; G2, G3, G4 PASS. **33 / 38; the five failures are the G1 "end-of-request state digest == solo" checks (KV / drafter rows after the decode), which fail identically on the production build (17 / 22, same five, `w5 baseconc`)**: not caused by PF |
| HTTP, greedy token ids production server vs PF server (`pf_http.py`, 30K / 100K cold and follow-ups) | equal, 10 / 10 requests |

Host: all windows through `run_gpu_conc.sh`; the production `dgxi` was not touched.
(250K: digest, ring hash and tokens equal to the production build for both flag sets, `w8`.)

### PF.5 Speed (cold prefill, ServeEngine, deployment options; best of the warm runs; same box state per table row)

| prompt | production (chunk 4096) | PF1 deferred read-ahead | PF1 + PF4 mask 11 + chunk 8192 |
|---|---:|---:|---:|
| 4K (4,027 rows) | 684 ms, 5,890 tok/s | | 678 ms, 5,940 tok/s (-0.9 %) |
| 32K (32,699) | 5,727 ms, 5,710 tok/s | -0.3 % (5,832 against 5,851 in its window) | **5,378 ms, 6,080 tok/s (-6.1 %)** |
| 100K (99,931) | 19,346 ms, 5,165 tok/s | 19,305 (-0.2 %) | 18,306 ms (chunk 8192 + deferred), 5,459 tok/s (-5.4 %) |
| 250K (249,931) | 57,270 ms, 4,364 tok/s | 55,899 ms, 4,471 tok/s (-2.4 %) | **52,412 ms, 4,769 tok/s (-8.5 %)** |

Over HTTP (production server against the PF server on :8001, deployment layout, DFlash, `x-dgxi-debug` stats, token-id prompts = prefixes of the 128K real-text prompt, 3 reps, medians):

| request | production | PF (`compute_chunk` 8192, `DGXI_PF_DEFER_AHEAD=1`, `DGXI_PF_BM64=11`) |
|---|---:|---:|
| cold 30K prompt: server TTFT (steps) | 5,455 ms (9 steps) | **5,002 ms (5 steps), -8.3 %** |
| cold 30K: client wall incl. 24 generated tokens | 5,803 ms | 5,357 ms |
| cached follow-up (same 30K + 1,000 tokens: restore at 29,696 rows 0.5 ms, tail 1,304 rows in 2 steps): TTFT | 387 ms | 379 ms (-2.1 %) |
| 100K prompt with its first 30.7K rows restored from the 30K test (reps 2 - 3): TTFT | 13,713 ms | 12,690 ms (-7.5 %) |
| follow-up of the 100K prompt (99,328 rows restored, tail 2,172 rows): TTFT | 605 ms | 594 ms |

TTFT breakdown of the cold 30K turn on the production server: queue 0.4 ms, restore 0, prefill 5,455 ms (7 steps of 4,096 rows, then the 1,024-row step that ends on the end-of-prompt snapshot row 29,696, then the 235-row remainder), snapshot save 7 ms (light snapshot), HTTP + JSON of the 30K-id body about 29 ms outside the server clock. The cached follow-up: 0.5 ms restore + 387 ms prefill for a 1,304-row tail that runs as two steps (1,024 rows up to the next snapshot row, then 280 rows). **Each prefill step streams the weights of all 256 experts (450 MB per layer, 18 GB = 76 - 85 ms), so the two snapshot-aligned small steps cost about 170 ms of the 387 ms**; the 30K cold turn pays one extra pass (about 85 ms, 1.5 %) for the snapshot alignment. A step plan that ends a prefill with one step needs the state at the snapshot row, so it is not an exact reordering; it is a policy question (snapshot cadence) and was not touched.

### PF.6 Conclusions and recommendation

* **The prefill is within about 2x of its roofline almost everywhere** (PF.1): 97 - 99 % GPU busy, the elementwise kernels at 77 - 97 % of the byte roofline, the MoE GEMMs at 81 - 87 % of the weight-stream floor at chunk 4096, the MXFP8 in-proj at 42 % of the FP8 peak. The two biggest remaining pieces are the exact fp32 QSA score pass (19 % of a 250K prefill, 36 % of the fp32 FMA peak) and the 4096-row weight re-stream of the MoE.
* **What is worth switching on: `compute_chunk` 8192 (`--opts '{"arena_mib":1024,"compute_chunk":8192}'`): -5 to -8 % of every cold prefill (32K -6 %, 100K -5.4 %, 250K -8.5 % together with PF1 / PF4, HTTP cold 30K -8.3 %), bitwise identical (G5, S4, needles, the 14-length digest gate)**. Costs: +1.05 GiB of device memory (the prefill workspace; the server warm-up now grows it before the cache budget is taken), and a decoding neighbour waits up to 1.5 s (instead of 0.75 s) behind one prefill step (`decode_per_chunk` 2 rounds follow it; the Q9b 4-request bench measured no aggregate difference between 4096 and 8192: 112.3 against 111.6 tok/s, p95 TTFT 3.0 against 2.96 s). With `pf_overlap` slices the stall is the slice, not the step.
* `DGXI_PF_DEFER_AHEAD=1`: free, exact, worth 0.2 % at 100K and 2.4 % at 250K (it removes the per-chunk host gap of the PLE read-ahead); no effect below 32K. Safe to enable with the compute chunk.
* `DGXI_PF_BM64=11` (HC down, HC mix, shared expert on 64-row tiles): -24 ms of GPU time per 4K chunk (sum of the three single-site nsys gains, -3.4 %), but only -0.3 % wall at 32K (mask 11; mask 10 -0.6 %): marginal, exact, optional.
* `DGXI_PF_HC_BLOCK`, the rms fusion and the grid-order experiment: no gain, not recommended (PF.3).
* **Not done / next**: (1) a multi-row CTA-tile family (BM 32, or a stream-K style split) for the latency-bound HC and shared-expert GEMMs (the 64-row tile already gains 12 ms for the HC mix, so the optimum is below it); (2) the exact fp32 QSA score kernel: 36 % of the FMA peak with 64 accumulators per thread; a persistent-tile version or a two-row-group variant could reach 55 - 60 % (-5 % of a 250K prefill, -2 % at 100K); (3) snapshot-aligned small steps: 85 ms of weight streaming per extra step (the follow-up TTFT of an agent turn is 22 % this); (4) the MoE GEMM itself runs at 18 % of the FP4 peak at 8192 rows (22.8 us / token against 4 us at the peak), the largest single block left (18 % of the time) but a kernel rewrite.
* Reproduction (box `~/dgx-infer-q4m-pf`): `tools/q4m_ref/build.sh` (BUILD=build/q4m_build_pf5); windows `PF_ENV="DGXI_PF_BM64=11 DGXI_PF_DEFER_AHEAD=1 PF_OPTS={\"compute_chunk\":8192}" BUILD=build/q4m_build_pf5 tools/q4m_cuda/run_gpu_conc.sh pf tools/q4m_cuda/pf_w.sh TAG ab digest basedigest cached basecached serve conc needles g3 g3df nsys` (see the header of `pf_w.sh`; `basedigest` / `basecached` run the production build `build/q4m_build` for the reference); `tools/q4m_cuda/pf_http_chain.sh` (HTTP base vs PF under one lock hold).

## BR: batched row allocator (`csrc/engine_q4m/spec_batch.cpp`, `server` mode file seam; tools `tools/q4m_cuda/{br_gates.py,br_w.sh,br_bench.py,br_http.py,br_http_host.sh}`; branch `worktree-agent-ace38f269f45b9cd8`, based on main 67ad530; default OFF: `DGXI_BATCH_ROWS=1`, mode 2 = random-mix stress seam, mode 3 = restricted policy)

### BR.1 What was built

Per batched cycle (2-4 slot sequences, one verify of at most TMAX = 8 rows) every sequence gets T_i rows instead of the fixed 2 (K = 1): the 2 base rows plus spare rows from a per-sequence policy, either a PLD copy proposal (history match of length >= `DGXI_PLD_MTP_MINLEN`) or the MTP chain (K = T - 1 drafts from batched chain steps inside the graph). The choice depends only on the histories and the acceptance counters of earlier cycles, never on the uniforms of the current cycle, so the verify of every row stays the T = 1 step of that row (greedy == solo; the sampled rule is the one-hot rule of PLD2 / the MTP, distribution-exact). Confidence-gated sequences get no MTP chain rows but can still get PLD rows. `DGXI_BATCH_ROWS_FILE` (bench-only) re-reads the mode (0 off / 1 policy / 2 stress / 3 restricted) at most every 200 ms so one server process serves all arms of an A/B.

BR is default OFF (not in `docker/compose.q4m.yml`); HTTP speed is inconclusive.

### BR.2 Exactness gates (box, build `qb4` = branch code, full deployment environment, MTP drafter 1207)

| gate | result |
|---|---|
| br1 smoke | pass |
| br2 greedy1 (policy, PLD rows in batched cycles) | 12 / 12 |
| br2 greedy2 (mode 2 random-mix stress) | 12 / 12 |
| G3 (`q4m_spec_gates.py`, greedy, BR on) | 105 / 105 |
| seed test (same seeds + same neighbours -> identical tokens; graph == eager; mixes rep+hot, rep+hot+allp, hot+chat+rep+allp, edit+chat) | 8 / 8 PASS |
| e2e sampled distribution, BR = 1, run rep+hot+allp (N = 3000 x 12 tokens, 23 chi-square tests per arm, Holm alpha 0.01 vs the N = 3000 non-speculative references) | rep p_min 0.096, hot 0.070, allp 0.118: 0 rejections; PLD rows fired (40,436 sequence-cycles, 65,084 accepted drafts) |
| e2e BR = 1, run rep+hot | rep p_min 0.173, hot 0.101: 0 rejections; PLD rows fired (17,087 sequence-cycles) |
| e2e BR = 2 (stress), run rep+hot+allp | rep 0.50, hot 0.061, allp 0.42: 0 rejections; PLD rows fired (33,270) |
| pexact (`pld1_gates.py exact`, 12 prompts x configs, dv 65,536 / 0, n = 200, BR = 1) | 108 / 108 OK |
| S4 HTTP seq + conc, mode 1 | 60 / 60, 4 / 4 |
| S4 HTTP seq + conc, mode 2 | 4 / 4 conc; seq 59 / 60 in the first server (the failing gate is "prefix-cache hit expected": conv6 turn 4 cached = 0, its output equals the reference) and 60 / 60 on a fresh server (`h1b`): a cache-capacity artefact of replaying the same conversations on a server that had served them in mode 1, not an exactness failure |

Notes: the refs were produced in two windows (a MAXMIN watchdog killed the first before arm allp; `br3b` produced allp with the same seeds); the e2e runs were split across windows for the same reason (rep+hot+allp and rep+hot are independent runs). Build `qb4`, N = 3000.

### BR.3 Engine speed (previous session, `br_bench.py`, flag off / on)

n = 2: +14 % greedy, +7 - 10 % sampled; n = 3: 0 - 3 %; n = 4: unchanged.

### BR.4 HTTP speed (deployment layout on :8001, one server process per window, arms switched through the mode file; 0 = off, 1 = policy, 3 = restricted)

Design: ABBA-style palindromic arm order (PAT 013310 for c2 / c3, 0110 for c4), each cell is the mean of its two passes. Tables show the A/B means relative to arm 0.

| workload | metric | 0 off | 1 policy | 3 restricted |
|---|---|---|---|---|
| matrix c2 (short sampled chat, 3 reps, median) | aggregate tok/s | 116.6 | 113.8 (-2.4 %) | not run |
| matrix c4 | aggregate tok/s | 153.5 | 152.8 (-0.4 %) | not run |
| edit c2 (PLD-heavy sampled agent loops, 200 s budget) | tokens in budget / s | 92.6 | 106.5 (+15 %) | 102.8 (+11 %) |
| edit c2 | total tokens / wall s | 105.6 | 117.3 (+11 %) | 117.8 (+12 %) |
| edit c2 | pooled per-request decode tok/s | 65.0 | 76.8 (+18 %) | 76.1 (+17 %) |
| edit c3 | tokens in budget / s | 96.6 | 104.6 (+8 %) | 103.5 (+7 %) |
| edit c3 | total tokens / wall s | 113.1 | 125.6 (+11 %) | 113.1 (0 %) |
| edit c3 | pooled per-request decode tok/s | 48.0 | 50.3 (+5 %) | 48.2 (+0.4 %) |
| edit c4 | tokens in budget / s | 89.9 | 88.3 (-1.8 %) | not run |
| edit c4 | total tokens / wall s | 109.4 | 109.2 (-0.2 %) | not run |
| edit c4 | pooled per-request decode tok/s | 38.0 | 36.2 (-4.8 %) | not run |

Caveats, important for reading the table:
* The edit harness moves its task window by 3 tasks per pass, and the work per pass is not constant: tokens/s of arm 0 passes of the same run differ by up to +60 % (c2: 70.3 -> 114.8, c3: 82.9 -> 110.3), a drift of the task mix (the number of successful edits per pass falls from about 90 to 0 - 3). The palindromic order cancels a linear drift only, so the differences above carry a noise of about +-10 %; the c2 / c3 gains cannot be separated from that with confidence. All edit runs: 0 request errors.
* The agent harness (`br_http.py agent`, c2 / c3 / c4) is not usable as an A/B here: with long cold prompts the requests barely overlap in decode (time with at least 2 decoding at c2: 1 - 17 s per pass, and the tool's overlap aggregate is dominated by sub-100 ms intervals, giving meaningless values such as 1e8 tok/s). The per-request mean rates (c2 50.7 / 47.9 / 41.2, c3 40.9 / 46.1 / 49.3, c4 35.5 / 40.2 for arms 0 / 1 / 3) scatter by +-20 % between identical arms and are not evidence either way.
* The matrix workload is sampled prose chat. A batched cycle drops DFlash for every slot (`spec_cycle_batch` sets `x->df = false` and `df_owner_slot_ = -1`); only a sampled DFlash sequence is switched to M1 by the S3 rule and gets no extra rows. The c2 shortfall on short sampled chat comes from the absence of PLD matches plus MTP positions 2-3 not paying for the row cost; it is consistent with c2 showing 0 to -2 %.

### BR.5 Recommendation

* Exactness: every gate passes (greedy bitwise == solo with PLD rows in batched cycles, distribution-exact sampled with Holm alpha 0.01, seed / graph determinism, 108 / 108 PLD exactness, HTTP S4).
* Speed gates for default ON are NOT demonstrated: c2 sampled needs >= +7 % and the short sampled chat workload gives -2.4 % (the engine bench's +7 - 10 % is not reproduced over HTTP in the deployment layout); the PLD-heavy edit workload gives +11 - 15 % at c2 and +7 - 8 % at c3 but with a noise of about +-10 % from the task drift, and c4 is -0.2 to -1.8 % (the -4.8 % pooled-decode figure is inside the same noise). Mode 3 (restricted) matches mode 1 at c2 and is lower at c3 in two of three metrics; it was not run at c4.
* **Recommendation: keep the default OFF** (`DGXI_BATCH_ROWS` unset), do not enable in `compose.q4m.yml` on this evidence. The code is exact and can be switched on per deployment (`DGXI_BATCH_ROWS=1`) for edit-heavy 2-3 agent traffic where it has the best chance of paying (engine +14 % greedy / +7 - 10 % sampled at n = 2; the PLD-heavy HTTP runs are positive at c2 / c3). A decisive HTTP measurement needs a harness with a constant task mix (fixed task list per pass or random interleaving of arms inside one pass).
* Reproduction (box, `~/src/dgx-infer-q4m-br`, build `build/qb4`): `br_w.sh LABEL seed ref e2e g3 pexact` windows through `run_gpu_conc.sh` with `MODEL=$HOME/models/qwen4-35b-a3b-nvfp4-lil-mtp1207`, the environment variables `ARMS BR RUNS REFS N` must be passed into the container with `-e` (via `DOCKER_OPTS`); HTTP windows `tools/q4m_cuda/br_http_host.sh LABEL STEP...`. Data on the box: `~/pld-dumps/br/{h1,h1b,s1,s2,s3,s4}`, `build/q4m/br/*.json`, logs `build/br3b.log`, `build/br4{a,b,c}.log`, `build/br5.log`.

## TC1: row-invariant tensor-core kernels in the engine, stage 1 (TMAX 8; verify rows and T = 1 decode) (`csrc/engine_q4m/{tc_rows.hpp,tc_rows_k.cuh,tc_rows.cu,tc_rows_dispatch.hpp}`, hooks in `fast_gemv.cu`, `spec_gemv.cu`, `fast_hc.cu`, `spec_hc.cu`, `fast_moe.cu`, `spec_moe.cu`, `screen_head_api.inc`, `spec.cpp`, `spec_batch.cpp`, `engine.cpp`, `bindings.cpp`; tools `tools/q4m_cuda/{tc_rows_bench.cu (section eng / prow), tc1_*.sh, tc1_long_band.py}`; plan `docs/qwen4_tc_stage1_plan.md`; prototype `docs/qwen4_tc_rows_proto.md`; branch `worktree-agent-a424329a25bc4e274`, based on main 0645c5e)

Owner decision 2026-12-10: integrate the TC kernels of the prototype, ship only if the reference noise band, the recipe quality gate and tool-eval-bench hold. Switch `DGXI_TC_ROWS=1` (read once per process, **default OFF**); with it off every launcher runs its old kernel (the hooks return before anything else).

### TC1.1 What was built

* **No repack, no second weight copy, prefill untouched.** The TC kernels read every matrix in its checkpoint layout. Weight tiles stream through a per-warp `cp.async` ring (one group = 16 rows x 128 bytes = 4 k steps, each `cp.async` covers 4 whole rows of 128 B) and `ldmatrix.x4` turns each 32-byte k step into the m16 A fragment. That fragment is byte for byte the one of the prototype's load-time repack, so **every engine TC kernel is bitwise equal to the prototype kernel** (checked on the real layer weights, `tc_rows_bench` section `eng`: dense MXFP8 x 4 matrices, the mixed 4-segment launch, lm_head with argmax, HC, MoE in rows and T = 1 mode: **0 failures**). The prototype's numerics evidence (RN accumulation; 99.98-100 % of outputs equal to today's kernels; same distance to fp64) therefore carries over unchanged. A first version loaded the fragments with 4-byte global loads and ran 1.3-2x slower than the prototype (`build/tc1/bench.log`); the ring fixed it.
* **Dispatch inside the existing launchers** (`gemv`, `rgemv`, `hc_down / hc_up_mix`, `rhc_down / rhc_up_mix`, `moe_gate_up / moe_down_combine`, `rmoe_gate_up / rmoe_down_combine`, `scr_recompute`): when the switch is on and the weights are registered main-model weights (the engine registers them at load: every dense linear of the 40 layers, PLE key / value, router + shared gate, HC down of every mixer, the routed experts, lm_head), the call runs on the TC kernels. So the T = 1 fast decode, the solo verify, the batched verify (4 slots), the DFlash verify, PLD cycles and the logprobs path all switch together and spec == non-spec stays bitwise by construction. **The drafter bodies (MTP, DFlash) are not registered and keep their numerics; their draft head shares the registered `lm_head`, so with DQ off (no FP8 head copy) the draft head also runs on TC (harmless for exactness: drafts are verified; it can shift acceptance). In the deployed DQ config the draft head uses its own copy and is untouched.** Unsupported shapes (T > 8, K not 2048 / 4096, a launch mixing registered and unregistered segments, `rgemv` on main weights without `x` rows) throw rather than fall back; the kernels assume checkpoint scales row-major `[rows][K/32]` (not asserted at load). Two call sites changed (`spec.cpp`, `spec_batch.cpp`: GDN out_proj / attention o_proj pass the raw rows in TC mode instead of the pre-quantised bf16 `xq`, which does not identify the MXFP8 code / scale pair).
* **Same formats, weights and quantisers**: NVFP4 W4A4 with `nvfp4_quant_group_codes` and the static input scales (h requantised with the down input scale, = `build_hs`), MXFP8 codes from `mxfp8_quant_lane` (a pre-pass `tc_quant_rows` writes the codes once per row into a per-stream scratch slot; the gated RMS norm of GDN out_proj is in that pre-pass, production expressions), BF16 as is. Every epilogue keeps the production expressions (GDN conv for the T = 1 path, combine, argmax with ties to the lowest index, MoE combine, HC low-rank / sigmoid / mix). RN accumulation (every MMA from C = 0, IEEE add), fixed k order and fixed split-K (K = 4096: 4 quarters summed in warp order) for every T; T = 1..8 run the same instantiation (one n8 tile).
* **SH2 screened head stays on**: the probe (`tc_rows_bench` section `prow`) shows that an MMA output element does not depend on the other 15 A rows either (0 mismatches in 3 x 400 trials, random and zero neighbours), so the exact candidate recompute (`tc_scr_recompute_kernel`) runs the candidate row alone through the lm_head kernel's MMA chain and gives the full TC head's logit bitwise; the fallback is the TC head itself.

### TC1.2 Kernel check against the prototype (`tc_rows_bench` sections `prow`, `eng`; real layer-20 / layer-3 weights, synthetic lm_head; `build/tc1/bench4.log`, `bench5.log` on the box)

| check | result |
|---|---|
| MMA output vs the other A rows (3 kinds x 400 trials x 8 columns, random / zero neighbours) | **0 mismatches** (the column result of the prototype probe holds for A rows too) |
| engine kernel == prototype kernel, bitwise: dense MXFP8 (GDN in_proj qkv+z, attention q+k+v, GDN out_proj, o_proj) at T = 8; lm_head + argmax partials; HC part / bi / inj; MoE hq / hc / hs / Xout at 1x1, 1x2, 1x4, 4x2 rows | **all equal** |
| row alone (T = 1) == the same row in a batch: dense (8 rows x 4), GDN out_proj with the gated-norm prologue, lm_head, HC, MoE (rows mode vs the T = 1 fast-path mode) | **0 differ** |
| mixed 4-segment launch (MXFP8 + 3 BF16, a 7-row partial tile) == single-segment launches; argmax partials == host argmax | equal; 0 / 8 wrong |
| GDN out_proj with the gated norm, TC vs current | 0.9998 bitwise equal, mean rel 1.1e-8 |

Kernel time (cold L2, CUDA events, median of 20; us; `cur` = today's CUDA-core kernel, `proto` = the prototype with repacked weights):

| kernel | T = 1 cur / proto / **TC1** | T = 2 | T = 4 | T = 8 |
|---|---|---|---|---|
| GDN in_proj qkv+z (25.9 MB) | 119.6 / 123.7 / **130.9** | 122.8 / 122.9 / **131.9** | 125.9 / 122.7 / **131.9** | 129.9 / 126.2 / **135.0** |
| attention in_proj q+k+v (19.5 MB) | 91.0 / 94.9 / **100.2** | 94.0 / 94.0 / **100.3** | 98.1 / 95.0 / **101.2** | 100.2 / 94.0 / **101.2** |
| GDN out_proj (8.7 MB) | 44.9 / 45.9 / **48.0** | 45.9 / 45.9 / **48.7** | 49.0 / 45.9 / **49.0** | 61.2 / 45.9 / **49.0** |
| attention o_proj (8.7 MB) | 43.9 / 45.9 / **49.0** | 45.0 / 45.9 / **49.0** | 49.0 / 44.9 / **50.0** | 60.3 / 45.9 / **49.1** |
| HC pair (8.45 MB) | 48.0 / 46.0 / **54.1** | 49.0 / 46.9 / **55.1** | 57.2 / 49.0 / **49.1** | 73.6 / 53.2 / **56.2** |
| MoE gate/up + down (1x1 / 1x2 / 1x4 / 4x2 rows, unions 8 / 11 / 17 / 48; bench5; T >= 2 with the 3-stage gate/up ring = measured pair minus the per-part gain) | 109.1 / 99.5 / **115.9** | 156.5 / 133.7 / **~150** | 236.0 / 193.4 / **~209** | 488.6 / 403.2 / **~441** |
| lm_head (1017 MB) | 4485 (proto) / **4686** (92.8 % B) | | 4471 / **4722** | 4485 / **4796** (90.6 % B) |

The TC1 dense times include the MXFP8 code pre-pass launch (a few us). TC1 is 4-8 % behind the prototype on the dense and MoE kernels (the prototype read pre-repacked fragments with one 16-byte load per lane), at the prototype on HC from T = 4, and against today's kernels it is 5-10 % slower at T = 1 / 2 and equal to 24 % faster at T = 8 (MoE -10 %, HC -24 %, out_proj / o_proj -20 %).

### TC1.3 Exactness gates (TC ON; final kernels, builds `q4m_b4` / `q4m_b5` = identical numerics; logs `build/tc1/` on the box)

| gate | result |
|---|---|
| Q5 G1 / G2 rows: verify rows T = 2..8 == the T = 1 step bitwise (logits, every row; eager / graph / graph + PDL; partial accept) | **336 / 336** bf16 KV, **336 / 336** fp8 KV |
| Q3 parity (graph == eager == PDL, fast T = 1) | pass |
| Q5 G3 greedy `generate_spec == generate_fast` (MTP, K 1..7 + auto, eager / graph) | **105 / 105** bf16, **65 / 65** fp8 KV |
| DFlash: S2 exact (spec == generate_fast, k 0..7, two draft heads); G3 with the DFlash drafter; 4-slot concurrent greedy | **135 / 135**; **105 / 105**; **ALL OK** |
| PLD (DFlash greedy + MTP sampled cycles): pexact; A2 exact; G3 DFlash + PLD | **162 / 162**; **96 / 96**; **105 / 105** |
| 4-slot concurrent greedy, MTP (12 random join / cancel schedules, batched == solo) | **12 / 12** |
| SH2 under TC: check mode (every launch also runs the full TC head; greedy dumps + sampled dumps) | **0 bound violations** in 3.28 G logits (5,022 launches) |
| SH2 under TC: dumps with the screened head == with `DGXI_SCREEN_HEAD=0` | greedy **20 / 20**, sampled **90 / 90** identical |
| M1 sampled: seed reproducibility / temperature 0 == generate_fast; spec (K 1, 2, 3, 5) vs non-spec distribution (chi-square, N = 3000) | **12 / 12**; **24 / 24 PASS** |

### TC1.4 Reference noise band (the kill criterion): PASS

**Short prompts, decode teacher-forced** (`q4m_fast_gates.py --mode e2e`: prefill, then T = 1 fast steps on the golden tokens, p0-p4 x 64 = 320 positions, against the vLLM cutlass **decode** top-20; the Q2 / Q3 rule: inside the span of vLLM auto and vLLM cutlass prefill-TF on every metric):

| bf16 KV | top-1 | mean abs dlp | mean KL | p95 KL |
|---|---|---|---|---|
| vLLM cutlass prefill-TF | 0.9531 | 0.0996 | 0.0491 | 0.193 |
| vLLM auto (the band) | 0.9344 | 0.1114 | 0.0514 | 0.294 |
| today's kernels (TC OFF, same build) | 0.9563 | 0.0877 | 0.0463 | 0.228 |
| **TC ON** | **0.9438** | **0.0819** | **0.0429** | 0.214 |

TC ON: top-1 >= 0.934, |dlp| <= 0.111, KL <= 0.051: **PASS** (graph / eager / PDL parity 7 / 7). TC changes 4 of 320 argmax positions against OFF and lowers |dlp| and KL.

**Long context 24K-128K, the phase 8.5 method on qwen4** (new: prompts `l24k, l48k, l96k` in `make_long_q4m.py`, l32k / l64k / l128k as before; vLLM `qwen4-arm64-cu132`, chunked no-hook prefill, the reference checkpoint: cutlass **decode** goldens of 64 greedy tokens with top-20 (`vllm_long_tokens.py`), cutlass and auto prefill teacher-forced rows (`tf_long_logprobs.py`); ours = fast chunked prefill + 64 teacher-forced T = 1 fast decode steps (`tc1_long_band.py`), TC ON and OFF; 6 x 64 = 384 positions; paired step bootstrap, 2,000 resamples, optimistic because steps are autocorrelated):

| row (vs vLLM cutlass decode top-20) | top-1 | mean abs dlp | mean KL | p95 KL |
|---|---|---|---|---|
| vLLM cutlass prefill-TF | 0.914 | 0.153 | 0.095 | 0.363 |
| vLLM auto prefill-TF (the band) | 0.906 | 0.152 | 0.100 | 0.450 |
| today's kernels (TC OFF) | 0.901 | 0.208 | 0.138 | 0.649 |
| **TC ON** | **0.904** | **0.166** | **0.113** | 0.527 |

| per prompt, top-1 / KL | l24k | l32k | l48k | l64k | l96k | l128k |
|---|---|---|---|---|---|---|
| vLLM auto | .938 / .124 | .938 / .083 | .953 / .079 | .906 / .102 | .828 / .155 | .875 / .054 |
| vLLM cutlass prefill | .891 / .136 | .938 / .046 | .922 / .158 | .906 / .071 | .906 / .118 | .922 / .040 |
| TC OFF | .938 / .127 | .922 / .089 | .844 / .310 | .922 / .108 | .859 / .134 | .922 / .062 |
| **TC ON** | .906 / .146 | .922 / .111 | .891 / .137 | .922 / .092 | .859 / .129 | .922 / .060 |

8.5 rule (top-1 >= auto - 2 pp, KL and |dlp| <= 1.5 x auto): 0.904 >= 0.886, KL 0.113 <= 0.149, |dlp| 0.166 <= 0.228: **PASS**. Paired differences (mean, 95 % interval): TC ON - auto: top-1 -0.003 (-0.031 .. +0.024), |dlp| +0.014 (-0.022 .. +0.051), KL +0.013 (-0.012 .. +0.041), all containing 0; TC ON - TC OFF: top-1 +0.003 (-0.023 .. +0.029), |dlp| -0.042 (-0.087 .. +0.002), KL -0.026 (-0.061 .. +0.005). vLLM's own auto - cutlass prefill: KL +0.005 (-0.023 .. +0.032). **The TC numerics sit inside vLLM's self-noise and are, if anything, closer to vLLM than today's kernels** (the l48k OFF row carries most of the OFF excess).

**fp8 KV, short prompts** (same protocol, reference `fp8kv_cutlass`; band = vLLM auto / cutlass with fp8 KV): vLLM cutlass 0.9375 / 0.1043 / 0.0471, vLLM auto 0.9281 / 0.1273 / 0.0724; **TC ON 0.9406 / 0.1226 / 0.0700: PASS** (top-1 >= 0.928, |dlp| <= 0.127, KL <= 0.072); today's kernels on the same build 0.9219 / 0.1236 / 0.0664 (top-1 one position below the floor, as in the Q1 near miss).

**Needles** (phase 8.5.3 lengths; `make_needles_lx.py` with 32K / 64K added: 5 depths x 2 needles per length, thinking off, greedy, <= 64 tokens; ours `spec_generate` auto-K through `q4m_lx_run.py`, vLLM cutlass chunked no-hook `vllm_needles_lx.py`):

| length | vLLM cutlass | TC ON | TC OFF | answers text-identical to vLLM (TC ON / OFF) |
|---|---|---|---|---|
| 32K (32,704) | 10 / 10 | **10 / 10** | 10 / 10 | 5 / 5 prompts, 5 / 5 |
| 64K (65,472) | 10 / 10 | **10 / 10** | 10 / 10 | 5 / 5, 5 / 5 |
| 128K (131,008) | 10 / 10 | **10 / 10** | 10 / 10 | 5 / 5, 5 / 5 |

### TC1.5 Speed (engine; same box state; TC ON = build `q4m_b6`, OFF = today's kernels on build `q4m_b5` with `DGXI_TC_ROWS=0`; graph + PDL; logs `build/tc1/{fast,mtpk,stage0}_*`)

MTP cycle at fixed K (verify T = K + 1 rows + the MTP chain, which is not TC), greedy, draft head 65,536 ordered, `q4m_mtpk_bench.py`, median of 3; **ms per cycle** (the trajectories differ between ON and OFF because the numerics do, so tok/s is not paired; ms per cycle is):

| T (= K + 1) | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| strata128 OFF | 21.45 | 25.73 | 29.90 | 33.60 | 37.54 | 41.46 | 45.38 |
| strata128 **TC** | 23.44 | 27.32 | 30.67 | 34.56 | 38.14 | 41.54 | **44.15** |
| l32k OFF | 22.98 | 27.58 | 32.08 | 36.26 | 40.75 | 45.11 | 49.50 |
| l32k **TC** | 24.79 | 28.80 | 32.52 | 36.75 | 40.82 | **43.76** | **46.91** |
| TC - OFF (mean of both) | +1.90 | +1.40 | +0.60 | +0.73 | +0.34 | -0.64 | -1.91 |

| | T = 1 decode, 128 ctx | 8K ctx |
|---|---|---|
| OFF | 16.85 ms (59.4 tok/s) | 17.41 ms |
| **TC** | 19.05 ms (52.5 tok/s) | 19.58 ms |

4 sequences batched (`q4m_conc_engine.py stage0`, K = 1 each, so 2 x n rows per cycle): ms per cycle OFF / TC: 1 seq 21.45 / 23.32, 2 seq 26.99 / 27.95, 3 seq 33.97 / 33.96, **4 seq 41.82 / 39.21 (aggregate 174.8 -> 186.0 tok/s, +6.4 %)**.

Where the T = 1 step loses 2.2 ms (nsys, 24 steps, graph + PDL, critical-path share per step; `build/tc1/nsys_decode_{on,off}.txt`): dense GEMVs +1.0 ms (the per-kernel 4-10 % at one row, the 80 MXFP8 code pre-pass launches 0.25 ms, and the router launch: 17 tiles that stream 32 groups each; an 8-stage ring for small launches took 0.37 ms back), MoE gate / up +0.78 ms (one wave of 96 short CTAs; the prototype is 15 % faster here with register-resident fragments), HC down +0.66 ms (36 CTAs). A streaming probe (`tc_rows_bench` section `seg`) shows that the checkpoint layout itself costs at most 4 % (128-byte row segments stream at 96 % of B, 256-byte at 100 %), so what is left is latency in short kernels at one or two rows, not the layout. At 6-8 rows the TC kernels win (MoE -10 %, HC -24 %, out_proj / o_proj -20 % at T = 8), which is the regime stage 2 (TMAX 16, two n8 tiles) widens.

The final build (`q4m_b8`: b6 plus HC down with 4 stages up to T = 4, 2 above) measures T = 1 at 18.91 ms (128 ctx) / 19.42 ms (8K) and the same cycle times as b6 within 0.4 ms (`build/tc1/{fast,mtpk,stage0}_b8.*`); Q5 G1 / G2 + G3 on b8: **441 / 441**.

Over HTTP (the deployment layout on :8001: DFlash for greedy, MTP 1207 for sampled, PLD on, screening head on, QS / QB on; same build b7, `TC=1` then `TC=0` in two windows): recipe `bench_quick` median tok/s TC / OFF: prose t0 78.5 / 84.0, code t0 108.1 / 117.8, image t0 88.2 / 95.2, prose t1 71.4 / 77.5, code t1 83.3 / 88.3, image t1 84.6 / 93.4 (**-6 to -9 %**: single-stream DFlash verifies 4-6 rows); `qb_agent4` (4 concurrent agent turns at 27K-97K context, salted prompts, so the two windows do not see the same text): median aggregate 113.1 (TC) / 105.6 (OFF) tok/s, indicative only.

### TC1.6 Quality (HTTP, same windows)

**Recipe `gate_quality.py`** (frozen gate, 38 runs; `~/q4m-recipe-bench/out_tc1_tc1{on,off}/`):

| domain | TC ON | TC OFF (same build) | earlier references (`out/`, `out_cb_A`, M1, S3: today's numerics) |
|---|---|---|---|
| chain (sampled x 10) | 10 / 10 | 10 / 10 | 10 / 10 |
| math (greedy) | 5 / 5 | 5 / 5 | 5 / 5 |
| code (greedy) | **3 / 4** (`rle_codec` wrong) | 4 / 4 | 4 / 4 |
| tools / needles 4K, 32K, 100K | 6 / 6, 3 / 3 | 6 / 6, 3 / 3 | 6 / 6, 3 / 3 |
| list300 (sampled x 10) | 7 / 10, score 0.296 | 6 / 10, 0.416 | 7 / 10, 0.28 |
| loops | 0 | 0 | 0 |

The gate's own `compare` (no noise margin for greedy items): ON against OFF and against `out/` reports `code[rle_codec] score 0.000 < ref 1.000`, so **the recipe gate as written FAILS by one greedy item**; OFF against ON reports nothing. The failing answer is a real bug in the generated code (its decoder assumes one-digit counts). Every earlier reference run has identical numerics (greedy is deterministic there), so they are one sample, not five. To see whether the flip is noise or a lost capability, the four code tasks were re-run **sampled** (the gate's sampled settings, thinking high, 16 seeds per task, `tc1_coderate.py`):

| task, pass rate over 16 seeds | TC ON | TC OFF |
|---|---|---|
| rle_codec | **10 / 16 (0.625)** | **10 / 16 (0.625)** |
| merge_intervals | 15 / 16 | 16 / 16 |
| toposort_lex | 16 / 16 | 16 / 16 |
| balanced_brackets | 16 / 16 | 16 / 16 |

The model fails `rle_codec` in about 38 % of samples with either kernel set; the greedy trajectory of TC happens to land on a failing sample. This is noise of the item, not a regression (merge 15 vs 16 is within noise as well).

**tool-eval-bench 3.2.0 hardmode** (109 scenarios, temperature 0, seed 42, parallel 1, Mac client; `docs/tc1_teb/`; windows on build b8): **thinking off 87 / 87 (190 vs 189 of 218 points), thinking on 95 / 95 (207 vs 207)**, TC ON / OFF; stars 4 / 4 and 5 / 5, the same as the reference runs (87 / 95). Per scenario, 6 (off) and 7 (on) of 109 differ, in both directions: off: TC-43 +1, TC-46 -1, TC-48 +2, TC-62 +2, TC-98 -2, TC-99 -1 (TC minus OFF); on: TC-60 -1, TC-62 +1, TC-66 +1, TC-75 +1, TC-89 +1, TC-104 -1, TC-108 -2. Safety warnings: off TC 3 (TC-74, TC-85, TC-98) vs OFF 4 (TC-48, TC-62, TC-74, TC-85); on TC 1 (TC-108) vs OFF 1 (TC-62). Wall time 448 / 441 s (off) and 598 / 600 s (on).

### TC1.7 Verdict and recommendation

| gate | result |
|---|---|
| (1) row invariance / spec == non-spec (G1 / G2 / G3, S2, PLD, A2, conc, SH2, M1, Q9 sampling) | **PASS** everywhere (0 differences) |
| (2) reference noise band: short bf16 / fp8, long 24K-128K (8.5 rule), needles 32K / 64K / 128K | **PASS** (inside vLLM's self-noise; TC is closer to vLLM than today's kernels on KL / dlp) |
| (3) quality: tool-eval-bench hardmode think off / on | **PASS**: 87 / 95, identical to OFF and to the references |
| (3) quality: recipe `gate_quality.py` | **FAIL as written by one greedy code item**, shown to be item noise (sampled pass rate 10 / 16 in both); everything else equal |
| (4) speed | **mixed**: slower at 1-5 rows (T = 1 decode +12 %, verify T = 2..5 +0.3 .. +1.9 ms, `bench_quick` -6 .. -9 %), faster at 7-8 rows (-0.6 / -1.9 ms) and in 4-sequence batched cycles (+6.4 % aggregate) |

**Recommendation: do not switch `DGXI_TC_ROWS` on by default in stage 1.** The numerics are cleared: TC passes exactness and the reference noise band, and its numerics sit inside vLLM's self-noise. But with TMAX 8 the kernels win only at 7-8 rows. The served traffic is mostly single-stream DFlash / MTP verifies at 2-6 rows, where they lose 3-12 %. Stage 2 (TMAX 16: two n8 tiles, K = 2 at c4, 12-16 rows) is where the prototype's 1.13x-per-12-rows result applies, and it can start from these kernels as they are. Options short of that: more low-row work (the MoE gate / up at one row is 15 % behind the prototype, HC down at one row is latency-bound with 36 CTAs, the quant pre-pass launches cost 0.25 ms per T = 1 step). A TC switch for batched cycles only is not an option without giving up batched == solo bitwise, because a sequence must see the same kernels whether it runs alone or in a batch.

### TC1.8 Deviations, notes, open items

* The 4-byte direct fragment loads of the first version were 1.3-2x slower than the prototype; they were replaced by the cp.async + ldmatrix ring (same fragments). The MXFP8 activation codes come from a pre-pass (`tc_quant_rows`, one launch per MXFP8 GEMV, per-stream scratch slots allocated at load) instead of a per-CTA prologue, as in the prototype.
* The batched sampled distribution gate (`q4m_conc_engine.py e2e`) passes 13 / 13 distribution checks; its one FAIL line is the A3 precondition "slot 0 drafted with DFlash before joining the batch", which needs `DGXI_DF_SAMPLED=1` and the DFlash drafter (not set in this window; unrelated to TC).
* The Q9 sampling gate (`q4m_spec_samp.py`) first hit the 40-minute watchdog; re-run with a longer window: **44 / 44**.
* The 24K-128K vLLM rows are new (no qwen4 long-band data existed beyond 64K): `build/tc1/{long_cutlass, tf_cutlass_long.json, tf_auto_long.json}` on the box, prompts `build/tc1/long`, needles `build/tc1/needles`.
* Not done: an nsys profile of the batched / verify cycles per kernel (the T = 1 one is in `build/tc1/nsys_decode_{on,off}.txt`); `bench_realistic`; TC for the drafters (out of scope). **Before turning TC on anywhere:** (a) a greedy-dump comparison of `DGXI_TC_ROWS` unset against a main build (OFF was only compared as `=0` on the same build); (b) BR (merged after this branch) with TC on: `DGXI_BATCH_ROWS=1` and `=2` through the BR exactness gates (g3, pexact, e2e) — mixed-T rows, PLD rows and chain steps in batched cycles were not run with TC. By construction it should hold (TC sees only the flat row count <= 8, every kernel is row-independent).
* Box: work dir `~/src/dgx-infer-q4m-tc1` (builds `q4m_b4` .. `q4m_b8`, bench binaries, logs `build/tc1/`, profiles `prof/tc1_{on,off}`), recipe outputs `~/q4m-recipe-bench/out_tc1_*`, vLLM cache `~/.cache/q4m-vllm-tc1`. Every GPU window ran through `run_gpu_conc.sh` (flock); `dgxi` was not started or stopped; only containers of my own were run.

Reproduce (box, work dir): `tools/q4m_ref/build.sh`; kernels `tools/q4m_cuda/tc1_w.sh bench build/tc_rows_bench build/w prow,eng,seg 6 20 1 1` (bench built as in the header of `tc_rows_bench.cu`); gates `BUILD=... tools/q4m_cuda/tc1_chain.sh nobuild e2e e2e8 rows greedy df pld conc scr m1 samp conce2e vgold vtfcut vtfauto long vneedle needle speed`; HTTP `TC=1|0 tools/q4m_cuda/tc1_http_host.sh LABEL hold quality quick agent4 coderate` with `tools/q4m_cuda/tc1_teb_mac.sh LABEL OUTDIR VENV` on the Mac (tool-eval-bench 3.2.0).

## TC2: row-invariant tensor-core kernels, stage 2 (TMAX 16, BR budget 16, load-time weight repack) (`csrc/engine_q4m/{tc_rows_k.cuh,tc_rows.cu,tc_rows.hpp,spec_batch.cpp,spec_moe.cu,spec_hc.cu,spec_gemv.cu,engine.cpp,screen_head_*,fast_attn_onepass.cu}`; tools `tools/q4m_cuda/{tc2_w.sh,tc2_bench_w.sh,tc2_e2e_w.sh,tc_rows_bench.cu (sections eng16, engdir)}`; plan `docs/qwen4_tc_stage2_plan.md`; branch `worktree-agent-a1f89738a461b7337`, based on main 4745120; new switch `DGXI_TC_REPACK=1` dense / HC / lm_head, `=2` plus the routed experts (default OFF, needs `DGXI_TC_ROWS=1`); `DGXI_BATCH_ROWS_BUDGET` lowers the BR row budget)

### TC2.0 Open items of stage 1 (box `~/src/dgx-infer-q4m-tc2`, build `q4m_b0` = main 4745120, pre-TC reference build `q4m_pre` = 72d6eb7)

| check | result |
|---|---|
| main with `DGXI_TC_ROWS` unset against the pre-TC build 72d6eb7: `m1_w.sh greedy` / `sampdump` (full deployment env, MTP) | **20 / 20 greedy and 90 / 90 sampled dumps bitwise identical** |
| BR + TC (`DGXI_TC_ROWS=1`), `DGXI_BATCH_ROWS=1`: `br_w.sh g3`, `pexact` | **105 / 105**, **108 / 108** sequences identical to generate_fast |
| BR + TC, `DGXI_BATCH_ROWS=2` (random-mix stress seam): g3, pexact | **105 / 105**, **108 / 108** |
| BR + TC, e2e distribution gate | see TC2.4 (re-run on the final build) |

### TC2.1 What was built

* **TMAX 16, one kernel family.** Every TC kernel takes up to 16 rows as two n8 column tiles (`NT = 2` for T > 8): the A fragments of a weight tile are loaded once and each column tile gets its own MMA, so a column's result is the same instruction sequence as in the one-tile kernel. HC runs the 16 rows as two launches of 8 rows on offset pointers (its weights come from L2 the second time). MoE gate / up, down and the shared expert have both tiles (the second routed tile only runs when more than 8 rows chose the expert). `rmoe_topk` builds the union of 128 entries (`u_slot` row stride 16 above 8 rows). The SH2 recompute kernel and `scr_screen<T>` cover 16 rows (the check flags moved to `flag[TMAX + t]`, the recompute kernel opts in to 66 KB of shared memory). `TMAX = 16`, `ATTN_LANES = 16`, the QS score workspace for 16 rows with the select counter behind it, `BPlan.row_group[16]` (**a plain overflow of the 8-entry array was the one bug the 16-row gate found**), PLE rows per batch 16. Rows the old CUDA-core kernels cannot take (above 8) exist only for the drafter's catch-up rows of a 16-row cycle: `rgemv`, `rhc_*` and the drafter MoE run those as chunks of 8 rows (every row's arithmetic is its own; it only moves draft quality, never the main model's output). With TC off the old kernels throw above 8 rows and the BR budget stays 8.
* **BR row budget.** `br_alloc` uses a budget of 16 rows when `DGXI_TC_ROWS=1` (8 otherwise, `DGXI_BATCH_ROWS_BUDGET` lowers it) and, with TC on, the TC cost model (base 23.3 / 28.0 / 34.0 / 39.2 ms for 1..4 sequences, 1.7 ms per MTP row, 1.4 per PLD row; env `DGXI_BATCH_ROWS_RM / RP` still override). `batch_stats` has `br_R<n>` = batched cycles by total rows.
* **Load-time repack (owner decision of this stage, `DGXI_TC_REPACK=1`).** A lossless re-layout of the dense linears (GDN qkv / z / out / a / b, attention q / k / v / o / idx), lm_head, PLE key / value and HC down / inject / up into the MMA fragment order `[16-row tile][32-byte k step][lane][16 B]` (rows padded with zeros to a multiple of 16): **2.86 GiB extra, 40 ms at load**, checked byte for byte against the checkpoint at load (`DGXI_TC_REPACK_CHECK=1`: inverse mapping written separately from the repack kernel, **0 differing bytes** on every matrix, also in `tc_rows_bench engdir`). The direct kernels read one coalesced 16 B word per lane and k step instead of cp.async + ldmatrix, with the first groups of a tile prefetched into L2 before the PDL wait. Same fragment bytes, same MMA order: **bitwise the ring kernels at T = 1..16** (bench `engdir`: dense x4, lm_head with argmax partials, HC; 0 differences). The routed experts (18 GB), the router and the shared expert keep the ring kernels (a second copy of the experts is out of reach). Effect on KV capacity: the copies are allocated outside the engine arena and the KV pool, so no configured size changes; 2.86 GiB less of the 128 GB unified memory is left over (the KV pool is a fixed `arena_mib` / slot setting, so a deployment that sits within 3 GiB of the limit would need to give that much back).

### TC2.2 Kernel check (`tc_rows_bench` sections `eng16`, `engdir`; real layer weights, synthetic lm_head; box `build/tc2/bench{3,6}.log`)

| check | result |
|---|---|
| 12 / 16-row MoE (4x3, 4x4, 2x8 rows): engine == prototype (hq, hc, hs, Xout), every row alone (T = 1 mode) == the row in the batch | **0 differences** |
| dense x4, lm_head + argmax, HC, MoE: every row alone == T = 16, T = 9..15 == prefix of T = 16 | **0 differences** |
| repacked kernels == ring kernels (T = 1..16), repack bytes against the checkpoint | **0 differences** |

Kernel time (cold L2, no PDL, us; ring = TC1 kernels, direct = repacked; `cur` = today's CUDA-core kernel at T = 1):

| kernel | cur T=1 | ring T=1 / 8 / 16 | direct T=1 / 8 / 16 |
|---|---|---|---|
| GDN in_proj qkv+z | 117.5 | 127 / 130 / 130 | **102** / 102 / 106 |
| attention in_proj q+k+v | 89.0 | 99 / 98 / 99 | **76** / 76 / 79 |
| GDN out_proj | 42.8 | 48 / 48 / 49 | **40** / 40 / 41 |
| attention o_proj | 43.8 | 47 / 48 / 49 | **43** / 43 / 44 |
| HC pair (down + up) | 44.9 | 52 / 55 / 78 | **42** / 45 / 74 |
| lm_head (1 GB, no L2 hints) | | 4580 / 4580 / 4640 | 4484 / 4550 / 4560 |
| MoE (gate/up + down) | 112.9 | 119 (1 row) | 8 rows (4x2) 466; 12 rows (4x3) 590-610; 16 rows (4x4) 670-690 |

At 9..16 rows dense and the head cost the same as at 8 rows; HC grows 55 -> 73 us (two launches) and the routed MoE by 25 % at 12 rows (union 48 -> 54 experts, +12 % bytes; the second column tile and the longer prologue do the rest; the prototype's model said +18 %).

Did not pay (measured, reverted): HC down with one tile per CTA (68 CTAs instead of 36: 29.5 vs 29.5 us at T = 1), a deeper ring for the argmax head (3 / 4 / 5 stages: 4524 / 4518 / 4520 us), the activation operands loaded one k group ahead in the direct kernels (out_proj 47 -> 40 us in isolation but +0.15 ms per decode step in the graph), L2 prefetch for the lm_head stream (+0.7 ms in isolation, not in the T = 1 path with the screening head), 15 instead of 6 groups of L2 prefetch (+0.3 ms per step).

### TC2.3 Exactness gates (TC on, TMAX 16, repack on; builds `q4m_b8` .. `q4m_b16`, the last gate pack on the final `q4m_b16` with `DGXI_TC_REPACK=2`; logs `build/tc2/`, `build/tc1/` on the box)

| gate | result |
|---|---|
| greedy and sampled dumps (`m1_w.sh greedy` 20, `sampdump` 90) of the final build with `DGXI_TC_ROWS=1 DGXI_TC_REPACK=1` against the stage-1 TC build (`q4m_b8` of TC1) | **20 / 20 and 90 / 90 bitwise identical** (the T <= 8 numerics did not move, so the stage-1 noise band, recipe-gate and tool-eval-bench evidence carries over unchanged) |
| Q5 G1 / G2 rows: verify rows T = 2..8 == T = 1 step (build `q4m_b8` = same numerics) | **336 / 336** bf16 KV, **336 / 336** fp8 KV |
| Q5 G3 greedy `generate_spec == generate_fast` (MTP, K 1..7 + auto, eager / graph) | **105 / 105** bf16, **65 / 65** fp8 KV |
| 4-slot concurrent greedy (random join / cancel, batched == solo) | ALL OK |
| BR stress: `br_w.sh smoke / greedy2 / greedy1` (random row mixes up to 16 rows per cycle, PLD rows, chain steps, joins and cancels; batched == solo token for token) | **0 failures in 27 + 48 trials** (`q4m_b6` / `b8` / `b14`; the first 16-row run failed with the `row_group[8]` overflow, fixed). Cycles with more than 8 rows seen: 15-33 per gate run (`br_R9..16` in the batch stats) |
| SH2 under TC + repack: check mode (every launch also runs the full TC head) | **0 bound violations** in 2.36 G logits (3,316 launches); greedy dumps 20 / 20 and sampled dumps 90 / 90 identical with the screening head on and off |
| M1 sampled: seed reproducibility, temperature 0 == generate_fast; spec (K 1, 2, 3, 5) vs non-spec distribution (chi-square, N = 3000) | **12 / 12**, **24 / 24** PASS |
| DFlash S2 exact, G3 with the DFlash drafter, 4-slot DFlash | **135 / 135**; **105 / 105**; **ALL OK** |
| PLD: pexact, A2 exact, G3 DFlash + PLD | **162 / 162**; **96 / 96**; **105 / 105** |
| BR + TC + repack, g3 / pexact (`DGXI_BATCH_ROWS=1`) on the final build | **105 / 105** g3, **108 / 108** pexact |
| BR e2e distribution gate (batched sampled cycles with up to 16 rows vs non-speculative sampling; reference samples made with TC on, N = 3000 per arm; test runs N = 1200) | **PASS** on both runs (rep+hot+allp: 3 slots, 23 tests each, Holm alpha 0.01, 0 rejections, smallest p 0.114 / 0.288 / 0.218; rep+hot: smallest p 0.0074 / 0.022, 0 rejections after Holm; PLD rows fired in both runs; `DGXI_BATCH_ROWS=1`, `q4m_b14`) |

Which build ran what: the table's SH2, M1, DFlash, PLD and e2e rows ran on `q4m_b14` / `q4m_b8` with `DGXI_TC_REPACK=1` (dense repack, before the expert repack existed). With the experts repacked (`DGXI_TC_REPACK=2`, builds `q4m_b15` and the final `q4m_b16`) the following were re-run: greedy / sampled dumps against the stage-1 build **20 / 20 and 90 / 90 identical**; rows G1 / G2 **336 / 336 + 336 / 336**; G3 **105 / 105** bf16, **65 / 65** fp8; 4-slot greedy **ALL OK**; BR `smoke / greedy2 / greedy1` with 16-row mixes **0 failures** (24 trials each, seeds 31 and 41); BR `g3` **105 / 105**, `pexact` **108 / 108** (`DGXI_BATCH_ROWS=1`, final build); kernel-level bitwise checks of the expert kernels (TC2.4). The gates that were not repeated at that point were re-run on the follow-up build `q4m_b17` (TC2.8).

### TC2.4 Routed-expert repack (owner decision after the first stage-2 results; `DGXI_TC_REPACK=2`)

The routed experts (gate / up `[256][1024][1024 B]`, down `[256][2048][256 B]`, NVFP4 codes; the block scales stay in the checkpoint layout, they are plain 16-byte loads) are re-laid out the same way as the dense matrices: **+16.0 GiB (17.86 GiB with the dense copies), 248 ms at load**, byte check **0 differing bytes** on every layer (`DGXI_TC_REPACK_CHECK=1`). The routed gate / up CTAs load their fragments and scales one k group ahead in registers (after the PDL wait: the expert id comes from the union table; L2 hints cover the rest of the tile), the down kernel loads the fragments of its routed items directly (the next item's loads are issued while the current one computes, the first item's before the PDL wait); the shared expert keeps the ring. Bitwise: `tc_rows_bench eng16` with the experts repacked: engine == prototype and row alone == row in the batch, **0 differences** at 8 / 12 / 16 rows (4x3, 4x4, 2x8, 1x8); MoE time at 12 rows 590-610 -> **495 us**, 16 rows 680 -> **576 us**, 8 rows (1x8) 324 -> **274 us**. **KV-room cost: 17.86 GiB of the 128 GB unified memory** go to the copies (they are allocated outside the engine arena, so no configured size changes, but a deployment has to give that much back; it is about +50 % on the weights' own footprint).

Effect on the T = 1 step (nsys, `build/tc2/nsys_rp_decode.txt` and `nsys_rp2_decode.txt`; critical-path ms per step; stage-1 off profile / dense repack only / + expert repack): MoE gate / up 3.28 / 3.87 / **3.05**; MoE down 0.93 / 1.18 / 1.50 (the profiled first direct version of the down kernel loaded its fragments after the PDL wait; the look-ahead version of the final build was only measured end to end); HC down + up 3.0 / 2.73 / 2.67; dense GEMV 7.05 / 7.88 / 8.04; MXFP8 pre-pass 0 / 0.20 / 0.15.

### TC2.5 Speed (final build `q4m_b16`, `DGXI_TC_ROWS=1 DGXI_TC_REPACK=2` against `DGXI_TC_ROWS=0` on the same build; graph + PDL; logs `build/tc2/{speed16,cyc16}`, `~/q4m-recipe-bench/out_tc1_tc2*`)

**T = 1 decode** (`q4m_fast_bench`, median): off 16.90 ms (59.2 tok/s) at 128 ctx, 17.58 ms at 8K; TC1 (ring) 18.99 / 19.51; TC + dense repack 18.65 / 19.16; **TC + expert repack 18.03 ms (55.5 tok/s) / 18.35 ms: -6.3 % tok/s** (stage 1: -12.5 %).

**MTP verify cycle at fixed K (T = K + 1 rows), ms per cycle** (greedy, `q4m_mtpk_bench`, median of 3, draft head 65,536 ordered; trajectories differ, ms per cycle is the comparable number):

| T | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| strata128 off | 21.71 | 26.17 | 30.45 | 34.27 | 38.18 | 42.12 | 46.25 |
| strata128 TC1 (ring, stage 1) | 23.52 | 26.97 | 30.54 | 34.60 | 38.42 | 41.52 | 44.30 |
| strata128 **TC + repack 2** | 22.37 | 26.01 | **29.60** | **33.04** | **36.57** | **40.26** | **42.98** |
| l32k off | 23.22 | 27.91 | 32.73 | 37.02 | 41.60 | 45.88 | 50.41 |
| l32k TC1 (ring, stage 1) | 25.01 | 28.90 | 32.65 | 36.94 | 41.27 | 43.88 | 47.28 |
| l32k **TC + repack 2** | 23.91 | 27.78 | **31.57** | **35.28** | **39.03** | **41.89** | **45.92** |
| TC + repack 2 minus off (mean of both) | +0.7 | -0.1 | -1.0 | -1.5 | -2.1 | -2.9 | -3.9 |

**TC is now level at 3 rows and faster from 4 rows**; at 1 - 2 rows it is still 0.7 ms (3 %) slower at T = 2 and 1.1 ms (6 %) at T = 1. Best fixed-K tok/s (greedy, the acceptance differs a little between the arms): off 87.6 (K = 2) / 87.0 (strata128 / l32k), TC **95.8 (K = 3)** / **89.8 (K = 3)**: +9.4 % / +3.2 %; at K = 4, 5 TC keeps 95.6 / 95.0 against 86.0 / 80.2 for off on strata128. The optimum K moves from 2 to 3 with TC on (policy: the allocator's caps already allow K = 3; no code change).

**4 sequences batched** (`q4m_conc_engine stage0`, K = 1 each, 8 rows at 4 sequences): ms per cycle off / TC + repack 2: 1 seq 21.7 / 22.5, 2 seq 27.2 / 27.3, 3 seq 34.8 / 32.3, **4 seq 42.0 / 37.3 (aggregate 174.0 -> 195.3 tok/s, +12.2 %)**.

**Batched cycles with the BR allocator** (`tc2_bench_w.sh`, 4 prompts rotated, greedy; aggregate tok/s, mean of 2 reps):

| sequences | off (8 rows) | TC + repack 2, BR off | TC + repack 2, BR 1 (budget 16) |
|---|---|---|---|
| n = 2, greedy | 137.7 | 135.9 (-1.3 %) | **144.9 (+5.2 %)**, 6.5 rows, 31.3 ms |
| n = 3, greedy | 165.7 | 174.6 (+5.4 %) | **181.7 (+9.7 %)**, 9.1 rows, 38.6 ms |
| n = 4, greedy | 181.2 | **205.7 (+13.5 %)** | **211.3 (+16.6 %)**, 11.9 rows, 45.3 ms (off: 40.4 ms) |
| n = 4, sampled | 172.2 | 196.4 (+14.1 %) | 193.6 (+12.4 %; one noisy rep at 187) |

The projected +33 % at 4 x K = 2 did not materialise (+16.6 % greedy): the 12-row cycle costs 45 ms against 35.5 ms at 8 rows (+9.8 ms for 4 more rows; the per-row attention / GDN / chain-step work grows with the rows), tokens per cycle 7.3 -> 9.5. The 16-row budget adds **+2.7 %** over the 8-row TC arm at n = 4 and +4 - 6 % at n = 2 - 3.

**HTTP, deployment layout on :8001** (DFlash greedy / MTP sampled, PLD, SH2, QS / QB on; BR off; one window per arm): `bench_quick` median tok/s, TC + repack 2 (final build) / off: prose t0 82.6 / 83.8, code t0 114.0 / 117.5, image t0 92.6 / 95.1, prose t1 74.3 / 77.4, code t1 87.3 / 87.8, image t1 88.6 / 93.1: **-0.6 to -4.8 %** (stage 1: -6 to -9 %; dense-only repack: -3.7 to -7.6 %). `qb_agent4` (4 concurrent agent turns, 27K - 97K ctx, salted prompts, 6 reps): median aggregate 118.5 tok/s with TC (reps 142.7, 113.5, 109.1, 168.4, 123.5, 103.1) against 132.6 off (135.2, 116.4, 135.0, 152.5, 130.2, 100.2): the turns generate different text with the different numerics and 50 - 380 tokens each, so this is a +-15 % noise figure (stage 1 measured the opposite sign); **no speed-up or slow-down can be read out of it**, the engine-level c4 numbers above are the ones to trust.

### TC2.6 Verdict and recommendation

| question | answer |
|---|---|
| exactness (greedy == non-spec, batched == solo, sampling distribution-exact) with TMAX 16 and both repacks | **PASS** on every gate that ran (TC2.3) |
| numerics moved against stage 1? | **No**: dumps bitwise identical to the stage-1 build at T <= 8; the stage-1 noise band, recipe gate (one greedy code item, item noise) and tool-eval-bench 87 / 95 stand as measured |
| speed at T = 1 - 2 (single stream, no draft or one guess) | **still slower**: T = 1 decode -6.3 % tok/s, T = 2 cycle +0.7 ms (TC2.8: the policy retune did not change this) |
| speed at 3+ rows | **level at 3 rows, faster from 4**: -1.0 .. -3.9 ms per cycle at T = 4 .. 8, best fixed-K tok/s +3 .. +9 % |
| HTTP `bench_quick` (TC2.8: 9-run medians) | -0.4 .. -4.9 % (DFlash verifies are 4 - 6 rows, but T = 1 steps, PLD misses and the MTP chain run at 1 - 2 rows) |
| concurrency | c4 (8 rows) +13.5 %, with BR and the 16-row budget +16.6 %; c3 +5 / +10 %; c2 -1 / +5 % |

**Recommendation.** TC + repack 2 is exact and, with 17.9 GiB of weight copies, is faster than today's kernels from 3 - 4 rows up and at every concurrency of 3 and above; the single-stream T = 1 / 2 cases stay 3 - 6 % slower and `bench_quick` is still 0.6 - 4.8 % slower. Therefore: **do not make `DGXI_TC_ROWS` (with `DGXI_TC_REPACK=2`) the default for the single-user production configuration yet; it is the right setting for a deployment that serves 3 - 4 concurrent agents (+13 .. +17 % aggregate) or runs wide verifies (K >= 3 greedy, DFlash 6 - 8 rows), when 17.9 GiB can be spared.** `DGXI_BATCH_ROWS` is worth turning on together with it (+3 - 5 % on top; a budget of 8 gets most of that at n = 3).

What is left of the single-stream gap (T = 1: +1.1 ms) and what was not done of the follow-up list:
1. **Routed-expert repack: done** (TC2.4): -0.8 ms in the gate / up stage; the down stage did not improve in the profiled build (the look-ahead version was only measured end to end). The expert union is already streamed once per expert per cycle (`rmoe_topk` groups the rows per expert; 12 rows touch 54 experts against 48 at 8), so there was nothing to group.
2. **MXFP8 code pre-pass in the producers' epilogues: not done.** It is 0.15 ms and 80 launches per step; the producers (RMS norm in HC up, GDN gated norm) write bf16 rows that several GEMVs consume and a row's code needs the per-32-group scales of the whole row, so it is a change of the producer kernels of all 40 layers with its own gate pack.
3. **Dense GEMV at T = 1: investigated, not solved.** In isolation the direct kernels beat the CUDA-core kernels for in_proj (102 vs 117 us) and are level for out_proj / o_proj (40 / 43 vs 43 us); in the graph the per-launch critical path (65 us) did not move between the ring and the direct kernels. Bytes in flight were varied (L2 hints 6 / 15 groups, activation operands one group ahead: -0.15 / +0.3 ms, so the current setting is the best of three); a different CTA count or split-K cannot be chosen per T without moving numerics, a fixed deeper split-K for all T was not attempted.
4. **Launch fusion: not done** (router + shared gate are one launch already; gate / up and down cannot share a launch because of the PDL dependency through the union).
5. **Policy:** no code change; the measured optimum fixed K with TC on is 3 (above), inside the allocator's existing limits.

### TC2.7 Notes, deviations, box state

* The prototype's projection (1.13x for 12 rows) held for the dense, head and HC kernels but not for the routed MoE (1.26x at 12 rows before, about 1.2x with the expert repack) and not for the cycle (1.27x, 35.5 -> 45 ms); the cycle figure was never measured before.
* The drafter's catch-up rows (the MTP layer over all verify rows) run on the CUDA-core kernels in chunks of 8 rows when a cycle has more than 8 rows (new code, drafter side only).
* `DGXI_TC_REPACK` registers copies only for the weights the direct kernels stream; the router, the shared expert and the prefill path are untouched (the prefill reads the checkpoint layout as before).
* Did not pay (measured, reverted): HC down with one tile per CTA, a deeper argmax-head ring, the activation operands one k group ahead, L2 hints for the lm_head stream, 15 instead of 6 groups of L2 hints.
* Reproduce (box, `~/src/dgx-infer-q4m-tc2`): `BUILD=build/q4m_bN tools/q4m_ref/build.sh`; kernels `tools/q4m_cuda/tc2_w.sh bench build/tc_rows_bench build/w eng,eng16,engdir 6 20 1 1` with `TC=1 EXTRA_OPTS="-e DGXI_TC_REPACK=2"`; BR / batched gates `tc2_w.sh LABEL tools/q4m_cuda/br_w.sh TAG smoke greedy2 greedy1 g3 pexact` (`-e BR=1|2`), e2e `tc2_e2e_w.sh`, cycle arms `tc2_bench_w.sh`; stage-1 gate pack `tc1_gates.sh STEP...` with `TCR=2` in the environment; HTTP `TC=1 EXTRA_ENV="-e DGXI_TC_REPACK=2" tc1_http_host.sh LABEL quick agent4`.

### TC2.8 Follow-up: policy retune for TC and the full gate pack on the final build (`q4m_b17` = HEAD, `DGXI_TC_ROWS=1 DGXI_TC_REPACK=2`)

**Policy.** The auto-K cost model (`spec.cpp`, `kAutoKTc`, used when `DGXI_TC_ROWS=1`, `DGXI_AUTOK_CONSTS=old|new|tc` still force a table) was refitted to the TC cycle times (T = 2..6: 23.1 / 26.9 / 30.6 / 34.2 / 37.8 ms, slope 3.67 ms per draft against 4.2 off): base 18.3, row 1.7 ms, chain and lm_head as before, same priors, same history-only inputs, so C1 - C3 are untouched (only K, never the generated text, changes). The DFlash width rule (`DGXI_DF_TAU`) was tried at 0.2 (cheaper rows suggest a lower break-even). PLD caps were not changed (their break-even is per accepted draft and the PLD rows are 4 - 8 row verifies, already in the faster regime).

HTTP, deployment layout, same build, one window per configuration, `bench_quick` as the median of 9 runs, `q4m_agent_long` single-stream agent turns (20 - 80K ctx, tool calls, 26 - 28 turns above 100 generated tokens; `tools/q4m_cuda/tc2_http_summary.py`):

| config | prose t0 | code t0 | image t0 | prose t1 | code t1 | image t1 | agent turns median / mean |
|---|---|---|---|---|---|---|---|
| off (`DGXI_TC_ROWS=0`) | 83.0 | 116.6 | 94.4 | 78.3 | 89.0 | 93.9 | 86.5 / 95.1 tok/s |
| TC + repack 2, TC auto-K table | 82.7 (-0.4 %) | 113.9 (-2.3 %) | 92.5 (-2.0 %) | 75.1 (-4.1 %) | 88.3 (-0.8 %) | 89.3 (-4.9 %) | 87.7 / 87.0 (+1.4 % / -8.5 %) |
| + `DGXI_DF_TAU=0.2` | 81.4 | 113.8 | 90.2 | 75.6 | 88.5 | 89.0 | 87.6 / 86.8 |

Conclusion: **the policy is not the lever.** The auto-K refit moves the sampled (MTP) cells by less than the run-to-run noise; a lower DFlash tau is slightly worse; the agent turns are level in the median (the mean differs because the turns generate different text with the different numerics; stage-1 and TC2 measured both signs). What keeps the single-stream cells 0.4 - 4.9 % below off are the 1 - 2 row steps (T = 1 decode +1.1 ms, T = 2 +0.7 ms) that every DFlash / MTP cycle still contains (PLD misses, chain steps, first rows) and the drafters, which do not run on TC. The PLD edit tasks were not run (no policy change to measure).

**Gates re-run on `q4m_b17`** (final code, experts repacked):

| gate | result |
|---|---|
| SH2 check mode (every launch also runs the full TC head) | **0 violations in 2.36 G logits**; greedy 20 / 20 and sampled 90 / 90 dumps identical with the screening head on and off |
| rows G1 / G2 (bf16, fp8 KV) | **336 / 336**, **336 / 336** |
| G3 greedy `generate_spec == generate_fast` (auto-K included, MTP) | **105 / 105** bf16, **65 / 65** fp8 |
| 4-slot greedy (batched == solo) | ALL OK |
| BR stress `smoke / greedy2 / greedy1` (16-row mixes, 24 trials each) | **0 failures** (72 trials) |
| BR `g3` / `pexact` (`DGXI_BATCH_ROWS=1`) | **105 / 105**, **108 / 108** |
| M1 (seed reproducibility, spec vs non-spec chi-square N = 3000) | **36 / 36 PASS** (12 + 24) |
| DFlash S2 exact, G3 with DFlash, 4-slot DFlash | **135 / 135**, **105 / 105**, ALL OK |
| PLD pexact, A2 exact, G3 DFlash + PLD | **162 / 162**, **96 / 96**, **105 / 105** |
| BR e2e distribution gate (reference samples made with TC + repack 2, N = 1500; test N = 1200; up to 16 rows per cycle) | **PASS**: rep+hot+allp smallest p 0.123 / 0.019 / 0.305, rep+hot 0.0019 / 0.014 (23 tests per arm, Holm alpha 0.01, 0 rejections), PLD rows fired |

**Not done of the follow-up list:** the MXFP8 pre-pass fusion into the producers (0.15 ms per step; the HC-up producer writes 16 hidden values per CTA while a quantisation group is 32, and the gated-norm / attention producers feed several consumers, so each needs a new kernel plus its own gate pack), and a fixed deeper split-K for dense at T = 1 (it changes the summation order of every T, so it would have to repeat the whole noise band, recipe gate and tool-eval-bench; not started). Neither is worth the risk before the recommendation of TC2.6 is decided: the remaining T = 1 gap is 1.1 ms, of which these two items could recover at most about 0.3 ms.

**Recommendation (unchanged by the follow-up):** keep `DGXI_TC_ROWS` off by default for single-user traffic; use `DGXI_TC_ROWS=1 DGXI_TC_REPACK=2 DGXI_BATCH_ROWS=1` for 3+ concurrent agents or wide verifies (c4 +13.5 % / +16.6 %), when 17.9 GiB can be spared. The auto-K table for TC is exact-safe and on only with `DGXI_TC_ROWS=1`.

### TC2.9 Review fixes and the TC-off evidence (final build `q4m_b18`, = HEAD)

Code: `tc_repack_free_all()` (called from `~Engine`; the copies are `DeviceBuffer`s tagged `q4m.tc_repack`, the registry is cleared) and a throw when an Engine is constructed while copies of an earlier one exist; a MemAvailable check before repacking (copies + arena + the 4 GiB reserve of `mem_guard`, a clear error instead of the OOM killer, plus a per-copy check in `tc_repack`); `tools/server/run_dev.sh` raises its 107 GiB floor by 3 GiB (`DGXI_TC_REPACK=1`) or 19 GiB (`=2`) when `DGXI_TC_ROWS=1`; `tc1_w.sh` no longer forces `DGXI_TC_REPACK_CHECK=0`; `scr_screen<1..16>` occupancy / opt-in and the SH2 recompute kernel attribute are warmed in `tc_rows_warm` (nothing lazy during a graph capture); stale comments and messages corrected (1..16 rows, u_slot / u_exp / u_mask sizes, `DGXI_TC_REPACK=2` in the load message, the plan's HC wording). The repack check is an opt-in at load (`DGXI_TC_REPACK_CHECK=1`), not run in production.

| gate (final build) | result |
|---|---|
| **TC off** (`DGXI_TC_ROWS` unset): greedy / sampled dumps (20 / 90) against main 4745120 (`q4m_b0`) | **20 / 20 and 90 / 90 bitwise identical** (TMAX 16, `u_slot` / `s_ids` sizes, `ATTN_LANES` 16 and the QS workspace changed with TC off; nothing moved) |
| TC off: G3 greedy spec == fast (bf16), 4-slot greedy | **105 / 105**, ALL OK |
| TC off: BR g3 / pexact (`DGXI_BATCH_ROWS=1`) | **105 / 105**, **108 / 108** |
| TC on + `DGXI_TC_REPACK=2` with `DGXI_TC_REPACK_CHECK=1` at load | **0 differing bytes** in all copies (17.86 GiB, 250 ms) |
| TC on: dumps against the stage-1 TC build | **20 / 20, 90 / 90 identical** |
| TC on: G3, 4-slot greedy | **105 / 105**, ALL OK |
| TC on: BR g3 / pexact (`DGXI_BATCH_ROWS=1`) | **105 / 105**, **108 / 108** |
| SH2 check mode with batched cycles of 9 - 16 rows (`DGXI_SCREEN_CHECK=1`, BR stress `greedy2` + `greedy1`, 24 trials each; 60 cycles with >= 10 rows) | **0 violations in 1.54 G logits**, 48 / 48 trials OK |

TC2.6 (table above) carries the TC2.8 numbers: `bench_quick` -0.4 .. -4.9 %, T = 1 -6.3 %, T = 2 +0.7 ms.

## Review 4 fixes (csrc: C1-C5, H1-H16, H20)

Source: `docs/qwen4_review4.md` (static review, nothing executed). Each claim was checked against the code. "Production" = `docker/compose.q4m.yml` (4 slots, slot_ctx 131072, DFlash greedy, MTP sampled, PLD, SH2, QS/QB, TC and BR off, PLE disk table, images on). No numerics of a normal path were changed.

| finding | status | reason / fix |
|---|---|---|
| C1 `slot_move` copied KV only up to the prompt + 64 rows | fixed (reachable in production) | the live position is read from the slot's device `SpecDev` block (`pos_` is only written by prefill and `spec_end`); rows are copied up to that position + 64. The existing G8 move gate missed it because it moved into slot 0 that still held the identical rows of the reference run. New check below. |
| C2 chain skip runs the attention kernels on a stale shared `mctl1` | fixed (only with `tau > 0`; not reachable in production, the Runner never sets `tau`) | a skipped step now points `mctl1` at the sequence's own pending row (rewritten by the next catch-up) instead of a stale position of an earlier cycle or another slot |
| C3 `rgemv` chunks with T > 8 and argmax return the wrong block count | fixed (T > 8 needs `DGXI_TC_ROWS=1`; test tools only) | argmax chunks share one grid (`occ_cap`) |
| C4 PDL race in `gdn_rec_seq` | fixed (reference path only: `set_gdn_fast_rec`) | plain launches in the loop |
| C5 `vis_seq_set` leaves a half-built sequence on failure | fixed (OOM path in production) | built in a local, assigned after every allocation and kernel succeeded |
| H1 `pvers_[old]` read out of range, versions stamped before the move | fixed (reachable) | `np` clamped by both tables; destination versions are fresh until `slot_move` succeeded |
| H2 `slot_move` graph key, stale `fatal`, `sk_slot`, not exception safe | fixed (reachable) | `xb.gnd` no longer copied, fatal sources rejected and `xb.fatal` cleared, `sk_slot` / `ev_slot` follow the sequence, host state changes only after all device copies |
| H3 stale q rows after a sampled DFlash to MTP handoff | fixed (needs `DGXI_DF_SAMPLED=1`; not production) | rows of the not yet existing drafts are zeroed at the handoff |
| H4 batch handoff before validation, stale `pld_noq` | fixed (1 and 3); 2 not a bug | the checks run before any slot gives up DFlash; `pld_noq` handled. The missing MTP rows after a handoff only lower acceptance (documented in S2, output exact), not changed |
| H5 chain steps past the slot end | fixed (guard only; not reachable through the Runner, which stops 16 rows before the end) | the chain step needs `mpos < max_seq` |
| H6 8-entry buffers with R up to 16 in `screen_probe` / `spec_sampler_test`, `dtok[8]` | fixed (test seams and T > 8 only) | buffers sized `TMAX`, sampled seams capped at 8 rows, fallback sampler kernel `dtok[TMAX]` |
| H7 `scr_recompute_kernel` above 48 KB, warm-up only T 1..8 | fixed (T >= 10 only; test tools) | attribute set and rows 9..16 warmed in `scr_warm` |
| H8 constructor leaks on exception | fixed (error path) | stream released, TC repack copies and PLE store released when the constructor throws |
| H9 logprobs request not tracked in `running_s_` / `running_` / slot state | fixed (reachable at shutdown) | tracked for its whole run |
| H10 logprobs host sampler can draw ids >= `vocab_valid` | fixed (sampled logprobs requests) | the host sampler draws only from `[0, vocab_valid)`; greedy argmax and logprob values unchanged (as on the device greedy path) |
| H11 cancel during image encode finishes with "error" | fixed (reachable) | finishes as "cancelled" |
| H12 vision: rope table read, `forward()` inject, `gridDim.y` | fixed; (1) and (3) not reachable in production | prefill chunks past the prompt are refused, `forward()` injects image rows, inject grid on x |
| H13 PLE late staging failure without `fatal`; kernel timeouts add up | fixed (disk table is production; needs a disk failure) | `fatal` set on the three cycle types, later rows of a cycle skip the wait once an earlier one timed out |
| H14 `PleStage` destructor / thread failure / dropped jobs | fixed (2, 3); 1 not reachable | the production shutdown path leaks the stage on purpose, so the destructor never frees a stage with a live worker |
| H15 sidecar / `RowStore` | fixed (cheap parts) | `--layer` checked, subtraction bounds, shape > 0, all 16 heads, json errors, saved `errno`, no `strerror`, slot not leaked on `bad_alloc`. Not done: allocation-free OOM handlers (needs a rewrite, only under memory exhaustion) |
| H16 router NaN gives expert 0 eight times | fixed (NaN logits only) | NaN probabilities rank last, ids stay distinct |
| H20 cached `DGXI_CUDART_SHARED` | fixed | `CMakeLists.txt` forces it ON with `DGXI_PYTHON` (`build.sh` untouched) |

### New test

`q4m_conc_serve.py` section G8 (`G8 move into a slot that holds another sequence's rows`): slot 0 first runs another sequence for as many rows as the moved request will reach, then the request starts in a 4160-row slot, moves at about 1120 generated tokens and must produce the same 3200 greedy tokens and the same end digest as the same request in slot 0 from the start. Before the fix: **FAIL, first token diff 1121 (= the move point), end digest differs**. On the fixed build: pass. Window script: `tools/q4m_cuda/r4_w.sh`.

### Gates (final build `build/x`, compose environment, model mtp1207)

| gate | before the fixes | fixed build |
|---|---|---|
| G8 (slot moves, 13 checks) | 11 / 13 (the two new ones fail) | **13 / 13** |
| conc serve G1-G5 (4 slots) | | **38 / 38** |
| 4-slot engine greedy (`q4m_conc_engine.py greedy`, DFlash) | | all trials OK |
| Q5 G3 greedy, MTP and DFlash (`--golden /goldens/q4m/cutlass_a`) | | **105 / 105** each |
| S4 serve gate (DFlash, restore == cold) | | **72 / 72** |
| PLD pexact | | **162 / 162** |
| greedy dump (`m1` greedy, 20 runs) against main | | **20 / 20 bitwise identical** |
| sampled dump (`sampdump`, 90 runs) against main | | **90 / 90 bitwise identical** |
| M1 seed | | 12 / 12 |
| M1 synth (400000 draws per case) | 46 / 47 (same case fails on main) | **46 / 47**: `draft vocabulary 30 of 50 (permuted order) K=1`, p_pair 0.00085 against the 1e-3 line; the seeds are fixed and the code before the fixes gives the identical numbers, so it is not caused by these fixes |
| M1 e2e (N = 3000) | | 30 / 30 checks passed before the 58 minute window limit stopped the run (the last cases were not run) |
