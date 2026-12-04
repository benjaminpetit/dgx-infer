# Plan: Qwen4-35B-A3B-NVFP4 (qwen4_moe) on dgx-infer

Status: plan only, nothing implemented. Target checkpoint: `local-inference-lab/Qwen4-35B-A3B-NVFP4`
(revision `42496ec4a707b56858943534cf3cd5b5aab93f15`, "LIL" below). The first draft of this plan read the RadixArk quant
(`RadixArk/Qwen4-35B-A3B-NVFP4`, "Radix"); where the two differ it is called out, and both are covered only where that
costs nothing (section 2.1).


Evidence labels: **[checkpoint]** read from the real safetensors headers / config of LIL, **[ref]** read from reference
source, **[measured]** measured on this box, **[estimate]** derived, not measured.

How the facts were gathered. LIL is still downloading on the box (`~/models/qwen4-35b-a3b-nvfp4-lil` had only config and
tokenizer files at the last check). All 7 LIL safetensors headers were therefore read from huggingface.co with HTTP Range
requests (header bytes only, plus 4-byte scalars: k_scale, v_scale, PLE weight_scale, and `weight_scale_2` / `input_scale`
of 96 sampled experts). No model data was downloaded and the box was not touched beyond `ls`, `cat` of small text files,
`df`, `free` and `docker images`. Phase Q0 repeats the census against the files on the box. The partial Radix download on
the box (config, tokenizer .py files, shards 1, 2, 6) was read only for the file list and the PLE shard header.

Reference sources saved in `third_party/ref_qwen4/` (URLs and commit SHAs in `SOURCES.txt`):

| Dir | What | Version |
|---|---|---|
| `transformers/src/transformers/models/qwen4_moe/` | `modeling_qwen4_moe.py` (2779 lines), `modular_qwen4_moe.py`, `configuration_qwen4_moe.py`; also `qwen4_exp/modular_qwen4_exp.py`, `qwen4/modeling_qwen4.py` | transformers `c7dbc44b` |
| `sglang/python/sglang/...` | `srt/models/qwen4_exp.py` (serves qwen4_moe too), `qwen4_exp_mtp.py`, `qwen4_exp_ple_table.py`, `srt/configs/qwen4_exp.py`, QSA (`layers/attention/qsa/*`), `layers/hyperconnection.py`, kernels | sglang `034117dc` |
| `vllm/vllm/models/qwen4_exp/` | current vLLM main `nvidia/` and `common/` for FP8 PLE, KV scales, MTP; `recipes/models/Qwen/Qwen4-35B-A3B.yaml` | vllm `e6c9c458` |
| `hf_lil/` | LIL `config.json`, `hf_quant_config.json`, `encoding_qwen4.py`, `qwen4_detector.py`, `tokenization_qwen4.py`, `tokenizer-compat/chat_template.jinja`, tokenizer config | LIL `42496ec4` |
| `hf_model_repo/` | the same files from Radix (superseded) | Radix `7d83fac3` |

## 0. Executive summary

1. **qwen4_moe shares its architecture with the `qwen4_exp` reference code.** transformers defines `Qwen4MoeTextModel`,
   `Qwen4MoeTextConfig` etc. as pure subclasses of the `Qwen4Exp*` classes (`modular_qwen4_moe.py:36-198`: only config
   defaults and `_keys_to_ignore_on_load_unexpected = [r"^mtp\."]` differ). SGLang serves both through one file
   (`srt/models/qwen4_exp.py`, `EntryClass` at line 3005), and the vLLM image runs it through `vllm/models/qwen4_exp`.
   Semantics (HC math, norm placement, router, gates, rope, PLE hash and conv, QSA indexer, MTP wiring) follow the reference code
   [ref]. The model-specific parts are: dimensions, expert count and top-k, GDN value-head ratio (3 to 2), the quantisation map, the PLE
   table format, real per-layer FP8 KV scales, MTP weights (all BF16), the chat template and the tokenizer files.
2. **The kernels are written for fixed dimensions** (H 2048, 32 v-heads, `h / 2`, 16 q heads, 256 experts, top-8, inter 512;
   section 2). Dimension-free utilities (sampling, hashing host code, the safetensors reader, the quant-config parser) are
   shared. Everything on the decode and prefill path is specialised, with assert-style config checks.
3. **What the model needs that is not standard**: BF16 GEMV/GEMM at hidden 2048 for the now-unquantised shared experts, `in_proj_a/b`,
   indexer, router (and MTP), FP8 (E4M3 x scalar) PLE rows, FP8 KV with per-layer k/v scales, a 256-expert/top-8 routed
   path with a BF16 shared expert fused next to NVFP4 experts, a GDN decode kernel that does not leave 16 of 48 SMs idle,
   a new tokenizer/template path (no root `tokenizer.json`, `{% generation %}` tag, token-exact segment encoding).
4. **Speed [estimate]**: about 4.1 GB read per decoded token, so roughly 48-55 tok/s without
   speculation and 75-95 tok/s with MTP at short context. Memory: 41.7 GiB resident
   weights, KV 26 KB/token bf16, so even 1M tokens of KV would fit; the engine's 262144 position cap is the limit.
5. **Reference oracle**: the card's vLLM image `vllm/vllm-openai:qwen4` exists for linux/arm64 (CUDA 13.2, 11.0 GB
   compressed, pushed 2026-12-04) [checked on Docker Hub]. Whether it runs on sm_121 is **unknown** and is the first
   thing Q0 tests; fallback is our own layer-streaming Python reference. GPU runs need the `dgxi` container stopped
   (it holds about 100 GB); that is an owner decision this plan does not take.

## 1. Architecture facts of qwen4_moe (LIL)

HF-moe = `third_party/ref_qwen4/transformers/.../qwen4_moe/modeling_qwen4_moe.py`.

### 1.1 Dimensions and counts

| Component | LIL | Refs |
|---|---|---|
| layers | 40 = 30 GDN + 10 QSA, QSA when `(i+1)%4==0` | config `layer_types`, `full_attention_interval 4`; HF-moe configuration `__post_init__` |
| hidden H | 2048 | config.json text_config |
| HC streams S, HC width 4H | 4, 8192 | config `hc_count` |
| HC low rank | 256 | config `hc_lowrank`; tensors `input_mix_weight_down [256,8192]` [checkpoint] |
| vocab / lm_head / embed | 248320, BF16, untied, `[248320,2048]` | tensors [checkpoint] |
| GDN k heads / v heads / dim | 16 / **32** / 128 (**2 v per k**) | HF-moe `:461-508` (`repeat_interleave(num_v/num_k)` at `:575` area, via `torch_*_gated_delta_rule` `:273-283`) |
| GDN projections | qkv **8192** (q2048+k2048+v4096), z **4096**, a,b **32**, conv 8192x4, out 2048x4096 | tensors [checkpoint] |
| GDN state | `[32,128,128]` fp32 (2 MiB/layer), 61 MiB/seq total | `mamba_ssm_dtype float32` in config |
| attention heads | **16** q, 2 kv, hd 256, **8** q per kv | HF-moe `:1399-1488` |
| attention projections | q_proj **8192**, k,v 512, o_proj `[2048,4096]` | tensors [checkpoint] |
| RoPE | partial 0.25 (64 dims), neox, theta 1e7, mrope [11,11,10] interleaved | config; text-only positions make mrope a plain 1D rope (HF-moe `:1040-1100`) |
| max positions | **1,048,576** | config |
| QSA indexer | 4 q heads x 128, 1 k head, compress 4, budget 2048; `index_qk_proj [640,2048]` BF16 | HF-moe `:1292-1359` |
| MoE experts | **256**, top-**8**, inter **512** | config |
| shared expert | inter **512**, **BF16**, sigmoid gate `[1,2048]` | HF-moe `:728-754`; tensors [checkpoint] |
| MTP | 1 hybrid layer, **everything BF16**, experts as fused 3-D tensors `[256,1024,2048]` (gate;up) and `[256,2048,512]`, 31 `mtp.*` tensors, 1.6 GiB | tensors [checkpoint] |
| PLE | layer 1 (`ple_layer_ids [2]`), 16 heads x **128** = 2048, base **10e6**, divisible-by 512 | HF-moe `:796-991` |
| vision | present (333 tensors, 0.83 GiB), ignored | |

### 1.2 Semantics

| Item | Result | Refs |
|---|---|---|
| RMSNorm | fp32, `x * rsqrt(mean(x^2)+eps) * (1 + w)`, grouped variant per H chunk; eps 1e-6 | HF-moe `:76-100` |
| Gated RMSNorm (GDN out) | engine uses the golden-measured form `bf16(x*rsqrt*w*sigmoid(z))` ; config `output_gate_type sigmoid` unchanged. HF-moe `:104-120` rounds to bf16 before the multiply, so HF is not the oracle for this op, vLLM is | HF-moe `:111` |
| HC math | `Xn = grouped_norm(X)`; `m = sigmoid(up(silu(down(Xn)/4)))`; `block_in = mean_s(m*Xn)`; `inj = 2*sigmoid(inject(Xn)/4)`; `X' = X + out (x) inj`; final mixer without combine; no final norm | HF-moe `:1491-1519`, `:1537-1573`, `:1576-1700` |
| Layer order | `[PLE on layer 1] -> attn HC -> mixer -> inject -> mlp HC -> MoE -> inject` | HF-moe `:1546-1572` |
| Router | softmax fp32 over experts, top-k, renormalise (`norm_topk_prob` default True), cast to bf16, no scaling factor | HF-moe `:707-725`; sglang has no `routed_scaling` |
| Routed expert | `down(silu(gate(x)) * up(x)) * w` | HF-moe `:680-704` |
| Shared expert | `down(silu(g)*u) * sigmoid(shared_expert_gate(x))`, added to routed | HF-moe `:728-754` |
| Attention | q/gate split per head, `q_norm`/`k_norm` (1+w), partial neox rope on the first 64 dims, softmax over indexer-selected keys, `out = attn * sigmoid(gate)`, `o_proj`; scale `256^-0.5` | HF-moe `:1428-1488` |
| QSA indexer | q layernorm + rope on q heads; keys mean-pooled in groups of 4 -> `k_layernorm` -> rope at group start; `score = sum_heads relu(q.k)`; top `budget/ratio = 512` blocks plus the tail; dense below 2052 visible tokens. HF-moe divides the score by `sqrt(128)` (`:1357`), which does not change the ordering | HF-moe `:1312-1359` |
| PLE hash | `mixed = t0*m0 ^ t1*m1 [^ t2*m2]` int64, `python_mod(mixed, size_h) + offset_h`; context = last 2 tokens, EOS-padded, segments reset at EOS; multipliers, sizes, offsets are **checkpoint buffers** (`layer_multipliers I64[3]`, `ngram_heads_vocab_sizes I64[16]`, `ngram_heads_offsets I64[16]`) so nothing to recompute; EOS id is config `eos_token_id` = 248044 | HF-moe `:796-909` |
| PLE injection | `k = grouped_norm(key_proj(e))`, `v = value_proj(e)`, `q = grouped_norm(X)`, `g = <k,q>/sqrt(H)`, `g = sign(g)*sqrt(max(|g|,1e-6))`, `gv = sigmoid(g)*v`, `out = gv + silu(conv1d(norm_conv(gv)))`, depthwise conv K=4 **dilation 3** (= `ngram_size`), state 9 steps, `X += out` before the layer-1 attn HC | HF-moe `:912-991` |
| MTP wiring | `e = fc_embedding(norm(embed(next)))`; `h = fc_hidden(norm_4H(X_pre_final_mixer))` per stream with shared weights; attn HC combine with `prev = e`; QSA + MoE; MTP final mixer -> `lm_head`; hidden state of the first step is the main model's pre-mixer 4H stream | vLLM `nvidia/mtp.py:317-341` (hoisted norms in one kernel) |
| GDN conv/recurrence | unchanged: depthwise conv K=4 silu, `g = -exp(A_log)*softplus(a+dt_bias)`, `beta = sigmoid(b)`, l2norm q,k, q scaled by `128^-0.5`, delta rule fp32 | HF-moe `:509-650` |

### 1.3 Quantisation and storage

| Tensor group | LIL | Radix |
|---|---|---|
| routed experts | NVFP4 W4A4, group 16, **plain F8_E4M3 scales** `[N, K/16]`, static `input_scale`, `weight_scale_2` per projection; `gate` and `up` share ws2 and input_scale (96 sampled experts of layers 0/20/39, all equal) | same |
| GDN `in_proj_qkv/z`, `out_proj` | MXFP8 (E4M3 + U8 UE8M0 scale per 32, scale `[N, K/32]`, dynamic act quant) | BF16 |
| attention `q/k/v/o_proj` | MXFP8 | BF16 |
| `in_proj_a/b` | **BF16** `[32,2048]` | BF16 |
| indexer `index_qk_proj` | **BF16** | BF16 |
| shared expert, shared gate | **BF16** / BF16 | BF16 |
| router | BF16 `[256,2048]` | BF16 |
| HC (down, up, inject), `hc_norm` | BF16, `hc_norm` **BF16** on disk | same |
| PLE key/value proj, conv, norms | BF16, norms BF16 | BF16 |
| PLE table | **FP8 E4M3 rows of 128 B**, 128 shards x 1,250,028 rows = 160,003,584 rows, 19.07 GiB; scalar `weight_scale` **BF16 `[1]` = 0.005126953** | same table, `weight_scale` F32 |
| embed, lm_head | BF16 | BF16 |
| KV cache | FP8 with real per-layer scales: `self_attn.k_proj.k_scale`, `v_proj.v_scale` F32 scalars, k 0.0169-0.0410, v 0.0168-0.1953 (layers 3,7,...,39) | none |
| MTP | all BF16, no scales | same |
| total size | 42.5 GiB: experts 16.9, other main 4.1 (incl. embed 0.95, lm_head 0.95), MTP 1.6, PLE 19.1, vision 0.83 (unused) | 46.9 GB |

Class-level decode rule for FP8 PLE rows: `bf16(e4m3 -> bf16) * bf16(weight_scale)`, one bf16 multiply, from
vLLM `common/ngram_embedding.py:367-423` (`embeddings.to(output_dtype) * weight_scale.to(output_dtype)`) [ref]. It is exact
in the first step, so only the final product rounds.

KV scale rule [ref]: vLLM stores `x / k_scale` (and `v / v_scale`) as e4m3 (`reshape_and_cache_flash` with `layer._k_scale`/`_v_scale`,
`nvidia/qsa.py:468-469`) and passes the host floats (`qsa.py:532-553, 635-669, 903-904`) to the attention kernel, which does
**not** dequantise the elements: `softmax_scale = head_dim^-0.5 * k_scale` and `output_scale = v_scale`
(`nvidia/ops/qsa.py:747-751`, saved in `third_party/ref_qwen4/vllm/`). The q4m engine therefore needs: store `fp32(bf16 x) / scale` (RN, satfinite), score with
`q.k_fp8 * (256^-0.5 * k_scale)`, scale the final `acc/l` by `v_scale` (fp32, before the `* sigmoid(gate)` rounding order). Tensor names are remapped onto the QSA owner by `_remap_qsa_cache_scale_name` (`nvidia/model.py:105-134`). Still
open (Q0, needs the image source): whether Q is cast to FP8 in `--kv-cache-dtype fp8` mode (`qsa.py:630-640` accepts "BF16 Q and K/V,
or FP8-e4m3 Q and K/V"; we assumed Q stays bf16) and whether the image differs from main.

### 1.4 Server-visible differences

| Item | LIL |
|---|---|
| tokenizer files | **no root `tokenizer.json`**: `tiktoken.model` + custom `tokenization_qwen4.py`; an HF-`tokenizers` file exists at `tokenizer-compat/tokenizer.json` (identical in LIL and Radix, 13.3 MB) |
| chat template | `tokenizer-compat/chat_template.jinja` (220 lines), described below |
| EOS | `<|im_end|>` 248046 and 248044 (`generation_config.json`: eos `[248046, 248044]`, T 1.0, top_k 20, top_p 0.95) |
| think | prompt ends `<think>`; off: `<think></think>` |
| system turn | **always** emitted: `<|im_start|>system\nReasoning effort is set to {xhigh|high|low|off}.[\n\n# Tools ...]<|im_end|>` |
| effort | `enable_thinking` (true/false/none) **and** `reasoning_effort` in {xhigh, high, low, off}; conflicting pairs raise |
| `preserve_thinking` | kwarg, default **true** |
| tool call text | `<tool_call>\n<function=N>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call>` (`qwen4_detector.py:20-30`) |
| tool results | `<|im_start|>tool\n...\n<|im_end|>` messages (role `tool`), results re-ordered by `tool_call_id` |
| template tags | uses HF's `{% generation %}` block (needs a no-op jinja extension), `items` filter |
| special-token safety | the reference encoder tokenises data with `allow_special=false` (README-tokenizer.md): the string route is **not** token-exact for user text containing control strings |
| max context | 1,048,576 |

## 2. Kernels and paths

Everything lives in `csrc/engine_q4m/` (module `_dgxi_q4m`, CMake option `DGXI_Q4M`), written for the dimensions of section 1.1 with
`expect<>`-style asserts on every config number, so a checkpoint with other dimensions is refused instead of run wrongly. Dimension-free
parts (safetensors reader, uploader, quant-config parser, quantisers, MMA wrappers, PLE hash host code) are shared. The decode and prefill
kernels hard-code H 2048, 4 HC streams, 32 GDN v-heads, 16 q heads, 256 experts / top-8 / inter 512. Two things have no earlier precedent
in the code: BF16 GEMV/GEMM at hidden 2048 (shared experts, `in_proj_a/b`, indexer, router, MTP) and the BF16 shared expert next to the NVFP4
routed experts. A GDN decode kernel with one block per v-head would leave 16 of 48 SMs idle, so the DV dimension is split (two CTAs per head).

### 2.1 Covering Radix and LIL together
Our `Linear` already carries a format tag (`WFmt::{BF16, MXFP8, NVFP4}`, `weights.hpp:9-20`). If the q4m copy chooses the
format per tensor from `quantization_config` (as `loader/quant_config.cpp` does), Radix (all dense layers BF16, PLE
`weight_scale` F32, no k/v scales) loads with no extra code: the BF16 GEMV at K 2048/4096 is needed anyway. Cost: about
+1.4 GB per token (BF16 vs MXFP8 for GDN and attention projections), so ~5.5 GB/token. Needs only: read `weight_scale` as
F32 or BF16, treat missing `k_scale`/`v_scale` as 1.0, and a 4096-K BF16 GEMV instantiation. Accept it as a free
side effect; do not tune for it.

## 3. Memory and speed on GB10

Bandwidth baseline [measured]: B = 238.4 GB/s (87 % of 273 peak), reached by one 256-thread
block per SM with 4 independent 16 B loads per thread.

### 3.1 Bytes read per decoded token, T = 1 (weights as stored in LIL) [estimate, arithmetic from checkpoint shapes]

| Component | Bytes |
|---|---|
| routed experts, 8 x 1,769,472 B (gate+up 1,048,576 + 131,072 scales; down 524,288 + 65,536 scales) x 40 layers | 566 MB |
| shared experts BF16, 3 x 512 x 2048 x 2 B x 40 | 252 MB |
| routers BF16 `256x2048` x 40 | 42 MB |
| HC BF16: 8.47 MB per module x 80 + final mixer 8.4 MB | 686 MB |
| GDN MXFP8 (qkv, z, out + scales, a/b BF16, conv) 34.9 MB x 30 | 1048 MB |
| QSA: MXFP8 q,k,v,o + BF16 indexer 30.7 MB x 10 | 307 MB |
| `lm_head` BF16 | 1017 MB |
| PLE key/value projections (BF16) + 16 table rows | 42 MB |
| **weights total** | **3.96 GB** |
| GDN state read+write (30 x 2 MiB x 2) | 126 MB |
| attention K/V reads (<= 2051 selected keys, bf16) + indexer pooled keys | about 42 MB + ctx/4 x 256 B x 10 (84 MB at 128K) |
| **per token total** | about 4.1 GB at short context, about 4.25 GB at 128K |

### 3.2 Decode speed

| Scenario | Estimate | Basis |
|---|---|---|
| roofline at B, 4.1 GB | 58 tok/s | 4.1 / 238.4 GB/s = 17.2 ms |
| T = 1, no speculation | **about 50 tok/s (range 45-58)** | 85-90 % of the roofline, minus a penalty for smaller K=2048 tiles and the 32-block GDN grid unless fixed (Q3) |
| MTP (K = 3, bf16 KV) | **about 75-95 tok/s on chat/code, 60-70 on low-acceptance thinking prose** | SGLang reports accept length 2.88 (GSM8K) / 2.42 (Terminal-Bench) for NEXTN 3 on this model (Radix README). Draft step is about 1.2 GB (BF16 MTP layer 0.16 GB + full-vocab `lm_head` 1.02 GB), about 29 % of a base step, so a draft-vocabulary subset for the `lm_head` is the single biggest drafter lever |
| FP8 KV | no speed gain at T = 1; FP8 KV with scale 1 is known to cut draft acceptance on this kind of model (cause unknown). Plan: **bf16 KV is the default, FP8 KV an option**, and measure acceptance with the real scales (the LIL scales are calibrated) |

### 3.3 Prefill [estimate]
Active MACs per token per layer, from checkpoint shapes: about 71 M, 40 layers, 2.8 G MAC per token. Estimate: **about 5000-6500
tok/s at 8K and 4500-5500 tok/s at 128K** (the GDN chunk scan, attention and the BF16 GEMMs do not scale with the MAC count).

### 3.4 Memory [estimate from shapes unless noted]
| Item | Size |
|---|---|
| resident weights | 41.7 GiB = experts 16.9 + other main 4.1 + MTP 1.6 + PLE 19.1 (vision 0.83 not loaded). |
| PLE table | 19.07 GiB = 160,003,584 rows x 128 B (8 heads bigram + 8 trigram, ~10e6 rows each) |
| KV per token, bf16 | 10 layers x 2 heads x 256 x 2 (K,V) x 2 B = 20,480 B, plus indexer raw keys 2,560 B and pooled keys 640 B = **23.7 KB**; with the MTP layer **26 KB** |
| KV per token, FP8 | 10,240 B + 3.2 KB indexer keys (bf16) = about 13.4 KB (14.7 KB with MTP) |
| at 128K / 256K tokens, bf16 | 3.2 GiB / 6.4 GiB |
| at 1M tokens | 25 GiB bf16, 14 GiB FP8: fits next to 42 GiB of weights, but see 5.4 |
| per-sequence recurrent state | GDN 30 x (2 MiB state + 48 KiB conv) = 61.4 MiB, PLE conv 147 KB, MTP KV |
| free for prefix cache at 256K bf16 | about 128 - 42 - 6.4 - 4 (reserve) = about 70 GiB |

## 4. Validation plan

Goal: goldens, teacher-forced layer
diffs, a noise band, then token identity. Reuse the structure of `tools/ref_dump`, `tools/eval/layer_diff`, `tools/eval/spec`
by copying to `*_q4m` (no edits to the originals).

### 4.1 Which reference is feasible on this box (honest assessment)

| Reference | Feasible? | Notes |
|---|---|---|
| vLLM `vllm/vllm-openai:qwen4` (arm64, cu132) with `--quantization modelopt_mixed`, eager, hooks | **Probably, unverified.** The image exists for arm64 (Docker Hub tag `qwen4`, `qwen4-arm64-cu132`, 11.0 GB). It is the card's own serving path, so quantised semantics (MXFP8 W8A8 dynamic, NVFP4 A4 static, FP8 PLE, FP8 KV with scales, MTP) are exactly what we must match. Risks: kernels built for sm100/sm103 (GB300) only (HC CuTe-DSL kernels, flashinfer/TileLang QSA); a vLLM `v0.34.0-aarch64` image ran on sm_121 only with `moe_backend=cutlass`. Needs the `dgxi` container stopped (it uses about 100 GB of the 121 GB). Costs an 11 GB pull (box has 128 GB free; the partial Radix download of ~25 GB can be deleted by the owner to make room) |
| Source extraction from that image (`docker create` + `docker cp`, no GPU, no running container) | **Yes, cheap, do first** | gives the exact `ops/qsa.py`, `qsa_fp8.py`, `hc.py`, `mtp.py` of the image (the KV-scale folding question in 1.3) and the qwen4_moe registration |
| SGLang (card's other engine) | **Unlikely on this box.** README targets TP 2 on GB300 with `fp8_e4m3` indexer (`--qsa-indexer-dtype`, requires SM90/SM100 per sglang `arg_groups/model_overrides/qwen4_exp.py`), flashinfer linear-attention backends, TileLang. No aarch64 sm_121 image identified. Use only as a **read-only semantic reference** (done) |
| transformers `Qwen4MoeForConditionalGeneration` | **Module-level only.** HF cannot load ModelOpt MXFP8/NVFP4; the BF16 base checkpoint is 72.7 GB + 41 GB PLE, which does not fit the 128 GB disk next to LIL. Use HF's single-layer modules (`Qwen4MoeTextDecoderLayer` etc.) fed with weights dequantised from LIL as a **structural cross-check of our own Python port** (CPU, one layer at a time) |
| Our own PyTorch reference port (layer-streaming, CPU or GPU) | **Yes, always available.** Reads one layer's tensors from safetensors, dequantises (MXFP8 with act quant-dequant, NVFP4 A4 qdq, FP8 PLE, FP8 KV), runs the layer. Peak memory a few GB, runs inside a container without `--gpus` on the Grace CPUs, so it can be developed while `dgxi` keeps serving |

Decision rule: if the vLLM image runs on sm_121 in eager/cutlass mode, it is the golden oracle. If not, goldens are our Python port (validated against HF modules at the unquantised-math level and against
the checkpoint's own numerics at the quantiser level), the "bit-exact vs vLLM" claims are replaced by
"within the measured noise band of the Python port", and that downgrade is recorded in the results doc.

### 4.2 Steps
1. **Static checks (no GPU)**: tensor census equals Appendix A on the real files; `gate`/`up` `weight_scale_2` and
   `input_scale` equal for all 10,240 experts (96 sampled already equal); decoded FP8 PLE row and scale in range; hash
   buffers equal the pure-Python port of HF-moe `:757-909` (`_build_layer_multipliers`, `_find_nth_prime_after`) for layer
   index 0. Gate: all assertions pass, zero mismatches.
2. **Python reference forward** (Q1): per-layer activations for 5 prompts (short, 1K, 4.5K sparse, EOS in the middle for the PLE segment reset,
   a chat prompt with template). Cross-checks: (a) each op against the HF-moe module on the same dequantised weights
   (rel-rms 1e-3 for bf16 ops); (b) full 40-layer greedy against the vLLM image if it runs.
3. **Goldens from vLLM** (`tools/ref_dump_q4m`): eager + hooks on layer inputs/outputs, HC mixes, GDN conv/q/k/v/g/beta/state, QSA q/k/v/gate/indices, router ids/weights, shared-expert, PLE ids and rows, logits, MTP stages, with `moe_backend=cutlass` (bit-reproducible) and a **noise band**: two vLLM runs of the same prompt give the run-to-run floor; our own fast vs reference path gives the second floor. Gates are quantiser-aware per op.
4. **Teacher-forced per-layer diffs** (do not compare accumulated activations): feed golden `state_in` of layer L, compare layer L out. Gate: per-op rel-rms inside limits measured from the run-to-run floor; routing sets equal (set-equal 100 % on dense prompts); expected points of risk: GDN with 2 v per k (only the head map changes), FP8 PLE (decode is exact, so bit-exact is the gate), MXFP8 act quant (bit 0.9999 as before), FP8 KV with scales.
5. **End to end**: greedy 256 tokens on 5 prompts, token identity with the oracle up to the first divergence inside the noise band (set the pass rule from the measured run-to-run floor, not from zero); logit KL < 1e-3 on held-out prompts; for sampling, KL of the output distribution.
6. **Speculative decoding** drafter argmax agreement with the reference drafter >= 98 %, per-position alpha_k compared with vLLM's `/metrics` per-position acceptance (note vLLM's `index_share_for_mtp_iteration` setting changes draft quality, so measure both), then verify == greedy bitwise (`verify_rows`, partial-accept stress) and distribution-exact sampling.
7. **KV format**: bf16 vs FP8 (real scales) compared on top-1 / KL against the vLLM FP8 run, and acceptance reported separately.
8. **Long context**: 16K and 64K goldens (indexer sparse regime above 2052 visible tokens), then 128K / 256K.

## 5. Server changes

### 5.1 Tokenizer
- LIL has no `tokenizer.json` at the root; use `tokenizer-compat/tokenizer.json` (HF `tokenizers`, 13.3 MB). `server/tokenizer.py:Tok(model_dir)` hard-codes `model_dir/tokenizer.json` and `tokenizer_config.json`; the q4m server path passes `model_dir/tokenizer-compat` (new constructor argument).
- **Parity gate**: the compat tokenizer must equal the reference tiktoken-based `Qwen4Tokenizer` ids on the README example (`README-tokenizer.md`: ids 248045, 8678, 198, ... 248068 for `<think>`) and on a 100K-string random corpus (code, CJK, whitespace runs, emoji). The README itself says that tokenising a rendered string does not reproduce the encoder's ids when user text contains control strings (` <think>` in a user message: `361, 26003, 29` with the encoder versus `220, 13314, 741, 29` with the compat route).
- **Token-exact encoding**: port the segment logic of `encoding_qwen4.py` (pure Python, no tokenizer dependency; `Qwen4ChatEncoder.encode` returns segments tagged `allow_special`) and tokenise data segments with a second `tokenizers.Tokenizer` built from the same `tokenizer.json` with the added/special tokens removed from the JSON (so `<think>` in data is ordinary BPE text) and delimiter segments with the full one. This avoids `tiktoken`/`trust_remote_code` at runtime. Keep `Tok.encode_chat`'s per-turn cache by splitting on segments.
- Special tokens relevant: `<|im_start|>` 248045, `<|im_end|>` 248046, `<|endoftext|>` 248044, `<think>` 248068; EOS set from `generation_config.json` (`[248046, 248044]`) as today (`server/config.py:load_model_defaults`).

### 5.2 Chat template
- `server/template.py:ChatTemplate` reads `model_dir/chat_template.jinja`; add a fallback to `tokenizer-compat/chat_template.jinja` (or render through the encoder port above and keep jinja only for a cross-check test).
- The template uses `{% generation %}...{% endgeneration %}` (HF extension) and the `items` filter: add a no-op `generation` jinja extension to the sandbox env in the q4m path; jinja >= 3.1.
- New kwargs: `enable_thinking` (bool or none), `reasoning_effort` in {xhigh, high, low, off} (conflict rules in the template raise `TemplateError`, which `convert.py`/`openai_api.py` already map to 400), `preserve_thinking` default **true**. `server/openai_api.py:145-151` and `responses_api.py:106-110` already pass `reasoning_effort` when `supports_reasoning_effort`; `anthropic_api.py:43-50` and `convert.py:316-318` set `enable_thinking` only: keep, verify the three pairings (thinking on/off x effort) against the template.
- Prompt shape to test: system turn always present; tools inside the system turn; role `tool` messages (`<|im_start|>tool`), results ordered by `tool_call_id`; generation prompt `<|im_start|>assistant\n<think>` (+ `</think>` when off).

### 5.3 Reasoning and tool-call parsing
- Reasoning: the prompt already ends inside `<think>`, so `server/template.py:starts_in_reasoning` (open `<think>` and no `</think>` after the last `<|im_start|>assistant`) works unchanged; the "off" prompt ends with `<think></think>` and returns False. Confirm the `ReasoningSplitter` copes with `<think>` immediately followed by text with no newline (Qwen3.5 had `<think>\n`); content after `</think>` may start without a newline.
- Tool calls: text format is identical to what `server/toolparse.py` parses (`<tool_call>` / `<function=` / `<parameter=`), strict newlines in the reference regex (`qwen4_detector.py:20-30`), lenient in ours. Check argument typing parity against `_decode_value` (`qwen4_detector.py:64-90`: string stays raw; non-string uses `json.loads` with a schema-typed fallback). `parse_assistant_response_ids` in `encoding_qwen4.py` is the token-level oracle for a conformance test.
- The vLLM flags `--reasoning-parser qwen4 --tool-call-parser qwen4` are the behaviour to match; fetch their source from the image in Q0 for edge cases (unterminated `</think>`, call inside reasoning).

### 5.4 Model setup
- The server serves one model. `config.json` `model_type` must be `qwen4_moe`; the server imports `_dgxi_q4m` (`/opt/dgxi/`) and refuses any other model type.
- Served name: default `Qwen4-35B-A3B`.
- Limits that depend on the model: `MAX_SEQ_LIMIT = 262144` (`server/config.py:11`) keeps the first release at 256K although the model has 1M positions; lifting it means `ATTN_MAX_POS` (`pf_attn.cu:42`), `qsa_select_long.cu` and the state sizing, plus a long-context band check at 512K/1M. Not in v1. `default_kv_fmt`/`default_cache_gib` (`config.py`) follow the 41.7 GiB resident footprint.
- `--ngram-table disk` stays unsupported for q4m in v1 (resident 19 GiB), see Q7.

### 5.5 Compose / config
- Add `docker/compose.q4m.yml` (override file; same service name, container name `dgxi` and port, so exactly one model can run, as today): `DGXI_MODEL_DIR=${HOME}/models/qwen4-35b-a3b-nvfp4-lil`, command `--model /model --max-seq 262144 --kv-fmt bf16` (no ngram flags), the same GPU reservation. Switching models = `docker compose -f docker/compose.yml down` then `up` with the other file; document it in the compose header.
- `docker/Dockerfile.server` builds from the vLLM 0.34 image; the q4m target needs the same toolchain (CUDA 13.0 nvcc accepts sm_121a). Building `_dgxi_q4m` in the same image is acceptable; do not swap the base image. The qwen4 vLLM image is only a reference/oracle container.

## 6. Phased implementation plan

Effort in Sonnet-implementer days (focused, with an Opus review at each gate); the owner can run each through `/pipeline`.
All GPU phases need the `dgxi` container stopped; each gate says so. Nothing below edits an existing file except adding
CMake options and the server's loader dispatch.

| Phase | Deliverable | Gate | Effort |
|---|---|---|---|
| **Q0 Recon on the box (no GPU)** | (a) verify LIL files on disk (sizes, hashes against HF), rerun the census from Appendix A, run section 4.2 step 1; (b) `docker pull vllm/vllm-openai:qwen4` (owner approval for 11 GB; delete the Radix partial first), then `docker create`/`cp` the image's `vllm/models/qwen4_exp`, `vllm/model_executor/layers/quantization` and the `qwen4` parsers into `third_party/ref_qwen4/vllm_image/` (no run); (c) confirm the k/v scale folding of 1.3 against the image and settle whether Q is FP8 under `--kv-cache-dtype fp8` | census equals Appendix A; image source saved; the open questions in 1.3 answered in writing | 1 |
| **Q1 Loader + slow correct reference forward** | `csrc/engine_q4m/` skeleton (with `loader`, CMake option `DGXI_Q4M`, module `_dgxi_q4m` builds); `ModelConfig` for qwen4_moe with asserts; `weights.cpp` loads every LIL tensor into the new `Linear` formats; `tools/q4m_ref/ref_forward.py`, a layer-streaming PyTorch forward (CPU container without `--gpus`, or GPU if free) implementing section 1.2 and the quantiser semantics; HF-moe module cross-check | census loads with zero unexpected/missing tensors and exact byte counts; Python forward on 3 prompts matches HF-moe modules per op (<= 1e-3 rel-rms bf16) and, if the vLLM image runs, its goldens within the noise bands; greedy 64 tokens equal to vLLM on the short prompts | 4-5 |
| **Q2 Engine reference path (slow CUDA)** | the copied literal ops (`ops_*.cu`, `pf_*` not yet) specialised to the new dims, BF16 GEMM/GEMV (naive), FP8 PLE lookup, GDN with 2:1 heads, scaled FP8 KV, router/MoE for 256/8/512, MTP reference (`mtp_forward_ref`), bindings | per-layer teacher-forced diffs vs goldens inside the noise band for all 40 layers on 5 prompts; routing sets equal; PLE rows bit-exact; greedy 256 tokens identical to the Python reference (or vLLM) up to the noise rule | 5-6 |
| **Q3 Fast decode T = 1** | specialised copies of `fast_gemv*`, `fast_hc*`, `fast_gdn*` (with the 2-CTA-per-head fix), `fast_attn`, `fast_moe*` incl. BF16 shared-expert path, `fast_misc`, CUDA graph + PDL decode loop (`decode_fast.cpp`, `decode_ctx.cpp`) | bitwise identical to the Q2 reference path for logits (`gemv<1>` rows); bandwidth >= 85 % of B per kernel class; **>= 45 tok/s T = 1 at 128 ctx** (estimate 50) | 6-8 |
| **Q4 Prefill** | specialised `pf_gemm`, `pf_moe`, `pf_attn`, `pf_gdn`, BF16 prefill GEMM (new), chunked prefill driver, indexer top-k long-context copies | numerics inside the band vs Q2; **>= 4500 tok/s at 8K** (estimate 5000-6500); 128K cold prefill completes and matches goldens at 16K and 64K | 6-8 |
| **Q5 MTP speculative decoding** | drafter (BF16 MTP layer, optional MXFP8 weight-only dense / W4A16 experts requant), verify rows (`verify_rows.cpp`, `spec_kernels.cu`, `spec_commit.cu`) at the new dims, auto-K, optional `index_share_for_mtp_iteration`-style top-k reuse, optional draft-vocabulary `lm_head` subset | verify == greedy bitwise (32/32 partial-accept checks as Phase 6); alpha_1 within 1-2 pp of vLLM's; **>= 70 tok/s MTP on chat/code at 128 ctx** (estimate 75-95); distribution-exact sampling | 6-8 |
| **Q6 Server, tokenizer, template, parsers, deployment** | section 5: tokenizer-compat route + segment encoder port, template with `generation` extension, parsers checks, `model_type` dispatch, `compose.q4m.yml`, FakeEngine tests | conformance suites (`tests/server`, `tests/conformance`) pass for the new model on CPU with the FakeEngine; token-id parity gate of 5.1; live: OpenAI + Anthropic SDK smoke, Claude Code session on the box | 4-5 |
| **Q7 Optional / later** | FP8 KV default decision (acceptance study), PLE disk sidecar for 128 B rows, FP8 HC / `lm_head` byte opt-ins (KL-gated), context > 256K (1M positions), Radix checkpoint smoke test, GDN/draft tuning | each gated separately by KL < 1e-3 and the eval set as in Phase 4g/9 | open |

Sequencing note: Q1 can start immediately and does not need the GPU; Q3 and Q4 can run in parallel after Q2 (different files);
Q6 can run in parallel with Q3-Q5 against the FakeEngine.

## 7. Risks and unknowns

1. **Oracle availability (highest).** The vLLM `qwen4` image may not execute on sm_121 (kernels validated on GB300 only). Mitigation: Q0 decides in one day; fallback is the Python port, with weaker bit-exact claims. Pulling the image and stopping `dgxi` are owner decisions.
2. **FP8 KV semantics with real scales.** Whether Q is FP8 in that mode (`nvidia/qsa.py:630-640` requires "BF16 Q and K/V, or FP8-e4m3 Q and K/V"), and `--attention-config.indexer_kv_dtype fp8` (FP8 indexer keys, fp8 x fp8 scoring) are not settled by the main-branch source; the card serves with both. Our engine keeps raw/compressed indexer keys bf16 (`weights.hpp` `kv_fmt` comment); a different selection set under FP8 scoring is expected noise, but must be measured. Default to bf16 KV and bf16 indexer keys.
3. **Acceptance with FP8 KV** may fall sharply (seen with scale-1 FP8 on a related model, cause unknown); the MTP layer has no k/v scales in LIL (scale 1.0 assumed, to be confirmed in the image).
4. **GDN 32 v-heads on 48 SMs.** Mapping one block per head halves GDN SM utilisation; the fix changes the reduction order, so the bitwise contracts between decode, rows and prefill kernels must be rebuilt, not assumed.
5. **MoE shared expert in BF16** breaks the fused 11-slot structure; measure fused-slot versus separate-stream before committing (Q3). Expert tiles (INTER 512 gives 16 tiles of 32 rows instead of 20; down-proj K = 512) may hit lower bandwidth.
6. **BF16 paths are bandwidth-heavy**: HC 17 %, shared 6 %, `lm_head` 26 % of bytes; speed targets depend on the BF16 GEMV reaching the same efficiency as the existing BF16 HC kernels. FP8 opt-ins (Q7) are the lever.
7. **Config differences hidden by `expect<>`.** LIL `config.json` has no `ple_embedding_dtype`; the PLE format must be taken from `quantized_layers` (`quant_algo: FP8`). Radix and LIL differ in `weight_scale` dtype (F32 vs BF16) and in 4 linear formats; assert, do not guess.
8. **Tokenizer exactness.** compat route vs reference encoder differ for control strings in user text (documented by the model's own README); long-prompt cache (`encode_chat`) assumes splitting on `<|im_start|>` is token-exact, which also needs a re-check with the new template (the tokenizer's `<|im_start|>` handling is identical, but the segmentation rules differ).
9. **Template edge cases**: `preserve_thinking` default true (older turns' reasoning are re-rendered), conflict errors become 400s, tool-result re-ordering by id. A prefix-cache hit depends on the re-rendered history being byte-stable.
10. **PLE multipliers/offsets** come from the checkpoint buffers; the HF code path with `seed` is only a cross-check. Table row count (160,003,584) times 128 B exceeds 2^31 bytes: use `size_t` row offsets.
11. **Context above 256K** is out of scope for v1; the model advertises 1,048,576.
12. **Time-to-reference**: the checkpoint is downloading; Radix partial (about 25 GB) is not the target. Disk 128 GB free: LIL 42.5 GB + image 11 GB fits, a BF16 base checkpoint does not.
13. **Native NVFP4 KV** is what the Qwen base recipe advertises (`recipes/models/Qwen/Qwen4-35B-A3B.yaml`: "native NVFP4 K/V cache"); LIL's checkpoint declares FP8. Not planned.

## Appendix A. LIL tensor census (header bytes read via HTTP Range, `P` = `model.language_model.`)

124,417 tensors in 7 shards (shard 1: embed/lm_head/layers 0..., shards 4-7: the 128 PLE shards, 32 per file; shard 3 holds the 31 `mtp.*` tensors).

```
lm_head.weight BF16 [248320, 2048]
P.embed_tokens.weight BF16 [248320, 2048]
P.hyper_connection_mixer.{hc_norm [8192], input_mix_weight_down [256,8192], input_mix_weight_up [8192,256]} BF16
P.layers.{0..39}.{attn,mlp}_hyper_connection.{block_inject_weight.weight [4,8192], hc_norm.weight [8192], input_mix_weight_down.weight [256,8192], input_mix_weight_up.weight [8192,256]} BF16
P.layers.{GDN 30}.linear_attn.A_log BF16 [32]; dt_bias BF16 [32]; conv1d.weight BF16 [8192,1,4]; norm.weight BF16 [128]
P.layers.{GDN}.linear_attn.in_proj_a/in_proj_b.weight BF16 [32,2048]
P.layers.{GDN}.linear_attn.in_proj_qkv.weight F8_E4M3 [8192,2048]  + weight_scale U8 [8192,64]
P.layers.{GDN}.linear_attn.in_proj_z.weight F8_E4M3 [4096,2048]     + weight_scale U8 [4096,64]
P.layers.{GDN}.linear_attn.out_proj.weight F8_E4M3 [2048,4096]      + weight_scale U8 [2048,128]
P.layers.{3,7,...,39}.self_attn.q_proj.weight F8_E4M3 [8192,2048] + weight_scale U8 [8192,64]
P.layers.{QSA}.self_attn.{k_proj,v_proj}.weight F8_E4M3 [512,2048] + weight_scale U8 [512,64]; k_proj.k_scale F32 []; v_proj.v_scale F32 []
P.layers.{QSA}.self_attn.o_proj.weight F8_E4M3 [2048,4096] + weight_scale U8 [2048,128]
P.layers.{QSA}.self_attn.{q_norm,k_norm}.weight BF16 [256]
P.layers.{QSA}.self_attn.indexer.index_qk_proj.weight BF16 [640,2048]; q_layernorm, k_layernorm BF16 [128]
P.layers.N.mlp.gate.weight BF16 [256,2048]; mlp.shared_expert.{gate_proj,up_proj}.weight BF16 [512,2048]; down_proj BF16 [2048,512]; shared_expert_gate.weight BF16 [1,2048]
P.layers.N.mlp.experts.E.{gate_proj,up_proj}: weight U8 [512,1024]; weight_scale F8_E4M3 [512,128]; weight_scale_2 F32 []; input_scale F32 []   (E = 0..255, 10240 expert-layer pairs x 4)
P.layers.N.mlp.experts.E.down_proj: weight U8 [2048,256]; weight_scale F8_E4M3 [2048,32]; weight_scale_2 F32 []; input_scale F32 []
P.layers.1.ple.{key_proj [8192,2048], value_proj [2048,2048], conv1d [8192,1,4], norm_key/norm_query/norm_conv [8192]} BF16
P.layers.1.ple.ple_embedding.layer_multipliers I64 [3]; ngram_heads_offsets I64 [16]; ngram_heads_vocab_sizes I64 [16]
P.layers.1.ple.ple_embedding.ngram_embedding.shard_{0..127}.weight F8_E4M3 [1250028, 128]; ngram_embedding.weight_scale BF16 [1] (= 0.005126953)
mtp.fc_embedding.weight, mtp.fc_hidden.weight BF16 [2048,2048]; mtp.pre_fc_norm_embedding BF16 [2048]; mtp.pre_fc_norm_hidden BF16 [8192]
mtp.hyper_connection_mixer.* (no inject); mtp.layers.0.{attn,mlp}_hyper_connection.* BF16
mtp.layers.0.self_attn.{q_proj [8192,2048], k_proj,v_proj [512,2048], o_proj [2048,4096], q_norm,k_norm, indexer.*} BF16
mtp.layers.0.mlp.gate [256,2048], shared_expert.* , shared_expert_gate BF16
mtp.layers.0.mlp.experts.gate_up_proj BF16 [256,1024,2048]; experts.down_proj BF16 [256,2048,512]
model.visual.* 333 tensors (ignored)
```
k_scale by QSA layer (3,7,...,39): 0.01925, 0.01869, 0.02079, 0.02414, 0.04102, 0.02804, 0.03083, 0.02567, 0.02553, 0.02706.
v_scale: 0.01681, 0.02372, 0.19531, 0.09208, 0.13560, 0.18862, 0.18304, 0.08650, 0.06083, 0.04632.

Sizes: experts 16.88 GiB, other main 4.11 GiB, MTP 1.60 GiB, PLE 19.07 GiB, vision 0.83 GiB; quantisation config groups (`config.json` `quantization_config`):
`group_0` MXFP8 W8A8 (weights static, activations **dynamic**, group 32, 130 targets), `group_1` NVFP4 W4A4 (static, group 16, 40 `mlp.experts` targets),
the FP8 PLE entry in `quantized_layers`, `kv_cache_scheme` FP8 static (config) / `kv_cache_quant_algo FP8` (`hf_quant_config.json`), `quant_algo MIXED_PRECISION`.

## Appendix B. Serving flags of the card (LIL README)

`vllm/vllm-openai:qwen4 local-inference-lab/Qwen4-35B-A3B-NVFP4 --quantization modelopt_mixed --trust-remote-code --enable-prefix-caching --tensor-parallel-size 1 --max-model-len auto --disable-flashinfer-autotune --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'`, env `VLLM_USE_RUST_FRONTEND=1`.
Recommended sampling (Radix README, same base model): temperature 1.0, top_p 0.95, top_k 20, min_p 0.
