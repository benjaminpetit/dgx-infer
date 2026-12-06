# Plan: image input for Qwen4-35B-A3B (qwen4_moe), phase V

Scope: still images only (no video). `csrc/engine_q4m` (module `_dgxi_q4m`) and `server/*_q4m.py`
(shared server files change only behind q4m hooks). Results: `docs/qwen4_results.md`, section V.

## 1. Reference facts (read from the vLLM image `vllm/vllm-openai:qwen4-arm64-cu132`; sources saved in `third_party/ref_qwen4/vllm_image/vision/`)

| Item | Reference behaviour | Source |
|---|---|---|
| Model class | `Qwen4MoeForConditionalGeneration` -> `Qwen4ExpForConditionalGeneration` (`Qwen3_5ForConditionalGeneration` -> `Qwen3VLForConditionalGeneration`) | `vllm/model_executor/models/registry.py:646`, `vllm/models/qwen4_exp/nvidia/model.py:1056-1260` |
| Vision tower | `Qwen3_VisionTransformer`: Conv3d patch embed (2x16x16, bias) == a 1536 -> 1152 linear; bilinear interpolation of the 48x48 `pos_embed` (weights rounded to bf16, order 00,01,10,11), in 2x2 merge order; 27 blocks `x += attn(LN1(x)); x += fc2(gelu_tanh(fc1(LN2(x))))`, 16 heads x 72, qkv bias, 2D rope on q and k over the whole head (36 pairs (i, i + 36): pairs 0..17 use the patch row, 18..35 the column, 18 frequencies each, theta 10000, neox, bf16 arithmetic); merger `LN(x)` -> group 4 patches (4608) -> fc1 -> GELU (exact erf) -> fc2 (2048). LayerNorm eps = `text_config.rms_norm_eps`. No deepstack | `vllm/model_executor/models/qwen3_vl.py:386-915` |
| Input norm | identity on the device (`mm_device_do_normalize` off): the processor rescales and normalises on the CPU | `vllm/model_executor/layers/fusion/mm_input_norm.py:394` |
| Processor | `Qwen4VLProcessor` (checkpoint) + `Qwen2VLImageProcessor` (torchvision backend): smart_resize (factor 32, min 65536, max 16777216 pixels), bicubic antialias on uint8, rescale 1/255, mean / std 0.5, frames duplicated to temporal 2, patchify in 2x2 merge order; tokens = t*h*w/4; the single `<|image_pad|>` of the template is expanded in token space | `processing_qwen4.py`, `transformers/models/qwen2_vl/image_processing_qwen2_vl.py` |
| Embedding merge | image rows of `inputs_embeds` take the vision features (`_merge_multimodal_embeddings`), every HC stream gets the same row as for text | `qwen3_vl.py:2898` |
| mRoPE | text rows `(p, p, p)`; an image of grid `gh x gw` (after the merge) at position `st`: `(st, st + row, st + col)`; the next text position is `st + max(gh, gw)`; decode positions are `row + delta`, `delta = max_pos + 1 - len`. Interleaved sections [11, 11, 10]: frequency `i` uses component `i % 3` (t, h, w) | `qwen3_vl.py:2682-2735`, `rotary_embedding/mrope.py`, `v1/worker/gpu/mm/rope.py` |
| QSA with mRoPE | selection and causality use the logical row; rope uses the 3D position; a compressed indexer key gets the rope of the 3D position of the first key of its group | `vllm/models/qwen4_exp/nvidia/qsa_indexer.py:262-390` |
| PLE n-gram | `requires_raw_input_tokens`: the hash context is the raw token ids, so an image row hashes `<|image_pad|>` (248056) like any token | `nvidia/model_state.py:71-123`, `v1/worker/gpu/model_runner.py:2124` |
| MTP drafter | `Qwen4ExpMTP` does not declare `supports_multimodal_embeddings`: the drafter gets text-only inputs, i.e. `embed_tokens[<|image_pad|>]` for image rows, and the target's positions | `v1/worker/gpu/spec_decode/speculator.py:321-331`, `nvidia/mtp.py` |

## 2. Design

**Server (CPU)**, `server/vision_q4m.py` + q4m hooks in the three APIs:
image decode as vLLM's media loader, the processor's resize / normalise / patchify re-implemented on the same torch ops (gate: bit-exact
against the reference processor), template renders `<|vision_start|><|image_pad|><|vision_end|>` per image and the pad is expanded in token space.
Each image goes to the engine as `(offset, grid_h, grid_w, key, pixels f32 [gh*gw][1536])`; `key` = 64 bits of a hash of the pixel values and the grid.

**Engine**:
1. `vis_q4m.{hpp,cu,cpp}`: BF16 tower on the GPU (tensor-core GEMM copied from `pf_q4m_gemm.cu`'s BF16 path with bias / activation epilogues,
   attention as GEMMs per head with a chunked query axis so that a 16K-token image stays bounded in memory), run in slices so the Runner can
   interleave decode rounds of other slots.
2. Injection: `pf_chunk_begin` overwrites the image rows of the embedded chunk with the features (all 4 streams).
3. mRoPE: a per-sequence rope table (`[T][64]`, built from the per-row 3D positions) replaces the global table in the prefill and drafter-prefill kernels and
   in the compressed-key builds; decode rows are text, so they use `pos + rope_off` (`FastCtl.pad` / `SpecDev.pad`, 0 for text-only sequences: same bits as before).
4. PLE and the drafter keep reading the true token ids (reference behaviour, table above).
5. Prefix cache: inside the Runner the ids of image rows (and of the `<|vision_start|>` before them) are replaced by synthetic negative ids derived from
   the image key and the row index, so the existing id-keyed cache distinguishes images without any change; the engine maps them back.
6. Runner: vision encode runs on the worker after the cache lookup (only images with rows at or after the restore point), sliced with `yield_decode`.
7. Images with `logprobs` (slow path): refused (400).

## 3. Gates

Preprocessing bit-exact (pixel values, grid, token count) vs the reference processor; tower output vs vLLM's (hooked, small images, chunked) in a
noise band; teacher-forced band on image prompts vs vLLM cutlass with vLLM auto as the band; VQA sanity set ours vs vLLM; exactness
(spec == fast, restore == cold, per-sequence greedy == solo with mixed neighbours, text gates unchanged); speed (encode ms, TTFT, decode tok/s).
Thresholds are fixed before measuring: tower cos >= 0.999 and rel-rms <= 2e-2 per image (or inside vLLM's own run-to-run / backend spread when that is larger);
TF band: ours within the cutlass-vs-auto spread + 0.01 top-1 / + 0.02 mean |dlp|; VQA: ours >= vLLM - 2 answers on the set.
