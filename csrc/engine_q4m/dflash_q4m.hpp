#pragma once
// S2 (docs/qwen4_dflash_plan.md): DFlash2 block drafter kernels (BF16 activations; weights BF16 or W8A16 FP8). New code, duplicated and specialised; nothing of the existing engine is shared except
// the helpers it includes. Dimensions are those of the checkpoint RadixArk/Qwen4-35B-A3B-Dflash2 (hidden 2048, 5 layers, 16 / 2 heads of 128, MLP 6144,
// 5 taps, selector rank 256 / top-16). Every launcher is allocation free and host-sync free (CUDA-graph capturable); positions are read from the device
// (SpecDev.pos) so that one graph serves every cycle.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "engine_q4m/ops.hpp"

namespace q4m {

constexpr int DF_L = 5, DF_H = 2048, DF_NH = 16, DF_NKV = 2, DF_HD = 128, DF_INTER = 6144;
constexpr int DF_RING = 2056;          // ring slots per layer: position mod 2056 (window 2048 + 8 query rows)
constexpr int DF_WIN = 2048;           // sliding window
constexpr int DF_TAPS = 5, DF_KTAP = DF_TAPS * DF_H;  // fc input width 10240
constexpr int DF_QKV = DF_NH * DF_HD + 2 * DF_NKV * DF_HD;  // 2560: q 2048, k 256, v 256
constexpr int DF_RANK = 256, DF_KSEL = 16;
constexpr int DF_MAXQ = 8;             // query rows (k + 1 <= 8)
constexpr int DF_NCH = 17;             // attention key chunks of 128 (2048 + 7 + 1 keys)
constexpr int DF_CTXMAX = 2048;        // context rows of one context step (prefill: the last 2048 prompt rows)
constexpr int DF_TOPCH = 2048;         // positions per chunk of the top-16 first stage
constexpr int DF_MASK_TOKEN = 248077;  // <|MASK|>

struct DfLayerW {
  const bf16 *wqkv, *wo, *wgu, *wdown;  // [2560][2048], [2048][2048], [12288][2048] (gate rows then up rows), [2048][6144]; with fp8 weights: e4m3 bytes (same shapes)
  const uint8_t *fgu = nullptr, *fsgu = nullptr, *fdown = nullptr, *fsdown = nullptr;  // DQ (DGXI_DF_MLP_FP4): NVFP4 weight-only MLP: codes [N][K / 2], e4m3 scales per 16 k [N][K / 16] (null = off)
  float gsgu = 0.f, gsdown = 0.f;               // DQ: the matrices' global scales
  const uint8_t *sqkv, *so, *sgu, *sdown;  // fp8 weights: ue8m0 block scales [N][K/32] (null = BF16 weights)
  const bf16 *attn_kp, *mlp_kp;         // kernel_projection [512][2048]
  const bf16 *attn_base, *mlp_base;     // base_kernel [2 sides][2 taps][2048]
  const bf16 *in_ln, *post_ln, *qn, *kn;
};
struct DfWeights {
  DfLayerW L[DF_L];
  const bf16 *fc, *hidden_norm, *norm, *sel_hp, *pred, *succ;  // fc [2048][10240]; selector hidden_projection [256][2048]; codebooks [248320][256]
  const bf16* wkv;  // context K/V of the 5 layers fused: [2560][2048] = per layer k rows (256) then v rows (256)
  const uint8_t *sfc, *swkv;  // fp8 weights: scales of fc / wkv (null = BF16)
};

// ------------------------------------------------------------------------------------------------------------------ GEMV
// y[m][n] = bf16(sum_k x[m][k] w[n][k]), m < M (any M; groups of 4 / 8 rows share every weight read), w [N][K] bf16, K a multiple of 256. The activation row may
// come from up to 5 segments of kseg columns each (x[j] + m * xs). (The SwiGLU input is precomputed by df_swiglu_kernel, K1 fix 1.)
struct DfGemvArgs {
  const bf16* w = nullptr;
  const uint8_t* sc4 = nullptr;  // DQ: != null: w holds NVFP4 codes [N][K / 2] with e4m3 scales sc4 [N][K / 16] and the global scale gs (K a multiple of 1024, K <= 6144)
  float gs = 1.f;
  const uint8_t* sc = nullptr;  // != null: w holds e4m3 bytes [N][K] with ue8m0 scales sc [N][K / 32] (K a multiple of 512)
  int N = 0, K = 0, M = 1;
  const bf16* x[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
  int kseg = 0, xs = 0;
  bf16* y = nullptr;
  int ys = 0;
};
void df_gemv(const DfGemvArgs&, cudaStream_t);
// K1.1: in place h = bf16(silu(gate) * up) over rows of [gate (DF_INTER) | up (DF_INTER)], h overwrites the gate half
void df_swiglu(bf16* gu, int rows, cudaStream_t);
// MXFP8 (e4m3, one ue8m0 scale per 32 k, the scale chosen so that the block maximum fits 448) quantisation of bf16 weights [N][K] (the drafter's W8A16 option)
void df_quantize(const bf16* w, long nrows, int K, uint8_t* q, uint8_t* sc, cudaStream_t);

// ------------------------------------------------------------------------------------------------------------------ small kernels
// out = bf16(rmsnorm(v) * w), v = res_in ? bf16(h + res_in) : h; res_out (nullable) = v. Rows of 2048, one block per row.
void df_rmsnorm(const bf16* h, const bf16* res_in, bf16* res_out, const bf16* w, bf16* out, int rows, float eps, cudaStream_t);
// X[r] = embedding row of tok_ptr[0] (r = 0) / of the <|MASK|> token (r >= 1)
void df_embed_q(const bf16* E, const int32_t* tok_ptr, bf16* X, int rows, cudaStream_t);
// grouped conv (DFlash2): out[r][c] = (b0[c] + d0[r][c/16]) x[r][c] + (r > 0 ? (b1[c] + d1[r][c/16]) x[r-1][c] : 0). coef rows [512] (side, tap, 128 groups);
// base = base_kernel of the conv ([2 sides][2 taps][2048]).
void df_conv(const bf16* x, const bf16* coef, const bf16* base, int side, bf16* out, int rows, cudaStream_t);
// q / k RMSNorm per head + NeoX RoPE (+ K / V ring store). Context mode: rows [M][in_stride], layers 5 (blockIdx.z), columns layer * 512 (k 256, v 256), no q.
// Query mode: one layer, columns q 0, k 2048, v 2304 of the qkv row; q written to qout [rows][16][128].
struct DfRopeArgs {
  const bf16* in = nullptr;
  int in_stride = 0, rows = 0;
  int layers = 1, layer_cols = 0;  // context mode: 5 layers, 512 columns each (k at +0, v at +256); query mode: 1 layer, k at 2048, v at 2304
  int q_cols = -1;                 // query mode: column of the q heads (0), -1 = none
  int k_col = 0, v_col = 0;
  const bf16* qn = nullptr;        // q_norm weight (query mode)
  const bf16* kn[DF_L] = {nullptr, nullptr, nullptr, nullptr, nullptr};
  bf16* qout = nullptr;
  bf16* kring = nullptr;           // layer 0 base; layer l at + l * ring_stride (elements); [RING][2][128]
  bf16* vring = nullptr;
  long ring_stride = 0;
  const int32_t* posp = nullptr;   // device: position of row 0
  int pos_bias = 0;
  float eps = 1e-6f;
  int rope_bf16 = 0;               // 1: cos / sin rounded to bf16 (vLLM's cache dtype)
};
void df_rope_store(const DfRopeArgs&, cudaStream_t);
// attention of the query rows against the K / V ring of one layer (causal, window 2048); partial results in part_acc [2][17][64][128] f32, part_ml [2][17][64][2]
struct DfAttnArgs {
  const bf16* q = nullptr;     // [rows][16][128]
  const bf16* kring = nullptr; // layer base
  const bf16* vring = nullptr;
  const int32_t* posp = nullptr;
  int rows = 0;
  float* part_acc = nullptr;
  float* part_ml = nullptr;
  bf16* out = nullptr;         // [rows][2048]
};
void df_attn(const DfAttnArgs&, cudaStream_t);
void df_attn_setup();  // opt-in to the dynamic shared memory of the partial kernel (once)
// top-16 of rows of logits [rows][nd] (bf16): first stage per chunk of 2048 positions, merge per row -> token ids (map or identity) and logits (f32)
void df_top16_part(const bf16* logits, int nd, int rows, float* pval, int32_t* ppos, cudaStream_t);
void df_top16_merge(const float* pval, const int32_t* ppos, int nch, const int32_t* map, int rows, int32_t* cand_tok, float* cand_val, cudaStream_t);
// selector walk (greedy): g [rows][256] bf16 (hidden_projection of the sampled rows); writes draft[0..rows) / conf / n_prod into the SpecDev at `dev`
// (draft, conf, n_prod are at the offsets given by the caller through plain pointers) and the realised score rows [rows][16] + chosen index [rows]
struct DfWalkArgs {
  const bf16 *pred = nullptr, *succ = nullptr, *g = nullptr;
  const int32_t* cand_tok = nullptr;
  const float* cand_val = nullptr;
  const int32_t* anchor_ptr = nullptr;  // device: the anchor (pending) token
  int rows = 0;
  int32_t* draft = nullptr;  // SpecDev.draft
  float* conf = nullptr;     // SpecDev.conf
  int32_t* n_prod = nullptr;
  float* scores = nullptr;   // [rows][16]
  int32_t* idx = nullptr;    // [rows]
};
void df_walk(const DfWalkArgs&, cudaStream_t);
// prefill tap: rows of one tap (bi [T][2048], rows pos0 .. pos0 + T) into the tap ring [2048][10240] at column tap * 2048 (only the last 2048 rows of the chunk)
void df_tapcopy(const bf16* bi, int T, int pos0, int tap, bf16* ring, cudaStream_t);

}  // namespace q4m
