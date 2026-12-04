#pragma once
// Q4 fast chunked prefill kernels for qwen4_moe (docs/qwen4_plan.md Q4). Written for H = 2048, 32 v-heads (2 per k-head), 16 q-heads (8 per kv head),
// 256 experts / top-8 / inter 512, BF16 shared expert, real FP8 KV scales. Everything takes device pointers and a stream; no host
// syncs and no allocation inside a call. The rounding points follow the Q2 reference path (csrc/engine_q4m/ops_*.cu), which is the oracle.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace q4m {
using bf16 = __nv_bfloat16;

// ---- dense tensor-core GEMM (pf_q4m_gemm.cu): C[M][N] = A[M][K] * W[N][K]^T, W in checkpoint layout (row-major, k contiguous)
enum : uint8_t { PGA_BF16 = 0, PGA_E4M3 = 1 };
enum : uint8_t { PGE_STORE, PGE_SILU4, PGE_COMBINE, PGE_HCMIX, PGE_SWIGLU_BF, PGE_COMBINE_ST };  // COMBINE_ST: COMBINE through a staged tile (same bits)
enum : uint8_t { PGW_BF16 = 0, PGW_MXFP8 = 1, PGW_NVFP4 = 2 };

struct PgSeg {
  const uint8_t* w = nullptr;   // [rows][K * bytes/elem]
  const uint8_t* sc = nullptr;  // MXFP8 ue8m0 [rows][K/32]; null for BF16
  int rows = 0;
  uint8_t wfmt = PGW_BF16;
  uint8_t silu4 = 0;  // STORE: y = bf16(silu(f32(bf16(acc))/4)) (HC low-rank)
  float ws2 = 1.f;
  bf16* y = nullptr;  // segment-local output [M][ldy]
  int ldy = 0;
};

struct PgParams {
  int M = 0, K = 0;
  uint8_t afmt = PGA_BF16;
  const void* a = nullptr;      // bf16 rows, or e4m3 bytes
  int lda = 0;                  // elements (bf16) / bytes (e4m3) between rows
  const uint8_t* as = nullptr;  // ue8m0 [M][ldas] (ldas = K/32, a multiple of 16), E4M3 only
  int ldas = 0;
  PgSeg seg[4];
  int nseg = 0;
  int col0[5] = {0, 0, 0, 0, 0};
  uint8_t epi = PGE_STORE;
  int split_k = 1;        // 1 or 4 (STORE / SILU4 only); fixed per call site
  float* part = nullptr;  // split-K partials f32 [split][M][col0[nseg]]
  // COMBINE (single segment, N = 2048): y = bf16(acc); Xout[t][s*2048+n] = bf16(Xres + y * 2 sigmoid(inj[t][s] / 4))
  const bf16* Xres = nullptr;
  const bf16* inj = nullptr;
  bf16* Xout = nullptr;
  // HCMIX (up GEMM, single segment N = 8192, K = 256): bi = hc gate mix of xn; optional MXFP8 bytes of bi
  const bf16* xn = nullptr;
  bf16* bi = nullptr;      // [M][2048]
  uint8_t* biq = nullptr;  // [M][2048]
  uint8_t* bis = nullptr;  // [M][ldbis] ue8m0
  int ldbis = 0;
  int mix_mode = 0;
  int bm = 0;              // PF4: 0 = auto (64 for small grids, else 128), 64 / 128 = forced CTA row tile; per-row results do not depend on it
  bf16* gdbg = nullptr;
  // SWIGLU_BF (segments {gate, up}, N = 1024, K = 2048, bf16 A): h = bf16(bf16(silu(g)) * u) -> hbf [M][ldhbf]
  bf16* hbf = nullptr;
  int ldhbf = 512;
};
void pg_gemm(const PgParams&, cudaStream_t);
void pg_set_combine_staged(bool on);  // default on; off = the scalar-epilogue COMBINE (A/B and bit-identity checks; env DGXI_Q4_COMBINE_SCALAR=1)
// xq[T][K] e4m3, xs[T][ldxs] ue8m0
void mxfp8_quant_rows(const bf16* x, int ldx, int T, int K, uint8_t* xq, uint8_t* xs, int ldxs, cudaStream_t);

// ---- routed experts (pf_q4m_moe.cu)
constexpr int PF_NE = 256, PF_TOPK = 8;
struct PfMoeBufs {
  int32_t *vals_in, *keys_out, *vals_out, *inv;  // [n], n = T * 8
  int32_t* seg_off;                               // [257]
  int32_t *tile_e, *tile_r0, *tile_rows;          // [n/64 + 512]
  int32_t* ntiles;
  void* cub_tmp;
  size_t cub_tmp_bytes;
  uint8_t *a4q, *a4s;  // [n][1024], [n][128]
  uint8_t *h4q, *h4s;  // [n][256], [n][32]
  bf16* y;             // [n][2048], slot-major (row t*8+j)
  int bm = 64;
};
void pf_moe_force_bm(int bm);
size_t pf_moe_route_tmp_bytes(int max_n);
void pf_moe_route(const int32_t* ids, int n, PfMoeBufs&, cudaStream_t);
void pf_moe_quant_a4(const bf16* bi, const int32_t* ids, const float* in_scale /*f32[256][3]*/, int T, PfMoeBufs&, cudaStream_t);
struct PfMoeW {
  const uint8_t *w13, *s13, *w2, *s2;
  const float *ws2, *in_scale;  // f32[256][3] (device)
};
void pg_moe_gemm_w13(const PfMoeW&, PfMoeBufs&, int n, int up_which, int h_mode, cudaStream_t s);
void pg_moe_gemm_w2(const PfMoeW&, PfMoeBufs&, int n, cudaStream_t s);
struct PfFinalize {
  const bf16* y;      // [T*8][2048]
  const float* wts;   // [T][8]
  const int32_t* ids;  // [T][8]
  const bf16* sd;     // shared down output [T][2048]
  const bf16* sgl;    // shared gate logit [T]
  const bf16* Xm;     // [T][8192]
  const bf16* inj;    // [T][4]
  bf16* Xout;         // [T][8192]
  bf16* moe_out;      // optional [T][2048] (bf16 of the deferred routed + gate * shared)
  bf16* routed_out;   // optional [T][2048]
};
void pf_moe_finalize(const PfFinalize&, int T, cudaStream_t);

// ---- GDN (pf_q4m_gdn.cu)
// conv: qkv rows [T][ldq] (first 8192 columns), hist bf16 [3][8192] in/out (updated), out [T][8192]. Each bf16 product rounded (Q2).
void pf_gdn_conv(const bf16* qkv, int ldq, const bf16* w, bf16* hist, int T, bf16* out, cudaStream_t);
// l2norm q, k of the conv output -> ql, kl bf16 [T][2048]; glog = -exp(A_log) softplus(a + dt_bias), beta = sigmoid(b), f32 [T][32]
void pf_gdn_prep(const bf16* conv, const bf16* ba /*[T][64] = b|a*/, const float* A_log, const float* dt_bias, int T, bf16* ql,
                 bf16* kl, float* glog, float* beta, cudaStream_t);
// chunked gated delta rule on tensor cores (32 v-heads, k-head = h / 2). S f32 [32][128 k][128 v] (the Q2 layout) in / out.
void pf_gdn_chunk(const bf16* ql, const bf16* kl, const bf16* conv, const float* glog, const float* beta, float* S, int T, int prec,
                  bf16* core, cudaStream_t s);
// gated RMSNorm (Q2 gdn_gate_norm arithmetic) then MXFP8 quantisation of the bf16 result: oq [T][4096], os [T][ldos]; out optional bf16.
void pf_gated_rmsnorm_mx(const bf16* o, const bf16* z, int ldz, const bf16* w128, int T, float eps, bf16* out, uint8_t* oq,
                         uint8_t* os, int ldos, cudaStream_t s);

// ---- QSA (pf_q4m_attn.cu, pf_q4m_select*.cu)
struct LongSel {
  float* score = nullptr;  // f32 [rows][ld]
  int ld = 0;
  int rows = 0;
  int max_nb = 0;
};
// LX: select for one decode / verify row at the device position *pos_dev for rows with >= min_nb blocks (else no-op); ws = pf_dec_ws_bytes(max_seq)
// bytes of device memory (f32 scores, then an int counter).
void pf_qsa_select_dec_long(const bf16* iqq, const bf16* ck, const int* pos_dev, int max_seq, int min_nb, float* ws, int32_t* sel, cudaStream_t s);
// QS: rows r = 0..T-1 at positions *pos_dev + r (clamped to max_seq - 1), scores at score + r * ld, counter nsparse; rows with < 513 blocks are left alone.
void pf_qsa_select_dec_rows(const float* score, int ld, const int* pos_dev, int T, int max_seq, int32_t* sel, int* nsparse, cudaStream_t s);
void pf_qsa_select_dec_rows_ctl(const float* score, int ld, const int* pos_dev, int pos_stride, int rows, int max_seq, int32_t* sel, int* nsparse, cudaStream_t s);  // QB: row r at pos_dev[r * pos_stride]
int pf_dec_ws_ld(int max_seq);
size_t pf_dec_ws_bytes(int max_seq);
// Row-wise top-512 block selection for tokens pos0 .. pos0 + T - 1: sel [T][2052] token ids (qsa_select.cuh layout).
void pf_qsa_select_rows(const bf16* iq /*[T][512]*/, const bf16* ck, int pos0, int T, int32_t* sel, int* nsparse, cudaStream_t s,
                        const LongSel* lw, int long_min_nb);
// q [T][4096] (rope'd, e4m3-rounded when fp8), gate [T][4096], kc / vc [max_seq][2][256] (bf16 or e4m3 when fp8), sel from select.
// kscale / vscale: the layer's FP8 KV scales (1 for bf16). Writes oq [T][4096] / os [T][ldos] (MXFP8 of the o_proj input), o_out optional.
void pf_attn_set_psplit(bool v);
void pf_attn_prefill(const bf16* q, const bf16* gate, const void* kc, const void* vc, const int32_t* sel, int pos0, int T, bool fp8,
                     float kscale, float vscale, bf16* o_out, uint8_t* oq, uint8_t* os, int ldos, cudaStream_t s);
// QSA preparation from the projections qg [T][8192] (q|gate per head), kk, vv [T][512], iqk [T][640]: q_norm / k_norm / indexer norms,
// rope (positions pos0 + t), gate split, KV store (bf16 or e4m3 with scales), raw indexer key store. Outputs q, gate [T][4096], iq [T][512].
struct PfQsaPrep {
  const bf16 *qg, *kk, *vv, *iqk;
  int ldq, ldk, ldv, ldi;
  const bf16 *q_norm, *k_norm, *iq_norm;
  const float* rope_cs;  // f32 [max_seq][2][32] (cos, sin) as Q2 rope_kernel
  int pos0, T;
  float eps;
  bool fp8;
  float kscale, vscale;
  void *kc, *vc;
  bf16* rawc;
  bf16 *q, *gate, *iq;
};
void pf_qsa_prepare(const PfQsaPrep&, cudaStream_t);
// compressed keys of blocks [b0, b1): mean of 4 raw keys -> bf16, RMSNorm (1 + w), rope at the first position of the group.
void pf_qsa_compress(const bf16* rawc, const bf16* ik_norm, const float* rope_cs, int b0, int b1, float eps, bf16* ck, cudaStream_t);
void pf_rope_table(int max_seq, float* cs, cudaStream_t);  // f32 [max_seq][64]: cos[32], sin[32] with the Q2 rope_kernel arithmetic

// ---- misc (pf_q4m_misc.cu)
void pf_hc_norm(const bf16* x, const float* w4H, int T, float eps, bf16* xn, cudaStream_t);
}  // namespace q4m
