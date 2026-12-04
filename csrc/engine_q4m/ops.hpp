#pragma once
// q4m reference ops (docs/qwen4_plan.md Q2): naive, literal CUDA kernels specialised to qwen4_moe dimensions. Everything runs on the
// legacy default stream; callers synchronise. Numerics follow tools/q4m_ref/ref_forward.py (fp32 math, explicit bf16 roundings).
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace q4m {
using bf16 = __nv_bfloat16;

constexpr int H = 2048, S = 4, H4 = 8192, LOWRANK = 256, NE = 256, TOPK = 8, INTER = 512, VOCAB = 248320;
constexpr int GDN_C = 8192, GDN_NV = 32, GDN_NK = 16, GDN_D = 128;
constexpr int NQ = 16, NKV = 2, HD = 256, ROT = 64, IDX_H = 4, IDX_D = 128, IDX_G = 4, IDX_BUDGET_BLOCKS = 512;

// ---- dense
void gemm_bf16(const bf16* x, int M, const bf16* w, int N, int K, bf16* y);  // y[M,N] = x[M,K] w[N,K]^T, fp32 accumulate, bf16 out
void gemm_mxfp8(const bf16* x, int M, const uint8_t* w, const uint8_t* sc, int N, int K, bf16* y);  // x already qdq'd; weights e4m3 * 2^(s-127)
void mx_qdq(const bf16* x, long rows, int K, bf16* y);  // MXFP8 activation quantise-dequantise (block 32)
void embed_streams(const bf16* E, const int64_t* ids, int T, bf16* X);  // X[T][4H] = embed repeated for every stream
void gather_embed(const bf16* E, const int64_t* ids, int T, bf16* e);
// (1 + w) RMSNorm as `y = x*rsqrt(mean+eps); y += y*w`; per (token, head) of D elements. x addr = x + t*tin + h*hin
void rms_gemma(const bf16* x, int T, int heads, int D, long tin, long hin, bf16* y, long tout, long hout, const bf16* wb,
               const float* wf, bool per_head_w, float eps);
void rope(bf16* x, int T, int heads, long tstride, long hstride, int pos0, int pos_stride);
// ---- hyperconnection
void hc_silu_low(const bf16* d, long n, bf16* low);
void hc_block(const bf16* g, const bf16* xn, int T, bf16* blk);
void hc_combine(const bf16* X, const bf16* out, const bf16* inj, int T, bf16* Xo);
void hc_combine_moe(const bf16* X, const bf16* routed, const bf16* shared, const bf16* gl, const bf16* inj, int T, bf16* Xo, bf16* moe_out);
void mtp_merge(const bf16* h, const bf16* e, int T, bf16* X);
// ---- GDN
void gdn_conv(const bf16* qkv, const bf16* hist, const bf16* w, int T, bf16* out, bf16* new_hist);
void gdn_rec(const bf16* conv, const bf16* a, const bf16* b, const float* A_log, const float* dt_bias, float* state, int T, bf16* core);
void gdn_gate_norm(const bf16* core, const bf16* z, const bf16* nw, int T, float eps, bf16* y);
// ---- QSA
void split_gate(const bf16* qg, int T, bf16* gate);  // gate[T,16,256] from qg[T,16,512]
void kv_store(const bf16* k, const bf16* v, const bf16* iq, int T, int pos0, bool fp8, float ks, float vs, void* kc, void* vc, bf16* rawc);
void idx_pool(const bf16* rawc, int nb, bf16* kb);  // mean of groups of 4 raw keys
void idx_scores(const bf16* iqq, int tq, int pos0, const bf16* kb, int nb, float* sc);
void idx_select(const float* sc, int tq, int pos0, int nb, uint8_t* sel);
void attn_scores(const bf16* q, int tq, int pos0, const void* kc, const uint8_t* sel, int nb, int Tk, float scale, bool fp8, float* scores);
void attn_softmax(float* scores, int rows, int Tk);
void attn_pv(const float* p, int tq, int Tk, const void* vc, bool fp8, float vs, const bf16* gate, bf16* o);
// ---- MoE
void router_topk(const bf16* logits, int T, int32_t* ids, float* w);
void gather_rows(const bf16* x, const int32_t* rows, int R, int K, bf16* out);
void nvfp4_quant(const bf16* x, const int32_t* rows, int R, int K, float gs, uint8_t* codes, uint8_t* sc);
void fp4_gemm_mma(const uint8_t* A, const uint8_t* As, int R, const uint8_t* W, const uint8_t* Ws, int N, int K, float alpha, bf16* y);
void fp4_gemm_emu(const uint8_t* A, const uint8_t* As, int R, const uint8_t* W, const uint8_t* Ws, int N, int K, float alpha, bf16* y);
void moe_act(const bf16* y, int R, bf16* h);  // h = bf16(silu(g) * u), g = y[:, :512], u = y[:, 512:]
void moe_accum(const bf16* o, const int32_t* rows, const float* w, int R, float* acc);
void f32_to_bf16(const float* x, long n, bf16* y);
void shared_act(const bf16* g, const bf16* u, long n, bf16* h);  // bf16(bf16(silu(g)) * u)
// ---- PLE
void ple_lookup(const uint8_t* table, const int64_t* gid, int n, float scale, bf16* out);
void ple_gate(const bf16* key_n, const bf16* q_n, const bf16* value, int T, bf16* gv);
void ple_conv(const bf16* gv, const bf16* gvn, const bf16* hist, const bf16* w, const bf16* X, int T, bf16* out_delta, bf16* Xo, bf16* new_hist);

}  // namespace q4m
