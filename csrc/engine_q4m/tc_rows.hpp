#pragma once
// TC1 (docs/qwen4_tc_stage1_plan.md): row-invariant tensor-core kernels for the main model's T = 1 decode and verify rows (T <= 8).
// Switch DGXI_TC_ROWS=1 (read once per process, default OFF). When on, the existing launchers (gemv, rgemv, hc_down / hc_up_mix,
// rhc_down / rhc_up_mix, moe_gate_up / moe_down_combine, rmoe_gate_up / rmoe_down_combine, the SH2 recompute) hand every call whose
// weights are registered main-model weights to these kernels; everything else (drafters, test seams with other weights) is unchanged.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "engine_q4m/fast.hpp"

namespace q4m {

struct TcSeg {
  const uint8_t* w;
  const uint8_t* sc;
  int rows;
  uint8_t fmt, epi;
  bf16* y;
  int ystride;
};
struct TcGemvP {
  TcSeg seg[4];
  int nseg = 0;
  int tile0[5] = {0, 0, 0, 0, 0};  // cumulative 16-row tiles
  int K = 2048, T = 1;
  const bf16* x = nullptr;
  int xstride = 2048;
  uint8_t pro = PRO_RAW;
  const bf16* z = nullptr;
  const bf16* gnorm_w = nullptr;
  float eps = 1e-6f;
  bf16* dbg_y = nullptr;
  const bf16* conv_w = nullptr;  // EPI_GDNCONV (T = 1)
  bf16* conv_state = nullptr;
  bf16* conv_out = nullptr;
  const bf16* Xres = nullptr;  // EPI_COMBINE: Xres / Xout [t * 8192 + s * 2048 + n], inj [t * 8 + s]
  const bf16* inj = nullptr;
  bf16* Xout = nullptr;
  float* am_val = nullptr;  // EPI_ARGMAX partials am_val[t * am_stride + block]
  int* am_idx = nullptr;
  int am_stride = 0;
  const int32_t* active = nullptr;
  const uint8_t* xc = nullptr;  // MXFP8 codes [T][K] + scales [T][K/32] of the rows (tc_quant_rows of x, or of the gated norm of x, z)
};
struct TcHcP {
  int T = 1;
  const bf16* X;
  const float* norm_w;
  float eps;
  const bf16 *down, *inject, *up;
  float* part;  // [T][4][260]
  float* rr;    // [T][4]
  bf16* bi;     // [T][2048]
  bf16* bi2 = nullptr;
  bf16* inj = nullptr;  // [T][8]
  bf16* dbg_xn = nullptr;
  bf16* dbg_lowrank = nullptr;
};
struct TcMoeP {
  int T = 1;
  bool t1 = false;  // T = 1 fast path: the union is the 8 ascending ids
  int maxu = 8;
  const bf16* bi;
  const bf16* rlog;
  int rlog_stride = 264;
  const int32_t* ids;
  const float* wts;
  const int32_t* u_exp;
  const uint32_t* u_mask;
  const int8_t* u_slot;  // [64][8]
  const int32_t* n_u;
  const uint8_t *w13, *s13, *w2, *s2;
  const float* qs;
  const bf16 *shg, *shu, *shd;
  bf16* hq;     // bf16 [T][9][512]
  uint8_t* hc;  // [T][8][256] NVFP4 codes of h requantised with the down input scale
  uint8_t* hs;  // [T][8][32] e4m3 block scales
  const bf16* Xm;
  const bf16* inj;
  bf16* Xout;
  bf16* moe_out = nullptr;
  bf16* dbg_shared = nullptr;
  bf16* dbg_routed = nullptr;
};

bool tc_rows_on();
// main-model weight registry (Engine at load): the switch applies to calls whose weights are registered
void tc_register(const void* p);
bool tc_registered(const void* p);
void tc_rows_warm();

int tc_gemv(const TcGemvP&, cudaStream_t);  // returns the number of blocks (= argmax partials); MXFP8 segments need p.xc
int tc_gemv_q(const TcGemvP&, cudaStream_t);  // tc_gemv with the MXFP8 codes made first (tc_quant_rows into the stream's scratch slot)
void tc_quant_rows(const TcGemvP&, uint8_t* xc, cudaStream_t);  // the codes of p.x (or its gated norm) for p.xc  // returns the number of blocks (= argmax partials)
void tc_hc_down(const TcHcP&, cudaStream_t);
void tc_hc_up(const TcHcP&, cudaStream_t);
void tc_moe_gate_up(const TcMoeP&, cudaStream_t);
void tc_moe_down(const TcMoeP&, cudaStream_t);
void tc_moe_set_nst(int gu, int dn);  // test hook: ring depths of the MoE kernels (default auto / 3); numerics do not depend on them

}  // namespace q4m
