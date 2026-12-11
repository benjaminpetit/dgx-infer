#pragma once
// TC1 (docs/qwen4_tc_stage1_plan.md): row-invariant tensor-core kernels of the main model, T = 1..16 activation rows as the MMA N columns (TC2: one or two n8 tiles).
// Device code only; included by tc_rows.cu (the engine; the bench links tc_rows.cu and calls its launchers).
//
// Same arithmetic as the prototype (docs/qwen4_tc_rows_proto.md, RN mode), but the weights are read in their CHECKPOINT layout (no repacked
// copy). Weight tiles stream through a per-warp cp.async ring: one "group" = 16 rows x 128 bytes (4 k steps of 32 bytes: nvf4 k64, mxf8 k32,
// bf16 k16) + the rows' block scales of those steps; each cp.async instruction covers 4 rows x 128 B (whole lines), and ldmatrix.x4 turns a
// k step into the m16 A fragment {row g / g + 8, bytes 4q / 16 + 4q} -- exactly the fragment of the prototype's load-time repack, so every MMA
// sees the same operands in the same order: the outputs are bitwise the prototype's (checked by tc_rows_bench section eng).
//
// Row invariance: a row's result depends only on its own column (instruction property: prototype 2.1, TC1 probe for A rows) and the
// per-element k order (k steps in order, a fixed split-K summed in warp order) is the same for every T; T = 1..8 run the same one-tile instantiation, T = 9..16 the two-tile one (a column is the same MMA sequence).
// RN accumulation: every MMA starts from C = 0 and its partial is added with an IEEE add.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cstdint>
#include <type_traits>

#include "engine_q4m/fast_common.cuh"
#include "engine_q4m/mma_sm121.cuh"
#include "engine_q4m/pdl.cuh"
#include "engine_q4m/tc_rows.hpp"

namespace q4m {
namespace tck {

constexpr int NSL = TOPK + 1;
constexpr int NRH = LOWRANK + 4;  // HC down rows: 256 low-rank + 4 inject

__device__ __forceinline__ uint32_t ld32(const uint8_t* p) { return __ldg(reinterpret_cast<const unsigned*>(p)); }
__device__ __forceinline__ uint32_t ls32(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }
__device__ __forceinline__ void acc4(float c[4], const float t[4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) c[i] = __fadd_rn(c[i], t[i]);
}
__device__ __forceinline__ void mbf(float c[4], const uint32_t a[4], const uint32_t b[2]) {
  float t[4] = {0.f, 0.f, 0.f, 0.f};
  mma::mma_bf16_16816(t, a, b);
  acc4(c, t);
}
__device__ __forceinline__ void mnv(float c[4], const uint32_t a[4], const uint32_t b[2], uint32_t sfa, uint32_t sfb) {
  float t[4] = {0.f, 0.f, 0.f, 0.f};
  mma::mma_nvf4_16864(t, a, b, sfa, sfb);
  acc4(c, t);
}
__device__ __forceinline__ void mmx(float c[4], const uint32_t a[4], const uint32_t b[2], uint32_t sfa, uint32_t sfb) {
  float t[4] = {0.f, 0.f, 0.f, 0.f};
  mma::mma_mxf8_16832(t, a, b, sfa, sfb);  // byte-id 0: the scale is the low byte of the register
  acc4(c, t);
}
// direct A fragment load (one k step, rows g / g + 8 at r0 / r8): the SH2 single-row recompute only
__device__ __forceinline__ void ldA(uint32_t a[4], const uint8_t* r0, const uint8_t* r8, bool v0, bool v8, int off) {
  a[0] = v0 ? ld32(r0 + off) : 0u;
  a[1] = v8 ? ld32(r8 + off) : 0u;
  a[2] = v0 ? ld32(r0 + off + 16) : 0u;
  a[3] = v8 ? ld32(r8 + off + 16) : 0u;
}
__device__ __forceinline__ int nth_bit(uint32_t m, int n) {
  for (int i = 0; i < n; ++i) m &= m - 1;
  return m ? __ffs(m) - 1 : -1;
}

// --------------------------------------------------------------------------------------------------------- per-warp cp.async ring
constexpr int GS = 2048 + 256;  // one stage: 16 rows x 128 B (xor-swizzled 16 B chunks) + 16 rows x 16 B of block scales
// The 4 data rows this lane copies (rows (lane >> 3) + 4 i, chunk lane & 7) and the scale row lane & 15 (lanes < 16)
struct Rows4 {
  const uint8_t* p[4];
  const uint8_t* s;
  uint32_t vmask;  // bit i: data row i exists; bit 4: scale row exists
};
__device__ __forceinline__ void cp4_zfill(void* s, const void* g, int bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(mma::smem_u32(s)), "l"(g), "r"(bytes));
}
// issue one group: data bytes [koff, koff + 128) of the 16 rows, scale bytes [skoff, skoff + sbytes) (sbytes 0, 4 or 16)
__device__ __forceinline__ void g_issue(uint8_t* st, const Rows4& R, int koff, int skoff, int sbytes, int lane) {
  const int c = lane & 7;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int row = (lane >> 3) + 4 * i;
    const bool v = (R.vmask >> i) & 1u;
    mma::cp_async16_zfill(st + row * 128 + ((c ^ (row & 7)) << 4), R.p[i] + (v ? koff + c * 16 : 0), v ? 16 : 0);
  }
  if (sbytes && lane < 16) {
    const bool v = (R.vmask >> 4) & 1u;
    if (sbytes == 16) mma::cp_async16_zfill(st + 2048 + lane * 16, R.s + (v ? skoff : 0), v ? 16 : 0);
    else cp4_zfill(st + 2048 + lane * 16, R.s + (v ? skoff : 0), v ? 4 : 0);
  }
}
// A fragment of k step s (0..3) of a staged group
__device__ __forceinline__ void g_frag(const uint8_t* st, int s, int lane, uint32_t a[4]) {
  const int row = (lane & 7) + ((lane >> 3) & 1) * 8, ch = 2 * s + (lane >> 4);
  mma::ldmatrix_x4(a, st + row * 128 + ((ch ^ (row & 7)) << 4));
}
// scale word of the A row rs = (lane & 1) * 8 + lane / 4 (mxf8: byte j = step j; nvf4: word j = step j)
__device__ __forceinline__ const uint8_t* g_sc(const uint8_t* st, int lane) { return st + 2048 + ((lane & 1) * 8 + (lane >> 2)) * 16; }
// Rows4 of a tile whose rows are base + row * RB (rows >= nrows are zero), plus the scale rows sbase + row * SRB
__device__ __forceinline__ Rows4 rows4(const uint8_t* base, size_t RB, int nrows, const uint8_t* sbase, size_t SRB, int lane) {
  Rows4 R;
  R.vmask = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int row = (lane >> 3) + 4 * i;
    const bool v = row < nrows;
    R.p[i] = base + (size_t)(v ? row : 0) * RB;
    R.vmask |= (v ? 1u : 0u) << i;
  }
  const int sr = lane & 15;
  const bool vs = sbase && sr < nrows;
  R.s = sbase ? sbase + (size_t)(vs ? sr : 0) * SRB : base;
  R.vmask |= (vs ? 1u : 0u) << 4;
  return R;
}

// TC2 direct kernels: weights are independent of the producer kernel, so the first groups of a tile are prefetched into L2 before the PDL wait and a few groups ahead
// in the main loop (only one group of fragments is held in registers). Pure performance hint.
#ifndef TC_PF_DEPTH
#define TC_PF_DEPTH 6
#endif
__device__ __forceinline__ void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }

// =============================================================================================================== TC2: fragment repack
__global__ void tc_repack_kernel(const uint8_t* src, uint8_t* dst, int rows, long tiles, int rb) {
  const long nks = rb / 32, total = tiles * nks * 32;
  for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < total; i += (long)gridDim.x * blockDim.x) {
    const int lane = (int)(i & 31), g = lane >> 2, q = lane & 3;
    const long ks = (i >> 5) % nks, tile = (i >> 5) / nks;
    const long r0 = tile * 16 + g, r1 = r0 + 8;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (r0 < rows) {
      v.x = *reinterpret_cast<const uint32_t*>(src + r0 * rb + ks * 32 + 4 * q);
      v.z = *reinterpret_cast<const uint32_t*>(src + r0 * rb + ks * 32 + 16 + 4 * q);
    }
    if (r1 < rows) {
      v.y = *reinterpret_cast<const uint32_t*>(src + r1 * rb + ks * 32 + 4 * q);
      v.w = *reinterpret_cast<const uint32_t*>(src + r1 * rb + ks * 32 + 16 + 4 * q);
    }
    *reinterpret_cast<uint4*>(dst + i * 16) = v;
  }
}
// byte-wise check from the destination side: byte index -> (tile, k step, lane, slot of the 16 B word, byte of the 4 B part) -> source byte
__global__ void tc_repack_check_kernel(const uint8_t* src, const uint8_t* dst, int rows, long tiles, int rb, unsigned long long* bad) {
  const long total = tiles * (rb / 32) * 512;  // bytes
  for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < total; i += (long)gridDim.x * blockDim.x) {
    const int byte = (int)(i & 3), slot = (int)((i >> 2) & 3), lane = (int)((i >> 4) & 31);
    const long unit = i >> 9, ks = unit % (rb / 32), tile = unit / (rb / 32);
    const int g = lane / 4, q = lane % 4;
    const long row = tile * 16 + g + ((slot & 1) ? 8 : 0);
    const long col = ks * 32 + ((slot & 2) ? 16 : 0) + 4 * q + byte;
    const uint8_t want = row < rows ? src[row * rb + col] : 0;
    if (dst[i] != want) atomicAdd(bad, 1ull);
  }
}

// =============================================================================================================== dense segment GEMV
// The MXFP8 activation codes are made once per row by tc_quant_kernel (p.xc: [T][K] codes then [T][K/32] ue8m0 scales); the b-fragments of
// both formats are read from global memory (L1 resident: xc for MXFP8, the raw rows x for BF16). smem = the warps' weight rings only.
constexpr int TG_NW = 4;  // warps per CTA
template <int NST>
__host__ __device__ inline size_t tg_smem() { return (size_t)TG_NW * NST * GS; }

struct TileInfo {
  Rows4 R;
  const uint4* wa;  // TC2 direct mode: the tile's repacked fragments (this lane's, at the warp's first k step)
  int fmt, sg, n0, nkg;
};

// One activation column element of the epilogue: row n of segment sg, column t, fp32 dot a0 (the production epilogue expressions)
__device__ __forceinline__ void tg_epi(const TcGemvP& p, int sg, int n, int t, float a0, float& bv, int& bi) {
  const TcSeg& S = p.seg[sg];
  bf16* y = S.y + (size_t)t * S.ystride;
  const int epi = S.epi;
  if (epi == EPI_STORE) {
    y[n] = __float2bfloat16_rn(a0);
  } else if (epi == EPI_GDNCONV) {  // T = 1 only (the fast path), as gemv_kernel
    float cw[4], st3[3];
#pragma unroll
    for (int k = 0; k < 4; ++k) cw[k] = ldbf(p.conv_w + (size_t)n * 4 + k);
#pragma unroll
    for (int k = 0; k < 3; ++k) st3[k] = ldbf(p.conv_state + (size_t)k * 8192 + n);
    const float cur = bf16r(a0);
    y[n] = __float2bfloat16_rn(a0);
    float a = 0.f;
    a += bf16r(__fmul_rn(st3[0], cw[0]));
    a += bf16r(__fmul_rn(st3[1], cw[1]));
    a += bf16r(__fmul_rn(st3[2], cw[2]));
    a += bf16r(__fmul_rn(cur, cw[3]));
    p.conv_out[n] = __float2bfloat16_rn(siluf_(a));
    p.conv_state[n] = __float2bfloat16_rn(st3[1]);
    p.conv_state[8192 + n] = __float2bfloat16_rn(st3[2]);
    p.conv_state[2 * 8192 + n] = __float2bfloat16_rn(cur);
  } else if (epi == EPI_COMBINE) {
    const bf16 bb = __float2bfloat16_rn(a0);
    y[n] = bb;
    const float of = __bfloat162float(bb);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float m = __fmul_rn(2.0f, sigmoidf_(__fdiv_rn(ldbf(p.inj + t * 8 + s), 4.0f)));
      p.Xout[(size_t)t * 8192 + s * 2048 + n] = __float2bfloat16_rn(__fadd_rn(ldbf(p.Xres + (size_t)t * 8192 + s * 2048 + n), __fmul_rn(of, m)));
    }
  } else {  // EPI_ARGMAX: value descending, index ascending (order independent)
    const bf16 bb = __float2bfloat16_rn(a0);
    y[n] = bb;
    const float v = __bfloat162float(bb);
    if (v > bv || (v == bv && n < bi)) {
      bv = v;
      bi = n;
    }
  }
}

// KS = 1 (K = 2048): warp = one 16-row tile at a time, all K; tiles walked grid-stride per warp (one tile per warp, except the argmax head,
// which runs a persistent grid). KS = 4 (K = 4096, MXFP8): CTA = one tile at a time, warp = a fixed K quarter, partials summed in warp order.
// Weights stream through the warp's ring over the flat (tile, k group) sequence, NST - 1 groups ahead (requested before the PDL wait).
// DIR (TC2): the A fragments come from the load-time repack of the weights (tc_repack: [tile][k step][lane] 16 B, the same fragment bytes the ring + ldmatrix
// path builds): one coalesced 16-byte load per lane and k step, one k group ahead in registers; no shared memory ring. Bitwise the ring path.
template <int K, int KS, int NST, int NT, bool DIR = false>  // NST: ring depth (numerics do not depend on it); NT: n8 column tiles (1: T <= 8, 2: T <= 16; a column's MMA does not depend on NT)
__global__ void __launch_bounds__(TG_NW * 32) tc_gemv_kernel(const TcGemvP p) {
  constexpr int NW = TG_NW;
  extern __shared__ __align__(16) uint8_t sm[];
  __shared__ float red[KS > 1 ? KS * 256 : 1];
  __shared__ float s_bv[8 * NT][NW];
  __shared__ int s_bi[8 * NT][NW];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const int T = p.T;
  const int ntiles = p.tile0[p.nseg];
  const int kw = KS == 1 ? 0 : warp;
  const int t_first = KS == 1 ? blockIdx.x * NW + warp : blockIdx.x;
  const int t_step = KS == 1 ? gridDim.x * NW : gridDim.x;
  uint8_t* ring = sm + warp * NST * GS;

  auto tinfo = [&](int tile) {
    TileInfo I;
    int sg = 0;
#pragma unroll
    for (int s = 1; s < 4; ++s)
      if (s < p.nseg && tile >= p.tile0[s]) sg = s;
    const TcSeg& S = p.seg[sg];
    I.sg = sg;
    I.fmt = S.fmt;
    I.n0 = (tile - p.tile0[sg]) * 16;
    const int RB = S.fmt == GFMT_MXFP8 ? K : 2 * K;
    const int nks = RB / 32 / KS;
    I.nkg = nks / 4;
    const bool mx = S.fmt == GFMT_MXFP8;
    if constexpr (DIR) {
      I.wa = reinterpret_cast<const uint4*>(S.wr) + ((size_t)(tile - p.tile0[sg]) * (RB / 32) + kw * nks) * 32 + lane;
    } else {
      I.R = rows4(S.w + (size_t)I.n0 * RB + kw * nks * 32, RB, S.rows - I.n0, mx ? S.sc + (size_t)I.n0 * (K / 32) + kw * nks : nullptr, K / 32, lane);
    }
    return I;
  };
  // issue side of the pipeline
  int itile = t_first, ikg = 0, gi = 0;
  TileInfo iinf{};
  if (itile < ntiles) iinf = tinfo(itile);
  // MXFP8 weight scales: plain loads into a register FIFO NST - 1 groups ahead (4-byte cp.async copies were slow); sq[0] = the group computed next
  uint32_t sq[NST];
#pragma unroll
  for (int i = 0; i < NST; ++i) sq[i] = 0u;
  const int rs = (lane & 1) * 8 + (lane >> 2);
  uint4 ac[4], an[4];  // DIR: the group being computed and the next one
  uint32_t scc = 0u, scn = 0u;
  auto issue_next = [&]() {
    sq[NST - 1] = 0u;
    if (itile < ntiles) {
      if constexpr (DIR) {
        const uint4* A = iinf.wa + (size_t)ikg * 4 * 32;
#pragma unroll
        for (int j = 0; j < 4; ++j) an[j] = __ldg(A + j * 32);
        if (lane < 16 && !p.am_val && ikg + 1 + TC_PF_DEPTH < iinf.nkg) pf_l2(reinterpret_cast<const char*>(A - lane) + (size_t)(1 + TC_PF_DEPTH) * 2048 + lane * 128);
        scn = 0u;
        if (iinf.fmt == GFMT_MXFP8) {
          const TcSeg& S = p.seg[iinf.sg];
          const int nks = K / 32 / KS;
          if (iinf.n0 + rs < S.rows) scn = ld32(S.sc + (size_t)(iinf.n0 + rs) * (K / 32) + kw * nks + ikg * 4);
        }
      } else {
        g_issue(ring + (gi % NST) * GS, iinf.R, ikg * 128, 0, 0, lane);
        if (iinf.fmt == GFMT_MXFP8) {
          const TcSeg& S = p.seg[iinf.sg];
          const int nks = K / 32 / KS;
          if (iinf.n0 + rs < S.rows) sq[NST - 1] = ld32(S.sc + (size_t)(iinf.n0 + rs) * (K / 32) + kw * nks + ikg * 4);
        }
      }
      if (++ikg == iinf.nkg) {
        ikg = 0;
        itile += t_step;
        if (itile < ntiles) iinf = tinfo(itile);
      }
    }
    if constexpr (!DIR) mma::cp_async_commit();
    ++gi;
  };
  if constexpr (DIR) {
    if (itile < ntiles && lane < 16 && !p.am_val) {  // (not for the lm_head: its 1 GB stream measured slower with the hints) group e of the first tile = 2 KB contiguous (4 k steps x 32 lanes x 16 B): lane l prefetches the 128 B line l
      const char* b0 = reinterpret_cast<const char*>(iinf.wa - lane);
#pragma unroll
      for (int e = 1; e <= TC_PF_DEPTH; ++e)
        if (e < iinf.nkg) pf_l2(b0 + (size_t)e * 2048 + lane * 128);
    }
    issue_next();
#pragma unroll
    for (int j = 0; j < 4; ++j) ac[j] = an[j];
    scc = scn;
  } else {
#pragma unroll
    for (int i = 0; i < NST - 1; ++i) {
      issue_next();
#pragma unroll
      for (int j = 0; j < NST - 1; ++j) sq[j] = sq[j + 1];
    }
  }
  pdl_wait();
  if (p.active && *p.active == 0) {
    mma::cp_async_wait<0>();
    if (p.am_val && tid < T) {
      p.am_val[(size_t)tid * p.am_stride + blockIdx.x] = -INFINITY;
      p.am_idx[(size_t)tid * p.am_stride + blockIdx.x] = INT_MAX;
    }
    return;
  }
  pdl_trigger();

  float bv[2 * NT], c[NT][4];
  int bi[2 * NT];
#pragma unroll
  for (int i = 0; i < 2 * NT; ++i) {
    bv[i] = -INFINITY;
    bi[i] = INT_MAX;
  }
#pragma unroll
  for (int n = 0; n < NT; ++n)
#pragma unroll
    for (int i = 0; i < 4; ++i) c[n][i] = 0.f;
  bool cv[NT];
  const uint8_t* xb[NT];  // BF16 b rows (raw activation), column g + 8 n
#pragma unroll
  for (int n = 0; n < NT; ++n) {
    const int col = g + 8 * n;
    cv[n] = col < T;
    xb[n] = reinterpret_cast<const uint8_t*>(p.x + (size_t)(cv[n] ? col : 0) * p.xstride) + 4 * q;
  }
  int tile = t_first, kg = 0, ci = 0;
  TileInfo cur{};
  if (tile < ntiles) cur = tinfo(tile);
  auto frag = [&](const uint8_t* st, int j, uint32_t af[4]) {
    if constexpr (DIR) {
      af[0] = ac[j].x;
      af[1] = ac[j].y;
      af[2] = ac[j].z;
      af[3] = ac[j].w;
    } else {
      g_frag(st, j, lane, af);
    }
  };
  // DIR: the activation (B) operands of one k group, loaded one group ahead like the weights (they depend on the producer, so only after the PDL wait)
  uint32_t bcur[NT][4][2], bnxt[NT][4][2], sbc[NT], sbn[NT];
  auto ldB = [&](int fmt, int kgl, uint32_t (&b)[NT][4][2], uint32_t (&sb)[NT]) {
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      const int col = g + 8 * n;
      if (fmt == GFMT_MXFP8) {
        const int ks0 = kw * (K / 32 / KS) + kgl * 4;
        const uint8_t* bq = p.xc + (size_t)(cv[n] ? col : 0) * K + ks0 * 32 + 4 * q;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          b[n][j][0] = cv[n] ? ld32(bq + j * 32) : 0u;
          b[n][j][1] = cv[n] ? ld32(bq + j * 32 + 16) : 0u;
        }
        sb[n] = cv[n] ? ld32(p.xc + (size_t)T * K + (size_t)col * (K / 32) + ks0) : 0u;  // the 4 scale bytes of the group (ks0 is a multiple of 4)
      } else {
        const uint8_t* br = xb[n] + (kw * (2 * K / 32 / KS) + kgl * 4) * 32;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          b[n][j][0] = cv[n] ? ld32(br + j * 32) : 0u;
          b[n][j][1] = cv[n] ? ld32(br + j * 32 + 16) : 0u;
        }
        sb[n] = 0u;
      }
    }
  };
  constexpr bool BPF = false;  // one-group-ahead B loads for the direct kernels: faster per kernel for K = 4096 (out_proj 47 -> 40 us) but 0.15 ms slower per decode step in the graph (and the lm_head / in_proj lose), so off
  if constexpr (BPF) {
    if (tile < ntiles) ldB(cur.fmt, 0, bcur, sbc);
  }
  while (tile < ntiles) {
    if constexpr (!DIR) {
      mma::cp_async_wait<NST - 2>();
      __syncwarp();
    }
    if constexpr (BPF) {
      const bool nv = itile < ntiles;
      const int nfmt = iinf.fmt, nkg = ikg;
      issue_next();
      if (nv) ldB(nfmt, nkg, bnxt, sbn);
    } else {
      issue_next();
    }
    const uint8_t* st = DIR ? nullptr : ring + (ci % NST) * GS;
    if (cur.fmt == GFMT_MXFP8) {
      const int ks0 = kw * (K / 32 / KS) + kg * 4;
      const uint32_t sa = DIR ? scc : sq[0];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t af[4];
        frag(st, j, af);
#pragma unroll
        for (int n = 0; n < NT; ++n) {
          if constexpr (BPF) {
            mmx(c[n], af, bcur[n][j], (sa >> (8 * j)) & 0xffu, (sbc[n] >> (8 * j)) & 0xffu);
          } else {
            const int col = g + 8 * n;
            const uint8_t* bq = p.xc + (size_t)(cv[n] ? col : 0) * K + ks0 * 32 + 4 * q;
            const uint8_t* bs = p.xc + (size_t)T * K + (cv[n] ? col : 0) * (K / 32) + ks0;
            const uint32_t bb[2] = {cv[n] ? ld32(bq + j * 32) : 0u, cv[n] ? ld32(bq + j * 32 + 16) : 0u};
            mmx(c[n], af, bb, (sa >> (8 * j)) & 0xffu, cv[n] ? (uint32_t)__ldg(bs + j) : 0u);
          }
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t af[4];
        frag(st, j, af);
#pragma unroll
        for (int n = 0; n < NT; ++n) {
          if constexpr (BPF) {
            mbf(c[n], af, bcur[n][j]);
          } else {
            const uint8_t* br = xb[n] + (kw * (2 * K / 32 / KS) + kg * 4) * 32;
            const uint32_t bb[2] = {cv[n] ? ld32(br + j * 32) : 0u, cv[n] ? ld32(br + j * 32 + 16) : 0u};
            mbf(c[n], af, bb);
          }
        }
      }
    }
    ++ci;
    if constexpr (DIR) {
#pragma unroll
      for (int j = 0; j < 4; ++j) ac[j] = an[j];
      scc = scn;
      if constexpr (BPF) {
#pragma unroll
        for (int n = 0; n < NT; ++n) {
          sbc[n] = sbn[n];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            bcur[n][j][0] = bnxt[n][j][0];
            bcur[n][j][1] = bnxt[n][j][1];
          }
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < NST - 1; ++j) sq[j] = sq[j + 1];
    }
    if (++kg < cur.nkg) continue;
    // tile end
    if (KS == 1) {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int n = cur.n0 + g + (i >> 1) * 8, t = 8 * nt + 2 * q + (i & 1);
          if (t < T && n < p.seg[cur.sg].rows) tg_epi(p, cur.sg, n, t, c[nt][i], bv[2 * nt + (i & 1)], bi[2 * nt + (i & 1)]);
        }
    } else {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) red[warp * 256 + (g + (i >> 1) * 8) * 16 + 8 * nt + 2 * q + (i & 1)] = c[nt][i];
      __syncthreads();
      for (int idx = tid; idx < 16 * T; idx += NW * 32) {
        const int rl = idx / T, t = idx % T;
        const int e = rl * 16 + t;
        float s = red[e];
#pragma unroll
        for (int w = 1; w < KS; ++w) s += red[w * 256 + e];
        const int n = cur.n0 + rl;
        float dv = 0.f;
        int di = 0;
        if (n < p.seg[cur.sg].rows) tg_epi(p, cur.sg, n, t, s, dv, di);
      }
      __syncthreads();
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i) c[nt][i] = 0.f;
    kg = 0;
    tile += t_step;
    if (tile < ntiles) cur = tinfo(tile);
  }
  mma::cp_async_wait<0>();
  if (p.am_val) {  // KS = 1 only: per column t, the best (value, index) of the CTA
#pragma unroll
    for (int h = 0; h < 2 * NT; ++h) {
#pragma unroll
      for (int o = 4; o < 32; o <<= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv[h], o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi[h], o);
        if (ov > bv[h] || (ov == bv[h] && oi < bi[h])) {
          bv[h] = ov;
          bi[h] = oi;
        }
      }
      if (g == 0) {
        s_bv[8 * (h >> 1) + 2 * q + (h & 1)][warp] = bv[h];
        s_bi[8 * (h >> 1) + 2 * q + (h & 1)][warp] = bi[h];
      }
    }
    __syncthreads();
    if (tid < T) {
      float mv = s_bv[tid][0];
      int mi = s_bi[tid][0];
      for (int w = 1; w < NW; ++w)
        if (s_bv[tid][w] > mv || (s_bv[tid][w] == mv && s_bi[tid][w] < mi)) {
          mv = s_bv[tid][w];
          mi = s_bi[tid][w];
        }
      p.am_val[(size_t)tid * p.am_stride + blockIdx.x] = mv;
      p.am_idx[(size_t)tid * p.am_stride + blockIdx.x] = mi;
    }
  }
}

// MXFP8 codes of T rows once (rows path; the codes are a pure function of the row values, so a row's codes equal the ones the T = 1 kernel
// computes in its prologue): xc = [T][K] codes then [T][K/32] scales. PRO_GDNNORM: from the gated RMSNorm of (x, z) as the prologue.
template <int K>
__global__ void __launch_bounds__(256) tc_quant_kernel(const TcGemvP p, uint8_t* xc) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, t = blockIdx.y;
  pdl_wait();
  pdl_trigger();
  if (p.pro == PRO_GDNNORM) {
    const int h = blockIdx.x * 8 + warp;
    if (h >= 32) return;
    float nwv[4], xv[4], zv[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      nwv[q] = ldbf(p.gnorm_w + q * 32 + lane);
      xv[q] = ldbf(p.x + (size_t)t * p.xstride + h * 128 + q * 32 + lane);
      zv[q] = ldbf(p.z + (size_t)t * p.xstride + h * 128 + q * 32 + lane);
    }
    float ss = 0.f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      float v = xv[q] * xv[q];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      ss += v;
    }
    const float r = rsqrtf(__fadd_rn(__fdiv_rn(ss, 128.f), p.eps));
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      float v = __fmul_rn(__fmul_rn(xv[q], r), nwv[q]);
      v = __fmul_rn(v, sigmoidf_(zv[q]));
      const bf16 yb = __float2bfloat16_rn(v);
      const float yf = __bfloat162float(yb);
      const int k = h * 128 + q * 32 + lane;
      if (p.dbg_y && t == 0) p.dbg_y[k] = yb;
      uint8_t qq, sb;
      mxfp8_quant_lane(yf, qq, sb);
      xc[(size_t)t * K + k] = qq;
      if (lane == 0) xc[(size_t)p.T * K + t * (K / 32) + k / 32] = sb;
    }
    return;
  }
  const int gg = blockIdx.x * 8 + warp;
  if (gg >= K / 32) return;
  uint8_t qq, sb;
  mxfp8_quant_lane(ldbf(p.x + (size_t)t * p.xstride + gg * 32 + lane), qq, sb);
  xc[(size_t)t * K + gg * 32 + lane] = qq;
  if (lane == 0) xc[(size_t)p.T * K + t * (K / 32) + gg] = sb;
}

// =============================================================================================================== hyperconnection
constexpr int XN_S = 4112;  // smem xn row (2048 bf16 + 16 B)
// ring depth HD_NST: 4 up to T = 4 (98,368 B at T = 4), 2 above (77,952 B at T = 8); opt-in limit 101,376
__host__ __device__ inline size_t thd_smem(int T, int nst) { return (size_t)T * XN_S + 8 * 256 * 4 + 8 * nst * GS; }
// HC down: CTA = (2 tiles of 16 rows, stream s); 8 warps = 2 tiles x 4 fixed K quarters. Production RMS-norm prologue (block_sum<256>).
// Rows 0..255 = down, 256..259 = inject (absent for the final mixer), 260..271 zero.
template <int HD_NST, bool DIR = false>  // DIR (TC2): A fragments from the load-time repack (a.down_r / a.inj_r), one k group ahead in registers, no ring
__global__ void __launch_bounds__(256) tc_hc_down_kernel(const TcHcP a) {
  extern __shared__ __align__(16) uint8_t sm[];
  __shared__ float red32[32];
  bf16* xn = reinterpret_cast<bf16*>(sm);
  float* red = reinterpret_cast<float*>(sm + a.T * XN_S);
  const int s = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  uint8_t* ring = sm + a.T * XN_S + 8 * 256 * 4 + warp * HD_NST * GS;
  const int tw = warp & 1, kq = warp >> 1, tile = blockIdx.x * 2 + tw;
  const int nrows = a.inject ? NRH : LOWRANK;
  Rows4 R;
  R.vmask = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int n = tile * 16 + (lane >> 3) + 4 * i;
    const bool v = n < nrows;
    const bf16* r = !v ? a.down : (n < LOWRANK ? a.down + (size_t)n * H4 : a.inject + (size_t)(n - LOWRANK) * H4);
    R.p[i] = reinterpret_cast<const uint8_t*>(r + s * H) + kq * 1024;  // K quarter = 512 bf16 = 32 k16 steps = 8 groups
    R.vmask |= (v ? 1u : 0u) << i;
  }
  R.s = R.p[0];
  int gi = 0;
  auto issue = [&](int kg) {
    if (kg < 8) g_issue(ring + (gi % HD_NST) * GS, R, kg * 128, 0, 0, lane);
    mma::cp_async_commit();
    ++gi;
  };
  // DIR: tile -> its repacked fragments (tiles 0..15 = down, tile 16 = inject), this warp's K quarter of stream s (16384 B rows = 512 k steps)
  const uint4* wr = nullptr;
  uint4 ac[4], an[4];
  if constexpr (DIR) {
    const uint8_t* base = tile < 16 ? a.down_r + (size_t)tile * 512 * 512 : (tile == 16 && a.inj_r ? a.inj_r : nullptr);
    if (base) wr = reinterpret_cast<const uint4*>(base) + (size_t)(s * 128 + kq * 32) * 32 + lane;
#pragma unroll
    for (int j = 0; j < 4; ++j) ac[j] = wr ? __ldg(wr + j * 32) : make_uint4(0u, 0u, 0u, 0u);
    if (wr) {  // the other 7 groups (2 KB each) into L2 before the producer's results are needed
      const char* b0 = reinterpret_cast<const char*>(wr - lane);
#pragma unroll
      for (int e = 1; e < 8; ++e)
        if (lane < 16) pf_l2(b0 + (size_t)e * 2048 + lane * 128);
    }
  } else {
    for (int i = 0; i < HD_NST - 1; ++i) issue(i);
  }
  float nwv[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) nwv[i] = a.norm_w[s * H + tid + 256 * i];
  pdl_wait();
  for (int t = 0; t < a.T; ++t) {
    float xv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) xv[i] = ldbf(a.X + (size_t)t * H4 + s * H + tid + 256 * i);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += xv[i] * xv[i];
    ss = block_sum<256>(ss, red32);
    const float rr = rsqrtf(__fadd_rn(__fdiv_rn(ss, (float)H), a.eps));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int h = tid + 256 * i;
      float y = __fmul_rn(xv[i], rr);
      y = __fadd_rn(y, __fmul_rn(y, nwv[i]));
      const bf16 xb = __float2bfloat16_rn(y);
      xn[t * (XN_S / 2) + h] = xb;
      if (a.dbg_xn && blockIdx.x == 0 && t == 0) a.dbg_xn[s * H + h] = xb;
    }
    if (blockIdx.x == 0 && tid == 0) a.rr[t * 4 + s] = rr;
  }
  __syncthreads();
  pdl_trigger();
  float c[4] = {0.f, 0.f, 0.f, 0.f};
  const int col = g;
  const bool cv = col < a.T;
  const uint8_t* xb = sm + col * XN_S + kq * 1024 + 4 * q;
  for (int kg = 0; kg < 8; ++kg) {
    if constexpr (DIR) {
#pragma unroll
      for (int j = 0; j < 4; ++j) an[j] = (wr && kg + 1 < 8) ? __ldg(wr + ((kg + 1) * 4 + j) * 32) : make_uint4(0u, 0u, 0u, 0u);
    } else {
      mma::cp_async_wait<HD_NST - 2>();
      __syncwarp();
      issue(kg + HD_NST - 1);
    }
    const uint8_t* st = DIR ? nullptr : ring + (kg % HD_NST) * GS;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int off = (kg * 4 + j) * 32;
      uint32_t af[4];
      if constexpr (DIR) {
        af[0] = ac[j].x;
        af[1] = ac[j].y;
        af[2] = ac[j].z;
        af[3] = ac[j].w;
      } else {
        g_frag(st, j, lane, af);
      }
      const uint32_t bb[2] = {cv ? ls32(xb + off) : 0u, cv ? ls32(xb + off + 16) : 0u};
      mbf(c, af, bb);
    }
    if constexpr (DIR) {
#pragma unroll
      for (int j = 0; j < 4; ++j) ac[j] = an[j];
    }
  }
  mma::cp_async_wait<0>();
#pragma unroll
  for (int i = 0; i < 4; ++i) red[warp * 256 + (g + (i >> 1) * 8) * 16 + 2 * q + (i & 1)] = c[i];
  __syncthreads();
  for (int idx = tid; idx < 512; idx += 256) {
    const int w2 = idx >> 8, rl = (idx >> 4) & 15, cc = idx & 15;
    const int n = (blockIdx.x * 2 + w2) * 16 + rl;
    if (cc >= a.T || n >= NRH) continue;
    float sum = red[(0 * 2 + w2) * 256 + rl * 16 + cc];
#pragma unroll
    for (int k = 1; k < 4; ++k) sum += red[(k * 2 + w2) * 256 + rl * 16 + cc];
    a.part[(size_t)cc * 4 * NRH + s * NRH + n] = sum;
  }
}
// HC up + mix: CTA = 16 h, warps 0..3 = stream group (one m16 tile of up [8192][256], 16 k16 steps = 4 groups, all requested before the PDL
// wait); production low-rank prologue and sigmoid / norm / 4-stream mix epilogue.
constexpr size_t THU_SMEM = 4 * 4 * GS;
template <bool DIR = false>  // DIR (TC2): the 16 k steps of the tile's fragments from the load-time repack (a.up_r: [8192 / 16 tiles][16 steps][lane] 16 B), loaded before the PDL wait
__global__ void __launch_bounds__(256) tc_hc_up_kernel(const TcHcP a) {
  extern __shared__ __align__(16) uint8_t sm[];
  __shared__ __align__(16) bf16 lr[8 * 264];
  __shared__ float sgm[4 * 256];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const int h0 = blockIdx.x * 16, grp = warp & 3, T = a.T;
  const bool mw = warp < 4;
  uint8_t* ring = sm + grp * 4 * GS;
  uint4 au[DIR ? 16 : 1];
  if (mw) {
    if constexpr (DIR) {
      const uint4* wr = reinterpret_cast<const uint4*>(a.up_r) + (size_t)((grp * H + h0) / 16) * 16 * 32 + lane;
#pragma unroll
      for (int ks = 0; ks < 16; ++ks) au[ks] = __ldg(wr + ks * 32);
    } else {
      const Rows4 R = rows4(reinterpret_cast<const uint8_t*>(a.up + (size_t)(grp * H + h0) * LOWRANK), LOWRANK * 2, 16, nullptr, 0, lane);
#pragma unroll
      for (int kg = 0; kg < 4; ++kg) g_issue(ring + kg * GS, R, kg * 128, 0, 0, lane);
      mma::cp_async_commit();
    }
  }
  pdl_wait();
  for (int idx = tid; idx < T * 256; idx += 256) {
    const int t = idx >> 8, j = idx & 255;
    const float* part = a.part + (size_t)t * 4 * NRH;
    float d = 0.f;
#pragma unroll
    for (int s = 0; s < 4; ++s) d += part[s * NRH + j];
    d = bf16r(d);
    const float l = bf16r(siluf_(__fdiv_rn(d, 4.0f)));
    lr[t * 264 + j] = __float2bfloat16_rn(l);
    if (a.dbg_lowrank && blockIdx.x == 0 && t == 0) a.dbg_lowrank[j] = __float2bfloat16_rn(l);
  }
  if (a.inj && blockIdx.x == 0 && tid < 4 * T) {
    const int t = tid >> 2, ss = tid & 3;
    float d = 0.f;
#pragma unroll
    for (int s = 0; s < 4; ++s) d += a.part[(size_t)t * 4 * NRH + s * NRH + LOWRANK + ss];
    a.inj[t * 8 + ss] = __float2bfloat16_rn(d);
  }
  mma::cp_async_wait<0>();
  __syncthreads();
  pdl_trigger();
  if (mw) {
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    const int col = g;
    const bool cv = col < T;
    const uint8_t* xp = reinterpret_cast<const uint8_t*>(lr) + col * 528 + 4 * q;
#pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
      uint32_t af[4];
      if constexpr (DIR) {
        af[0] = au[ks].x;
        af[1] = au[ks].y;
        af[2] = au[ks].z;
        af[3] = au[ks].w;
      } else {
        g_frag(ring + (ks >> 2) * GS, ks & 3, lane, af);
      }
      const uint32_t bb[2] = {cv ? ls32(xp + ks * 32) : 0u, cv ? ls32(xp + ks * 32 + 16) : 0u};
      mbf(c, af, bb);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int cc = 2 * q + (i & 1);
      if (cc < T) sgm[grp * 256 + (g + (i >> 1) * 8) * 16 + cc] = sigmoidf_(bf16r(c[i]));
    }
  }
  __syncthreads();
  for (int idx = tid; idx < T * 16; idx += 256) {
    const int t = idx >> 4, hl = idx & 15, h = h0 + hl;
    float o = 0.f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float rrg = a.rr[t * 4 + s];
      float y = __fmul_rn(ldbf(a.X + (size_t)t * H4 + s * H + h), rrg);
      y = __fadd_rn(y, __fmul_rn(y, a.norm_w[s * H + h]));
      o += __fmul_rn(sgm[s * 256 + hl * 16 + t], bf16r(y));
    }
    const bf16 bo = __float2bfloat16_rn(__fdiv_rn(o, (float)S));
    a.bi[(size_t)t * H + h] = bo;
    if (a.bi2) a.bi2[(size_t)t * H + h] = bo;
  }
}

// =============================================================================================================== MoE
// union view: rows mode (rmoe_topk's union tables) or T = 1 mode (the 8 ascending ids of the fast top-k: entry u = slot u, mask 1)
__device__ __forceinline__ int un_n(const TcMoeP& a) { return a.t1 ? TOPK : *a.n_u; }
__device__ __forceinline__ int un_e(const TcMoeP& a, int u) { return a.t1 ? a.ids[u] : a.u_exp[u]; }
__device__ __forceinline__ uint32_t un_mask(const TcMoeP& a, int u) { return a.t1 ? 1u : a.u_mask[u]; }
// u_slot row stride: 8 for T <= 8 (rmoe_topk's layout there), 16 above
__device__ __forceinline__ int un_slot(const TcMoeP& a, int u, int t) { return a.t1 ? u : (int)a.u_slot[u * (a.T > 8 ? 16 : 8) + t]; }

constexpr int GU_CS = 1040, GU_SS = 132;  // smem activation code row (1024 + 16 B), scale row
// GU_NST stages per ring (4 warps x (gate, up) rings; the epilogue staging reuses them)
__host__ __device__ constexpr size_t gu_ring(int nst) { return (size_t)4 * 2 * nst * GS; }
__host__ __device__ inline size_t tgu_smem(int nst, int nt = 1) { return gu_ring(nst) + (size_t)nt * 8 * (GU_CS + GU_SS); }
// Gate / up. Routed CTA = (union entry u, 64 intermediate rows): warp = gate tile + up tile of 16 rows, 32 k64 steps in order, columns = the
// rows that chose the expert; activations quantised in the CTA with the expert's gate input scale (nvfp4_quant_group_codes); epilogue
// g = bf16(acc * alpha1), u likewise, h = bf16(silu(g) * u) -> hq; h requantised with the down input scale -> hc / hs (= build_hs).
// Shared CTA = 16 intermediate rows (gate tile, up tile), warps = 4 fixed K quarters (bf16 m16n8k16), partials summed in warp order.
template <int GU_NST, int NT>  // NT n8 column tiles (1: T <= 8, 2: T <= 16)
__global__ void __launch_bounds__(128) tc_moe_gu_kernel(const TcMoeP a) {
  constexpr size_t GU_RING = gu_ring(GU_NST);
  extern __shared__ __align__(16) uint8_t sm[];
  __shared__ int s_colt[8 * NT], s_slot[8 * NT], s_n;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const int nrouted = a.maxu * 8;
  uint8_t* rg = sm + warp * 2 * GU_NST * GS;  // gate ring
  uint8_t* ru = rg + GU_NST * GS;             // up ring
  int gi = 0;
  if ((int)blockIdx.x < nrouted) {
    const int u = blockIdx.x >> 3, p = blockIdx.x & 7;
    pdl_wait();
    if (u >= un_n(a)) return;
    const int e = un_e(a, u);
    const uint32_t mask = un_mask(a, u);
    const int i0 = p * 64 + warp * 16;
    const Rows4 RG = rows4(a.w13 + ((size_t)e * 1024 + i0) * 1024, 1024, 16, a.s13 + ((size_t)e * 1024 + i0) * 128, 128, lane);
    const Rows4 RU = rows4(a.w13 + ((size_t)e * 1024 + 512 + i0) * 1024, 1024, 16, a.s13 + ((size_t)e * 1024 + 512 + i0) * 128, 128, lane);
    // TC2 direct mode (a.w13r: the load-time repack of the experts): fragments and block scales straight from global memory, one k group ahead in registers
    const bool dir = a.w13r != nullptr;
    const int rsc = (lane & 1) * 8 + (lane >> 2);
    const uint4 *Wg = nullptr, *Wu = nullptr;
    const uint8_t *Sg = nullptr, *Su = nullptr;
    uint4 gc[4], uc[4], gsc = make_uint4(0u, 0u, 0u, 0u), usc = make_uint4(0u, 0u, 0u, 0u);
    if (dir) {
      Wg = reinterpret_cast<const uint4*>(a.w13r) + (size_t)(e * 64 + i0 / 16) * 1024 + lane;  // a 16-row tile = 32 k steps x 32 lanes of 16 B
      Wu = reinterpret_cast<const uint4*>(a.w13r) + (size_t)(e * 64 + (512 + i0) / 16) * 1024 + lane;
      Sg = a.s13 + ((size_t)e * 1024 + i0 + rsc) * 128;
      Su = a.s13 + ((size_t)e * 1024 + 512 + i0 + rsc) * 128;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        gc[j] = __ldg(Wg + j * 32);
        uc[j] = __ldg(Wu + j * 32);
      }
      gsc = *reinterpret_cast<const uint4*>(Sg);
      usc = *reinterpret_cast<const uint4*>(Su);
      if (!a.t1 || true) {  // the remaining 7 groups (2 KB each, gate and up) into L2 while the prologue runs
        const char* bg = reinterpret_cast<const char*>(Wg - lane);
        const char* bu = reinterpret_cast<const char*>(Wu - lane);
#pragma unroll
        for (int k = 0; k < 6; ++k) {
          const int line = lane + 32 * k;  // 0..191: groups 1..7 minus one, 16 lines of 128 B per group
          pf_l2((line < 96 ? bg : bu) + (size_t)2048 + (size_t)(line % 96) * 128);
        }
      }
    }
    auto issue = [&](int kg) {
      if (kg < 8) {
        g_issue(rg + (gi % GU_NST) * GS, RG, kg * 128, kg * 16, 16, lane);
        g_issue(ru + (gi % GU_NST) * GS, RU, kg * 128, kg * 16, 16, lane);
      }
      mma::cp_async_commit();
      ++gi;
    };
    if (!dir)
      for (int i = 0; i < GU_NST - 1; ++i) issue(i);
    if (tid == 0) {
      int n = 0;
      for (int t = 0; t < a.T; ++t)
        if ((mask >> t) & 1u) {
          s_colt[n] = t;
          s_slot[n] = un_slot(a, u, t);
          ++n;
        }
      s_n = n;
    }
    __syncthreads();
    const int ncol = s_n;
    const float gs1 = a.qs[e * 4], alpha1 = a.qs[e * 4 + 1], gs2 = a.qs[e * 4 + 2];
    uint8_t* scod = sm + GU_RING;
    uint8_t* ssc = scod + 8 * NT * GU_CS;
    for (int idx = tid; idx < 8 * NT * 128; idx += 128) {
      const int cc = idx >> 7, grp = idx & 127;
      uint32_t pk[2] = {0u, 0u};
      uint8_t sb = 0;
      if (cc < ncol) {
        const bf16* src = a.bi + (size_t)s_colt[cc] * H + grp * 16;
        const uint4 p0 = *reinterpret_cast<const uint4*>(src), p1 = *reinterpret_cast<const uint4*>(src + 8);
        const uint32_t pw[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
        float v[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          v[2 * i] = __uint_as_float(pw[i] << 16);
          v[2 * i + 1] = __uint_as_float(pw[i] & 0xffff0000u);
        }
        nvfp4_quant_group_codes(v, gs1, pk, sb);
      }
      *reinterpret_cast<uint2*>(scod + cc * GU_CS + grp * 8) = make_uint2(pk[0], pk[1]);
      ssc[cc * GU_SS + grp] = sb;
    }
    __syncthreads();
    pdl_trigger();
    float cg[NT][4], cu[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) cg[n][i] = cu[n][i] = 0.f;
    const uint8_t* bc = scod + g * GU_CS + q * 4;
    const uint8_t* bs = ssc + g * GU_SS;
    for (int kg = 0; kg < 8; ++kg) {
      const uint8_t *sg = nullptr, *su = nullptr;
      uint4 gn[4], un[4], gscn = gsc, uscn = usc;
      if (dir) {
        if (kg + 1 < 8) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            gn[j] = __ldg(Wg + ((kg + 1) * 4 + j) * 32);
            un[j] = __ldg(Wu + ((kg + 1) * 4 + j) * 32);
          }
          gscn = *reinterpret_cast<const uint4*>(Sg + (kg + 1) * 16);
          uscn = *reinterpret_cast<const uint4*>(Su + (kg + 1) * 16);
        }
      } else {
        mma::cp_async_wait<GU_NST - 2>();
        __syncwarp();
        issue(kg + GU_NST - 1);
        sg = rg + (kg % GU_NST) * GS;
        su = ru + (kg % GU_NST) * GS;
      }
      const uint4 sgw4 = dir ? gsc : *reinterpret_cast<const uint4*>(g_sc(sg, lane)), suw4 = dir ? usc : *reinterpret_cast<const uint4*>(g_sc(su, lane));
      const uint32_t sgw[4] = {sgw4.x, sgw4.y, sgw4.z, sgw4.w}, suw[4] = {suw4.x, suw4.y, suw4.z, suw4.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int ks = kg * 4 + j;
        uint32_t ga[4], ua[4];
        if (dir) {
          ga[0] = gc[j].x, ga[1] = gc[j].y, ga[2] = gc[j].z, ga[3] = gc[j].w;
          ua[0] = uc[j].x, ua[1] = uc[j].y, ua[2] = uc[j].z, ua[3] = uc[j].w;
        } else {
          g_frag(sg, j, lane, ga);
          g_frag(su, j, lane, ua);
        }
#pragma unroll
        for (int n = 0; n < NT; ++n) {
          if (n == 0 || ncol > 8) {  // warp-uniform: the second column tile only when more than 8 rows chose the expert
            const uint32_t bb[2] = {ls32(bc + n * 8 * GU_CS + ks * 32), ls32(bc + n * 8 * GU_CS + ks * 32 + 16)};
            const uint32_t sfb = ls32(bs + n * 8 * GU_SS + ks * 4);
            mnv(cg[n], ga, bb, sgw[j], sfb);
            mnv(cu[n], ua, bb, suw[j], sfb);
          }
        }
      }
      if (dir) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          gc[j] = gn[j];
          uc[j] = un[j];
        }
        gsc = gscn;
        usc = uscn;
      }
    }
    mma::cp_async_wait<0>();
    __syncwarp();
    float* stage = reinterpret_cast<float*>(rg);  // this warp's ring is idle now
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int rl = g + (i >> 1) * 8, cc = 8 * n + 2 * q + (i & 1);
        const float gv = bf16r(__fmul_rn(cg[n][i], alpha1)), uv = bf16r(__fmul_rn(cu[n][i], alpha1));
        stage[rl * 16 + cc] = bf16r(__fmul_rn(siluf_(gv), uv));
      }
    __syncwarp();
    if (lane < ncol) {
      const int t = s_colt[lane], sl = s_slot[lane];
      float v[16];
      uint32_t hw[8];
#pragma unroll
      for (int r = 0; r < 16; ++r) v[r] = stage[r * 16 + lane];
#pragma unroll
      for (int r = 0; r < 8; ++r)
        hw[r] = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(v[2 * r])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(v[2 * r + 1])) << 16);
      bf16* dst = a.hq + ((size_t)t * NSL + sl) * INTER + i0;
      *reinterpret_cast<uint4*>(dst) = make_uint4(hw[0], hw[1], hw[2], hw[3]);
      *reinterpret_cast<uint4*>(dst + 8) = make_uint4(hw[4], hw[5], hw[6], hw[7]);
      uint32_t pk[2];
      uint8_t sb;
      nvfp4_quant_group_codes(v, gs2, pk, sb);
      *reinterpret_cast<uint2*>(a.hc + ((size_t)t * 8 + sl) * 256 + i0 / 2) = make_uint2(pk[0], pk[1]);
      a.hs[((size_t)t * 8 + sl) * 32 + i0 / 16] = sb;
    }
  } else {
    const int cti = blockIdx.x - nrouted;  // tile of 16 intermediate rows; warp = K quarter (32 k16 steps = 8 groups)
    const Rows4 RG = rows4(reinterpret_cast<const uint8_t*>(a.shg + (size_t)cti * 16 * H) + warp * 1024, H * 2, 16, nullptr, 0, lane);
    const Rows4 RU = rows4(reinterpret_cast<const uint8_t*>(a.shu + (size_t)cti * 16 * H) + warp * 1024, H * 2, 16, nullptr, 0, lane);
    auto issue = [&](int kg) {
      if (kg < 8) {
        g_issue(rg + (gi % GU_NST) * GS, RG, kg * 128, 0, 0, lane);
        g_issue(ru + (gi % GU_NST) * GS, RU, kg * 128, 0, 0, lane);
      }
      mma::cp_async_commit();
      ++gi;
    };
    for (int i = 0; i < GU_NST - 1; ++i) issue(i);
    const int T = a.T;
    pdl_wait();
    pdl_trigger();
    bool cv[NT];
    const uint8_t* xp[NT];
    float cg[NT][4], cu[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      cv[n] = g + 8 * n < T;
      xp[n] = reinterpret_cast<const uint8_t*>(a.bi + (size_t)(cv[n] ? g + 8 * n : 0) * H) + warp * 1024 + 4 * q;
#pragma unroll
      for (int i = 0; i < 4; ++i) cg[n][i] = cu[n][i] = 0.f;
    }
    for (int kg = 0; kg < 8; ++kg) {
      mma::cp_async_wait<GU_NST - 2>();
      __syncwarp();
      issue(kg + GU_NST - 1);
      const uint8_t* sg = rg + (kg % GU_NST) * GS;
      const uint8_t* su = ru + (kg % GU_NST) * GS;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int off = (kg * 4 + j) * 32;
        uint32_t ga[4], ua[4];
        g_frag(sg, j, lane, ga);
        g_frag(su, j, lane, ua);
#pragma unroll
        for (int n = 0; n < NT; ++n) {
          const uint32_t bb[2] = {cv[n] ? ld32(xp[n] + off) : 0u, cv[n] ? ld32(xp[n] + off + 16) : 0u};
          mbf(cg[n], ga, bb);
          mbf(cu[n], ua, bb);
        }
      }
    }
    mma::cp_async_wait<0>();
    __syncthreads();
    float* red = reinterpret_cast<float*>(sm);  // [4 warps][2][16 rows][16 cols] (the rings are idle)
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int rl = g + (i >> 1) * 8, cc = 8 * n + 2 * q + (i & 1);
        red[((warp * 2 + 0) * 16 + rl) * 16 + cc] = cg[n][i];
        red[((warp * 2 + 1) * 16 + rl) * 16 + cc] = cu[n][i];
      }
    __syncthreads();
    for (int idx = tid; idx < 16 * T; idx += 128) {
      const int rl = idx & 15, t = idx >> 4;
      float sgv = red[(0 * 16 + rl) * 16 + t], suv = red[(1 * 16 + rl) * 16 + t];
#pragma unroll
      for (int w = 1; w < 4; ++w) {
        sgv += red[((w * 2) * 16 + rl) * 16 + t];
        suv += red[((w * 2 + 1) * 16 + rl) * 16 + t];
      }
      const float gg = bf16r(sgv), uu = bf16r(suv);
      a.hq[((size_t)t * NSL + TOPK) * INTER + cti * 16 + rl] = __float2bfloat16_rn(__fmul_rn(bf16r(siluf_(gg)), uu));
    }
  }
}

__host__ __device__ inline size_t tdn_smem(int T, int nst) { return (size_t)T * 9 * 16 * 4 + (size_t)4 * nst * GS; }
// Down + combine. CTA = 16 output rows; warps take the union entries (and the shared expert, item nu) round-robin, their weight groups
// streaming through the warp's ring (routed item: 2 groups = 8 k64 steps; shared: 8 groups = 32 k16 steps). Routed: B = the requantised h
// codes of (row, slot); y = bf16(acc * alpha2); then per row the ascending-slot weighted sum, shared expert, shared gate and the
// hyperconnection combine (production epilogue).
template <int DN_NST, int NT>
__global__ void __launch_bounds__(128) tc_moe_dn_kernel(const TcMoeP a) {
  extern __shared__ __align__(16) uint8_t sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const int r0 = blockIdx.x * 16, T = a.T;
  float* yw = reinterpret_cast<float*>(sm);  // [T*8][16]
  float* ysh = yw + T * 8 * 16;              // [T][16]
  uint8_t* ring = sm + (size_t)T * 9 * 16 * 4 + warp * DN_NST * GS;
  // PDL: the union / routing tables were complete before the gate / up kernel triggered (every CTA of it waited first)
  const int nu = un_n(a);
  auto rows_of = [&](int it) {
    if (it < nu) {
      const int e = un_e(a, it);
      return rows4(a.w2 + ((size_t)e * H + r0) * 256, 256, 16, a.s2 + ((size_t)e * H + r0) * 32, 32, lane);
    }
    return rows4(reinterpret_cast<const uint8_t*>(a.shd + (size_t)r0 * INTER), INTER * 2, 16, nullptr, 0, lane);
  };
  auto nkg_of = [&](int it) { return it < nu ? 2 : 8; };
  // TC2 direct mode (a.w2r: the repack of the experts' down matrices): the routed items read their fragments and scales straight from global memory, so the
  // ring only carries the shared expert's groups
  const bool dir = a.w2r != nullptr;
  const int rsc = (lane & 1) * 8 + (lane >> 2);
  // issue side over the flat (item, k group) sequence of this warp
  int iit = warp, ikg = 0, gi = 0;
  if (dir)
    while (iit < nu) iit += 4;
  Rows4 IR = rows_of(iit);
  auto issue_next = [&]() {
    if (iit <= nu) {
      g_issue(ring + (gi % DN_NST) * GS, IR, ikg * 128, ikg * 16, iit < nu ? 16 : 0, lane);
      if (++ikg == nkg_of(iit)) {
        ikg = 0;
        iit += 4;
        if (dir)
          while (iit < nu) iit += 4;
        if (iit <= nu) IR = rows_of(iit);
      }
    }
    mma::cp_async_commit();
    ++gi;
  };
  for (int i = 0; i < DN_NST - 1; ++i) issue_next();
  // direct mode: the fragments and scales of an item (tile of its expert's down matrix: 2 k groups) are loaded one item ahead; the first item's before the
  // PDL wait (the union tables were complete before the gate / up kernel triggered)
  uint4 dcA[2][4], dscA[2], dcN[2][4], dscN[2];
  auto ld_item = [&](int it_, uint4 (&dcx)[2][4], uint4 (&dsx)[2]) {
    if (it_ < nu) {
      const int e_ = un_e(a, it_);
      const uint4* W = reinterpret_cast<const uint4*>(a.w2r) + (size_t)(e_ * 128 + r0 / 16) * 256 + lane;  // tile: 8 k steps x 32 lanes
      const uint8_t* S = a.s2 + ((size_t)e_ * H + r0 + rsc) * 32;
#pragma unroll
      for (int kg = 0; kg < 2; ++kg) {
#pragma unroll
        for (int j = 0; j < 4; ++j) dcx[kg][j] = __ldg(W + (kg * 4 + j) * 32);
        dsx[kg] = *reinterpret_cast<const uint4*>(S + kg * 16);
      }
    }
  };
  if (dir) ld_item(warp, dcA, dscA);
  pdl_wait();
  int ci = 0;
  for (int it = warp; it <= nu; it += 4) {
    if (dir) ld_item(it + 4, dcN, dscN);
    float c[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) c[n][i] = 0.f;
    if (it < nu) {
      const int e = un_e(a, it);
      const uint32_t mask = un_mask(a, it);
      const int cnt = __popc(mask);
      int tcol[NT];
      const uint8_t* xp[NT];
      const uint8_t* xs[NT];
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        tcol[n] = g + 8 * n < cnt ? nth_bit(mask, g + 8 * n) : -1;
        const int brow = tcol[n] >= 0 ? tcol[n] * 8 + un_slot(a, it, tcol[n]) : 0;
        xp[n] = a.hc + (size_t)brow * 256 + 4 * q;
        xs[n] = a.hs + (size_t)brow * 32;
      }
      uint4(&dc)[2][4] = dcA;
      uint4(&dsc)[2] = dscA;
#pragma unroll
      for (int kg = 0; kg < 2; ++kg) {
        const uint8_t* st = nullptr;
        if (!dir) {
          mma::cp_async_wait<DN_NST - 2>();
          __syncwarp();
          issue_next();
          st = ring + (ci % DN_NST) * GS;
          ++ci;
        }
        const uint4 sw4 = dir ? dsc[kg] : *reinterpret_cast<const uint4*>(g_sc(st, lane));
        const uint32_t sw[4] = {sw4.x, sw4.y, sw4.z, sw4.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int ks = kg * 4 + j;
          uint32_t af[4];
          if (dir) {
            af[0] = dc[kg][j].x, af[1] = dc[kg][j].y, af[2] = dc[kg][j].z, af[3] = dc[kg][j].w;
          } else {
            g_frag(st, j, lane, af);
          }
#pragma unroll
          for (int n = 0; n < NT; ++n) {
            if (n == 0 || cnt > 8) {  // warp-uniform
              const bool v = tcol[n] >= 0;
              const uint32_t bb[2] = {v ? ld32(xp[n] + ks * 32) : 0u, v ? ld32(xp[n] + ks * 32 + 16) : 0u};
              const uint32_t sfb = v ? ld32(xs[n] + ks * 4) : 0u;
              mnv(c[n], af, bb, sw[j], sfb);
            }
          }
        }
      }
      const float al2 = a.qs[e * 4 + 3];
#pragma unroll
      for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int rl = g + (i >> 1) * 8, cc = 8 * n + 2 * q + (i & 1);
          if (cc < cnt) {
            const int tt = nth_bit(mask, cc);
            yw[(tt * 8 + un_slot(a, it, tt)) * 16 + rl] = bf16r(__fmul_rn(c[n][i], al2));
          }
        }
    } else {  // shared expert down: bf16 [2048][512], 32 k16 steps, columns = all rows
      bool cv[NT];
      const uint8_t* xp[NT];
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        cv[n] = g + 8 * n < T;
        xp[n] = reinterpret_cast<const uint8_t*>(a.hq + ((size_t)(cv[n] ? g + 8 * n : 0) * NSL + TOPK) * INTER) + 4 * q;
      }
      for (int kg = 0; kg < 8; ++kg) {
        mma::cp_async_wait<DN_NST - 2>();
        __syncwarp();
        issue_next();
        const uint8_t* st = ring + (ci % DN_NST) * GS;
        ++ci;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int off = (kg * 4 + j) * 32;
          uint32_t af[4];
          g_frag(st, j, lane, af);
#pragma unroll
          for (int n = 0; n < NT; ++n) {
            const uint32_t bb[2] = {cv[n] ? ld32(xp[n] + off) : 0u, cv[n] ? ld32(xp[n] + off + 16) : 0u};
            mbf(c[n], af, bb);
          }
        }
      }
#pragma unroll
      for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int rl = g + (i >> 1) * 8, cc = 8 * n + 2 * q + (i & 1);
          if (cc < T) ysh[cc * 16 + rl] = bf16r(c[n][i]);
        }
    }
    if (dir) {
#pragma unroll
      for (int kg = 0; kg < 2; ++kg) {
#pragma unroll
        for (int j = 0; j < 4; ++j) dcA[kg][j] = dcN[kg][j];
        dscA[kg] = dscN[kg];
      }
    }
  }
  mma::cp_async_wait<0>();
  __syncthreads();
  pdl_trigger();
  for (int idx = tid; idx < T * 16; idx += 128) {
    const int t = idx >> 4, rl = idx & 15, r = r0 + rl;
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < TOPK; ++j) acc = __fadd_rn(acc, __fmul_rn(yw[(t * 8 + j) * 16 + rl], a.wts[t * 8 + j]));
    const float routed = bf16r(acc);
    const float sgt = sigmoidf_(ldbf(a.rlog + (size_t)t * a.rlog_stride + NE));
    const float o = __fadd_rn(routed, __fmul_rn(sgt, ysh[t * 16 + rl]));
    if (a.dbg_shared) a.dbg_shared[r] = __float2bfloat16_rn(ysh[t * 16 + rl]);
    if (a.dbg_routed) a.dbg_routed[r] = __float2bfloat16_rn(routed);
    if (a.moe_out) a.moe_out[r] = __float2bfloat16_rn(o);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float m = __fmul_rn(2.0f, sigmoidf_(__fdiv_rn(ldbf(a.inj + t * 8 + s), 4.0f)));
      a.Xout[(size_t)t * H4 + s * H + r] = __float2bfloat16_rn(__fadd_rn(ldbf(a.Xm + (size_t)t * H4 + s * H + r), __fmul_rn(o, m)));
    }
  }
}

}  // namespace tck
}  // namespace q4m
