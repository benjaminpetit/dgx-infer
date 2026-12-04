// Dense prefill GEMM on tensor cores: hand-written mma.sync, weights and scales stay in the
// checkpoint row-major layout. Two operand modes:
//   AF = E4M3 : A = e4m3 bytes + ue8m0 scale per (row, 32 k); weights MXFP8; kind::mxf8f6f4 mma (m16n8k32, 1X scales).
//   AF = BF16 : A = bf16; weights BF16 (cp.async direct) or MXFP8 / NVFP4 weight-only (dequantised to bf16 in the smem
//               tile, exact; NVFP4 ws2 is applied in the epilogue); bf16 mma m16n8k16.
// CTA tile BM x 128 (BM = 64 or 128), 256 threads = 8 warps (2 x 4), 64 B k-tiles (E4M3: 64 k, BF16: 32 k), 4 stages.
// Per-row results do not depend on M, BM or the grid order: the k order is fixed (and split-K is fixed per call site).
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "engine_q4m/dequant.cuh"
#include "engine_q4m/mma_sm121.cuh"
#include "engine_q4m/pf_q4m_ops.hpp"
#include "engine_q4m/quant.cuh"
#include "loader/common.hpp"

namespace q4m {
namespace {

constexpr int BN = 128, NTHR = 256, STAGES = 4, SST = 136;  // SST: staged-epilogue row stride (bf16)
constexpr int GROUP_M = 8;

enum { WM_DIRECT = 0, WM_CONV = 1 };

template <int EPI>
__device__ __forceinline__ int gcol_of(const PgParams& p, int nt, int c) {
  if constexpr (EPI == PGE_HCMIX) return ((c >> 5) * 2048) + 32 * nt + (c & 31);
  else if constexpr (EPI == PGE_SWIGLU_BF) return c < 64 ? 64 * nt + c : p.col0[1] + 64 * nt + (c - 64);
  else return nt * BN + c;
}

__device__ __forceinline__ int seg_of(const PgParams& p, int gcol) {
  int s = 0;
#pragma unroll
  for (int i = 1; i < 4; ++i)
    if (i < p.nseg && gcol >= p.col0[i]) s = i;
  return s;
}

__device__ __forceinline__ int swz64(int row, int ch) { return row * 64 + ((ch ^ ((row >> 1) & 3)) << 4); }

// 16 weights (raw bytes) -> 16 bf16 (two uint4). fmt: PGW_*; raw0/raw1 hold 16 bf16 / 16 e4m3 bytes (raw0) / 16 nibbles (raw0.xy)
__device__ __forceinline__ void conv16(int fmt, const uint4& r0, const uint4& r1, uint32_t sb, uint4& o0, uint4& o1) {
  if (fmt == PGW_BF16) {
    o0 = r0;
    o1 = r1;
    return;
  }
  uint32_t out[8];
  if (fmt == PGW_MXFP8) {
    const uint32_t raw[4] = {r0.x, r0.y, r0.z, r0.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      uint32_t w = raw[i >> 1] >> (16 * (i & 1));
      float v0 = mxfp8_value((uint8_t)(w & 0xff), (uint8_t)sb);
      float v1 = mxfp8_value((uint8_t)((w >> 8) & 0xff), (uint8_t)sb);
      __nv_bfloat162 b = __floats2bfloat162_rn(v0, v1);
      out[i] = *reinterpret_cast<uint32_t*>(&b);
    }
  } else {
    const float sc = e4m3_to_f32((uint8_t)sb);
    const uint32_t raw[2] = {r0.x, r0.y};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      uint32_t w = raw[i >> 2] >> (8 * (i & 3));
      float v0 = e2m1_to_f32(w & 15) * sc;
      float v1 = e2m1_to_f32((w >> 4) & 15) * sc;
      __nv_bfloat162 b = __floats2bfloat162_rn(v0, v1);
      out[i] = *reinterpret_cast<uint32_t*>(&b);
    }
  }
  o0 = make_uint4(out[0], out[1], out[2], out[3]);
  o1 = make_uint4(out[4], out[5], out[6], out[7]);
}

template <int AF, int WMODE, int BM, int EPI>
__global__ void __launch_bounds__(NTHR) pg_kernel(const PgParams p) {
  extern __shared__ __align__(128) uint8_t smem[];
  constexpr int MT = BM / 32;  // m16 tiles per warp
  constexpr int A_BYTES = BM * 64, B_BYTES = BN * 64, STAGE_BYTES = A_BYTES + B_BYTES;
  constexpr int KT_BYTES = 64;                  // bytes per row per k-tile
  constexpr int KT_K = AF == PGA_E4M3 ? 64 : 32;  // k elements per k-tile
  constexpr int SC_ROWS = BM + BN;
  uint8_t* const sc_smem = smem + STAGES * STAGE_BYTES;  // [2][SC_ROWS][8] (E4M3 only)

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp >> 2, wn = warp & 3;
  const int Ntot = p.col0[p.nseg];
  const int ntm = (p.M + BM - 1) / BM;
  int ntn;
  if constexpr (EPI == PGE_HCMIX) ntn = 64;
  else if constexpr (EPI == PGE_SWIGLU_BF) ntn = p.col0[1] / 64;
  else ntn = (Ntot + BN - 1) / BN;
  // GROUP_M rasterisation
  int mt_i, nt_i;
  {
    const int pid = blockIdx.x, width = GROUP_M * ntn;
    const int gid = pid / width, first_m = gid * GROUP_M;
    const int gsz = min(ntm - first_m, GROUP_M);
    mt_i = first_m + (pid % width) % gsz;
    nt_i = (pid % width) / gsz;
  }
  const int m0 = mt_i * BM;
  const int z = blockIdx.z;
  const int Kz = p.K / p.split_k;
  const int kbeg = z * Kz;  // k elements
  const int nk = Kz / KT_K;
  const size_t a_elem = AF == PGA_E4M3 ? 1 : 2;

  // ---- A loader state: BM/64 slots of 16 B per k-tile
  const uint8_t* abase[BM / 64];
  bool avalid[BM / 64];
  uint32_t adst[BM / 64];
#pragma unroll
  for (int r = 0; r < BM / 64; ++r) {
    const int i = tid + NTHR * r, row = i >> 2, ch = i & 3;
    const int grow = m0 + row;
    avalid[r] = grow < p.M;
    abase[r] = static_cast<const uint8_t*>(p.a) + (size_t)(avalid[r] ? grow : 0) * p.lda * a_elem + (size_t)kbeg * a_elem + ch * 16;
    adst[r] = A_BYTES * 0 + swz64(row, ch);
  }

  // ---- B loader state
  const uint8_t* bbase[2];
  bool bvalid[2];
  uint32_t bdst[2];
  // CONV state
  const uint8_t* cw = nullptr;
  const uint8_t* csc = nullptr;
  int cfmt = 0, crow = 0, chalf = 0;
  bool cvalid = false;
  if constexpr (WMODE == WM_DIRECT) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int i = tid + NTHR * r, row = i >> 2, ch = i & 3;
      const int gc = gcol_of<EPI>(p, nt_i, row);
      bvalid[r] = gc < Ntot;
      const int sg = seg_of(p, gc);
      const PgSeg& sgm = p.seg[sg];
      const size_t rb = (size_t)p.K * (sgm.wfmt == PGW_BF16 ? 2 : 1);
      bbase[r] = sgm.w + (size_t)(bvalid[r] ? gc - p.col0[sg] : 0) * rb + (size_t)kbeg * (sgm.wfmt == PGW_BF16 ? 2 : 1) + ch * 16;
      bdst[r] = swz64(row, ch);
    }
  } else {
    crow = tid >> 1;
    chalf = tid & 1;
    const int gc = gcol_of<EPI>(p, nt_i, crow);
    cvalid = gc < Ntot;
    const int sg = seg_of(p, gc);
    const PgSeg& sgm = p.seg[sg];
    cfmt = sgm.wfmt;
    const int lr = cvalid ? gc - p.col0[sg] : 0;
    cw = sgm.w + (size_t)lr * p.K * (cfmt == PGW_BF16 ? 2 : cfmt == PGW_MXFP8 ? 1 : 0) + (cfmt == PGW_NVFP4 ? (size_t)lr * (p.K / 2) : 0);
    csc = sgm.sc ? sgm.sc + (size_t)lr * (cfmt == PGW_MXFP8 ? p.K / 32 : p.K / 16) : nullptr;
  }

  // ---- scale loader (E4M3): thread tid < SC_ROWS owns one scale row (A rows first, then B rows)
  const uint8_t* srow_ptr = nullptr;
  int srow_nsc = 0;
  bool s_ok8 = false;
  if constexpr (AF == PGA_E4M3) {
    if (tid < SC_ROWS) {
      if (tid < BM) {
        const int grow = min(m0 + tid, p.M - 1);
        srow_ptr = p.as + (size_t)grow * p.ldas;
        srow_nsc = p.ldas;
      } else {
        const int gc = gcol_of<EPI>(p, nt_i, tid - BM);
        if (gc < Ntot) {
          const int sg = seg_of(p, gc);
          srow_nsc = p.K / 32;
          srow_ptr = p.seg[sg].sc + (size_t)(gc - p.col0[sg]) * srow_nsc;
        }
      }
      if (srow_ptr != nullptr) {  // H1/B3: split-K slice z starts at k element kbeg, i.e. at scale column kbeg / 32 (0 for split_k == 1)
        srow_ptr += kbeg / 32;
        srow_nsc -= kbeg / 32;
      }
      s_ok8 = (srow_ptr != nullptr) && ((srow_nsc & 7) == 0) && (((uintptr_t)srow_ptr & 7) == 0);
    }
  }
  uint64_t sc_regs = 0;
  auto sc_fetch = [&](int chunk) {
    sc_regs = 0;
    if (srow_ptr == nullptr) return;
    const int ks = chunk * 8;
    if (s_ok8) {
      sc_regs = *reinterpret_cast<const uint64_t*>(srow_ptr + ks);
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i)
        if (ks + i < srow_nsc) sc_regs |= (uint64_t)srow_ptr[ks + i] << (8 * i);
    }
  };
  auto sc_store = [&](int chunk) {
    if (tid < SC_ROWS) *reinterpret_cast<uint64_t*>(sc_smem + ((chunk & 1) * SC_ROWS + tid) * 8) = sc_regs;
  };

  // ---- tile loads
  uint4 craw0 = make_uint4(0, 0, 0, 0), craw1 = make_uint4(0, 0, 0, 0);
  uint32_t csb = 0;
  auto conv_fetch = [&](int kt) {
    craw0 = make_uint4(0, 0, 0, 0);
    craw1 = make_uint4(0, 0, 0, 0);
    csb = 0;
    if (!cvalid) return;
    const int k0 = kbeg + kt * 32;  // elements
    if (cfmt == PGW_BF16) {
      const uint4* g = reinterpret_cast<const uint4*>(cw + (size_t)(k0 + 16 * chalf) * 2);
      craw0 = g[0];
      craw1 = g[1];
    } else if (cfmt == PGW_MXFP8) {
      craw0 = *reinterpret_cast<const uint4*>(cw + k0 + 16 * chalf);
      csb = csc[k0 / 32];
    } else {
      const uint2 v = *reinterpret_cast<const uint2*>(cw + (k0 + 16 * chalf) / 2);
      craw0 = make_uint4(v.x, v.y, 0, 0);
      csb = csc[(k0 + 16 * chalf) / 16];
    }
  };
  auto conv_store = [&](int stage) {
    uint4 o0, o1;
    if (cvalid) conv16(cfmt, craw0, craw1, csb, o0, o1);
    else {
      o0 = make_uint4(0, 0, 0, 0);
      o1 = o0;
    }
    uint8_t* sb = smem + stage * STAGE_BYTES + A_BYTES;
    *reinterpret_cast<uint4*>(sb + swz64(crow, chalf * 2)) = o0;
    *reinterpret_cast<uint4*>(sb + swz64(crow, chalf * 2 + 1)) = o1;
  };
  auto load_tile = [&](int kt, int stage) {
    uint8_t* sa = smem + stage * STAGE_BYTES;
    uint8_t* sb = sa + A_BYTES;
#pragma unroll
    for (int r = 0; r < BM / 64; ++r)
      mma::cp_async16_zfill(sa + adst[r], abase[r] + (size_t)kt * KT_BYTES, avalid[r] ? 16 : 0);
    if constexpr (WMODE == WM_DIRECT) {
#pragma unroll
      for (int r = 0; r < 2; ++r) mma::cp_async16_zfill(sb + bdst[r], bbase[r] + (size_t)kt * KT_BYTES, bvalid[r] ? 16 : 0);
    }
  };

  float acc[MT][4][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;

  // ---- prologue
  if constexpr (AF == PGA_E4M3) {
    sc_fetch(0);
    sc_store(0);
  }
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < nk) {
      load_tile(s, s);
      if constexpr (WMODE == WM_CONV) {
        conv_fetch(s);
        conv_store(s);
      }
    }
    mma::cp_async_commit();
  }
  if constexpr (WMODE == WM_CONV) {
    if (STAGES - 1 < nk) conv_fetch(STAGES - 1);
  }

  // per-lane ldmatrix offsets
  const int a_lrow = (lane & 7) + ((lane >> 3) & 1) * 8, a_lch = lane >> 4;
  const int b_lrow = (lane & 7) + (lane >> 4) * 8, b_lch = (lane >> 3) & 1;

  for (int kt = 0; kt < nk; ++kt) {
    mma::cp_async_wait<STAGES - 2>();
    __syncthreads();
    if constexpr (AF == PGA_E4M3) {
      if ((kt & 3) == 0 && ((kt >> 2) + 1) * 4 < nk) sc_fetch((kt >> 2) + 1);
    }
    {
      const int nxt = kt + STAGES - 1;
      if (nxt < nk) {
        load_tile(nxt, nxt % STAGES);
        if constexpr (WMODE == WM_CONV) {
          conv_store(nxt % STAGES);
          if (nxt + 1 < nk) conv_fetch(nxt + 1);
        }
      }
      mma::cp_async_commit();
    }
    const uint8_t* sa = smem + (kt % STAGES) * STAGE_BYTES;
    const uint8_t* sb = sa + A_BYTES;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      uint32_t af[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int row = wm * (BM / 2) + mt * 16 + a_lrow;
        mma::ldmatrix_x4(af[mt], sa + swz64(row, 2 * j + a_lch));
      }
      uint32_t bfr[4][2];
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        const int row = wn * 32 + np * 16 + b_lrow;
        uint32_t r4[4];
        mma::ldmatrix_x4(r4, sb + swz64(row, 2 * j + b_lch));
        bfr[2 * np][0] = r4[0];
        bfr[2 * np][1] = r4[1];
        bfr[2 * np + 1][0] = r4[2];
        bfr[2 * np + 1][1] = r4[3];
      }
      if constexpr (AF == PGA_E4M3) {
        const uint8_t* scb = sc_smem + (((kt >> 2) & 1) * SC_ROWS) * 8;
        const int kk = (kt & 3) * 2 + j;
        uint32_t sfa[MT], sfb[4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
          sfa[mt] = scb[(wm * (BM / 2) + mt * 16 + (lane & 1) * 8 + (lane >> 2)) * 8 + kk];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) sfb[nt] = scb[(BM + wn * 32 + nt * 8 + (lane >> 2)) * 8 + kk];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) mma::mma_mxf8_16832(acc[mt][nt], af[mt], bfr[nt], sfa[mt], sfb[nt]);
      } else {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) mma::mma_bf16_16816(acc[mt][nt], af[mt], bfr[nt]);
      }
    }
    if constexpr (AF == PGA_E4M3) {
      if ((kt & 3) == 3 && ((kt >> 2) + 1) * 4 < nk) sc_store((kt >> 2) + 1);
    }
  }

  // ---------------------------------------------------------------- epilogues
  const int g = lane >> 2, q = lane & 3;
  if constexpr (EPI == PGE_STORE) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int row = m0 + wm * (BM / 2) + mt * 16 + g + h * 8;
          const int gc = gcol_of<EPI>(p, nt_i, wn * 32 + nt * 8 + 2 * q);
          if (row >= p.M || gc >= Ntot) continue;
          const float v0 = acc[mt][nt][2 * h], v1 = acc[mt][nt][2 * h + 1];
          if (p.split_k > 1) {
            float* pd = p.part + ((size_t)z * p.M + row) * Ntot + gc;
            if (gc + 1 < Ntot) {
              if ((((uintptr_t)pd) & 7) == 0) *reinterpret_cast<float2*>(pd) = make_float2(v0, v1);
              else { pd[0] = v0; pd[1] = v1; }  // H1/C4: odd Ntot: the pair is only 4 B aligned
            } else pd[0] = v0;
            continue;
          }
          const int sg = seg_of(p, gc);
          const PgSeg& sgm = p.seg[sg];
          const int lc = gc - p.col0[sg];
          const bool two = (gc + 1 < p.col0[sg + 1]);
          float o0 = v0 * sgm.ws2, o1 = v1 * sgm.ws2;
          if (sgm.silu4) {
            o0 = siluf_(bf16r(o0) / 4.0f);
            o1 = siluf_(bf16r(o1) / 4.0f);
          }
          bf16* dst = sgm.y + (size_t)row * sgm.ldy + lc;
          if (two && (((uintptr_t)dst) & 3) == 0) *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(o0, o1);
          else if (two) { dst[0] = __float2bfloat16_rn(o0); dst[1] = __float2bfloat16_rn(o1); }  // H1/C4: odd ldy / unaligned y
          else dst[0] = __float2bfloat16_rn(o0);
        }
  } else if constexpr (EPI == PGE_COMBINE) {
    const PgSeg& sgm = p.seg[0];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int row = m0 + wm * (BM / 2) + mt * 16 + g + h * 8;
          const int gc = nt_i * BN + wn * 32 + nt * 8 + 2 * q;
          if (row >= p.M || gc >= Ntot) continue;
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int n = gc + e;
            const bf16 b = __float2bfloat16_rn(acc[mt][nt][2 * h + e] * sgm.ws2);
            if (sgm.y) sgm.y[(size_t)row * sgm.ldy + n] = b;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
              const size_t i = (size_t)row * 8192 + s * 2048 + n;
              const float m = __fmul_rn(2.0f, sigmoidf_(__fdiv_rn(ldbf(p.inj + (size_t)row * 4 + s), 4.0f)));
              const float v = __fadd_rn(ldbf(p.Xres + i), __fmul_rn(ldbf(&b), m));
              p.Xout[i] = __float2bfloat16_rn(v);
            }
          }
        }
  } else {
    // staged epilogues (HCMIX, SWIGLU_BF, COMBINE_ST): bf16(acc * ws2) tile -> smem [BM][SST]
    mma::cp_async_wait<0>();
    __syncthreads();
    bf16* st = reinterpret_cast<bf16*>(smem);
    const float ws2 = p.seg[0].ws2;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r = wm * (BM / 2) + mt * 16 + g + h * 8, c = wn * 32 + nt * 8 + 2 * q;
          *reinterpret_cast<__nv_bfloat162*>(st + r * SST + c) =
              __floats2bfloat162_rn(acc[mt][nt][2 * h] * ws2, acc[mt][nt][2 * h + 1] * ws2);
        }
    __syncthreads();
    if constexpr (EPI == PGE_COMBINE_ST) {
      // y = bf16(acc); Xout[t][s*2048 + c] = bf16(Xres + y * 2 sigmoid(inj[t][s] / 4)): one warp per row, 4 consecutive columns (8 B) per lane
      const PgSeg& sgm = p.seg[0];
      const int c0 = nt_i * BN + lane * 4;
      for (int r = warp; r < BM; r += 8) {
        const int t = m0 + r;
        if (t >= p.M || c0 >= Ntot) continue;
        const uint2 bv = *reinterpret_cast<const uint2*>(st + r * SST + lane * 4);
        if (sgm.y) *reinterpret_cast<uint2*>(sgm.y + (size_t)t * sgm.ldy + c0) = bv;
        const float b0 = __uint_as_float(bv.x << 16), b1 = __uint_as_float(bv.x & 0xffff0000u);
        const float b2 = __uint_as_float(bv.y << 16), b3 = __uint_as_float(bv.y & 0xffff0000u);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float m = __fmul_rn(2.0f, sigmoidf_(__fdiv_rn(ldbf(p.inj + (size_t)t * 4 + s), 4.0f)));
          const size_t i = (size_t)t * 8192 + s * 2048 + c0;
          const uint2 xv = *reinterpret_cast<const uint2*>(p.Xres + i);
          const __nv_bfloat162 o01 = __floats2bfloat162_rn(__fadd_rn(__uint_as_float(xv.x << 16), __fmul_rn(b0, m)),
                                                           __fadd_rn(__uint_as_float(xv.x & 0xffff0000u), __fmul_rn(b1, m)));
          const __nv_bfloat162 o23 = __floats2bfloat162_rn(__fadd_rn(__uint_as_float(xv.y << 16), __fmul_rn(b2, m)),
                                                           __fadd_rn(__uint_as_float(xv.y & 0xffff0000u), __fmul_rn(b3, m)));
          uint2 ov;
          ov.x = *reinterpret_cast<const uint32_t*>(&o01);
          ov.y = *reinterpret_cast<const uint32_t*>(&o23);
          *reinterpret_cast<uint2*>(p.Xout + i) = ov;
        }
      }
    } else if constexpr (EPI == PGE_HCMIX) {
      constexpr int RU = 4;  // rows per iteration: all xn loads of the group are issued before any use
      for (int r0 = warp; r0 < BM; r0 += 8 * RU) {
        float xv[RU][4];
#pragma unroll
        for (int u = 0; u < RU; ++u) {
          const int t = m0 + r0 + 8 * u;
#pragma unroll
          for (int s = 0; s < 4; ++s)
            xv[u][s] = (r0 + 8 * u < BM && t < p.M) ? ldbf(p.xn + (size_t)t * 4 * 2048 + s * 2048 + 32 * nt_i + lane) : 0.f;
        }
#pragma unroll
        for (int u = 0; u < RU; ++u) {
          const int r = r0 + 8 * u, t = m0 + r;
          if (r >= BM || t >= p.M) continue;  // warp-uniform
          const int hcol = 32 * nt_i + lane;
          if (p.gdbg)
            for (int s = 0; s < 4; ++s) p.gdbg[(size_t)t * 8192 + s * 2048 + hcol] = st[r * SST + s * 32 + lane];
          float a2 = 0.f;
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            float sg = sigmoidf_(ldbf(st + r * SST + s * 32 + lane));
            if (p.mix_mode >= 1) sg = bf16r(sg);
            float pr = __fmul_rn(sg, xv[u][s]);
            if (p.mix_mode >= 2) pr = bf16r(pr);
            a2 = __fadd_rn(a2, pr);
          }
          const bf16 bv = __float2bfloat16_rn(__fdiv_rn(a2, 4.0f));
          p.bi[(size_t)t * 2048 + hcol] = bv;
          if (p.biq) {
            uint8_t qq, sb;
            mxfp8_quant_lane(__bfloat162float(bv), qq, sb);
            p.biq[(size_t)t * 2048 + hcol] = qq;
            if (lane == 0) p.bis[(size_t)t * p.ldbis + nt_i] = sb;
          }
        }
      }
    } else {  // SWIGLU_BF: shared expert, h = bf16(bf16(silu(g)) * u) with g, u the bf16 GEMM outputs (Q2 shared_act)
      for (int r = warp; r < BM; r += 8) {
        const int t = m0 + r;
        if (t >= p.M) continue;
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int c = lane + 32 * hh;
          const float gv = ldbf(st + r * SST + c), uv = ldbf(st + r * SST + 64 + c);
          const float sg = bf16r(siluf_(gv));
          p.hbf[(size_t)t * p.ldhbf + 64 * nt_i + c] = __float2bfloat16_rn(__fmul_rn(sg, uv));
        }
      }
    }
  }
}

// split-K reduction in split order + the per-segment STORE epilogue
__global__ void pg_splitk_reduce_kernel(const PgParams p) {
  const int Ntot = p.col0[p.nseg];
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)p.M * Ntot) return;
  const int row = (int)(i / Ntot), gc = (int)(i % Ntot);
  float a = 0.f;
  for (int z = 0; z < p.split_k; ++z) a += p.part[((size_t)z * p.M + row) * Ntot + gc];
  const int sg = seg_of(p, gc);
  const PgSeg& sgm = p.seg[sg];
  float o = a * sgm.ws2;
  if (sgm.silu4) o = siluf_(bf16r(o) / 4.0f);
  sgm.y[(size_t)row * sgm.ldy + (gc - p.col0[sg])] = __float2bfloat16_rn(o);
}

template <int AF, int WMODE, int BM, int EPI>
void launch(const PgParams& p, cudaStream_t s) {
  constexpr int SC = AF == PGA_E4M3 ? 2 * (BM + BN) * 8 : 0;
  constexpr size_t SMEM = (size_t)STAGES * (BM * 64 + BN * 64) + SC;
  static_assert(SMEM >= (size_t)BM * SST * 2 || true, "");
  static bool attr = false;
  if (!attr) {
    CUDA_CHECK(cudaFuncSetAttribute(pg_kernel<AF, WMODE, BM, EPI>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM));
    attr = true;
  }
  int ntn;
  if (EPI == PGE_HCMIX) ntn = 64;
  else if (EPI == PGE_SWIGLU_BF) ntn = p.col0[1] / 64;
  else ntn = (p.col0[p.nseg] + BN - 1) / BN;
  const int ntm = (p.M + BM - 1) / BM;
  dim3 grid((unsigned)(ntm * ntn), 1, (unsigned)p.split_k);
  pg_kernel<AF, WMODE, BM, EPI><<<grid, NTHR, SMEM, s>>>(p);
  CUDA_CHECK(cudaGetLastError());
}

template <int AF, int WMODE, int EPI>
void launch_bm(const PgParams& p, cudaStream_t s) {
  // BM = 64 when M is small or the 128-row grid would leave the GPU under-filled (per-row results are unchanged)
  int ntn = EPI == PGE_HCMIX ? 64 : EPI == PGE_SWIGLU_BF ? p.col0[1] / 64 : (p.col0[p.nseg] + BN - 1) / BN;
  const long tiles128 = (long)((p.M + 127) / 128) * ntn * p.split_k;
  if (p.bm == 64 || p.M <= 64 || (p.bm != 128 && tiles128 < 96)) launch<AF, WMODE, 64, EPI>(p, s);
  else launch<AF, WMODE, 128, EPI>(p, s);
}

__global__ void mxfp8_quant_rows_kernel(const bf16* x, int ldx, int T, int K, uint8_t* xq, uint8_t* xs, int ldxs) {
  const size_t gw = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;  // H1/C6: 64-bit warp index
  const int lane = threadIdx.x & 31;
  const int nbk = K / 32;
  if (gw >= (size_t)T * nbk) return;
  const unsigned g32 = (unsigned)gw;  // < 2^32 after the bounds check: 32-bit div / mod
  const int t = (int)(g32 / (unsigned)nbk), kb = (int)(g32 % (unsigned)nbk);
  const float v = ldbf(x + (size_t)t * ldx + kb * 32 + lane);
  uint8_t qq, sb;
  mxfp8_quant_lane(v, qq, sb);
  xq[(size_t)t * K + kb * 32 + lane] = qq;
  if (lane == 0) xs[(size_t)t * ldxs + kb] = sb;
}

}  // namespace

void mxfp8_quant_rows(const bf16* x, int ldx, int T, int K, uint8_t* xq, uint8_t* xs, int ldxs, cudaStream_t s) {
  if (T <= 0) return;
  const size_t warps = (size_t)T * (K / 32);
  mxfp8_quant_rows_kernel<<<(unsigned)((warps * 32 + 255) / 256), 256, 0, s>>>(x, ldx, T, K, xq, xs, ldxs);
  CUDA_CHECK(cudaGetLastError());
}

static bool g_combine_staged = !getenv("DGXI_Q4_COMBINE_SCALAR");
void pg_set_combine_staged(bool on) { g_combine_staged = on; }

void pg_gemm(const PgParams& p, cudaStream_t s) {
  auto bad = [](const std::string& m) { throw std::runtime_error("pg_gemm: " + m); };
  if (p.M <= 0) return;
  if (p.nseg < 1 || p.nseg > 4) bad("nseg");
  const int kt_k = p.afmt == PGA_E4M3 ? 64 : 32;
  if (p.K % kt_k) bad("K must be a multiple of " + std::to_string(kt_k));
  if (p.split_k < 1 || p.K % (p.split_k * kt_k)) bad("split_k does not divide K");
  if (p.split_k > 1 && p.epi != PGE_STORE && p.epi != PGE_SILU4) bad("split-K only for STORE/SILU4");
  if (p.split_k > 1 && !p.part) bad("split-K needs partials");
  const size_t ae = p.afmt == PGA_E4M3 ? 1 : 2;
  if ((((uintptr_t)p.a) & 15) || ((size_t)p.lda * ae) % 16) bad("A must be 16 B aligned");
  bool all_bf16 = true;
  for (int i = 0; i < p.nseg; ++i) {
    if (p.col0[i + 1] - p.col0[i] != p.seg[i].rows) bad("col0 / rows mismatch");
    if (p.col0[i] & 1) bad("segment starts must be even");
    const PgSeg& sg = p.seg[i];
    if (sg.wfmt != PGW_BF16) all_bf16 = false;
    if (p.afmt == PGA_E4M3 && sg.wfmt != PGW_MXFP8) bad("E4M3 activations need MXFP8 weights");
    const size_t rb = (size_t)p.K * (sg.wfmt == PGW_BF16 ? 2 : sg.wfmt == PGW_MXFP8 ? 1 : 0) + (sg.wfmt == PGW_NVFP4 ? p.K / 2 : 0);
    if ((((uintptr_t)sg.w) & 15) || rb % 16) bad("weight rows must be 16 B aligned");
    if (sg.wfmt != PGW_BF16 && !sg.sc) bad("missing weight scales");
    if (p.epi != PGE_HCMIX && p.epi != PGE_SWIGLU_BF && p.split_k == 1 && !sg.y) bad("missing output");
  }
  if (p.afmt == PGA_E4M3 && (!p.as || p.ldas % 16 || p.ldas < p.K / 32)) bad("bad activation scales");
  if (p.epi == PGE_COMBINE && (p.nseg != 1 || p.col0[1] != 2048 || p.afmt != PGA_E4M3)) bad("COMBINE shape");
  if (p.epi == PGE_HCMIX && (p.nseg != 1 || p.col0[1] != 8192 || p.afmt != PGA_BF16)) bad("HCMIX shape");
  if (p.epi == PGE_SWIGLU_BF && (p.nseg != 2 || p.seg[0].rows != p.seg[1].rows || p.seg[0].rows % 64 || p.afmt != PGA_BF16 || !p.hbf)) bad("SWIGLU_BF shape");
  switch (p.epi) {
    case PGE_STORE:
    case PGE_SILU4:
      if (p.afmt == PGA_E4M3) launch_bm<PGA_E4M3, WM_DIRECT, PGE_STORE>(p, s);
      else if (all_bf16) launch_bm<PGA_BF16, WM_DIRECT, PGE_STORE>(p, s);
      else launch_bm<PGA_BF16, WM_CONV, PGE_STORE>(p, s);
      break;
    case PGE_COMBINE:
      if (g_combine_staged) launch_bm<PGA_E4M3, WM_DIRECT, PGE_COMBINE_ST>(p, s);
      else launch_bm<PGA_E4M3, WM_DIRECT, PGE_COMBINE>(p, s);
      break;
    case PGE_SWIGLU_BF: launch_bm<PGA_BF16, WM_DIRECT, PGE_SWIGLU_BF>(p, s); break;
    case PGE_HCMIX:
      if (all_bf16) launch_bm<PGA_BF16, WM_DIRECT, PGE_HCMIX>(p, s);
      else launch_bm<PGA_BF16, WM_CONV, PGE_HCMIX>(p, s);
      break;
    default: bad("epilogue");
  }
  if (p.split_k > 1) {
    const size_t n = (size_t)p.M * p.col0[p.nseg];
    pg_splitk_reduce_kernel<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(p);
    CUDA_CHECK(cudaGetLastError());
  }
}

}  // namespace q4m
