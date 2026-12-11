// Row-invariant tensor-core verify kernels: standalone prototype + microbenchmark (docs/qwen4_tc_rows_proto.md; step 3 of
// docs/qwen4_batched_guesses.md, ferrite study item 5). NO engine integration: the production kernels (spec_moe.cu, spec_gemv.cu, spec_hc.cu) are
// linked unchanged as the "current" CUDA-core baseline; the prototypes below use block-scaled / bf16 mma.sync on sm_121a with
//   * the reference activation quantisers unchanged (nvfp4_quant_group_codes with the expert's static input scale; mxfp8_quant_lane),
//   * the same weights, the same formats (NVFP4 W4A4 routed experts, MXFP8 W8A8 dense, BF16 shared expert / HC / lm_head),
//   * a fixed K order per output element (fixed split-K, fixed reduction order), the activation rows as the MMA N dimension (columns),
//     so a row's result cannot depend on how many rows (or which) share the launch, and T = 1 runs the same kernel.
// Measured per kernel and row count: us (cold L2, CUDA events), % of the byte floor (B = 234 GB/s), bitwise row invariance (row t alone == row t in
// any batch), the difference to the current kernel's output and the distance of both to an fp64 reference of the same quantised operands.
//   weights: tools/q4m_cuda/tc_rows_extract.py <model> <dir>    (real layer 20 MoE / GDN / HC, layer 3 attention; lm_head is synthetic)
//   build:   nvcc -O3 -std=c++20 -arch=sm_121a -I csrc tools/q4m_cuda/tc_rows_bench.cu csrc/engine_q4m/spec_{moe,gemv,hc}.cu csrc/engine_q4m/tc_rows.cu -o tc_rows_bench
//   TC1:     sections prow (A-row probe) and eng (engine kernels vs prototype, needs RN mode: args ... 1 1)
//   run:     tc_rows_bench <dir> [sections=probe,moe,dense,hc,head] [moe_trials=6] [reps=30]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "engine_q4m/fast_common.cuh"
#include "engine_q4m/mma_sm121.cuh"
#include "engine_q4m/spec.hpp"
#include "engine_q4m/tc_rows.hpp"  // TC1 engine kernels (section eng)

using namespace q4m;
#define CK(x)                                                                                    \
  do {                                                                                           \
    cudaError_t e_ = (x);                                                                        \
    if (e_ != cudaSuccess) {                                                                     \
      fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);         \
      exit(1);                                                                                   \
    }                                                                                            \
  } while (0)

namespace {
constexpr int NSL = TOPK + 1;
constexpr int NRH = LOWRANK + 4;  // 260 HC down rows (256 low-rank + 4 inject)
constexpr int TCM = 16;           // max rows of the prototype
constexpr double BW = 234.0;      // GB/s, profile2 bwbench

// ================================================================================================ device helpers
template <int BA, int BB>
__device__ __forceinline__ void mma_mxf8_b(float c[4], const uint32_t a[4], const uint32_t b[2], uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "n"(BA), "n"(0), "r"(sfb), "n"(BB), "n"(0));
}
// scale byte j of the u32 (4 consecutive k32 steps per register)
__device__ __forceinline__ void mma_mxf8_sel0(float c[4], const uint32_t a[4], const uint32_t b[2], uint32_t sfa, uint32_t sfb, int j) {
  switch (j) {
    case 0: mma_mxf8_b<0, 0>(c, a, b, sfa, sfb); break;
    case 1: mma_mxf8_b<1, 1>(c, a, b, sfa, sfb); break;
    case 2: mma_mxf8_b<2, 2>(c, a, b, sfa, sfb); break;
    default: mma_mxf8_b<3, 3>(c, a, b, sfa, sfb); break;
  }
}
__constant__ int c_rn_mx = 0;
__device__ __forceinline__ void mma_mxf8_sel(float c[4], const uint32_t a[4], const uint32_t b[2], uint32_t sfa, uint32_t sfb, int j) {
  if (c_rn_mx) {
    float t[4] = {0.f, 0.f, 0.f, 0.f};
    mma_mxf8_sel0(t, a, b, sfa, sfb, j);
#pragma unroll
    for (int i = 0; i < 4; ++i) c[i] = __fadd_rn(c[i], t[i]);
  } else mma_mxf8_sel0(c, a, b, sfa, sfb, j);
}
// RN mode (c_rn = 1): every MMA starts from C = 0 and its partial is added to the fp32 accumulator with an IEEE round-to-nearest add, so the
// tensor core's internal accumulation (truncating alignment, see the probe) only ever sums one k step. Fixed order either way.
__constant__ int c_rn = 0;
__device__ __forceinline__ void acc4(float c[4], const float t[4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) c[i] = __fadd_rn(c[i], t[i]);
}
__device__ __forceinline__ void mbf(float c[4], const uint32_t a[4], const uint32_t b[2]) {
  if (c_rn) {
    float t[4] = {0.f, 0.f, 0.f, 0.f};
    mma::mma_bf16_16816(t, a, b);
    acc4(c, t);
  } else mma::mma_bf16_16816(c, a, b);
}
__device__ __forceinline__ void mnv(float c[4], const uint32_t a[4], const uint32_t b[2], uint32_t sfa, uint32_t sfb) {
  if (c_rn) {
    float t[4] = {0.f, 0.f, 0.f, 0.f};
    mma::mma_nvf4_16864(t, a, b, sfa, sfb);
    acc4(c, t);
  } else mma::mma_nvf4_16864(c, a, b, sfa, sfb);
}
__device__ __forceinline__ uint32_t ldu32(const void* p) { return __ldg(reinterpret_cast<const unsigned*>(p)); }
__device__ __forceinline__ int nth_bit(uint32_t m, int n) {
  for (int i = 0; i < n; ++i) m &= m - 1;
  return m ? __ffs(m) - 1 : -1;
}
__device__ __forceinline__ void u4w(const uint4& v, uint32_t w[4]) {
  w[0] = v.x;
  w[1] = v.y;
  w[2] = v.z;
  w[3] = v.w;
}

// Fragment repack (load time, pure byte permutation): src [R][RB] (k contiguous) -> [R/16][RB/32][lane][16 B] holding the m16 A fragment
// {row g bytes 4q.., row g+8 bytes 4q.., row g bytes 16+4q.., row g+8 bytes 16+4q..} of every 32-byte k step. The same byte pattern serves
// nvf4 (k64 / 32 B), mxf8 (k32 / 32 B) and bf16 (k16 / 32 B). One coalesced 16-byte load per lane per k step and 16-row tile.
__global__ void repack_kernel(const uint8_t* src, uint8_t* dst, long R, int RB) {
  const long nks = RB / 32, total = R / 16 * nks * 32;
  for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < total; i += (long)gridDim.x * blockDim.x) {
    const int lane = (int)(i & 31), g = lane >> 2, q = lane & 3;
    const long ks = (i >> 5) % nks, tile = (i >> 5) / nks;
    const uint8_t* r0 = src + (tile * 16 + g) * (long)RB + ks * 32;
    const uint8_t* r1 = r0 + 8L * RB;
    uint4 v;
    v.x = *reinterpret_cast<const uint32_t*>(r0 + 4 * q);
    v.y = *reinterpret_cast<const uint32_t*>(r1 + 4 * q);
    v.z = *reinterpret_cast<const uint32_t*>(r0 + 16 + 4 * q);
    v.w = *reinterpret_cast<const uint32_t*>(r1 + 16 + 4 * q);
    *reinterpret_cast<uint4*>(dst + i * 16) = v;
  }
}

// ================================================================================================ MMA probe (instruction level)
// A [16][nks*32] bytes, B [8][nks*32] bytes, SA [16][nks*4], SB [8][nks*4] (nvf4: 4 ue4m3 per k step; mxf8: byte 0 = the ue8m0 of the k step)
template <int KIND>  // 0 nvf4 m16n8k64, 1 mxf8 m16n8k32, 2 bf16 m16n8k16
__global__ void probe_kernel(const uint8_t* A, const uint8_t* B, const uint8_t* SA, const uint8_t* SB, int nks, float* D) {
  const int lane = threadIdx.x, g = lane >> 2, q = lane & 3, RB = nks * 32;
  float c[4] = {0.f, 0.f, 0.f, 0.f};
  for (int ks = 0; ks < nks; ++ks) {
    const uint32_t a[4] = {*(const uint32_t*)(A + g * RB + ks * 32 + 4 * q), *(const uint32_t*)(A + (g + 8) * RB + ks * 32 + 4 * q),
                           *(const uint32_t*)(A + g * RB + ks * 32 + 16 + 4 * q), *(const uint32_t*)(A + (g + 8) * RB + ks * 32 + 16 + 4 * q)};
    const uint32_t b[2] = {*(const uint32_t*)(B + g * RB + ks * 32 + 4 * q), *(const uint32_t*)(B + g * RB + ks * 32 + 16 + 4 * q)};
    const uint32_t sfa = *(const uint32_t*)(SA + (((lane & 1) * 8 + (lane >> 2)) * nks + ks) * 4);
    const uint32_t sfb = *(const uint32_t*)(SB + (g * nks + ks) * 4);
    if (KIND == 0) mma::mma_nvf4_16864(c, a, b, sfa, sfb);
    else if (KIND == 1) mma_mxf8_b<0, 0>(c, a, b, sfa, sfb);
    else mma::mma_bf16_16816(c, a, b);
  }
  D[g * 8 + 2 * q] = c[0];
  D[g * 8 + 2 * q + 1] = c[1];
  D[(g + 8) * 8 + 2 * q] = c[2];
  D[(g + 8) * 8 + 2 * q + 1] = c[3];
}

// ================================================================================================ MoE (routed NVFP4 W4A4 + BF16 shared)
struct TMoe {
  int T, maxu;
  const bf16* bi;  // [T][H]
  const int32_t* n_u;
  const int32_t* u_exp;
  const uint32_t* u_mask;
  const int8_t* u_slot;  // [maxu][16]
  const uint8_t *w13r, *s13, *w2r, *s2;
  const float* qs;
  const uint8_t *shgur, *shdr;  // repacked shared gate/up [1024][4096 B], down [2048][1024 B]
  bf16* hq;                     // [T][9][512]
  uint8_t* hc;                  // [T][8][256] NVFP4 codes of h requantised with the down input scale (= build_hs)
  uint8_t* hs;                  // [T][8][32] their e4m3 block scales
  const float* wts;
  const bf16* rlog;
  const bf16* Xm;
  const bf16* inj;
  bf16* Xout;
};
constexpr int GU_CS = 1040, GU_SS = 132;  // smem activation code row (1024 + 16 B: conflict-free b0/b1), scale row (33 words)
size_t tgu_smem(int ntm) { return (size_t)ntm * 8 * (GU_CS + GU_SS) + 4 * 256 * 4; }

// Gate/up. Routed CTA = (union entry u, 64 intermediate rows); warp = 16 rows: one gate and one up m16 tile, all 32 k64 steps in order, the
// rows that chose the expert as the N columns (<= 16: NTM n8 tiles). The CTA quantises its columns with the expert's gate input scale (the T = 1
// quantiser). Epilogue: g = bf16(acc * alpha1), u likewise, h = bf16(silu(g) * u) -> hq; h requantised with the expert's down input scale -> hc/hs.
// Shared-expert CTA = 16 intermediate rows, warps = 4 fixed K quarters (bf16 m16n8k16), partials summed in warp order.
template <int NTM>
__global__ void __launch_bounds__(128) tgu_kernel(const TMoe a) {
  extern __shared__ __align__(16) uint8_t sm[];
  __shared__ int s_colt[TCM], s_slot[TCM], s_n;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const int nrouted = a.maxu * 8;
  if ((int)blockIdx.x < nrouted) {
    const int u = blockIdx.x >> 3, p = blockIdx.x & 7;
    if (u >= *a.n_u) return;
    const int e = a.u_exp[u];
    const uint32_t mask = a.u_mask[u];
    const int i0 = p * 64 + warp * 16;
    const size_t tG = (size_t)e * 64 + (i0 >> 4), tU = tG + 32;
    const uint4* AG = reinterpret_cast<const uint4*>(a.w13r) + tG * 32 * 32 + lane;
    const uint4* AU = reinterpret_cast<const uint4*>(a.w13r) + tU * 32 * 32 + lane;
    const int rs = (lane & 1) * 8 + (lane >> 2);
    const uint8_t* SGp = a.s13 + ((size_t)e * 1024 + i0 + rs) * 128;
    const uint8_t* SUp = a.s13 + ((size_t)e * 1024 + 512 + i0 + rs) * 128;
    uint4 ga[2][4], ua[2][4], sg[2], su[2];
    auto ld = [&](int b, int kg) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        ga[b][j] = ldg16(AG + (kg * 4 + j) * 32);
        ua[b][j] = ldg16(AU + (kg * 4 + j) * 32);
      }
      sg[b] = ldg16(SGp + kg * 16);
      su[b] = ldg16(SUp + kg * 16);
    };
    ld(0, 0);
    if (tid == 0) {
      int n = 0;
      for (int t = 0; t < a.T; ++t)
        if ((mask >> t) & 1u) {
          s_colt[n] = t;
          s_slot[n] = a.u_slot[u * 16 + t];
          ++n;
        }
      s_n = n;
    }
    __syncthreads();
    const int ncol = s_n, NT = (ncol + 7) >> 3;
    const float gs1 = a.qs[e * 4], alpha1 = a.qs[e * 4 + 1], gs2 = a.qs[e * 4 + 2];
    uint8_t* scod = sm;
    uint8_t* ssc = sm + NTM * 8 * GU_CS;
    float* stage = reinterpret_cast<float*>(sm + NTM * 8 * (GU_CS + GU_SS)) + warp * 256;
    for (int idx = tid; idx < NT * 8 * 128; idx += 128) {
      const int col = idx >> 7, grp = idx & 127;
      uint32_t pk[2] = {0u, 0u};
      uint8_t sb = 0;
      if (col < ncol) {
        const bf16* src = a.bi + (size_t)s_colt[col] * H + grp * 16;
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
      *reinterpret_cast<uint2*>(scod + col * GU_CS + grp * 8) = make_uint2(pk[0], pk[1]);
      ssc[col * GU_SS + grp] = sb;
    }
    __syncthreads();
    float cg[NTM][4], cu[NTM][4];
#pragma unroll
    for (int nt = 0; nt < NTM; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i) cg[nt][i] = cu[nt][i] = 0.f;
    const uint8_t* bc = scod + g * GU_CS + q * 4;
    const uint8_t* bs = ssc + g * GU_SS;
#pragma unroll
    for (int kg = 0; kg < 8; ++kg) {
      const int b = kg & 1;
      if (kg + 1 < 8) ld(b ^ 1, kg + 1);
      uint32_t sgw[4], suw[4];
      u4w(sg[b], sgw);
      u4w(su[b], suw);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int ks = kg * 4 + j;
        uint32_t af[4], au[4];
        u4w(ga[b][j], af);
        u4w(ua[b][j], au);
#pragma unroll
        for (int nt = 0; nt < NTM; ++nt)
          if (nt < NT) {
            const uint32_t bb[2] = {*reinterpret_cast<const uint32_t*>(bc + nt * 8 * GU_CS + ks * 32),
                                    *reinterpret_cast<const uint32_t*>(bc + nt * 8 * GU_CS + ks * 32 + 16)};
            const uint32_t sfb = *reinterpret_cast<const uint32_t*>(bs + nt * 8 * GU_SS + ks * 4);
            mnv(cg[nt], af, bb, sgw[j], sfb);
            mnv(cu[nt], au, bb, suw[j], sfb);
          }
      }
    }
#pragma unroll
    for (int nt = 0; nt < NTM; ++nt)
      if (nt < NT) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int rl = g + (i >> 1) * 8, col = nt * 8 + 2 * q + (i & 1);
          const float gv = bf16r(__fmul_rn(cg[nt][i], alpha1)), uv = bf16r(__fmul_rn(cu[nt][i], alpha1));
          stage[rl * 16 + col] = bf16r(__fmul_rn(siluf_(gv), uv));
        }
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
    // shared expert: tile c of 16 intermediate rows (gate tile c, up tile 32 + c of [1024][2048] bf16), warp = K quarter (32 k16 steps)
    const int c = blockIdx.x - nrouted;
    const uint4* AG = reinterpret_cast<const uint4*>(a.shgur) + ((size_t)c * 128 + warp * 32) * 32 + lane;
    const uint4* AU = reinterpret_cast<const uint4*>(a.shgur) + ((size_t)(32 + c) * 128 + warp * 32) * 32 + lane;
    const int T = a.T;
    uint4 ga[2][4], ua[2][4];
    uint32_t bb[2][NTM][4][2];
    auto ld = [&](int b, int kg) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        ga[b][j] = ldg16(AG + (kg * 4 + j) * 32);
        ua[b][j] = ldg16(AU + (kg * 4 + j) * 32);
        const int ks = warp * 32 + kg * 4 + j;
#pragma unroll
        for (int nt = 0; nt < NTM; ++nt) {
          const int t = nt * 8 + g;
          const uint8_t* xp = reinterpret_cast<const uint8_t*>(a.bi + (size_t)(t < T ? t : 0) * H) + ks * 32 + 4 * q;
          bb[b][nt][j][0] = t < T ? ldu32(xp) : 0u;
          bb[b][nt][j][1] = t < T ? ldu32(xp + 16) : 0u;
        }
      }
    };
    ld(0, 0);
    float cg[NTM][4], cu[NTM][4];
#pragma unroll
    for (int nt = 0; nt < NTM; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i) cg[nt][i] = cu[nt][i] = 0.f;
#pragma unroll
    for (int kg = 0; kg < 8; ++kg) {
      const int b = kg & 1;
      if (kg + 1 < 8) ld(b ^ 1, kg + 1);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t af[4], au[4];
        u4w(ga[b][j], af);
        u4w(ua[b][j], au);
#pragma unroll
        for (int nt = 0; nt < NTM; ++nt) {
          mbf(cg[nt], af, bb[b][nt][j]);
          mbf(cu[nt], au, bb[b][nt][j]);
        }
      }
    }
    float* red = reinterpret_cast<float*>(sm);  // [4 warps][2][16 rows][16 cols]
#pragma unroll
    for (int nt = 0; nt < NTM; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int rl = g + (i >> 1) * 8, col = nt * 8 + 2 * q + (i & 1);
        red[((warp * 2 + 0) * 16 + rl) * 16 + col] = cg[nt][i];
        red[((warp * 2 + 1) * 16 + rl) * 16 + col] = cu[nt][i];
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
      a.hq[((size_t)t * NSL + TOPK) * INTER + c * 16 + rl] = __float2bfloat16_rn(__fmul_rn(bf16r(siluf_(gg)), uu));
    }
  }
}

// Down + combine. CTA = 16 output rows, warps take the union entries (and the shared expert, item nu) round-robin. Routed item: m16 tile of w2,
// 8 k64 steps in order, B = the requantised h codes of (row, slot) read through L1/L2. y = bf16(acc * alpha2) -> smem; then per row the
// ascending-slot weighted sum, shared expert, shared gate and the hyperconnection combine (the production epilogue, unchanged).
template <int NTM>
__global__ void __launch_bounds__(128) tdn_kernel(const TMoe a) {
  extern __shared__ __align__(16) float smf[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const int r0 = blockIdx.x * 16, T = a.T;
  const int nu = *a.n_u;
  float* yw = smf;              // [T*8][16]
  float* ysh = smf + T * 8 * 16;  // [T][16]
  const int rs = (lane & 1) * 8 + (lane >> 2);
  for (int it = warp; it <= nu; it += 4) {
    float c[NTM][4];
#pragma unroll
    for (int nt = 0; nt < NTM; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i) c[nt][i] = 0.f;
    if (it < nu) {
      const int e = a.u_exp[it];
      const uint32_t mask = a.u_mask[it];
      const int cnt = __popc(mask), NT = (cnt + 7) >> 3;
      const uint4* A = reinterpret_cast<const uint4*>(a.w2r) + ((size_t)e * 128 + (r0 >> 4)) * 8 * 32 + lane;
      uint4 af[8];
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) af[ks] = ldg16(A + ks * 32);
      const uint8_t* sp = a.s2 + ((size_t)e * H + r0 + rs) * 32;
      const uint4 s0 = ldg16(sp), s1 = ldg16(sp + 16);
      uint32_t bb[NTM][8][2], sfb[NTM][8];
#pragma unroll
      for (int nt = 0; nt < NTM; ++nt) {
        const int col = nt * 8 + g;
        const int t = col < cnt ? nth_bit(mask, col) : -1;
        const int brow = t >= 0 ? t * 8 + a.u_slot[it * 16 + t] : 0;
        const uint8_t* xp = a.hc + (size_t)brow * 256 + 4 * q;
        const uint8_t* xs = a.hs + (size_t)brow * 32;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          bb[nt][ks][0] = (t >= 0 && nt < NT) ? ldu32(xp + ks * 32) : 0u;
          bb[nt][ks][1] = (t >= 0 && nt < NT) ? ldu32(xp + ks * 32 + 16) : 0u;
          sfb[nt][ks] = (t >= 0 && nt < NT) ? ldu32(xs + ks * 4) : 0u;
        }
      }
      uint32_t sw[8];
      u4w(s0, sw);
      u4w(s1, sw + 4);
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        uint32_t aw[4];
        u4w(af[ks], aw);
#pragma unroll
        for (int nt = 0; nt < NTM; ++nt)
          if (nt < NT) mnv(c[nt], aw, bb[nt][ks], sw[ks], sfb[nt][ks]);
      }
      const float al2 = a.qs[e * 4 + 3];
#pragma unroll
      for (int nt = 0; nt < NTM; ++nt)
        if (nt < NT) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int rl = g + (i >> 1) * 8, col = nt * 8 + 2 * q + (i & 1);
            if (col < cnt) {
              const int t = nth_bit(mask, col);
              yw[(t * 8 + a.u_slot[it * 16 + t]) * 16 + rl] = bf16r(__fmul_rn(c[nt][i], al2));
            }
          }
        }
    } else {  // shared expert down: bf16 [2048][512], 32 k16 steps, columns = all rows
      const uint4* A = reinterpret_cast<const uint4*>(a.shdr) + (size_t)(r0 >> 4) * 32 * 32 + lane;
#pragma unroll
      for (int kg = 0; kg < 4; ++kg) {
        uint4 af[8];
        uint32_t bb[NTM][8][2];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          af[j] = ldg16(A + (kg * 8 + j) * 32);
#pragma unroll
          for (int nt = 0; nt < NTM; ++nt) {
            const int t = nt * 8 + g;
            const uint8_t* xp = reinterpret_cast<const uint8_t*>(a.hq + ((size_t)(t < T ? t : 0) * NSL + TOPK) * INTER) + (kg * 8 + j) * 32 + 4 * q;
            bb[nt][j][0] = t < T ? ldu32(xp) : 0u;
            bb[nt][j][1] = t < T ? ldu32(xp + 16) : 0u;
          }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          uint32_t aw[4];
          u4w(af[j], aw);
#pragma unroll
          for (int nt = 0; nt < NTM; ++nt) mbf(c[nt], aw, bb[nt][j]);
        }
      }
#pragma unroll
      for (int nt = 0; nt < NTM; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int rl = g + (i >> 1) * 8, col = nt * 8 + 2 * q + (i & 1);
          if (col < T) ysh[col * 16 + rl] = bf16r(c[nt][i]);
        }
    }
  }
  __syncthreads();
  for (int idx = tid; idx < T * 16; idx += 128) {
    const int t = idx >> 4, rl = idx & 15, r = r0 + rl;
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < TOPK; ++j) acc = __fadd_rn(acc, __fmul_rn(yw[(t * 8 + j) * 16 + rl], a.wts[t * 8 + j]));
    const float routed = bf16r(acc);
    const float sgt = sigmoidf_(ldbf(a.rlog + (size_t)t * 264 + NE));
    const float o = __fadd_rn(routed, __fmul_rn(sgt, ysh[t * 16 + rl]));
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float m = __fmul_rn(2.0f, sigmoidf_(__fdiv_rn(ldbf(a.inj + t * 8 + s), 4.0f)));
      a.Xout[(size_t)t * H4 + s * H + r] = __float2bfloat16_rn(__fadd_rn(ldbf(a.Xm + (size_t)t * H4 + s * H + r), __fmul_rn(o, m)));
    }
  }
}
size_t tdn_smem(int T) { return (size_t)T * 9 * 16 * 4; }

// ================================================================================================ dense GEMV rows (MXFP8 W8A8 / BF16)
struct TG {
  const uint8_t* wr;  // repacked weights
  const uint8_t* sc;  // MXFP8: ue8m0 [N][K/32]
  int N;
  const uint8_t* xc;  // MXFP8: e4m3 codes [16][K] (rows >= T zero); BF16: bf16 [16][K]
  const uint8_t* xs;  // MXFP8: ue8m0 [16][K/32]
  int T;
  bf16* y;  // [T][N]
};
// warp = one m16 tile and K / KS consecutive k steps (fixed split-K, KS warps of one CTA, partials summed in warp order); KS = 1: CTA = 4 tiles.
// One k group (4 k steps) of A and B in flight ahead of the MMAs.
template <int FMT, int K, int KS, int NTM>  // FMT 0: MXFP8 (k32 steps), 1: BF16 (k16 steps)
__global__ void __launch_bounds__(128) tg_kernel(const TG p) {
  constexpr int RB = FMT == 0 ? K : 2 * K, NKS = RB / 32, NKW = NKS / KS, NKG = NKW / 4;
  __shared__ float red[KS > 1 ? KS * 256 : 1];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const int tile = KS == 1 ? blockIdx.x * 4 + warp : blockIdx.x;
  const int kw = KS == 1 ? 0 : warp;
  if (KS == 1 && tile * 16 >= p.N) return;
  const uint4* A = reinterpret_cast<const uint4*>(p.wr) + ((size_t)tile * NKS + kw * NKW) * 32 + lane;
  const int rs = (lane & 1) * 8 + (lane >> 2);
  const uint8_t* SA = FMT == 0 ? p.sc + ((size_t)tile * 16 + rs) * (K / 32) + kw * NKW : nullptr;
  const uint8_t* XB[NTM];
  const uint8_t* XS[NTM];
#pragma unroll
  for (int nt = 0; nt < NTM; ++nt) {
    XB[nt] = p.xc + (size_t)(nt * 8 + g) * RB + kw * NKW * 32 + 4 * q;
    XS[nt] = FMT == 0 ? p.xs + (size_t)(nt * 8 + g) * (K / 32) + kw * NKW : nullptr;
  }
  uint4 af[2][4];
  uint32_t sa[2], bb[2][NTM][4][2], sb[2][NTM];
  auto ld = [&](int b, int kg) {
#pragma unroll
    for (int j = 0; j < 4; ++j) af[b][j] = ldg16(A + (kg * 4 + j) * 32);
    if (FMT == 0) sa[b] = ldu32(SA + kg * 4);
#pragma unroll
    for (int nt = 0; nt < NTM; ++nt) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        bb[b][nt][j][0] = ldu32(XB[nt] + (kg * 4 + j) * 32);
        bb[b][nt][j][1] = ldu32(XB[nt] + (kg * 4 + j) * 32 + 16);
      }
      if (FMT == 0) sb[b][nt] = ldu32(XS[nt] + kg * 4);
    }
  };
  float c[NTM][4];
#pragma unroll
  for (int nt = 0; nt < NTM; ++nt)
#pragma unroll
    for (int i = 0; i < 4; ++i) c[nt][i] = 0.f;
  ld(0, 0);
#pragma unroll
  for (int kg = 0; kg < NKG; ++kg) {
    const int b = kg & 1;
    if (kg + 1 < NKG) ld(b ^ 1, kg + 1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint32_t aw[4];
      u4w(af[b][j], aw);
#pragma unroll
      for (int nt = 0; nt < NTM; ++nt) {
        if (FMT == 0) mma_mxf8_sel(c[nt], aw, bb[b][nt][j], sa[b], sb[b][nt], j);
        else mbf(c[nt], aw, bb[b][nt][j]);
      }
    }
  }
  if (KS == 1) {
#pragma unroll
    for (int nt = 0; nt < NTM; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int col = nt * 8 + 2 * q + (i & 1), row = tile * 16 + g + (i >> 1) * 8;
        if (col < p.T) p.y[(size_t)col * p.N + row] = __float2bfloat16_rn(c[nt][i]);
      }
  } else {
#pragma unroll
    for (int nt = 0; nt < NTM; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i) red[warp * 256 + (g + (i >> 1) * 8) * 16 + nt * 8 + 2 * q + (i & 1)] = c[nt][i];
    __syncthreads();
    for (int idx = tid; idx < 256; idx += 128) {
      const int rl = idx >> 4, col = idx & 15;
      if (col >= p.T) continue;
      float s = red[idx];
#pragma unroll
      for (int w = 1; w < KS; ++w) s += red[w * 256 + idx];
      p.y[(size_t)col * p.N + tile * 16 + rl] = __float2bfloat16_rn(s);
    }
  }
}
// MXFP8 activation codes (the reference quantiser, one warp per 32-group): xc [t][K] e4m3, xs [t][K/32] ue8m0
__global__ void qmx_kernel(const bf16* x, int K, uint8_t* xc, uint8_t* xs) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, t = blockIdx.y, gg = blockIdx.x * 8 + warp;
  if (gg * 32 >= K) return;
  uint8_t qq, sb;
  mxfp8_quant_lane(ldbf(x + (size_t)t * K + gg * 32 + lane), qq, sb);
  xc[(size_t)t * K + gg * 32 + lane] = qq;
  if (lane == 0) xs[(size_t)t * (K / 32) + gg] = sb;
}

// ================================================================================================ HC rows (BF16)
struct THc {
  int T;
  const bf16* X;
  const float* norm_w;
  float eps;
  const uint8_t* dr;  // repacked [272][16384 B] (rows 260.. zero)
  const uint8_t* ur;  // repacked [8192][512 B]
  float* rr;
  float* part;  // [T][4][260]
  bf16* inj;
  bf16* bi;
};
constexpr int XN_S = 4112;  // smem xn row (2048 bf16 + 16 B)
size_t thd_smem(int ntm) { return (size_t)ntm * 8 * XN_S + 8 * 256 * 4; }
// HC down: CTA = (2 tiles of 16 rows, stream s); 8 warps = 2 tiles x 4 fixed K quarters. The per-row RMS norm is the production prologue
// (block_sum<256> over 256 threads, same expressions), xn rows are bf16 in smem and are the N columns.
template <int NTM>
__global__ void __launch_bounds__(256) thc_down_kernel(const THc a) {
  extern __shared__ __align__(16) uint8_t sm[];
  __shared__ float red32[32];
  bf16* xn = reinterpret_cast<bf16*>(sm);
  float* red = reinterpret_cast<float*>(sm + NTM * 8 * XN_S);
  const int s = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const int tw = warp & 1, kq = warp >> 1, tile = blockIdx.x * 2 + tw;
  const bool act = tile < 17;
  const uint4* A = reinterpret_cast<const uint4*>(a.dr) + ((size_t)(act ? tile : 0) * 512 + s * 128 + kq * 32) * 32 + lane;
  uint4 af[2][4];
  auto lda = [&](int b, int kg) {
#pragma unroll
    for (int j = 0; j < 4; ++j) af[b][j] = ldg16(A + (kg * 4 + j) * 32);
  };
  if (act) lda(0, 0);
  float nwv[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) nwv[i] = a.norm_w[s * H + tid + 256 * i];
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
      xn[t * (XN_S / 2) + h] = __float2bfloat16_rn(y);
    }
    if (blockIdx.x == 0 && tid == 0) a.rr[t * 4 + s] = rr;
  }
  __syncthreads();
  float c[NTM][4];
#pragma unroll
  for (int nt = 0; nt < NTM; ++nt)
#pragma unroll
    for (int i = 0; i < 4; ++i) c[nt][i] = 0.f;
  if (act) {
#pragma unroll
    for (int kg = 0; kg < 8; ++kg) {
      const int b = kg & 1;
      if (kg + 1 < 8) lda(b ^ 1, kg + 1);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int ks = kq * 32 + kg * 4 + j;
        uint32_t aw[4];
        u4w(af[b][j], aw);
#pragma unroll
        for (int nt = 0; nt < NTM; ++nt) {
          const int col = nt * 8 + g;
          const uint8_t* xp = sm + col * XN_S + ks * 32 + 4 * q;
          const uint32_t bb[2] = {col < a.T ? *reinterpret_cast<const uint32_t*>(xp) : 0u, col < a.T ? *reinterpret_cast<const uint32_t*>(xp + 16) : 0u};
          mbf(c[nt], aw, bb);
        }
      }
    }
  }
#pragma unroll
  for (int nt = 0; nt < NTM; ++nt)
#pragma unroll
    for (int i = 0; i < 4; ++i) red[warp * 256 + (g + (i >> 1) * 8) * 16 + nt * 8 + 2 * q + (i & 1)] = c[nt][i];
  __syncthreads();
  for (int idx = tid; idx < 512; idx += 256) {
    const int w2 = idx >> 8, rl = (idx >> 4) & 15, col = idx & 15;
    const int n = (blockIdx.x * 2 + w2) * 16 + rl;
    if (col >= a.T || n >= NRH) continue;
    float sum = red[(0 * 2 + w2) * 256 + rl * 16 + col];
#pragma unroll
    for (int k = 1; k < 4; ++k) sum += red[(k * 2 + w2) * 256 + rl * 16 + col];
    a.part[(size_t)col * 4 * NRH + s * NRH + n] = sum;
  }
}
// HC up + mix: CTA = 16 h, warp = stream group (one m16 tile of [8192][256], 16 k16 steps); the low-rank activation is the production prologue,
// the sigmoid / norm / 4-stream mix epilogue is the production one.
template <int NTM>
__global__ void __launch_bounds__(256) thc_up_kernel(const THc a) {
  __shared__ __align__(16) bf16 lr[TCM * 264];
  __shared__ float sgm[4 * 256];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const int h0 = blockIdx.x * 16, grp = warp & 3, T = a.T;
  const bool mw = warp < 4;
  const uint4* A = reinterpret_cast<const uint4*>(a.ur) + (size_t)((grp * H + h0) >> 4) * 16 * 32 + lane;
  uint4 af[16];
  if (mw) {
#pragma unroll
    for (int k = 0; k < 16; ++k) af[k] = ldg16(A + k * 32);
  }
  for (int idx = tid; idx < T * 256; idx += 256) {
    const int t = idx >> 8, j = idx & 255;
    const float* part = a.part + (size_t)t * 4 * NRH;
    float d = 0.f;
#pragma unroll
    for (int s = 0; s < 4; ++s) d += part[s * NRH + j];
    d = bf16r(d);
    lr[t * 264 + j] = __float2bfloat16_rn(bf16r(siluf_(__fdiv_rn(d, 4.0f))));
  }
  if (blockIdx.x == 0 && tid < 4 * T) {
    const int t = tid >> 2, ss = tid & 3;
    float d = 0.f;
#pragma unroll
    for (int s = 0; s < 4; ++s) d += a.part[(size_t)t * 4 * NRH + s * NRH + LOWRANK + ss];
    a.inj[t * 8 + ss] = __float2bfloat16_rn(d);
  }
  __syncthreads();
  float c[NTM][4];
#pragma unroll
  for (int nt = 0; nt < NTM; ++nt)
#pragma unroll
    for (int i = 0; i < 4; ++i) c[nt][i] = 0.f;
#pragma unroll
  for (int ks = 0; ks < 16; ++ks) {
    if (!mw) break;
    uint32_t aw[4];
    u4w(af[ks], aw);
#pragma unroll
    for (int nt = 0; nt < NTM; ++nt) {
      const int col = nt * 8 + g;
      const uint8_t* xp = reinterpret_cast<const uint8_t*>(lr) + col * 528 + ks * 32 + 4 * q;
      const uint32_t bb[2] = {col < T ? *reinterpret_cast<const uint32_t*>(xp) : 0u, col < T ? *reinterpret_cast<const uint32_t*>(xp + 16) : 0u};
      mbf(c[nt], aw, bb);
    }
  }
#pragma unroll
  for (int nt = 0; nt < NTM; ++nt)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int col = nt * 8 + 2 * q + (i & 1);
      if (mw && col < T) sgm[grp * 256 + (g + (i >> 1) * 8) * 16 + col] = sigmoidf_(bf16r(c[nt][i]));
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
    a.bi[(size_t)t * H + h] = __float2bfloat16_rn(__fdiv_rn(o, (float)S));
  }
}

// ================================================================================================ fp64 references (same quantised operands)
__device__ double e2m1d(uint32_t nib) { return (double)e2m1_to_f32((uint8_t)nib); }
// gate/up h of (t, slot): activations quantised with the T = 1 quantiser, exact sums in double, then the production epilogue
__global__ void ref_gu_kernel(const bf16* bi, const int32_t* ids, const uint8_t* w13, const uint8_t* s13, const float* qs, int T, bf16* href) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;  // intermediate row
  const int ts = blockIdx.y;                            // t * 8 + slot
  if (i >= INTER) return;
  const int t = ts >> 3, e = ids[ts];
  const float gs1 = qs[e * 4], alpha1 = qs[e * 4 + 1];
  double sg = 0.0, su = 0.0;
  for (int grp = 0; grp < H / 16; ++grp) {
    float v[16];
    for (int k = 0; k < 16; ++k) v[k] = ldbf(bi + (size_t)t * H + grp * 16 + k);
    uint32_t pk[2];
    uint8_t sb;
    nvfp4_quant_group_codes(v, gs1, pk, sb);
    const double sa = (double)e4m3_to_f32(sb);
    const uint8_t* wg = w13 + ((size_t)e * 1024 + i) * 1024 + grp * 8;
    const uint8_t* wu = w13 + ((size_t)e * 1024 + 512 + i) * 1024 + grp * 8;
    const double sgw = (double)e4m3_to_f32(s13[((size_t)e * 1024 + i) * 128 + grp]);
    const double suw = (double)e4m3_to_f32(s13[((size_t)e * 1024 + 512 + i) * 128 + grp]);
    for (int k = 0; k < 16; ++k) {
      const double xa = e2m1d((pk[k >> 3] >> (4 * (k & 7))) & 15u) * sa;
      sg += xa * e2m1d((wg[k >> 1] >> (4 * (k & 1))) & 15u) * sgw;
      su += xa * e2m1d((wu[k >> 1] >> (4 * (k & 1))) & 15u) * suw;
    }
  }
  const float gv = bf16r(__fmul_rn((float)sg, alpha1)), uv = bf16r(__fmul_rn((float)su, alpha1));
  href[(size_t)ts * INTER + i] = __float2bfloat16_rn(__fmul_rn(siluf_(gv), uv));
}
__global__ void ref_mx_kernel(const uint8_t* w, const uint8_t* ws, int N, int K, const uint8_t* xc, const uint8_t* xs, int T, bf16* yref) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
  if (n >= N) return;
  double s = 0.0;
  for (int k = 0; k < K; ++k) {
    const double wv = (double)e4m3_to_f32(w[(size_t)n * K + k]) * ldexp(1.0, (int)ws[(size_t)n * (K / 32) + k / 32] - 127);
    const double xv = (double)e4m3_to_f32(xc[(size_t)t * K + k]) * ldexp(1.0, (int)xs[(size_t)t * (K / 32) + k / 32] - 127);
    s += wv * xv;
  }
  yref[(size_t)t * N + n] = __float2bfloat16_rn((float)s);
}
__global__ void ref_bf_kernel(const bf16* w, int N, int K, const bf16* x, int T, bf16* yref) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
  if (n >= N) return;
  double s = 0.0;
  for (int k = 0; k < K; ++k) s += (double)ldbf(w + (size_t)n * K + k) * (double)ldbf(x + (size_t)t * K + k);
  yref[(size_t)t * N + n] = __float2bfloat16_rn((float)s);
}
// HC down partials from the production rr (xn recomputed with the production expressions), double sums
__global__ void ref_hcd_kernel(const bf16* X, const float* norm_w, const float* rr, const bf16* dw, int T, double* pref) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x, ts = blockIdx.y;
  if (n >= NRH) return;
  const int t = ts >> 2, s = ts & 3;
  double acc = 0.0;
  for (int h = 0; h < H; ++h) {
    float y = __fmul_rn(ldbf(X + (size_t)t * H4 + s * H + h), rr[t * 4 + s]);
    y = __fadd_rn(y, __fmul_rn(y, norm_w[s * H + h]));
    acc += (double)bf16r(y) * (double)ldbf(dw + (size_t)n * H4 + s * H + h);
  }
  pref[(size_t)t * 4 * NRH + s * NRH + n] = acc;
}

__device__ __forceinline__ uint32_t hash32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}
__global__ void fill_bf_kernel(bf16* p, size_t n, uint32_t seed, float sd) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const uint32_t h1 = hash32((uint32_t)i * 2u + seed * 0x9e3779b9u), h2 = hash32((uint32_t)i * 2u + 1u + seed * 0x85ebca6bu ^ (uint32_t)(i >> 32));
    const float u1 = ((h1 >> 8) + 1) * (1.0f / 16777217.0f), u2 = (h2 >> 8) * (1.0f / 16777216.0f);
    p[i] = __float2bfloat16_rn(sd * sqrtf(-2.f * logf(u1)) * cospif(2.f * u2));
  }
}

// ================================================================================================ timing
__global__ void flush_kernel(const uint4* p, size_t n, unsigned* sink) {
  uint32_t x = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const uint4 v = p[i];
    x ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (x == 0x12345678u) *sink = x;
}
__global__ void empty_kernel() {}
__global__ void stream_kernel(const uint4* p, size_t n, unsigned* sink) {
  uint32_t x = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const uint4 v = ldg16(p + i);
    x ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (x == 0x12345678u) *sink = x;
}

uint4* g_flush = nullptr;
unsigned* g_sink = nullptr;
constexpr size_t FLUSH_BYTES = 256ull << 20;
cudaEvent_t g_e0, g_e1;
double g_empty_us = 0;
void flush() { flush_kernel<<<48 * 4, 512>>>(g_flush, FLUSH_BYTES / 16, g_sink); }
double time_us(const std::function<void()>& f, int reps) {
  std::vector<float> v;
  for (int r = 0; r < reps; ++r) {
    flush();
    CK(cudaEventRecord(g_e0));
    f();
    CK(cudaEventRecord(g_e1));
    CK(cudaEventSynchronize(g_e1));
    float ms;
    CK(cudaEventElapsedTime(&ms, g_e0, g_e1));
    v.push_back(ms * 1000.f);
  }
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// ================================================================================================ host helpers
template <class T>
T* dalloc(size_t n) {
  T* p;
  CK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
  CK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)));
  return p;
}
std::vector<uint8_t> readf(const std::string& path) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) {
    fprintf(stderr, "cannot open %s\n", path.c_str());
    exit(1);
  }
  fseek(f, 0, SEEK_END);
  const long n = ftell(f);
  fseek(f, 0, SEEK_SET);
  std::vector<uint8_t> v(n);
  if (fread(v.data(), 1, n, f) != (size_t)n) exit(1);
  fclose(f);
  return v;
}
uint8_t* upload(const std::vector<uint8_t>& v, size_t pad = 0) {
  uint8_t* d = dalloc<uint8_t>(v.size() + pad);
  CK(cudaMemcpy(d, v.data(), v.size(), cudaMemcpyHostToDevice));
  return d;
}
uint8_t* repack(const uint8_t* src, long R, int RB) {
  uint8_t* d = dalloc<uint8_t>((size_t)R * RB);
  repack_kernel<<<4096, 256>>>(src, d, R, RB);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  return d;
}
uint16_t f2bf(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  u += 0x7fff + ((u >> 16) & 1);
  return (uint16_t)(u >> 16);
}
float bf2f(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}
std::vector<uint16_t> randn_bf(size_t n, float sd, std::mt19937& rng) {
  std::normal_distribution<float> nd(0.f, sd);
  std::vector<uint16_t> v(n);
  for (auto& x : v) x = f2bf(nd(rng));
  return v;
}
template <class T>
std::vector<T> dl(const T* d, size_t n) {
  std::vector<T> v(n);
  CK(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
  return v;
}
template <class T>
T* up(const std::vector<T>& v) {
  T* d = dalloc<T>(v.size());
  CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return d;
}
// bf16 ordered distance (ulps)
int bfdist(uint16_t a, uint16_t b) {
  auto key = [](uint16_t x) { return (x & 0x8000) ? -(int)(x & 0x7fff) : (int)x; };
  return std::abs(key(a) - key(b));
}
struct Cmp {
  size_t n = 0, eq = 0;
  int maxd = 0;
  double sumabs = 0, sumref = 0, maxabs = 0;
  void add_bf(const uint16_t* a, const uint16_t* b, size_t cnt) {
    for (size_t i = 0; i < cnt; ++i) {
      ++n;
      if (a[i] == b[i]) ++eq;
      maxd = std::max(maxd, bfdist(a[i], b[i]));
      const double d = std::fabs((double)bf2f(a[i]) - bf2f(b[i]));
      sumabs += d;
      maxabs = std::max(maxabs, d);
      sumref += std::fabs((double)bf2f(b[i]));
    }
  }
  std::string str() const {
    char buf[256];
    snprintf(buf, sizeof buf, "n %zu, equal %.4f, max %d bf16 ulp, max |d| %.3g, mean |d| / mean |ref| %.3g", n, n ? (double)eq / n : 0.0, maxd, maxabs,
             sumref > 0 ? sumabs / sumref : 0.0);
    return buf;
  }
};
// fp32 vs reference (double): error in units of the reference's fp32 ulp
struct CmpF {
  size_t n = 0, eq = 0;
  double maxu = 0, sumu = 0, sumsig = 0;
  void add(const float* a, const double* ref, size_t cnt) {
    for (size_t i = 0; i < cnt; ++i) {
      ++n;
      const float r = (float)ref[i];
      if (a[i] == r) ++eq;
      const double ulp = std::max(std::ldexp(1.0, std::ilogb(std::fabs(r) > 0 ? (double)r : 1e-30) - 23), 1e-45);
      const double u = ((double)a[i] - ref[i]) / ulp;
      maxu = std::max(maxu, std::fabs(u));
      sumu += std::fabs(u);
      sumsig += u;
    }
  }
  std::string str() const {
    char buf[256];
    snprintf(buf, sizeof buf, "n %zu, == fp32(exact) %.4f, max %.2f fp32 ulp, mean |err| %.3f ulp, mean signed %.3f ulp", n, n ? (double)eq / n : 0.0, maxu,
             n ? sumu / n : 0.0, n ? sumsig / n : 0.0);
    return buf;
  }
};
std::string ratio_str(double a, double b) {
  char buf[32];
  snprintf(buf, sizeof buf, "%.3f", b > 0 ? a / b : 0.0);
  return buf;
}

// ================================================================================================ probe
float host_e4m3(uint8_t b) {
  const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
  float v = e ? std::ldexp(1.f + m / 8.f, e - 7) : std::ldexp(m / 8.f, -6);
  return s ? -v : v;
}
float host_e2m1(int nib) {
  static const float t[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  return (nib & 8) ? -t[nib & 7] : t[nib & 7];
}
void run_probe() {
  printf("\n=== PROBE: mma.sync output element vs column position / neighbour columns, vs fp64 and sequential fp32 fma ===\n");
  std::mt19937 rng(7);
  const int nks = 32;
  for (int kind = 0; kind < 3; ++kind) {
    const int RB = nks * 32;
    std::vector<uint8_t> A(16 * RB), B(8 * RB), SA(16 * nks * 4), SB(8 * nks * 4);
    auto rnd_byte = [&](int k) -> uint8_t {
      uint8_t b = (uint8_t)(rng() & 0xff);
      if (k == 1)
        while ((b & 0x7f) == 0x7f) b = (uint8_t)(rng() & 0xff);  // e4m3 NaN
      return b;
    };
    auto fill_rows = [&](std::vector<uint8_t>& M, int rows) {
      for (int r = 0; r < rows; ++r)
        for (int i = 0; i < RB; ++i) {
          if (kind == 2) {
            if (i % 2 == 0) {
              std::normal_distribution<float> nd(0.f, 1.f);
              const uint16_t v = f2bf(nd(rng));
              M[r * RB + i] = v & 0xff;
              M[r * RB + i + 1] = v >> 8;
            }
          } else M[r * RB + i] = rnd_byte(kind);
        }
    };
    auto fill_sc = [&](std::vector<uint8_t>& S, int rows) {
      for (int r = 0; r < rows; ++r)
        for (int ks = 0; ks < nks; ++ks)
          for (int j = 0; j < 4; ++j) S[(r * nks + ks) * 4 + j] = kind == 0 ? (uint8_t)(0x28 + rng() % 0x28) : (uint8_t)(118 + rng() % 16);
    };
    fill_rows(A, 16);
    fill_sc(SA, 16);
    fill_rows(B, 8);
    fill_sc(SB, 8);
    uint8_t *dA = upload(A), *dB = upload(B), *dSA = upload(SA), *dSB = upload(SB);
    float* dD = dalloc<float>(128);
    auto run = [&](const std::vector<uint8_t>& Bh, const std::vector<uint8_t>& SBh) {
      CK(cudaMemcpy(dB, Bh.data(), Bh.size(), cudaMemcpyHostToDevice));
      CK(cudaMemcpy(dSB, SBh.data(), SBh.size(), cudaMemcpyHostToDevice));
      if (kind == 0) probe_kernel<0><<<1, 32>>>(dA, dB, dSA, dSB, nks, dD);
      else if (kind == 1) probe_kernel<1><<<1, 32>>>(dA, dB, dSA, dSB, nks, dD);
      else probe_kernel<2><<<1, 32>>>(dA, dB, dSA, dSB, nks, dD);
      CK(cudaDeviceSynchronize());
      return dl(dD, 128);
    };
    // reference column = column 0 of B; move it to every position p with fresh random neighbours, 400 trials
    const std::vector<float> base = run(B, SB);
    int mism = 0, trials = 400;
    for (int tr = 0; tr < trials; ++tr) {
      const int p = tr % 8;
      std::vector<uint8_t> B2(8 * RB), SB2(8 * nks * 4);
      fill_rows(B2, 8);
      fill_sc(SB2, 8);
      memcpy(&B2[p * RB], &B[0], RB);
      memcpy(&SB2[p * nks * 4], &SB[0], nks * 4);
      const std::vector<float> D = run(B2, SB2);
      for (int r = 0; r < 16; ++r)
        if (memcmp(&D[r * 8 + p], &base[r * 8 + 0], 4)) ++mism;
    }
    // exact and sequential-fma references for every output element of the base run
    double maxu_mma = 0, maxu_seq = 0, mu_mma = 0, mu_seq = 0, sg_mma = 0;
    int eq_seq = 0, eq_ex = 0, eq_seq_ex = 0;
    for (int r = 0; r < 16; ++r)
      for (int n = 0; n < 8; ++n) {
        double ex = 0;
        float seq = 0.f;
        for (int ks = 0; ks < nks; ++ks) {
          const int kper = kind == 0 ? 64 : (kind == 1 ? 32 : 16);
          for (int k = 0; k < kper; ++k) {
            float wa, xb;
            if (kind == 0) {
              const int byte = ks * 32 + k / 2, sh = 4 * (k & 1);
              wa = host_e2m1((A[r * RB + byte] >> sh) & 15) * host_e4m3(SA[(r * nks + ks) * 4 + k / 16]);
              xb = host_e2m1((B[n * RB + byte] >> sh) & 15) * host_e4m3(SB[(n * nks + ks) * 4 + k / 16]);
            } else if (kind == 1) {
              wa = host_e4m3(A[r * RB + ks * 32 + k]) * std::ldexp(1.f, SA[(r * nks + ks) * 4] - 127);
              xb = host_e4m3(B[n * RB + ks * 32 + k]) * std::ldexp(1.f, SB[(n * nks + ks) * 4] - 127);
            } else {
              wa = bf2f(A[r * RB + ks * 32 + 2 * k] | (A[r * RB + ks * 32 + 2 * k + 1] << 8));
              xb = bf2f(B[n * RB + ks * 32 + 2 * k] | (B[n * RB + ks * 32 + 2 * k + 1] << 8));
            }
            ex += (double)wa * xb;
            seq = std::fmaf(xb, wa, seq);
          }
        }
        const float m = base[r * 8 + n], exf = (float)ex;
        const double ulp = std::ldexp(1.0, std::ilogb(std::fabs(exf) > 0 ? exf : 1e-30f) - 23);
        const double um = (m - ex) / ulp, us = (seq - ex) / ulp;
        maxu_mma = std::max(maxu_mma, std::fabs(um));
        maxu_seq = std::max(maxu_seq, std::fabs(us));
        mu_mma += std::fabs(um) / 128;
        mu_seq += std::fabs(us) / 128;
        sg_mma += um / 128;
        eq_seq += m == seq;
        eq_ex += m == exf;
        eq_seq_ex += seq == exf;
      }
    const char* nm[3] = {"nvf4 m16n8k64 ue4m3 x4", "mxf8 m16n8k32 ue8m0 x1", "bf16 m16n8k16"};
    printf("%-24s K=%4d: column moved to all 8 positions with random neighbours, %d trials x 16 rows: %d mismatching elements\n", nm[kind],
           nks * (kind == 0 ? 64 : kind == 1 ? 32 : 16), trials, mism);
    printf("  vs fp64: mma max %.2f ulp (mean %.3f, signed %.3f), sequential fp32 fma max %.2f ulp (mean %.3f); mma==fp32(exact) %d/128, seq==exact %d/128, "
           "mma==seq %d/128\n",
           maxu_mma, mu_mma, sg_mma, maxu_seq, mu_seq, eq_ex, eq_seq_ex, eq_seq);
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dSA);
    cudaFree(dSB);
    cudaFree(dD);
  }
}

// ================================================================================================ weights
struct W {
  uint8_t *w13, *s13, *w2, *s2, *w13r, *w2r;
  float* qs;
  uint8_t *shgu, *shd, *shgur, *shdr;
  uint8_t *gin, *gin_s, *gout, *gout_s, *qin, *qin_s, *qo, *qo_s;
  uint8_t *ginr, *goutr, *qinr, *qor;
  uint8_t *hcd, *hcu, *hcdr, *hcur;
  float* hcn;
  int n_gin, n_qin;
};
W load(const std::string& dir) {
  W w{};
  auto rd = [&](const char* n) { return readf(dir + "/" + n); };
  w.w13 = upload(rd("w13.bin"));
  w.s13 = upload(rd("s13.bin"));
  w.w2 = upload(rd("w2.bin"));
  w.s2 = upload(rd("s2.bin"));
  w.qs = reinterpret_cast<float*>(upload(rd("qs.bin")));
  w.shgu = upload(rd("shgu.bin"));
  w.shd = upload(rd("shd.bin"));
  auto gin = rd("gin.bin");
  w.n_gin = (int)(gin.size() / 2048);
  w.gin = upload(gin);
  w.gin_s = upload(rd("gin_s.bin"));
  w.gout = upload(rd("gout.bin"));
  w.gout_s = upload(rd("gout_s.bin"));
  auto qin = rd("qin.bin");
  w.n_qin = (int)(qin.size() / 2048);
  w.qin = upload(qin);
  w.qin_s = upload(rd("qin_s.bin"));
  w.qo = upload(rd("qo.bin"));
  w.qo_s = upload(rd("qo_s.bin"));
  w.hcd = upload(rd("hcd.bin"), (size_t)12 * 16384);  // padded to 272 rows (zero)
  w.hcu = upload(rd("hcu.bin"));
  w.hcn = reinterpret_cast<float*>(upload(rd("hcn.bin")));
  w.w13r = repack(w.w13, 256L * 1024, 1024);
  w.w2r = repack(w.w2, 256L * 2048, 256);
  w.shgur = repack(w.shgu, 1024, 4096);
  w.shdr = repack(w.shd, 2048, 1024);
  w.ginr = repack(w.gin, w.n_gin, 2048);
  w.goutr = repack(w.gout, 2048, 4096);
  w.qinr = repack(w.qin, w.n_qin, 2048);
  w.qor = repack(w.qo, 2048, 4096);
  w.hcdr = repack(w.hcd, 272, 16384);
  w.hcur = repack(w.hcu, 8192, 512);
  return w;
}

// ================================================================================================ MoE section
// per-sequence row expert sets: row k of a sequence re-uses an expert of the sequence's earlier rows with probability P[k] (decode-row overlap of
// docs/qwen4_batched_guesses.md section 3; target 4 x 2 / 4 x 3 / 4 x 4 rows -> 43.6 / 54.8 / 63.3 distinct experts; one sequence: 11.7 / 15 / 18 against the measured 12.5 / 16.4 / 19.6),
// sequences independent (uniform expert choice: cross-sequence overlap a little lower than measured, compensated by the within-sequence reuse)
std::vector<std::vector<int>> gen_rows(int nseq, int rps, std::mt19937& rng) {
  static const double P[4] = {0.0, 0.60, 0.63, 0.68};  // calibrated offline to 4x2 / 4x3 / 4x4 = 43.8 / 54.8 / 63.5
  std::vector<std::vector<int>> rows;
  std::uniform_real_distribution<double> U(0, 1);
  for (int s = 0; s < nseq; ++s) {
    std::vector<int> pool;
    for (int r = 0; r < rps; ++r) {
      std::vector<int> sel;
      while ((int)sel.size() < 8) {
        int e;
        if (r > 0 && U(rng) < P[std::min(r, 3)]) e = pool[rng() % pool.size()];
        else e = (int)(rng() % 256);
        if (std::find(sel.begin(), sel.end(), e) != sel.end()) continue;
        sel.push_back(e);
      }
      for (int e : sel)
        if (std::find(pool.begin(), pool.end(), e) == pool.end()) pool.push_back(e);
      std::sort(sel.begin(), sel.end());
      rows.push_back(sel);
    }
  }
  return rows;
}
struct TUnion {
  int nu;
  std::vector<int32_t> exp;
  std::vector<uint32_t> mask;
  std::vector<int8_t> slot;  // [128][16]
};
TUnion build_union(const std::vector<int32_t>& ids, int T) {
  TUnion u{0, std::vector<int32_t>(128, 0), std::vector<uint32_t>(128, 0), std::vector<int8_t>(128 * 16, 0)};
  std::map<int, int> idx;
  for (int t = 0; t < T; ++t)
    for (int j = 0; j < 8; ++j) {
      const int e = ids[t * 8 + j];
      auto it = idx.find(e);
      int k;
      if (it == idx.end()) {
        k = u.nu++;
        idx[e] = k;
        u.exp[k] = e;
      } else k = it->second;
      u.mask[k] |= 1u << t;
      u.slot[k * 16 + t] = (int8_t)j;
    }
  return u;
}

struct MoeBufs {
  bf16 *bi, *rlog, *Xm, *inj;
  // current
  int32_t *ids, *u_exp, *n_u;
  float *wts, *hq;
  uint32_t* u_mask;
  int8_t* u_slot;
  bf16* Xout;
  // tc
  int32_t *t_ids, *t_exp, *t_nu;
  uint32_t* t_mask;
  int8_t* t_slot;
  float* t_wts;
  bf16 *t_hq, *t_Xout;
  uint8_t *t_hc, *t_hs;
  bf16* href;
};
MoeBufs moe_bufs() {
  MoeBufs b{};
  b.bi = dalloc<bf16>(TCM * H);
  b.rlog = dalloc<bf16>(TCM * 264);
  b.Xm = dalloc<bf16>(TCM * H4);
  b.inj = dalloc<bf16>(TCM * 8);
  b.ids = dalloc<int32_t>(TCM * 8);
  b.wts = dalloc<float>(TCM * 8);
  b.u_exp = dalloc<int32_t>(2 * 128);  // TC2: 16 rows
  b.u_mask = dalloc<uint32_t>(2 * 128);
  b.u_slot = dalloc<int8_t>(2 * 128 * 16);
  b.n_u = dalloc<int32_t>(2 * 4);
  b.hq = dalloc<float>(TCM * NSL * INTER);
  b.Xout = dalloc<bf16>(TCM * H4);
  b.t_exp = dalloc<int32_t>(128);
  b.t_mask = dalloc<uint32_t>(128);
  b.t_slot = dalloc<int8_t>(128 * 16);
  b.t_nu = dalloc<int32_t>(4);
  b.t_ids = dalloc<int32_t>(TCM * 8);
  b.t_wts = dalloc<float>(TCM * 8);
  b.t_hq = dalloc<bf16>(TCM * NSL * INTER);
  b.t_Xout = dalloc<bf16>(TCM * H4);
  b.t_hc = dalloc<uint8_t>(TCM * 8 * 256);
  b.t_hs = dalloc<uint8_t>(TCM * 8 * 32);
  b.href = dalloc<bf16>(TCM * 8 * INTER);
  return b;
}
// current: groups of <= 8 rows, each its own top-k / union (a TMAX = 8 engine widened by running two row groups)
RMoeArgs cur_args(const W& w, MoeBufs& b, int r0, int n, int grp) {
  RMoeArgs a;
  a.T = n;
  a.bi = b.bi + (size_t)r0 * H;
  a.rlog = b.rlog + (size_t)r0 * 264;
  a.ids = b.ids + r0 * 8;
  a.wts = b.wts + r0 * 8;
  a.u_exp = b.u_exp + grp * 128;
  a.u_mask = b.u_mask + grp * 128;
  a.u_slot = b.u_slot + grp * 128 * 16;
  a.n_u = b.n_u + grp * 4;
  a.w13 = w.w13;
  a.s13 = w.s13;
  a.w2 = w.w2;
  a.s2 = w.s2;
  a.qs = w.qs;
  a.g_up = a.g_down = nullptr;
  a.shg_w = reinterpret_cast<const bf16*>(w.shgu);
  a.shu_w = reinterpret_cast<const bf16*>(w.shgu) + 512 * H;
  a.shd_w = reinterpret_cast<const bf16*>(w.shd);
  a.hq = b.hq + (size_t)r0 * NSL * INTER / 2;  // bf16 [T][9][512] inside a float buffer
  a.hd = nullptr;
  a.Xm = b.Xm + (size_t)r0 * H4;
  a.inj = b.inj + r0 * 8;
  a.Xout = b.Xout + (size_t)r0 * H4;
  return a;
}
TMoe tc_args(const W& w, MoeBufs& b, int T) {
  TMoe a{};
  a.T = T;
  a.maxu = std::min(128, T * 8);
  a.bi = b.bi;
  a.n_u = b.t_nu;
  a.u_exp = b.t_exp;
  a.u_mask = b.t_mask;
  a.u_slot = b.t_slot;
  a.w13r = w.w13r;
  a.s13 = w.s13;
  a.w2r = w.w2r;
  a.s2 = w.s2;
  a.qs = w.qs;
  a.shgur = w.shgur;
  a.shdr = w.shdr;
  a.hq = b.t_hq;
  a.hc = b.t_hc;
  a.hs = b.t_hs;
  a.wts = b.t_wts;
  a.rlog = b.rlog;
  a.Xm = b.Xm;
  a.inj = b.inj;
  a.Xout = b.t_Xout;
  return a;
}
void set_tc_attrs() {
  CK(cudaFuncSetAttribute(tgu_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)tgu_smem(1)));
  CK(cudaFuncSetAttribute(tgu_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)tgu_smem(2)));
  CK(cudaFuncSetAttribute(thc_down_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)thd_smem(1)));
  CK(cudaFuncSetAttribute(thc_down_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)thd_smem(2)));
}
void tc_gu(const TMoe& a) {
  const int grid = a.maxu * 8 + 32;
  if (a.T <= 8) tgu_kernel<1><<<grid, 128, tgu_smem(1)>>>(a);
  else tgu_kernel<2><<<grid, 128, tgu_smem(2)>>>(a);
}
void tc_dn(const TMoe& a) {
  if (a.T <= 8) tdn_kernel<1><<<H / 16, 128, tdn_smem(a.T)>>>(a);
  else tdn_kernel<2><<<H / 16, 128, tdn_smem(a.T)>>>(a);
}
void upload_union(MoeBufs& b, const TUnion& u) {
  CK(cudaMemcpy(b.t_exp, u.exp.data(), 128 * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(b.t_mask, u.mask.data(), 128 * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(b.t_slot, u.slot.data(), 128 * 16, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(b.t_nu, &u.nu, 4, cudaMemcpyHostToDevice));
}

struct Row {
  std::string name;
  int T;
  double cur_us, tc_us, bytes, union_mean;
};
std::vector<Row> g_rows;
void report(const char* sec, const std::string& name, int T, double cur, double tc, double bytes, double un = 0) {
  const double floor_us = bytes / (BW * 1e3);
  printf("%-6s %-22s T=%2d %s cur %8.1f us (%5.1f%% B) | tc %8.1f us (%5.1f%% B) | tc/cur %.3f | floor %.1f us, %.2f MB\n", sec, name.c_str(), T,
         un > 0 ? ("u=" + std::to_string(un).substr(0, 5)).c_str() : "        ", cur, 100 * floor_us / cur, tc, 100 * floor_us / tc, tc / cur, floor_us,
         bytes / 1e6);
  g_rows.push_back({name, T, cur, tc, bytes, un});
}

void run_moe(const W& w, int trials, int reps) {
  printf("\n=== MoE (layer 20 routed NVFP4 W4A4 + BF16 shared): gate/up and down+combine, union of the rows' experts ===\n");
  MoeBufs b = moe_bufs();
  struct Cfg {
    int nseq, rps;
  };
  const Cfg cfgs[] = {{1, 1}, {1, 2}, {1, 4}, {4, 2}, {4, 3}, {4, 4}};
  std::mt19937 rng(1234);
  Cmp c_h_tc_cur, c_x_tc_cur, c_h_cur_ref, c_h_tc_ref;
  int inv_bad = 0, inv_rows = 0, inv_cur_bad = 0;
  for (const Cfg& cf : cfgs) {
    const int T = cf.nseq * cf.rps;
    double s_cgu = 0, s_cdn = 0, s_tgu = 0, s_tdn = 0, s_bgu = 0, s_bdn = 0, s_u = 0;
    for (int tr = 0; tr < trials; ++tr) {
      auto rows = gen_rows(cf.nseq, cf.rps, rng);
      // inputs
      CK(cudaMemcpy(b.bi, randn_bf((size_t)T * H, 1.f, rng).data(), (size_t)T * H * 2, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(b.Xm, randn_bf((size_t)T * H4, 1.f, rng).data(), (size_t)T * H4 * 2, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(b.inj, randn_bf((size_t)T * 8, 1.f, rng).data(), (size_t)T * 8 * 2, cudaMemcpyHostToDevice));
      std::vector<uint16_t> rl((size_t)T * 264);
      std::uniform_real_distribution<float> U(0, 1);
      std::normal_distribution<float> N(0, 1);
      for (int t = 0; t < T; ++t) {
        for (int e = 0; e < 264; ++e) rl[t * 264 + e] = f2bf(-3.f + 0.5f * N(rng));
        for (int e : rows[t]) rl[t * 264 + e] = f2bf(1.f + 0.5f * U(rng));
        rl[t * 264 + NE] = f2bf(N(rng));
      }
      CK(cudaMemcpy(b.rlog, rl.data(), rl.size() * 2, cudaMemcpyHostToDevice));
      // current: groups of 8 rows
      std::vector<RMoeArgs> ga;
      for (int r0 = 0, gi = 0; r0 < T; r0 += 8, ++gi) ga.push_back(cur_args(w, b, r0, std::min(8, T - r0), gi));
      for (auto& a : ga) rmoe_topk(a, 0);
      for (auto& a : ga) rmoe_gate_up(a, 0);
      for (auto& a : ga) rmoe_down_combine(a, 0);
      CK(cudaDeviceSynchronize());
      // tc union over all T rows from the production top-k
      auto ids = dl(b.ids, (size_t)T * 8);
      auto wts = dl(b.wts, (size_t)T * 8);
      CK(cudaMemcpy(b.t_wts, wts.data(), wts.size() * 4, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(b.t_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
      for (int t = 0; t < T; ++t) {
        std::vector<int> s(ids.begin() + t * 8, ids.begin() + t * 8 + 8);
        if (s != rows[t]) {
          fprintf(stderr, "top-k mismatch\n");
          exit(1);
        }
      }
      TUnion un = build_union(ids, T);
      upload_union(b, un);
      TMoe ta = tc_args(w, b, T);
      tc_gu(ta);
      tc_dn(ta);
      CK(cudaGetLastError());
      CK(cudaDeviceSynchronize());
      // bytes: unique experts of the union (codes + scales) + shared
      const double bgu = un.nu * (1024.0 * 1024 + 1024.0 * 128) + 1024.0 * 2048 * 2;
      const double bdn = un.nu * (2048.0 * 256 + 2048.0 * 32) + 2048.0 * 512 * 2;
      s_u += un.nu;
      s_bgu += bgu;
      s_bdn += bdn;
      s_cgu += time_us([&] { for (auto& a : ga) rmoe_gate_up(a, 0); }, reps);
      s_cdn += time_us([&] { for (auto& a : ga) rmoe_down_combine(a, 0); }, reps);
      s_tgu += time_us([&] { tc_gu(ta); }, reps);
      s_tdn += time_us([&] { tc_dn(ta); }, reps);
      // numerics: tc vs current (h of all (row, slot) incl. shared, and Xout)
      auto h_cur = dl(reinterpret_cast<uint16_t*>(b.hq), (size_t)T * NSL * INTER);
      auto h_tc = dl(reinterpret_cast<uint16_t*>(b.t_hq), (size_t)T * NSL * INTER);
      auto x_cur = dl(reinterpret_cast<uint16_t*>(b.Xout), (size_t)T * H4);
      auto x_tc = dl(reinterpret_cast<uint16_t*>(b.t_Xout), (size_t)T * H4);
      c_h_tc_cur.add_bf(h_tc.data(), h_cur.data(), h_tc.size());
      c_x_tc_cur.add_bf(x_tc.data(), x_cur.data(), x_tc.size());
      if (tr == 0 && T <= 8) {  // fp64 reference of the routed gate/up h (same quantised activations)
        dim3 grd(INTER / 128, T * 8);
        ref_gu_kernel<<<grd, 128>>>(b.bi, b.t_ids, w.w13, w.s13, w.qs, T, b.href);
        CK(cudaDeviceSynchronize());
        auto hr = dl(reinterpret_cast<uint16_t*>(b.href), (size_t)T * 8 * INTER);
        for (int t = 0; t < T; ++t)
          for (int sl = 0; sl < 8; ++sl) {
            c_h_cur_ref.add_bf(&h_cur[((size_t)t * NSL + sl) * INTER], &hr[((size_t)t * 8 + sl) * INTER], INTER);
            c_h_tc_ref.add_bf(&h_tc[((size_t)t * NSL + sl) * INTER], &hr[((size_t)t * 8 + sl) * INTER], INTER);
          }
      }
      // row invariance: every row alone (T = 1, its own union, column 0 of every tile) == the same row inside the batch, bitwise
      if (tr == 0 && T > 1) {
        for (int t = 0; t < T; ++t) {
          MoeBufs s1 = b;  // same buffers, row t moved to row 0 of scratch copies
          static bf16 *bi1 = dalloc<bf16>(H), *rl1 = dalloc<bf16>(264), *xm1 = dalloc<bf16>(H4), *inj1 = dalloc<bf16>(8), *hq1 = dalloc<bf16>(NSL * INTER),
                      *xo1 = dalloc<bf16>(H4);
          static float* w1 = dalloc<float>(8);
          CK(cudaMemcpy(bi1, b.bi + (size_t)t * H, H * 2, cudaMemcpyDeviceToDevice));
          CK(cudaMemcpy(rl1, b.rlog + (size_t)t * 264, 264 * 2, cudaMemcpyDeviceToDevice));
          CK(cudaMemcpy(xm1, b.Xm + (size_t)t * H4, H4 * 2, cudaMemcpyDeviceToDevice));
          CK(cudaMemcpy(inj1, b.inj + t * 8, 8 * 2, cudaMemcpyDeviceToDevice));
          CK(cudaMemcpy(w1, b.t_wts + t * 8, 8 * 4, cudaMemcpyDeviceToDevice));
          std::vector<int32_t> id1(ids.begin() + t * 8, ids.begin() + t * 8 + 8);
          TUnion u1 = build_union(id1, 1);
          upload_union(s1, u1);
          TMoe a1 = tc_args(w, s1, 1);
          a1.bi = bi1;
          a1.rlog = rl1;
          a1.Xm = xm1;
          a1.inj = inj1;
          a1.wts = w1;
          a1.hq = hq1;
          a1.Xout = xo1;
          tc_gu(a1);
          tc_dn(a1);
          CK(cudaDeviceSynchronize());
          auto h1 = dl(reinterpret_cast<uint16_t*>(hq1), (size_t)NSL * INTER);
          auto x1 = dl(reinterpret_cast<uint16_t*>(xo1), (size_t)H4);
          ++inv_rows;
          if (memcmp(h1.data(), &h_tc[(size_t)t * NSL * INTER], h1.size() * 2) || memcmp(x1.data(), &x_tc[(size_t)t * H4], x1.size() * 2)) ++inv_bad;
          upload_union(b, un);
          // the production kernels (sanity: their rows are T = 1 bitwise by construction): row t alone through rmoe_* with T = 1
          RMoeArgs c1 = cur_args(w, b, t, 1, 0);
          bf16* hq1c = hq1;
          c1.hq = reinterpret_cast<float*>(hq1c);
          c1.Xout = xo1;
          rmoe_topk(c1, 0);
          rmoe_gate_up(c1, 0);
          rmoe_down_combine(c1, 0);
          CK(cudaDeviceSynchronize());
          auto h1c = dl(reinterpret_cast<uint16_t*>(hq1c), (size_t)NSL * INTER);
          auto x1c = dl(reinterpret_cast<uint16_t*>(xo1), (size_t)H4);
          if (memcmp(h1c.data(), &h_cur[(size_t)t * NSL * INTER], h1c.size() * 2) || memcmp(x1c.data(), &x_cur[(size_t)t * H4], x1c.size() * 2))
            ++inv_cur_bad;
        }
        // restore the batch's own group-0 union of the current kernels (row-alone runs overwrote it)
        for (auto& a : ga) rmoe_topk(a, 0);
        CK(cudaDeviceSynchronize());
      }
    }
    const double k = 1.0 / trials;
    char nm[64];
    snprintf(nm, sizeof nm, "moe gate/up %dx%d", cf.nseq, cf.rps);
    report("MOE", nm, T, s_cgu * k, s_tgu * k, s_bgu * k, s_u * k);
    snprintf(nm, sizeof nm, "moe down+comb %dx%d", cf.nseq, cf.rps);
    report("MOE", nm, T, s_cdn * k, s_tdn * k, s_bdn * k, s_u * k);
    snprintf(nm, sizeof nm, "moe total %dx%d", cf.nseq, cf.rps);
    report("MOE", nm, T, (s_cgu + s_cdn) * k, (s_tgu + s_tdn) * k, (s_bgu + s_bdn) * k, s_u * k);
  }
  printf("MOE row invariance (row alone, T = 1, vs the same row in its batch; h of 9 slots + Xout bitwise): tc %d / %d rows differ; current %d / %d\n",
         inv_bad, inv_rows, inv_cur_bad, inv_rows);
  printf("MOE h   tc vs current: %s\n", c_h_tc_cur.str().c_str());
  printf("MOE Xout tc vs current: %s\n", c_x_tc_cur.str().c_str());
  printf("MOE h (routed) current vs fp64 ref: %s\n", c_h_cur_ref.str().c_str());
  printf("MOE h (routed) tc      vs fp64 ref: %s\n", c_h_tc_ref.str().c_str());
}

// ================================================================================================ dense section
void run_dense(const W& w, int reps) {
  printf("\n=== Dense MXFP8 W8A8 rows (activations pre-quantised once per row, as rquant_rows / rgnorm_rows in the engine) ===\n");
  struct D {
    const char* name;
    const uint8_t *wt, *sc, *wr;
    int N, K;
  };
  const D ds[] = {{"gdn in_proj qkv+z", w.gin, w.gin_s, w.ginr, w.n_gin, 2048},
                  {"attn in_proj q+k+v", w.qin, w.qin_s, w.qinr, w.n_qin, 2048},
                  {"gdn out_proj", w.gout, w.gout_s, w.goutr, 2048, 4096},
                  {"attn o_proj", w.qo, w.qo_s, w.qor, 2048, 4096}};
  std::mt19937 rng(99);
  const int Ts[] = {1, 2, 4, 8, 12, 16};
  bf16* x = dalloc<bf16>(TCM * 4096);
  bf16* xq = dalloc<bf16>(TCM * 4096);
  uint8_t* xc = dalloc<uint8_t>(TCM * 4096);
  uint8_t* xs = dalloc<uint8_t>(TCM * 128);
  bf16* yc = dalloc<bf16>((size_t)TCM * 16384);
  bf16* yt = dalloc<bf16>((size_t)TCM * 16384);
  bf16* y1 = dalloc<bf16>((size_t)16384);
  bf16* yr = dalloc<bf16>((size_t)TCM * 16384);
  for (const D& d : ds) {
    const int K = d.K, N = d.N;
    CK(cudaMemcpy(x, randn_bf((size_t)TCM * K, 1.f, rng).data(), (size_t)TCM * K * 2, cudaMemcpyHostToDevice));
    rquant_rows(x, K, xq, TCM, K, 0);
    qmx_kernel<<<dim3(K / 32 / 8, TCM), 256>>>(x, K, xc, xs);
    CK(cudaDeviceSynchronize());
    auto cur = [&](int T, bf16* y) {
      for (int r0 = 0; r0 < T; r0 += 8) {
        RGemvParams p;
        p.nseg = 1;
        p.seg[0] = RSeg{d.wt, d.sc, N, GFMT_MXFP8, 1, EPI_STORE, 0, y + (size_t)r0 * N, N};
        p.row0[1] = N;
        p.K = K;
        p.T = std::min(8, T - r0);
        p.x = xq + (size_t)r0 * K;
        p.xq = xq + (size_t)r0 * K;
        p.xstride = K;
        rgemv(p, 0);
      }
    };
    auto tc = [&](int T, const uint8_t* xcp, const uint8_t* xsp, bf16* y) {
      TG p{d.wr, d.sc, N, xcp, xsp, T, y};
      if (K == 2048) {
        if (T <= 8) tg_kernel<0, 2048, 1, 1><<<(N / 16 + 3) / 4, 128>>>(p);
        else tg_kernel<0, 2048, 1, 2><<<(N / 16 + 3) / 4, 128>>>(p);
      } else {
        if (T <= 8) tg_kernel<0, 4096, 4, 1><<<N / 16, 128>>>(p);
        else tg_kernel<0, 4096, 4, 2><<<N / 16, 128>>>(p);
      }
    };
    const double bytes = (double)N * K + (double)N * K / 32;
    // reference + numerics at T = 16 (all rows)
    cur(TCM, yc);
    tc(TCM, xc, xs, yt);
    ref_mx_kernel<<<dim3((N + 127) / 128, 8), 128>>>(d.wt, d.sc, N, K, xc, xs, 8, yr);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    auto hc = dl(reinterpret_cast<uint16_t*>(yc), (size_t)TCM * N);
    auto ht = dl(reinterpret_cast<uint16_t*>(yt), (size_t)TCM * N);
    auto hr = dl(reinterpret_cast<uint16_t*>(yr), (size_t)8 * N);
    Cmp tvc, cvr, tvr;
    tvc.add_bf(ht.data(), hc.data(), ht.size());
    cvr.add_bf(hc.data(), hr.data(), hr.size());
    tvr.add_bf(ht.data(), hr.data(), hr.size());
    // invariance: every row alone (T = 1, its activation at column 0) == its value at T = 16
    static uint8_t* xc1 = dalloc<uint8_t>(TCM * 4096);
    static uint8_t* xs1 = dalloc<uint8_t>(TCM * 128);
    int bad = 0, badc = 0;
    for (int t = 0; t < TCM; ++t) {
      CK(cudaMemcpy(xc1, xc + (size_t)t * K, K, cudaMemcpyDeviceToDevice));
      CK(cudaMemcpy(xs1, xs + (size_t)t * (K / 32), K / 32, cudaMemcpyDeviceToDevice));
      tc(1, xc1, xs1, y1);
      CK(cudaDeviceSynchronize());
      auto h1 = dl(reinterpret_cast<uint16_t*>(y1), (size_t)N);
      if (memcmp(h1.data(), &ht[(size_t)t * N], (size_t)N * 2)) ++bad;
      // current at T = 1 for the same row
      RGemvParams p;
      p.nseg = 1;
      p.seg[0] = RSeg{d.wt, d.sc, N, GFMT_MXFP8, 1, EPI_STORE, 0, y1, N};
      p.row0[1] = N;
      p.K = K;
      p.T = 1;
      p.x = p.xq = xq + (size_t)t * K;
      p.xstride = K;
      rgemv(p, 0);
      CK(cudaDeviceSynchronize());
      auto h1c = dl(reinterpret_cast<uint16_t*>(y1), (size_t)N);
      if (memcmp(h1c.data(), &hc[(size_t)t * N], (size_t)N * 2)) ++badc;
    }
    printf("DENSE %-20s N=%d K=%d: invariance tc %d / 16 rows differ (current %d / 16); tc vs current: %s\n", d.name, N, K, bad, badc, tvc.str().c_str());
    printf("      current vs fp64 ref: %s\n      tc      vs fp64 ref: %s\n", cvr.str().c_str(), tvr.str().c_str());
    for (int T : Ts) {
      const double c = time_us([&] { cur(T, yc); }, reps), t = time_us([&] { tc(T, xc, xs, yt); }, reps);
      report("DENSE", d.name, T, c, t, bytes);
    }
  }
}

// ================================================================================================ lm_head (BF16, synthetic weights)
void run_head(int reps) {
  printf("\n=== lm_head BF16 [248320][2048] (synthetic N(0, 0.02) weights), y stored as bf16 (no argmax) ===\n");
  const int N = VOCAB, K = 2048;
  std::mt19937 rng(5);
  bf16* wt = dalloc<bf16>((size_t)N * K);
  fill_bf_kernel<<<4096, 256>>>(wt, (size_t)N * K, 5u, 0.02f);
  CK(cudaGetLastError());
  uint8_t* wr = repack(reinterpret_cast<uint8_t*>(wt), N, 2 * K);
  bf16* x = dalloc<bf16>(TCM * K);
  CK(cudaMemcpy(x, randn_bf((size_t)TCM * K, 1.f, rng).data(), (size_t)TCM * K * 2, cudaMemcpyHostToDevice));
  bf16* yc = dalloc<bf16>((size_t)TCM * N);
  bf16* yt = dalloc<bf16>((size_t)TCM * N);
  bf16* y1 = dalloc<bf16>((size_t)N);
  bf16* yr = dalloc<bf16>((size_t)2 * N);
  auto cur = [&](int T, const bf16* xp, bf16* y) {
    for (int r0 = 0; r0 < T; r0 += 8) {
      RGemvParams p;
      p.nseg = 1;
      p.seg[0] = RSeg{reinterpret_cast<const uint8_t*>(wt), nullptr, N, GFMT_BF16, 0, EPI_STORE, 0, y + (size_t)r0 * N, N};
      p.row0[1] = N;
      p.K = K;
      p.T = std::min(8, T - r0);
      p.x = xp + (size_t)r0 * K;
      p.xstride = K;
      rgemv(p, 0);
    }
  };
  auto tc = [&](int T, const bf16* xp, bf16* y) {
    TG p{wr, nullptr, N, reinterpret_cast<const uint8_t*>(xp), nullptr, T, y};
    if (T <= 8) tg_kernel<1, 2048, 1, 1><<<(N / 16 + 3) / 4, 128>>>(p);
    else tg_kernel<1, 2048, 1, 2><<<(N / 16 + 3) / 4, 128>>>(p);
  };
  cur(TCM, x, yc);
  tc(TCM, x, yt);
  ref_bf_kernel<<<dim3((N + 127) / 128, 2), 128>>>(wt, N, K, x, 2, yr);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  auto hc = dl(reinterpret_cast<uint16_t*>(yc), (size_t)TCM * N);
  auto ht = dl(reinterpret_cast<uint16_t*>(yt), (size_t)TCM * N);
  auto hr = dl(reinterpret_cast<uint16_t*>(yr), (size_t)2 * N);
  Cmp tvc, cvr, tvr;
  tvc.add_bf(ht.data(), hc.data(), ht.size());
  cvr.add_bf(hc.data(), hr.data(), hr.size());
  tvr.add_bf(ht.data(), hr.data(), hr.size());
  bf16* x1 = dalloc<bf16>(16 * K);  // rows >= 1 zero
  int bad = 0;
  for (int t = 0; t < TCM; t += 5) {
    CK(cudaMemcpy(x1, x + (size_t)t * K, K * 2, cudaMemcpyDeviceToDevice));
    tc(1, x1, y1);
    CK(cudaDeviceSynchronize());
    auto h1 = dl(reinterpret_cast<uint16_t*>(y1), (size_t)N);
    if (memcmp(h1.data(), &ht[(size_t)t * N], (size_t)N * 2)) ++bad;
  }
  printf("HEAD invariance tc %d / 4 rows differ; tc vs current: %s\n", bad, tvc.str().c_str());
  printf("     current vs fp64 ref: %s\n     tc      vs fp64 ref: %s\n", cvr.str().c_str(), tvr.str().c_str());
  const double bytes = (double)N * K * 2;
  for (int T : {1, 4, 8, 12, 16}) {
    const double c = time_us([&] { cur(T, x, yc); }, reps), t = time_us([&] { tc(T, x, yt); }, reps);
    report("HEAD", "lm_head bf16", T, c, t, bytes);
  }
  cudaFree(wt);
  cudaFree(wr);
}

// ================================================================================================ HC section
void run_hc(const W& w, int reps) {
  printf("\n=== HC rows (layer 20 attn hyperconnection, BF16): down + inject (norm prologue), up + mix ===\n");
  std::mt19937 rng(42);
  bf16* X = dalloc<bf16>((size_t)TCM * H4);
  CK(cudaMemcpy(X, randn_bf((size_t)TCM * H4, 1.f, rng).data(), (size_t)TCM * H4 * 2, cudaMemcpyHostToDevice));
  float *part_c = dalloc<float>(TCM * 4 * NRH), *part_t = dalloc<float>(TCM * 4 * NRH), *rr_c = dalloc<float>(TCM * 4), *rr_t = dalloc<float>(TCM * 4);
  bf16 *bi_c = dalloc<bf16>(TCM * H), *bi_t = dalloc<bf16>(TCM * H), *inj_c = dalloc<bf16>(TCM * 8), *inj_t = dalloc<bf16>(TCM * 8);
  double* pref = dalloc<double>(TCM * 4 * NRH);
  auto cargs = [&](int T, const bf16* x, float* part, float* rr, bf16* bi, bf16* inj) {
    RHcArgs a;
    a.T = T;
    a.X = x;
    a.norm_w = w.hcn;
    a.eps = 1e-6f;
    a.down = reinterpret_cast<const bf16*>(w.hcd);
    a.inject = reinterpret_cast<const bf16*>(w.hcd) + (size_t)LOWRANK * H4;
    a.up = reinterpret_cast<const bf16*>(w.hcu);
    a.part = part;
    a.rr = rr;
    a.bi = bi;
    a.inj = inj;
    return a;
  };
  auto targs = [&](int T, const bf16* x, float* part, float* rr, bf16* bi, bf16* inj) {
    return THc{T, x, w.hcn, 1e-6f, w.hcdr, w.hcur, rr, part, inj, bi};
  };
  auto tdown = [&](const THc& a) {
    if (a.T <= 8) thc_down_kernel<1><<<dim3(9, 4), 256, thd_smem(1)>>>(a);
    else thc_down_kernel<2><<<dim3(9, 4), 256, thd_smem(2)>>>(a);
  };
  auto tup = [&](const THc& a) {
    if (a.T <= 8) thc_up_kernel<1><<<H / 16, 256>>>(a);
    else thc_up_kernel<2><<<H / 16, 256>>>(a);
  };
  // numerics at T = 16
  {
    RHcArgs ca = cargs(TCM, X, part_c, rr_c, bi_c, inj_c);
    rhc_down(ca, 0);
    rhc_up_mix(ca, 0);
    THc ta = targs(TCM, X, part_t, rr_t, bi_t, inj_t);
    tdown(ta);
    tup(ta);
    ref_hcd_kernel<<<dim3((NRH + 127) / 128, TCM * 4), 128>>>(X, w.hcn, rr_c, reinterpret_cast<const bf16*>(w.hcd), TCM, pref);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    auto pc = dl(part_c, TCM * 4 * NRH), pt = dl(part_t, TCM * 4 * NRH);
    auto pr = dl(pref, TCM * 4 * NRH);
    auto rc = dl(rr_c, TCM * 4), rt = dl(rr_t, TCM * 4);
    CmpF cvr, tvr;
    cvr.add(pc.data(), pr.data(), pc.size());
    tvr.add(pt.data(), pr.data(), pt.size());
    size_t peq = 0;
    for (size_t i = 0; i < pc.size(); ++i) peq += pc[i] == pt[i];
    auto bc = dl(reinterpret_cast<uint16_t*>(bi_c), TCM * H), bt = dl(reinterpret_cast<uint16_t*>(bi_t), TCM * H);
    auto ic = dl(reinterpret_cast<uint16_t*>(inj_c), TCM * 8), it = dl(reinterpret_cast<uint16_t*>(inj_t), TCM * 8);
    Cmp cb, ci;
    cb.add_bf(bt.data(), bc.data(), bt.size());
    for (int t = 0; t < TCM; ++t) ci.add_bf(&it[t * 8], &ic[t * 8], 4);
    printf("HC rr tc == current: %s; part tc == current %.4f of %zu\n", memcmp(rc.data(), rt.data(), rc.size() * 4) ? "NO" : "yes",
           (double)peq / pc.size(), pc.size());
    printf("HC part current vs fp64: %s\nHC part tc      vs fp64: %s\n", cvr.str().c_str(), tvr.str().c_str());
    printf("HC bi (after up+mix) tc vs current: %s\nHC inj tc vs current: %s\n", cb.str().c_str(), ci.str().c_str());
    // invariance: each row alone
    bf16* X1 = dalloc<bf16>(H4);
    float *p1 = dalloc<float>(4 * NRH), *r1 = dalloc<float>(4);
    bf16 *b1 = dalloc<bf16>(H), *i1 = dalloc<bf16>(8);
    int bad = 0, badc = 0;
    for (int t = 0; t < TCM; ++t) {
      CK(cudaMemcpy(X1, X + (size_t)t * H4, H4 * 2, cudaMemcpyDeviceToDevice));
      THc a1 = targs(1, X1, p1, r1, b1, i1);
      tdown(a1);
      tup(a1);
      CK(cudaDeviceSynchronize());
      auto q1 = dl(p1, 4 * NRH);
      auto bb = dl(reinterpret_cast<uint16_t*>(b1), H);
      if (memcmp(q1.data(), &pt[(size_t)t * 4 * NRH], q1.size() * 4) || memcmp(bb.data(), &bt[(size_t)t * H], H * 2)) ++bad;
      RHcArgs c1 = cargs(1, X1, p1, r1, b1, i1);
      rhc_down(c1, 0);
      rhc_up_mix(c1, 0);
      CK(cudaDeviceSynchronize());
      auto q1c = dl(p1, 4 * NRH);
      auto bbc = dl(reinterpret_cast<uint16_t*>(b1), H);
      if (memcmp(q1c.data(), &pc[(size_t)t * 4 * NRH], q1c.size() * 4) || memcmp(bbc.data(), &bc[(size_t)t * H], H * 2)) ++badc;
    }
    printf("HC invariance (part + bi, row alone vs T = 16): tc %d / 16 rows differ; current %d / 16\n", bad, badc);
  }
  const double bd = (double)NRH * H4 * 2, bu = (double)H4 * LOWRANK * 2;
  for (int T : {1, 2, 4, 8, 12, 16}) {
    RHcArgs ca = cargs(T, X, part_c, rr_c, bi_c, inj_c);
    THc ta = targs(T, X, part_t, rr_t, bi_t, inj_t);
    const double cd = time_us([&] { rhc_down(ca, 0); }, reps), td = time_us([&] { tdown(ta); }, reps);
    const double cu = time_us([&] { rhc_up_mix(ca, 0); }, reps), tu = time_us([&] { tup(ta); }, reps);
    report("HC", "hc down+inject", T, cd, td, bd);
    report("HC", "hc up+mix", T, cu, tu, bu);
    report("HC", "hc pair", T, cd + cu, td + tu, bd + bu);
  }
}

// ================================================================================================ TC1: engine kernels (tc_rows.cu, checkpoint layout)
// Every engine TC kernel against the prototype kernel above (RN mode, repacked weights): outputs must be BITWISE equal (same fragments, same
// order), each row alone (T = 1) must equal its row in the batch, and the time is reported next to the prototype's and the current kernel's.
void run_probe_rows() {
  printf("\n=== TC1 PROBE: mma.sync output element vs its A row position / the other A rows (screen-head recompute) ===\n");
  std::mt19937 rng(11);
  const int nks = 32;
  for (int kind = 0; kind < 3; ++kind) {
    const int RB = nks * 32;
    std::vector<uint8_t> A(16 * RB), B(8 * RB), SA(16 * nks * 4), SB(8 * nks * 4);
    auto fill = [&](std::vector<uint8_t>& M, int rows) {
      std::normal_distribution<float> nd(0.f, 1.f);
      for (int r = 0; r < rows; ++r)
        for (int i = 0; i < RB; ++i) {
          if (kind == 2) {
            if (i % 2 == 0) {
              const uint16_t v = f2bf(nd(rng));
              M[r * RB + i] = v & 0xff;
              M[r * RB + i + 1] = v >> 8;
            }
          } else {
            uint8_t b = (uint8_t)(rng() & 0xff);
            if (kind == 1)
              while ((b & 0x7f) == 0x7f) b = (uint8_t)(rng() & 0xff);
            M[r * RB + i] = b;
          }
        }
    };
    auto fill_sc = [&](std::vector<uint8_t>& S, int rows) {
      for (int r = 0; r < rows; ++r)
        for (int ks = 0; ks < nks; ++ks)
          for (int j = 0; j < 4; ++j) S[(r * nks + ks) * 4 + j] = kind == 0 ? (uint8_t)(0x28 + rng() % 0x28) : (uint8_t)(118 + rng() % 16);
    };
    fill(A, 16);
    fill_sc(SA, 16);
    fill(B, 8);
    fill_sc(SB, 8);
    uint8_t *dA = upload(A), *dB = upload(B), *dSA = upload(SA), *dSB = upload(SB);
    float* dD = dalloc<float>(128);
    auto run = [&](const std::vector<uint8_t>& Ah, const std::vector<uint8_t>& SAh) {
      CK(cudaMemcpy(dA, Ah.data(), Ah.size(), cudaMemcpyHostToDevice));
      CK(cudaMemcpy(dSA, SAh.data(), SAh.size(), cudaMemcpyHostToDevice));
      if (kind == 0) probe_kernel<0><<<1, 32>>>(dA, dB, dSA, dSB, nks, dD);
      else if (kind == 1) probe_kernel<1><<<1, 32>>>(dA, dB, dSA, dSB, nks, dD);
      else probe_kernel<2><<<1, 32>>>(dA, dB, dSA, dSB, nks, dD);
      CK(cudaDeviceSynchronize());
      return dl(dD, 128);
    };
    const std::vector<float> base = run(A, SA);
    int mism = 0, mism_zero = 0;
    const int trials = 400;
    for (int tr = 0; tr < trials; ++tr) {
      const int p = tr % 16;
      std::vector<uint8_t> A2(16 * RB, 0), SA2(16 * nks * 4, 0);
      if (tr % 2 == 0) {  // random neighbour rows
        fill(A2, 16);
        fill_sc(SA2, 16);
      }  // else: all other rows zero (the recompute case)
      memcpy(&A2[p * RB], &A[0], RB);
      memcpy(&SA2[p * nks * 4], &SA[0], nks * 4);
      const std::vector<float> D = run(A2, SA2);
      for (int n = 0; n < 8; ++n)
        if (memcmp(&D[p * 8 + n], &base[0 * 8 + n], 4)) (tr % 2 == 0 ? mism : mism_zero)++;
    }
    const char* nm[3] = {"nvf4 m16n8k64", "mxf8 m16n8k32", "bf16 m16n8k16"};
    printf("%-14s A row 0 moved to all 16 positions, %d trials x 8 columns: %d mismatches with random other rows, %d with zero other rows\n", nm[kind], trials,
           mism, mism_zero);
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dSA);
    cudaFree(dSB);
    cudaFree(dD);
  }
}

void run_eng(const W& w, int reps) {
  printf("\n=== TC1 engine kernels (checkpoint layout) vs the prototype (repacked, RN) and the current kernels ===\n");
  std::mt19937 rng(2026);
  int fails = 0;
  auto bit = [&](const char* what, const void* a, const void* b, size_t bytes) {
    std::vector<uint8_t> ha(bytes), hb(bytes);
    CK(cudaMemcpy(ha.data(), a, bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hb.data(), b, bytes, cudaMemcpyDeviceToHost));
    const bool eq = !memcmp(ha.data(), hb.data(), bytes);
    if (!eq) {
      ++fails;
      size_t nd = 0;
      for (size_t i = 0; i < bytes; ++i) nd += ha[i] != hb[i];
      printf("  MISMATCH %s: %zu of %zu bytes differ\n", what, nd, bytes);
    }
    return eq;
  };
  // ---------------------------------------------------------------- dense MXFP8
  struct D {
    const char* name;
    const uint8_t *wt, *sc, *wr;
    int N, K;
  };
  const D ds[] = {{"gdn in_proj qkv+z", w.gin, w.gin_s, w.ginr, w.n_gin, 2048},
                  {"attn in_proj q+k+v", w.qin, w.qin_s, w.qinr, w.n_qin, 2048},
                  {"gdn out_proj", w.gout, w.gout_s, w.goutr, 2048, 4096},
                  {"attn o_proj", w.qo, w.qo_s, w.qor, 2048, 4096}};
  bf16* x = dalloc<bf16>(8 * 4096);
  bf16* xq = dalloc<bf16>(8 * 4096);
  uint8_t* xc = dalloc<uint8_t>(8 * 4096);
  uint8_t* xs = dalloc<uint8_t>(8 * 128);
  bf16* yp = dalloc<bf16>((size_t)8 * 16384);
  bf16* ye = dalloc<bf16>((size_t)8 * 16384);
  bf16* yc = dalloc<bf16>((size_t)8 * 16384);
  bf16* y1 = dalloc<bf16>((size_t)16384);
  for (const D& d : ds) {
    const int K = d.K, N = d.N;
    CK(cudaMemcpy(x, randn_bf((size_t)8 * K, 1.f, rng).data(), (size_t)8 * K * 2, cudaMemcpyHostToDevice));
    qmx_kernel<<<dim3(K / 32 / 8, 8), 256>>>(x, K, xc, xs);
    rquant_rows(x, K, xq, 8, K, 0);
    auto prot = [&](int T, bf16* y) {
      TG p{d.wr, d.sc, N, xc, xs, T, y};
      if (K == 2048) tg_kernel<0, 2048, 1, 1><<<(N / 16 + 3) / 4, 128>>>(p);
      else tg_kernel<0, 4096, 4, 1><<<N / 16, 128>>>(p);
    };
    auto eng = [&](int T, const bf16* xp, bf16* y) {
      TcGemvP p{};
      p.nseg = 1;
      p.seg[0] = TcSeg{d.wt, d.sc, N, GFMT_MXFP8, EPI_STORE, y, N};
      p.K = K;
      p.T = T;
      p.x = xp;
      p.xstride = K;
      tc_gemv_q(p, 0);
    };
    auto cur = [&](int T, bf16* y) {
      RGemvParams p;
      p.nseg = 1;
      p.seg[0] = RSeg{d.wt, d.sc, N, GFMT_MXFP8, 1, EPI_STORE, 0, y, N};
      p.row0[1] = N;
      p.K = K;
      p.T = T;
      p.x = p.xq = xq;
      p.xstride = K;
      rgemv(p, 0);
    };
    prot(8, yp);
    eng(8, x, ye);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    const bool eq = bit(d.name, yp, ye, (size_t)8 * N * 2);
    int bad = 0;
    for (int t = 0; t < 8; ++t) {
      eng(1, x + (size_t)t * K, y1);
      CK(cudaDeviceSynchronize());
      std::vector<uint16_t> h1 = dl(reinterpret_cast<uint16_t*>(y1), (size_t)N), hb = dl(reinterpret_cast<uint16_t*>(ye) + (size_t)t * N, (size_t)N);
      bad += memcmp(h1.data(), hb.data(), (size_t)N * 2) != 0;
    }
    fails += bad;
    // the rows path's pre-quantised codes (tc_quant_rows -> xc) must give the same result as the kernel prologue
    static uint8_t* xcb = dalloc<uint8_t>(8 * (4096 + 128));
    auto engq = [&](int T, bf16* y) {
      TcGemvP p{};
      p.nseg = 1;
      p.seg[0] = TcSeg{d.wt, d.sc, N, GFMT_MXFP8, EPI_STORE, y, N};
      p.K = K;
      p.T = T;
      p.x = x;
      p.xstride = K;
      tc_quant_rows(p, xcb, 0);
      p.xc = xcb;
      tc_gemv(p, 0);
    };
    engq(8, yc);
    CK(cudaDeviceSynchronize());
    const bool eqx = bit("xc path", ye, yc, (size_t)8 * N * 2);
    printf("ENG DENSE %-20s eng == proto (T = 8): %s; xc path == prologue: %s; row alone == row in T = 8: %d / 8 differ\n", d.name, eq ? "yes" : "NO",
           eqx ? "yes" : "NO", bad);
    for (int T : {1, 2, 4, 8}) printf("ENG DENSE %-20s T=%d eng with tc_quant_rows + xc: %7.1f us\n", d.name, T, time_us([&] { engq(T, yc); }, reps));
    const double bytes = (double)N * K + (double)N * K / 32;
    for (int T : {1, 2, 4, 8}) {
      const double tp = time_us([&] { prot(T, yp); }, reps), te = time_us([&] { eng(T, x, ye); }, reps), tc_ = time_us([&] { cur(T, yc); }, reps);
      printf("ENG DENSE %-20s T=%d cur %7.1f us | proto %7.1f | eng %7.1f us (%5.1f%% B) | eng/proto %.3f eng/cur %.3f\n", d.name, T, tc_, tp, te,
             100 * bytes / (BW * 1e3) / te, te / tp, te / tc_);
    }
  }
  // GDN out_proj with the gated-norm prologue against the current kernel (no prototype counterpart): agreement level only
  {
    const int K = 4096, N = 2048;
    bf16* core = dalloc<bf16>(8 * 4096);
    bf16* z = dalloc<bf16>(8 * 4096);
    bf16* gw = dalloc<bf16>(128);
    CK(cudaMemcpy(core, randn_bf((size_t)8 * K, 1.f, rng).data(), (size_t)8 * K * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(z, randn_bf((size_t)8 * K, 1.f, rng).data(), (size_t)8 * K * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(gw, randn_bf(128, 0.3f, rng).data(), 256, cudaMemcpyHostToDevice));
    rgnorm_rows(core, z, K, gw, 1e-6f, xq, 8, 0);
    RGemvParams c;
    c.nseg = 1;
    c.seg[0] = RSeg{w.gout, w.gout_s, N, GFMT_MXFP8, 1, EPI_STORE, 0, yc, N};
    c.row0[1] = N;
    c.K = K;
    c.T = 8;
    c.xq = xq;
    c.xstride = K;
    rgemv(c, 0);
    TcGemvP p{};
    p.nseg = 1;
    p.seg[0] = TcSeg{w.gout, w.gout_s, N, GFMT_MXFP8, EPI_STORE, ye, N};
    p.K = K;
    p.T = 8;
    p.x = core;
    p.xstride = K;
    p.pro = PRO_GDNNORM;
    p.z = z;
    p.gnorm_w = gw;
    p.eps = 1e-6f;
    tc_gemv_q(p, 0);
    CK(cudaDeviceSynchronize());
    auto hc = dl(reinterpret_cast<uint16_t*>(yc), (size_t)8 * N), he = dl(reinterpret_cast<uint16_t*>(ye), (size_t)8 * N);
    Cmp cm;
    cm.add_bf(he.data(), hc.data(), he.size());
    printf("ENG DENSE gdn out_proj PRO_GDNNORM eng vs current: %s\n", cm.str().c_str());
    if ((double)cm.eq / cm.n < 0.99) ++fails;
    int bad = 0;
    for (int t = 0; t < 8; ++t) {
      p.T = 1;
      p.x = core + (size_t)t * K;
      p.z = z + (size_t)t * K;
      p.seg[0].y = y1;
      tc_gemv_q(p, 0);
      CK(cudaDeviceSynchronize());
      auto h1 = dl(reinterpret_cast<uint16_t*>(y1), (size_t)N);
      bad += memcmp(h1.data(), &he[(size_t)t * N], (size_t)N * 2) != 0;
    }
    fails += bad;
    printf("ENG DENSE gdn out_proj PRO_GDNNORM row alone == row in T = 8: %d / 8 differ\n", bad);
  }
  // ---------------------------------------------------------------- lm_head (bf16, synthetic) with ARGMAX, and a 4-segment mixed launch
  {
    const int N = VOCAB, K = 2048;
    bf16* wt = dalloc<bf16>((size_t)N * K);
    fill_bf_kernel<<<4096, 256>>>(wt, (size_t)N * K, 5u, 0.02f);
    uint8_t* wr = repack(reinterpret_cast<uint8_t*>(wt), N, 2 * K);
    bf16* hx = dalloc<bf16>(8 * K);
    CK(cudaMemcpy(hx, randn_bf((size_t)8 * K, 1.f, rng).data(), (size_t)8 * K * 2, cudaMemcpyHostToDevice));
    bf16* hp = dalloc<bf16>((size_t)8 * N);
    bf16* he = dalloc<bf16>((size_t)8 * N);
    bf16* h1 = dalloc<bf16>((size_t)N);
    float* amv = dalloc<float>(8 * 4096);
    int* ami = dalloc<int>(8 * 4096);
    TG pp{wr, nullptr, N, reinterpret_cast<const uint8_t*>(hx), nullptr, 8, hp};
    tg_kernel<1, 2048, 1, 1><<<(N / 16 + 3) / 4, 128>>>(pp);
    auto eng = [&](int T, const bf16* xp, bf16* y) {
      TcGemvP p{};
      p.nseg = 1;
      p.seg[0] = TcSeg{reinterpret_cast<const uint8_t*>(wt), nullptr, N, GFMT_BF16, EPI_ARGMAX, y, N};
      p.K = K;
      p.T = T;
      p.x = xp;
      p.xstride = K;
      p.am_val = amv;
      p.am_idx = ami;
      p.am_stride = 4096;
      return tc_gemv_q(p, 0);
    };
    const int nb = eng(8, hx, he);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    const bool eq = bit("lm_head", hp, he, (size_t)8 * N * 2);
    auto hl = dl(reinterpret_cast<uint16_t*>(he), (size_t)8 * N);
    auto av = dl(amv, 8 * 4096);
    auto ai = dl(ami, 8 * 4096);
    int am_bad = 0;
    for (int t = 0; t < 8; ++t) {
      float bv = -INFINITY;
      int bi = INT_MAX;
      for (int n = 0; n < N; ++n) {
        const float v = bf2f(hl[(size_t)t * N + n]);
        if (v > bv) {
          bv = v;
          bi = n;
        }
      }
      float mv = -INFINITY;
      int mi = INT_MAX;
      for (int b = 0; b < nb; ++b) {
        const float v = av[t * 4096 + b];
        const int i = ai[t * 4096 + b];
        if (v > mv || (v == mv && i < mi)) {
          mv = v;
          mi = i;
        }
      }
      am_bad += mi != bi;
    }
    fails += am_bad;
    int bad = 0;
    for (int t = 0; t < 8; t += 3) {
      eng(1, hx + (size_t)t * K, h1);
      CK(cudaDeviceSynchronize());
      auto a1 = dl(reinterpret_cast<uint16_t*>(h1), (size_t)N);
      bad += memcmp(a1.data(), &hl[(size_t)t * N], (size_t)N * 2) != 0;
    }
    fails += bad;
    printf("ENG HEAD eng == proto (T = 8): %s; argmax partials (%d blocks) == host argmax: %d / 8 wrong; row alone: %d / 3 differ\n", eq ? "yes" : "NO", nb,
           am_bad, bad);
    const double bytes = (double)N * K * 2;
    for (int T : {1, 4, 8}) {
      TG p2{wr, nullptr, N, reinterpret_cast<const uint8_t*>(hx), nullptr, T, hp};
      const double tp = time_us([&] { tg_kernel<1, 2048, 1, 1><<<(N / 16 + 3) / 4, 128>>>(p2); }, std::max(5, reps / 3));
      const double te = time_us([&] { eng(T, hx, he); }, std::max(5, reps / 3));
      printf("ENG HEAD T=%d proto %8.1f us | eng %8.1f us (%5.1f%% B) | eng/proto %.3f\n", T, tp, te, 100 * bytes / (BW * 1e3) / te, te / tp);
    }
    // mixed launch: qkv+z (MXFP8, 12288 rows) | 32 bf16 rows | 32 bf16 rows | 7 bf16 rows (partial tile) vs four single-segment launches
    {
      bf16* m0 = dalloc<bf16>((size_t)8 * 16384);
      bf16* m1 = dalloc<bf16>((size_t)8 * 64);
      bf16* s0 = dalloc<bf16>((size_t)8 * 16384);
      bf16* s1 = dalloc<bf16>((size_t)8 * 64);
      CK(cudaMemcpy(x, randn_bf((size_t)8 * 2048, 1.f, rng).data(), (size_t)8 * 2048 * 2, cudaMemcpyHostToDevice));
      const uint8_t* wb = reinterpret_cast<const uint8_t*>(wt);
      TcGemvP p{};
      p.nseg = 4;
      p.seg[0] = TcSeg{w.gin, w.gin_s, w.n_gin, GFMT_MXFP8, EPI_STORE, m0, w.n_gin};
      p.seg[1] = TcSeg{wb, nullptr, 32, GFMT_BF16, EPI_STORE, m1, 64};
      p.seg[2] = TcSeg{wb + (size_t)32 * 4096, nullptr, 32, GFMT_BF16, EPI_STORE, m1 + 32, 64};
      p.seg[3] = TcSeg{wb + (size_t)64 * 4096, nullptr, 7, GFMT_BF16, EPI_STORE, m1 + 64 * 0 + 0, 64};
      // seg 3 writes into m1 columns 0..6 of a separate buffer below
      bf16* m3 = dalloc<bf16>((size_t)8 * 16);
      bf16* s3 = dalloc<bf16>((size_t)8 * 16);
      p.seg[3].y = m3;
      p.seg[3].ystride = 16;
      p.K = 2048;
      p.T = 5;
      p.x = x;
      p.xstride = 2048;
      tc_gemv_q(p, 0);
      for (int sgi = 0; sgi < 4; ++sgi) {
        TcGemvP q1 = p;
        q1.nseg = 1;
        q1.seg[0] = p.seg[sgi];
        q1.seg[0].y = sgi == 0 ? s0 : (sgi == 3 ? s3 : s1 + (sgi == 2 ? 32 : 0));
        tc_gemv_q(q1, 0);
      }
      CK(cudaDeviceSynchronize());
      bool ok = bit("mixed seg0", m0, s0, (size_t)5 * w.n_gin * 2) & bit("mixed seg1/2", m1, s1, (size_t)5 * 64 * 2);
      {
        auto a3 = dl(reinterpret_cast<uint16_t*>(m3), 5 * 16), b3 = dl(reinterpret_cast<uint16_t*>(s3), 5 * 16);
        for (int t = 0; t < 5; ++t)
          if (memcmp(&a3[t * 16], &b3[t * 16], 7 * 2)) ok = false;
      }
      if (!ok) ++fails;
      printf("ENG DENSE mixed 4-segment launch (MXFP8 + 3 BF16, partial tile) == single-segment launches: %s\n", ok ? "yes" : "NO");
    }
    cudaFree(wt);
    cudaFree(wr);
  }
  // ---------------------------------------------------------------- HC
  {
    bf16* X = dalloc<bf16>((size_t)8 * H4);
    CK(cudaMemcpy(X, randn_bf((size_t)8 * H4, 1.f, rng).data(), (size_t)8 * H4 * 2, cudaMemcpyHostToDevice));
    float *pp = dalloc<float>(8 * 4 * NRH), *pe = dalloc<float>(8 * 4 * NRH), *rp = dalloc<float>(32), *re = dalloc<float>(32);
    bf16 *bp = dalloc<bf16>(8 * H), *be = dalloc<bf16>(8 * H), *ip = dalloc<bf16>(64), *ie = dalloc<bf16>(64);
    THc ta{8, X, w.hcn, 1e-6f, w.hcdr, w.hcur, rp, pp, ip, bp};
    thc_down_kernel<1><<<dim3(9, 4), 256, thd_smem(1)>>>(ta);
    thc_up_kernel<1><<<H / 16, 256>>>(ta);
    auto eargs = [&](int T, const bf16* Xp, float* part, float* rr, bf16* bi, bf16* inj) {
      return TcHcP{T, Xp, w.hcn, 1e-6f, reinterpret_cast<const bf16*>(w.hcd), reinterpret_cast<const bf16*>(w.hcd) + (size_t)LOWRANK * H4,
                   reinterpret_cast<const bf16*>(w.hcu), part, rr, bi, nullptr, inj, nullptr, nullptr};
    };
    TcHcP ea = eargs(8, X, pe, re, be, ie);
    tc_hc_down(ea, 0);
    tc_hc_up(ea, 0);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    bool ok = bit("hc part", pp, pe, (size_t)8 * 4 * NRH * 4) & bit("hc bi", bp, be, (size_t)8 * H * 2);
    {
      auto a = dl(reinterpret_cast<uint16_t*>(ip), 64), b = dl(reinterpret_cast<uint16_t*>(ie), 64);
      for (int t = 0; t < 8; ++t)
        if (memcmp(&a[t * 8], &b[t * 8], 8)) ok = false;
    }
    int bad = 0;
    float *p1 = dalloc<float>(4 * NRH), *r1 = dalloc<float>(4);
    bf16 *b1 = dalloc<bf16>(H), *i1 = dalloc<bf16>(8);
    auto hpe = dl(pe, 8 * 4 * NRH);
    auto hbe = dl(reinterpret_cast<uint16_t*>(be), 8 * H);
    for (int t = 0; t < 8; ++t) {
      TcHcP a1 = eargs(1, X + (size_t)t * H4, p1, r1, b1, i1);
      tc_hc_down(a1, 0);
      tc_hc_up(a1, 0);
      CK(cudaDeviceSynchronize());
      auto q1 = dl(p1, 4 * NRH);
      auto bb = dl(reinterpret_cast<uint16_t*>(b1), H);
      bad += memcmp(q1.data(), &hpe[(size_t)t * 4 * NRH], q1.size() * 4) || memcmp(bb.data(), &hbe[(size_t)t * H], H * 2);
    }
    if (!ok) ++fails;
    fails += bad;
    printf("ENG HC eng == proto (part, bi, inj; T = 8): %s; row alone: %d / 8 differ\n", ok ? "yes" : "NO", bad);
    for (int T : {1, 2, 4, 8}) {
      THc t2{T, X, w.hcn, 1e-6f, w.hcdr, w.hcur, rp, pp, ip, bp};
      TcHcP e2 = eargs(T, X, pe, re, be, ie);
      RHcArgs c2;
      c2.T = T;
      c2.X = X;
      c2.norm_w = w.hcn;
      c2.eps = 1e-6f;
      c2.down = e2.down;
      c2.inject = e2.inject;
      c2.up = e2.up;
      c2.part = pp;
      c2.rr = rp;
      c2.bi = bp;
      c2.inj = ip;
      const double tp = time_us([&] {
        thc_down_kernel<1><<<dim3(9, 4), 256, thd_smem(1)>>>(t2);
        thc_up_kernel<1><<<H / 16, 256>>>(t2);
      }, reps);
      const double te = time_us([&] {
        tc_hc_down(e2, 0);
        tc_hc_up(e2, 0);
      }, reps);
      const double tc_ = time_us([&] {
        rhc_down(c2, 0);
        rhc_up_mix(c2, 0);
      }, reps);
      printf("ENG HC pair T=%d cur %6.1f us | proto %6.1f | eng %6.1f | eng/proto %.3f eng/cur %.3f\n", T, tc_, tp, te, te / tp, te / tc_);
    }
  }
  // ---------------------------------------------------------------- MoE
  {
    MoeBufs b = moe_bufs();
    bf16* e_hq = dalloc<bf16>((size_t)8 * NSL * INTER);
    uint8_t* e_hc = dalloc<uint8_t>(8 * 8 * 256);
    uint8_t* e_hs = dalloc<uint8_t>(8 * 8 * 32);
    bf16* e_X = dalloc<bf16>((size_t)8 * H4);
    bf16* o_hq = dalloc<bf16>((size_t)NSL * INTER);
    uint8_t* o_hc = dalloc<uint8_t>(8 * 256);
    uint8_t* o_hs = dalloc<uint8_t>(8 * 32);
    bf16* o_X = dalloc<bf16>((size_t)H4);
    struct Cfg {
      int nseq, rps;
    };
    TcMoeP ea_last{};
    for (const Cfg cf : {Cfg{1, 1}, Cfg{1, 2}, Cfg{1, 4}, Cfg{4, 2}}) {
      const int T = cf.nseq * cf.rps;
      double s_c = 0, s_p = 0, s_e = 0;
      const int trials = 3;
      for (int tr = 0; tr < trials; ++tr) {
        auto rows = gen_rows(cf.nseq, cf.rps, rng);
        CK(cudaMemcpy(b.bi, randn_bf((size_t)T * H, 1.f, rng).data(), (size_t)T * H * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(b.Xm, randn_bf((size_t)T * H4, 1.f, rng).data(), (size_t)T * H4 * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(b.inj, randn_bf((size_t)T * 8, 1.f, rng).data(), (size_t)T * 8 * 2, cudaMemcpyHostToDevice));
        std::vector<uint16_t> rl((size_t)T * 264);
        std::uniform_real_distribution<float> U(0, 1);
        std::normal_distribution<float> Nn(0, 1);
        for (int t = 0; t < T; ++t) {
          for (int e = 0; e < 264; ++e) rl[t * 264 + e] = f2bf(-3.f + 0.5f * Nn(rng));
          for (int e : rows[t]) rl[t * 264 + e] = f2bf(1.f + 0.5f * U(rng));
          rl[t * 264 + NE] = f2bf(Nn(rng));
        }
        CK(cudaMemcpy(b.rlog, rl.data(), rl.size() * 2, cudaMemcpyHostToDevice));
        RMoeArgs ca = cur_args(w, b, 0, T, 0);
        rmoe_topk(ca, 0);
        rmoe_gate_up(ca, 0);
        rmoe_down_combine(ca, 0);
        CK(cudaDeviceSynchronize());
        auto ids = dl(b.ids, (size_t)T * 8);
        CK(cudaMemcpy(b.t_wts, b.wts, (size_t)T * 8 * 4, cudaMemcpyDeviceToDevice));
        TUnion un = build_union(ids, T);
        upload_union(b, un);
        TMoe ta = tc_args(w, b, T);
        tc_gu(ta);
        tc_dn(ta);
        TcMoeP ea{};
        ea.T = T;
        ea.t1 = false;
        ea.maxu = std::min(64, T * 8);
        ea.bi = b.bi;
        ea.rlog = b.rlog;
        ea.rlog_stride = 264;
        ea.ids = b.ids;
        ea.wts = b.wts;
        ea.u_exp = b.u_exp;
        ea.u_mask = b.u_mask;
        ea.u_slot = b.u_slot;
        ea.n_u = b.n_u;
        ea.w13 = w.w13;
        ea.s13 = w.s13;
        ea.w2 = w.w2;
        ea.s2 = w.s2;
        ea.qs = w.qs;
        ea.shg = reinterpret_cast<const bf16*>(w.shgu);
        ea.shu = reinterpret_cast<const bf16*>(w.shgu) + 512 * H;
        ea.shd = reinterpret_cast<const bf16*>(w.shd);
        ea.hq = e_hq;
        ea.hc = e_hc;
        ea.hs = e_hs;
        ea.Xm = b.Xm;
        ea.inj = b.inj;
        ea.Xout = e_X;
        tc_moe_gate_up(ea, 0);
        tc_moe_down(ea, 0);
        ea_last = ea;
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        char nm[64];
        snprintf(nm, sizeof nm, "moe %dx%d", cf.nseq, cf.rps);
        bool ok = bit(nm, b.t_hq, e_hq, (size_t)T * NSL * INTER * 2) & bit(nm, b.t_hc, e_hc, (size_t)T * 8 * 256) & bit(nm, b.t_hs, e_hs, (size_t)T * 8 * 32) &
                  bit(nm, b.t_Xout, e_X, (size_t)T * H4 * 2);
        // T = 1 fast-path mode (union from the 8 ids) for every row alone == its row in the batch
        int bad = 0;
        auto hqe = dl(reinterpret_cast<uint16_t*>(e_hq), (size_t)T * NSL * INTER);
        auto xe = dl(reinterpret_cast<uint16_t*>(e_X), (size_t)T * H4);
        for (int t = 0; t < T; ++t) {
          TcMoeP a1 = ea;
          a1.T = 1;
          a1.t1 = true;
          a1.maxu = 8;
          a1.bi = b.bi + (size_t)t * H;
          a1.rlog = b.rlog + (size_t)t * 264;
          a1.rlog_stride = 0;
          a1.ids = b.ids + t * 8;
          a1.wts = b.wts + t * 8;
          a1.hq = o_hq;
          a1.hc = o_hc;
          a1.hs = o_hs;
          a1.Xm = b.Xm + (size_t)t * H4;
          a1.inj = b.inj + t * 8;
          a1.Xout = o_X;
          tc_moe_gate_up(a1, 0);
          tc_moe_down(a1, 0);
          CK(cudaDeviceSynchronize());
          auto h1 = dl(reinterpret_cast<uint16_t*>(o_hq), (size_t)NSL * INTER);
          auto x1 = dl(reinterpret_cast<uint16_t*>(o_X), (size_t)H4);
          bad += memcmp(h1.data(), &hqe[(size_t)t * NSL * INTER], h1.size() * 2) || memcmp(x1.data(), &xe[(size_t)t * H4], x1.size() * 2);
        }
        if (!ok) ++fails;
        fails += bad;
        if (tr == 0) printf("ENG MOE %dx%d (union %d) eng == proto (hq, hc, hs, Xout): %s; row alone (T = 1 mode): %d / %d differ\n", cf.nseq, cf.rps, un.nu,
                            ok ? "yes" : "NO", bad, T);
        s_c += time_us([&] {
          rmoe_gate_up(ca, 0);
          rmoe_down_combine(ca, 0);
        }, reps);
        s_p += time_us([&] {
          tc_gu(ta);
          tc_dn(ta);
        }, reps);
        s_e += time_us([&] {
          tc_moe_gate_up(ea, 0);
          tc_moe_down(ea, 0);
        }, reps);
      }
      printf("ENG MOE %dx%d T=%d cur %7.1f us | proto %7.1f | eng %7.1f | eng/proto %.3f eng/cur %.3f\n", cf.nseq, cf.rps, T, s_c / trials, s_p / trials,
             s_e / trials, s_e / s_p, s_e / s_c);
      {  // per part and ring-depth variants (last trial's inputs)
        auto tm = [&](const std::function<void()>& f) { return time_us(f, reps); };
        RMoeArgs ca = cur_args(w, b, 0, T, 0);
        TMoe ta = tc_args(w, b, T);
        const double cgu = tm([&] { rmoe_gate_up(ca, 0); }), cdn = tm([&] { rmoe_down_combine(ca, 0); });
        const double pgu = tm([&] { tc_gu(ta); }), pdn = tm([&] { tc_dn(ta); });
        printf("ENG MOE %dx%d T=%d parts: gate/up cur %.1f proto %.1f | down cur %.1f proto %.1f\n", cf.nseq, cf.rps, T, cgu, pgu, cdn, pdn);
        for (int gn : {2, 3})
          for (int dnn : {2, 3, 4}) {
            tc_moe_set_nst(gn, dnn);
            const double egu = tm([&] { tc_moe_gate_up(ea_last, 0); }), edn = tm([&] { tc_moe_down(ea_last, 0); });
            printf("ENG MOE %dx%d T=%d   eng nst gu %d dn %d: gate/up %.1f down %.1f\n", cf.nseq, cf.rps, T, gn, dnn, egu, edn);
          }
        tc_moe_set_nst(0, 3);
      }
    }
  }
  printf("ENG RESULT: %d failures\n", fails);
}


// ================================================================================================ TC2: 9..16 rows (two n8 column tiles)
// Every engine TC kernel at T = 9..16 against (a) every row alone (T = 1) and (b) the prototype's two-tile kernels where one exists; timings per T.
void run_eng16(const W& w, int reps) {
  printf("\n=== TC2 engine kernels at 9..16 rows: row alone == row in the batch, and timings ===\n");
  std::mt19937 rng(4242);
  int fails = 0;
  const int TT = 16;
  struct D {
    const char* name;
    const uint8_t *wt, *sc;
    int N, K;
  };
  const D ds[] = {{"gdn in_proj qkv+z", w.gin, w.gin_s, w.n_gin, 2048},
                  {"attn in_proj q+k+v", w.qin, w.qin_s, w.n_qin, 2048},
                  {"gdn out_proj", w.gout, w.gout_s, 2048, 4096},
                  {"attn o_proj", w.qo, w.qo_s, 2048, 4096}};
  bf16* x = dalloc<bf16>((size_t)TT * 4096);
  bf16* y = dalloc<bf16>((size_t)TT * 16384);
  bf16* y1 = dalloc<bf16>((size_t)16384);
  bf16* yv = dalloc<bf16>((size_t)TT * 16384);
  for (const D& d : ds) {
    const int K = d.K, N = d.N;
    CK(cudaMemcpy(x, randn_bf((size_t)TT * K, 1.f, rng).data(), (size_t)TT * K * 2, cudaMemcpyHostToDevice));
    auto eng = [&](int T, const bf16* xp, bf16* yy) {
      TcGemvP p{};
      p.nseg = 1;
      p.seg[0] = TcSeg{d.wt, d.sc, N, GFMT_MXFP8, EPI_STORE, yy, N};
      p.K = K;
      p.T = T;
      p.x = xp;
      p.xstride = K;
      tc_gemv_q(p, 0);
    };
    eng(TT, x, y);
    CK(cudaDeviceSynchronize());
    auto h16 = dl(reinterpret_cast<uint16_t*>(y), (size_t)TT * N);
    int bad = 0;
    for (int t = 0; t < TT; ++t) {
      eng(1, x + (size_t)t * K, y1);
      CK(cudaDeviceSynchronize());
      auto h1 = dl(reinterpret_cast<uint16_t*>(y1), (size_t)N);
      bad += memcmp(h1.data(), &h16[(size_t)t * N], (size_t)N * 2) != 0;
    }
    for (int T = 9; T < TT; ++T) {  // every T in 9..15: the first T rows equal the T = 16 rows
      eng(T, x, yv);
      CK(cudaDeviceSynchronize());
      auto hv = dl(reinterpret_cast<uint16_t*>(yv), (size_t)T * N);
      bad += memcmp(hv.data(), h16.data(), (size_t)T * N * 2) != 0;
    }
    fails += bad;
    printf("ENG16 DENSE %-20s row alone / T = 9..15 prefix == T = 16: %d differ\n", d.name, bad);
    for (int T : {8, 12, 16}) printf("ENG16 DENSE %-20s T=%2d %7.1f us\n", d.name, T, time_us([&] { eng(T, x, y); }, reps));
  }
  {  // lm_head (synthetic) + argmax
    const int N = VOCAB, K = 2048;
    bf16* wt = dalloc<bf16>((size_t)N * K);
    fill_bf_kernel<<<4096, 256>>>(wt, (size_t)N * K, 5u, 0.02f);
    bf16* hx = dalloc<bf16>((size_t)TT * K);
    CK(cudaMemcpy(hx, randn_bf((size_t)TT * K, 1.f, rng).data(), (size_t)TT * K * 2, cudaMemcpyHostToDevice));
    bf16* he = dalloc<bf16>((size_t)TT * N);
    bf16* h1 = dalloc<bf16>((size_t)N);
    float* amv = dalloc<float>(TT * 4096);
    int* ami = dalloc<int>(TT * 4096);
    auto eng = [&](int T, const bf16* xp, bf16* yy) {
      TcGemvP p{};
      p.nseg = 1;
      p.seg[0] = TcSeg{reinterpret_cast<const uint8_t*>(wt), nullptr, N, GFMT_BF16, EPI_ARGMAX, yy, N};
      p.K = K;
      p.T = T;
      p.x = xp;
      p.xstride = K;
      p.am_val = amv;
      p.am_idx = ami;
      p.am_stride = 4096;
      return tc_gemv_q(p, 0);
    };
    const int nb = eng(TT, hx, he);
    CK(cudaDeviceSynchronize());
    auto hl = dl(reinterpret_cast<uint16_t*>(he), (size_t)TT * N);
    auto av = dl(amv, TT * 4096);
    auto ai = dl(ami, TT * 4096);
    int am_bad = 0, bad = 0;
    for (int t = 0; t < TT; ++t) {
      float bv = -INFINITY;
      int bi = INT_MAX;
      for (int n = 0; n < N; ++n) {
        const float v = bf2f(hl[(size_t)t * N + n]);
        if (v > bv) bv = v, bi = n;
      }
      float mv = -INFINITY;
      int mi = INT_MAX;
      for (int b = 0; b < nb; ++b) {
        const float v = av[t * 4096 + b];
        const int i = ai[t * 4096 + b];
        if (v > mv || (v == mv && i < mi)) mv = v, mi = i;
      }
      am_bad += mi != bi;
    }
    for (int t = 0; t < TT; t += 3) {
      eng(1, hx + (size_t)t * K, h1);
      CK(cudaDeviceSynchronize());
      auto a1 = dl(reinterpret_cast<uint16_t*>(h1), (size_t)N);
      bad += memcmp(a1.data(), &hl[(size_t)t * N], (size_t)N * 2) != 0;
    }
    fails += am_bad + bad;
    printf("ENG16 HEAD argmax partials (%d blocks) == host argmax: %d / 16 wrong; row alone: %d / 6 differ\n", nb, am_bad, bad);
    for (int T : {8, 12, 16}) printf("ENG16 HEAD T=%2d %8.1f us\n", T, time_us([&] { eng(T, hx, he); }, std::max(5, reps / 3)));
    cudaFree(wt);
  }
  {  // HC
    bf16* X = dalloc<bf16>((size_t)TT * H4);
    CK(cudaMemcpy(X, randn_bf((size_t)TT * H4, 1.f, rng).data(), (size_t)TT * H4 * 2, cudaMemcpyHostToDevice));
    float *pe = dalloc<float>(TT * 4 * NRH), *re = dalloc<float>(TT * 4), *p1 = dalloc<float>(4 * NRH), *r1 = dalloc<float>(4);
    bf16 *be = dalloc<bf16>(TT * H), *ie = dalloc<bf16>(TT * 8), *b1 = dalloc<bf16>(H), *i1 = dalloc<bf16>(8);
    auto eargs = [&](int T, const bf16* Xp, float* part, float* rr, bf16* bi, bf16* inj) {
      return TcHcP{T, Xp, w.hcn, 1e-6f, reinterpret_cast<const bf16*>(w.hcd), reinterpret_cast<const bf16*>(w.hcd) + (size_t)LOWRANK * H4,
                   reinterpret_cast<const bf16*>(w.hcu), part, rr, bi, nullptr, inj, nullptr, nullptr};
    };
    TcHcP ea = eargs(TT, X, pe, re, be, ie);
    tc_hc_down(ea, 0);
    tc_hc_up(ea, 0);
    CK(cudaDeviceSynchronize());
    auto hpe = dl(pe, TT * 4 * NRH);
    auto hbe = dl(reinterpret_cast<uint16_t*>(be), TT * H);
    auto hie = dl(reinterpret_cast<uint16_t*>(ie), TT * 8);
    int bad = 0;
    for (int t = 0; t < TT; ++t) {
      TcHcP a1 = eargs(1, X + (size_t)t * H4, p1, r1, b1, i1);
      tc_hc_down(a1, 0);
      tc_hc_up(a1, 0);
      CK(cudaDeviceSynchronize());
      auto q1 = dl(p1, 4 * NRH);
      auto bb = dl(reinterpret_cast<uint16_t*>(b1), H);
      auto ii = dl(reinterpret_cast<uint16_t*>(i1), 8);
      bad += memcmp(q1.data(), &hpe[(size_t)t * 4 * NRH], q1.size() * 4) || memcmp(bb.data(), &hbe[(size_t)t * H], H * 2) || memcmp(ii.data(), &hie[t * 8], 8 * 2);
    }
    fails += bad;
    printf("ENG16 HC row alone == row in T = 16 (part, bi, inj): %d / 16 differ\n", bad);
    for (int T : {8, 12, 16}) {
      TcHcP e2 = eargs(T, X, pe, re, be, ie);
      printf("ENG16 HC pair T=%2d %6.1f us\n", T, time_us([&] { tc_hc_down(e2, 0); tc_hc_up(e2, 0); }, reps));
    }
  }
  {  // MoE
    if (tc_repack_experts_on()) {  // DGXI_TC_REPACK=2: the direct expert kernels (checked against the prototype and row-alone below)
      tc_repack(w.w13, 256 * 1024, 1024, 0);
      tc_repack(w.w2, 256 * 2048, 256, 0);
      printf("ENG16 MOE experts repacked: bytes differing w13 %ld, w2 %ld\n", tc_repack_verify(w.w13), tc_repack_verify(w.w2));
    }
    MoeBufs b = moe_bufs();
    bf16* e_hq = dalloc<bf16>((size_t)TT * NSL * INTER);
    uint8_t* e_hc = dalloc<uint8_t>(TT * 8 * 256);
    uint8_t* e_hs = dalloc<uint8_t>(TT * 8 * 32);
    bf16* e_X = dalloc<bf16>((size_t)TT * H4);
    bf16* o_hq = dalloc<bf16>((size_t)NSL * INTER);
    uint8_t* o_hc = dalloc<uint8_t>(8 * 256);
    uint8_t* o_hs = dalloc<uint8_t>(8 * 32);
    bf16* o_X = dalloc<bf16>((size_t)H4);
    struct Cfg {
      int nseq, rps;
    };
    for (const Cfg cf : {Cfg{4, 3}, Cfg{4, 4}, Cfg{2, 8}, Cfg{1, 8}}) {
      const int T = cf.nseq * cf.rps;
      auto rows = gen_rows(cf.nseq, cf.rps, rng);
      CK(cudaMemcpy(b.bi, randn_bf((size_t)T * H, 1.f, rng).data(), (size_t)T * H * 2, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(b.Xm, randn_bf((size_t)T * H4, 1.f, rng).data(), (size_t)T * H4 * 2, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(b.inj, randn_bf((size_t)T * 8, 1.f, rng).data(), (size_t)T * 8 * 2, cudaMemcpyHostToDevice));
      std::vector<uint16_t> rl((size_t)T * 264);
      std::uniform_real_distribution<float> U(0, 1);
      std::normal_distribution<float> Nn(0, 1);
      for (int t = 0; t < T; ++t) {
        for (int e = 0; e < 264; ++e) rl[t * 264 + e] = f2bf(-3.f + 0.5f * Nn(rng));
        for (int e : rows[t]) rl[t * 264 + e] = f2bf(1.f + 0.5f * U(rng));
        rl[t * 264 + NE] = f2bf(Nn(rng));
      }
      CK(cudaMemcpy(b.rlog, rl.data(), rl.size() * 2, cudaMemcpyHostToDevice));
      RMoeArgs ca = cur_args(w, b, 0, T, 0);
      rmoe_topk(ca, 0);  // the engine's union tables for T rows (stride 16 above 8 rows)
      CK(cudaDeviceSynchronize());
      auto ids = dl(b.ids, (size_t)T * 8);
      auto nu = dl(b.n_u, 4);
      CK(cudaMemcpy(b.t_wts, b.wts, (size_t)T * 8 * 4, cudaMemcpyDeviceToDevice));
      TUnion un = build_union(ids, T);
      upload_union(b, un);
      TMoe ta = tc_args(w, b, T);
      tc_gu(ta);
      tc_dn(ta);
      TcMoeP ea{};
      ea.T = T;
      ea.t1 = false;
      ea.maxu = std::min(128, T * 8);
      ea.bi = b.bi;
      ea.rlog = b.rlog;
      ea.rlog_stride = 264;
      ea.ids = b.ids;
      ea.wts = b.wts;
      ea.u_exp = b.u_exp;
      ea.u_mask = b.u_mask;
      ea.u_slot = b.u_slot;
      ea.n_u = b.n_u;
      ea.w13 = w.w13;
      ea.s13 = w.s13;
      ea.w2 = w.w2;
      ea.s2 = w.s2;
      ea.qs = w.qs;
      ea.shg = reinterpret_cast<const bf16*>(w.shgu);
      ea.shu = reinterpret_cast<const bf16*>(w.shgu) + 512 * H;
      ea.shd = reinterpret_cast<const bf16*>(w.shd);
      ea.hq = e_hq;
      ea.hc = e_hc;
      ea.hs = e_hs;
      ea.Xm = b.Xm;
      ea.inj = b.inj;
      ea.Xout = e_X;
      tc_moe_gate_up(ea, 0);
      tc_moe_down(ea, 0);
      CK(cudaGetLastError());
      CK(cudaDeviceSynchronize());
      int bad = 0;
      auto bitd = [&](const void* a, const void* c, size_t bytes) {
        std::vector<uint8_t> ha(bytes), hb(bytes);
        CK(cudaMemcpy(ha.data(), a, bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hb.data(), c, bytes, cudaMemcpyDeviceToHost));
        return (int)(memcmp(ha.data(), hb.data(), bytes) != 0);
      };
      const int bp = bitd(b.t_hq, e_hq, (size_t)T * NSL * INTER * 2) + bitd(b.t_hc, e_hc, (size_t)T * 8 * 256) + bitd(b.t_hs, e_hs, (size_t)T * 8 * 32) +
                     bitd(b.t_Xout, e_X, (size_t)T * H4 * 2);
      auto hqe = dl(reinterpret_cast<uint16_t*>(e_hq), (size_t)T * NSL * INTER);
      auto xe = dl(reinterpret_cast<uint16_t*>(e_X), (size_t)T * H4);
      for (int t = 0; t < T; ++t) {
        TcMoeP a1 = ea;
        a1.T = 1;
        a1.t1 = true;
        a1.maxu = 8;
        a1.bi = b.bi + (size_t)t * H;
        a1.rlog = b.rlog + (size_t)t * 264;
        a1.rlog_stride = 0;
        a1.ids = b.ids + t * 8;
        a1.wts = b.wts + t * 8;
        a1.hq = o_hq;
        a1.hc = o_hc;
        a1.hs = o_hs;
        a1.Xm = b.Xm + (size_t)t * H4;
        a1.inj = b.inj + t * 8;
        a1.Xout = o_X;
        tc_moe_gate_up(a1, 0);
        tc_moe_down(a1, 0);
        CK(cudaDeviceSynchronize());
        auto h1 = dl(reinterpret_cast<uint16_t*>(o_hq), (size_t)NSL * INTER);
        auto x1 = dl(reinterpret_cast<uint16_t*>(o_X), (size_t)H4);
        bad += memcmp(h1.data(), &hqe[(size_t)t * NSL * INTER], h1.size() * 2) || memcmp(x1.data(), &xe[(size_t)t * H4], x1.size() * 2);
      }
      fails += bad + bp;
      printf("ENG16 MOE %dx%d T=%d (union %d): engine == prototype (4 buffers, %d differ); row alone (T = 1 mode): %d / %d differ; %.1f us\n", cf.nseq, cf.rps, T,
             nu[0], bp, bad, T, time_us([&] { tc_moe_gate_up(ea, 0); tc_moe_down(ea, 0); }, reps));
    }
  }
  printf("ENG16 RESULT: %d failures\n", fails);
}



// ================================================================================================ TC2: repacked weights, direct-fragment kernels
// Needs DGXI_TC_ROWS=1 DGXI_TC_REPACK=1 in the environment. For every dense matrix, the lm_head and HC: the ring-path output first (weights not repacked yet), then
// tc_repack + the byte-for-byte check + the direct-path output, which must be bitwise the ring path for every T 1..16; timings of both.
void run_dir(const W& w, int reps) {
  printf("\n=== TC2 repacked weights (DIR kernels) vs the ring path: bitwise and timing (repack %s) ===\n", tc_repack_on() ? "ON" : "OFF: set DGXI_TC_ROWS=1 DGXI_TC_REPACK=1");
  std::mt19937 rng(777);
  int fails = 0;
  const int TT = 16;
  struct D {
    const char* name;
    const uint8_t *wt, *sc;
    int N, K;
  };
  const D ds[] = {{"gdn in_proj qkv+z", w.gin, w.gin_s, w.n_gin, 2048},
                  {"attn in_proj q+k+v", w.qin, w.qin_s, w.n_qin, 2048},
                  {"gdn out_proj", w.gout, w.gout_s, 2048, 4096},
                  {"attn o_proj", w.qo, w.qo_s, 2048, 4096}};
  bf16* x = dalloc<bf16>((size_t)TT * 4096);
  bf16* yr = dalloc<bf16>((size_t)TT * 16384);
  bf16* yd = dalloc<bf16>((size_t)TT * 16384);
  for (const D& d : ds) {
    const int K = d.K, N = d.N;
    CK(cudaMemcpy(x, randn_bf((size_t)TT * K, 1.f, rng).data(), (size_t)TT * K * 2, cudaMemcpyHostToDevice));
    auto eng = [&](int T, bf16* yy) {
      TcGemvP p{};
      p.nseg = 1;
      p.seg[0] = TcSeg{d.wt, d.sc, N, GFMT_MXFP8, EPI_STORE, yy, N};
      p.K = K;
      p.T = T;
      p.x = x;
      p.xstride = K;
      tc_gemv_q(p, 0);
    };
    std::vector<std::vector<uint16_t>> ring(TT + 1);
    for (int T = 1; T <= TT; ++T) {
      eng(T, yr);
      CK(cudaDeviceSynchronize());
      ring[T] = dl(reinterpret_cast<uint16_t*>(yr), (size_t)T * N);
    }
    double t_ring[3];
    int ti = 0;
    for (int T : {1, 4, 16}) t_ring[ti++] = time_us([&] { eng(T, yr); }, reps);
    tc_repack(d.wt, N, K, 0);
    const long bad_bytes = tc_repack_verify(d.wt);
    int bad = 0;
    for (int T = 1; T <= TT; ++T) {
      eng(T, yd);
      CK(cudaDeviceSynchronize());
      auto h = dl(reinterpret_cast<uint16_t*>(yd), (size_t)T * N);
      bad += memcmp(h.data(), ring[T].data(), h.size() * 2) != 0;
    }
    fails += bad + (bad_bytes != 0);
    printf("ENGDIR DENSE %-20s repack bytes differing: %ld; direct == ring for T = 1..16: %d / 16 differ\n", d.name, bad_bytes, bad);
    ti = 0;
    for (int T : {1, 4, 16}) printf("ENGDIR DENSE %-20s T=%2d ring %7.1f us | direct %7.1f us\n", d.name, T, t_ring[ti++], time_us([&] { eng(T, yd); }, reps));
  }
  {  // lm_head (synthetic) with ARGMAX
    const int N = VOCAB, K = 2048;
    bf16* wt = dalloc<bf16>((size_t)N * K);
    fill_bf_kernel<<<4096, 256>>>(wt, (size_t)N * K, 5u, 0.02f);
    bf16* hx = dalloc<bf16>((size_t)TT * K);
    CK(cudaMemcpy(hx, randn_bf((size_t)TT * K, 1.f, rng).data(), (size_t)TT * K * 2, cudaMemcpyHostToDevice));
    bf16* he = dalloc<bf16>((size_t)TT * N);
    float* amv = dalloc<float>(TT * 4096);
    int* ami = dalloc<int>(TT * 4096);
    auto eng = [&](int T, bf16* yy) {
      TcGemvP p{};
      p.nseg = 1;
      p.seg[0] = TcSeg{reinterpret_cast<const uint8_t*>(wt), nullptr, N, GFMT_BF16, EPI_ARGMAX, yy, N};
      p.K = K;
      p.T = T;
      p.x = hx;
      p.xstride = K;
      p.am_val = amv;
      p.am_idx = ami;
      p.am_stride = 4096;
      return tc_gemv_q(p, 0);
    };
    std::vector<std::vector<uint16_t>> ring(TT + 1);
    for (int T : {1, 2, 5, 8, 9, 16}) {
      eng(T, he);
      CK(cudaDeviceSynchronize());
      ring[T] = dl(reinterpret_cast<uint16_t*>(he), (size_t)T * N);
    }
    double t_ring[3];
    int ti = 0;
    for (int T : {1, 8, 16}) t_ring[ti++] = time_us([&] { eng(T, he); }, std::max(5, reps / 3));
    tc_repack(wt, N, 2 * K, 0);
    const long bad_bytes = tc_repack_verify(wt);
    int bad = 0, am_bad = 0;
    for (int T : {1, 2, 5, 8, 9, 16}) {
      const int nb = eng(T, he);
      CK(cudaDeviceSynchronize());
      auto h = dl(reinterpret_cast<uint16_t*>(he), (size_t)T * N);
      bad += memcmp(h.data(), ring[T].data(), h.size() * 2) != 0;
      auto av = dl(amv, TT * 4096);
      auto ai = dl(ami, TT * 4096);
      for (int t = 0; t < T; ++t) {
        float bv = -INFINITY;
        int bi = INT_MAX;
        for (int n = 0; n < N; ++n) {
          const float v = bf2f(h[(size_t)t * N + n]);
          if (v > bv) bv = v, bi = n;
        }
        float mv = -INFINITY;
        int mi = INT_MAX;
        for (int b = 0; b < nb; ++b) {
          const float v = av[t * 4096 + b];
          const int i = ai[t * 4096 + b];
          if (v > mv || (v == mv && i < mi)) mv = v, mi = i;
        }
        am_bad += mi != bi;
      }
    }
    fails += bad + am_bad + (bad_bytes != 0);
    printf("ENGDIR HEAD repack bytes differing: %ld; direct logits == ring (T = 1,2,5,8,9,16): %d / 6 differ; argmax partials wrong: %d\n", bad_bytes, bad, am_bad);
    ti = 0;
    for (int T : {1, 8, 16}) printf("ENGDIR HEAD T=%2d ring %8.1f us | direct %8.1f us\n", T, t_ring[ti++], time_us([&] { eng(T, he); }, std::max(5, reps / 3)));
    cudaFree(wt);
  }
  {  // HC
    bf16* X = dalloc<bf16>((size_t)TT * H4);
    CK(cudaMemcpy(X, randn_bf((size_t)TT * H4, 1.f, rng).data(), (size_t)TT * H4 * 2, cudaMemcpyHostToDevice));
    float *pe = dalloc<float>(TT * 4 * NRH), *re = dalloc<float>(TT * 4);
    bf16 *be = dalloc<bf16>(TT * H), *ie = dalloc<bf16>(TT * 8);
    float *pd = dalloc<float>(TT * 4 * NRH), *rd = dalloc<float>(TT * 4);
    bf16 *bd = dalloc<bf16>(TT * H), *id_ = dalloc<bf16>(TT * 8);
    const bf16* down = reinterpret_cast<const bf16*>(w.hcd);
    const bf16* inject = down + (size_t)LOWRANK * H4;
    const bf16* up = reinterpret_cast<const bf16*>(w.hcu);
    auto args = [&](int T, float* part, float* rr, bf16* bi, bf16* inj) {
      return TcHcP{T, X, w.hcn, 1e-6f, down, inject, up, part, rr, bi, nullptr, inj, nullptr, nullptr};
    };
    std::vector<std::vector<uint16_t>> rb(TT + 1), ri(TT + 1);
    std::vector<std::vector<float>> rp(TT + 1);
    for (int T : {1, 2, 4, 8, 9, 16}) {
      TcHcP a = args(T, pe, re, be, ie);
      tc_hc_down(a, 0);
      tc_hc_up(a, 0);
      CK(cudaDeviceSynchronize());
      rp[T] = dl(pe, (size_t)T * 4 * NRH);
      rb[T] = dl(reinterpret_cast<uint16_t*>(be), (size_t)T * H);
      ri[T] = dl(reinterpret_cast<uint16_t*>(ie), (size_t)T * 8);
    }
    double t_ring[3];
    int ti = 0;
    for (int T : {1, 4, 16}) {
      TcHcP a = args(T, pe, re, be, ie);
      t_ring[ti++] = time_us([&] { tc_hc_down(a, 0); tc_hc_up(a, 0); }, reps);
    }
    tc_repack(down, LOWRANK, 2 * H4, 0);
    tc_repack(inject, 4, 2 * H4, 0);
    tc_repack(up, H4, 2 * LOWRANK, 0);
    const long bad_bytes = std::max(0L, tc_repack_verify(down)) + std::max(0L, tc_repack_verify(inject)) + std::max(0L, tc_repack_verify(up));
    int bad = 0;
    for (int T : {1, 2, 4, 8, 9, 16}) {
      TcHcP a = args(T, pd, rd, bd, id_);
      tc_hc_down(a, 0);
      tc_hc_up(a, 0);
      CK(cudaDeviceSynchronize());
      auto p2 = dl(pd, (size_t)T * 4 * NRH);
      auto b2 = dl(reinterpret_cast<uint16_t*>(bd), (size_t)T * H);
      auto i2 = dl(reinterpret_cast<uint16_t*>(id_), (size_t)T * 8);
      bad += memcmp(p2.data(), rp[T].data(), p2.size() * 4) || memcmp(b2.data(), rb[T].data(), b2.size() * 2) || memcmp(i2.data(), ri[T].data(), i2.size() * 2);
    }
    fails += bad + (bad_bytes != 0);
    printf("ENGDIR HC repack bytes differing: %ld; direct == ring (part, bi, inj; T = 1,2,4,8,9,16): %d / 6 differ\n", bad_bytes, bad);
    ti = 0;
    for (int T : {1, 4, 16}) {
      TcHcP a = args(T, pd, rd, bd, id_);
      printf("ENGDIR HC pair T=%2d ring %6.1f us | direct %6.1f us\n", T, t_ring[ti++], time_us([&] { tc_hc_down(a, 0); tc_hc_up(a, 0); }, reps));
    }
  }
  printf("ENGDIR RESULT: %d failures\n", fails);
}


// ================================================================================================ TC1: streaming probe (row segment length)
// One warp streams 16-row tiles of a [R][RB] matrix through a cp.async ring, SEG bytes per row per group (16 rows x SEG per stage), NST stages;
// no MMA. Measures the DRAM rate of the checkpoint-layout access pattern as a function of SEG (128 = the TC1 kernels, 512 / 2048 closer to the
// prototype's contiguous fragments) and of the CTA shape.
template <int SEG, int NST>
__global__ void __launch_bounds__(128) seg_kernel(const uint8_t* W, int R, int RB, int tiles_per_warp, unsigned* sink) {
  extern __shared__ __align__(16) uint8_t sm[];
  constexpr int CPR = SEG / 16, RPI = 32 / CPR;  // chunks per row, rows per instruction
  constexpr int STG = 16 * SEG;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  uint8_t* ring = sm + warp * NST * STG;
  const int gw = blockIdx.x * 4 + warp;
  const int ngroups = RB / SEG;
  const long total = (long)tiles_per_warp * ngroups;
  uint32_t acc = 0;
  auto issue = [&](long gi) {
    if (gi < total) {
      const int t = (int)(gi / ngroups), kg = (int)(gi % ngroups);
      const long tile = (long)gw * tiles_per_warp + t;
      uint8_t* st = ring + (gi % NST) * STG;
#pragma unroll
      for (int i = 0; i < 16 / RPI; ++i) {
        const int row = lane / CPR + i * RPI, c = lane % CPR;
        const long r = tile * 16 + row;
        mma::cp_async16_zfill(st + row * SEG + c * 16, W + (r < R ? r : 0) * (long)RB + kg * SEG + c * 16, 16);
      }
    }
    mma::cp_async_commit();
  };
  for (int i = 0; i < NST - 1; ++i) issue(i);
  for (long gi = 0; gi < total; ++gi) {
    mma::cp_async_wait<NST - 2>();
    __syncwarp();
    issue(gi + NST - 1);
    acc ^= *reinterpret_cast<const uint32_t*>(ring + (gi % NST) * STG + lane * 16);
  }
  if (acc == 0x12345678u) *sink = acc;
}
void run_seg(int reps) {
  printf("\n=== TC1 streaming probe: checkpoint-layout tiles through a cp.async ring, bytes per row segment ===\n");
  const int RB = 4096;  // lm_head-like rows (bf16 K = 2048)
  const long R = 248320;
  uint8_t* W = dalloc<uint8_t>((size_t)R * RB);
  const double bytes = (double)R * RB;
  auto go = [&](auto kern, int seg, int nst, int warps_total) {
    const int tiles = (int)(R / 16);
    const int tpw = (tiles + warps_total - 1) / warps_total;
    const int blocks = (tiles / tpw + 3) / 4;
    const size_t smem = (size_t)4 * nst * 16 * seg;
    CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    const double us = time_us([&] { kern<<<blocks, 128, smem>>>(W, (int)R, RB, tpw, g_sink); }, reps);
    printf("SEG %4d B NST %d (%5.1f KB in flight per warp) warps %5d: %8.1f us = %6.1f GB/s (%5.1f%% B)\n", seg, nst, (nst - 1) * 16.0 * seg / 1024,
           blocks * 4, us, bytes / us / 1e3, 100 * bytes / (BW * 1e3) / us);
  };
  for (int wt : {48 * 8, 48 * 16, 48 * 32}) {
    go(seg_kernel<128, 3>, 128, 3, wt);
    go(seg_kernel<128, 5>, 128, 5, wt);
    go(seg_kernel<256, 2>, 256, 2, wt);
    go(seg_kernel<256, 3>, 256, 3, wt);
    go(seg_kernel<512, 2>, 512, 2, wt);
    go(seg_kernel<512, 3>, 512, 3, wt);
  }
  cudaFree(W);
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: %s <weights dir> [sections] [moe_trials] [reps]\n", argv[0]);
    return 1;
  }
  const std::string dir = argv[1];
  const std::string sec = argc > 2 ? argv[2] : "probe,moe,dense,hc,head";
  const int trials = argc > 3 ? atoi(argv[3]) : 6, reps = argc > 4 ? atoi(argv[4]) : 30;
  const int rn = argc > 5 ? atoi(argv[5]) : 0, rn_mx = argc > 6 ? atoi(argv[6]) : rn;  // RN accumulation (bf16 + nvf4 / mxf8)
  auto has = [&](const char* s) { return sec.find(s) != std::string::npos; };
  setvbuf(stdout, nullptr, _IOLBF, 0);
  CK(cudaSetDevice(0));
  g_pdl = false;
  CK(cudaEventCreate(&g_e0));
  CK(cudaEventCreate(&g_e1));
  g_flush = reinterpret_cast<uint4*>(dalloc<uint8_t>(FLUSH_BYTES));
  g_sink = dalloc<unsigned>(1);
  rmoe_warm();
  rgemv_warm();
  set_tc_attrs();
  CK(cudaMemcpyToSymbol(c_rn, &rn, sizeof(int)));
  CK(cudaMemcpyToSymbol(c_rn_mx, &rn_mx, sizeof(int)));
  printf("tc accumulation mode: bf16/nvf4 %s, mxf8 %s\n", rn ? "RN (per-MMA partial + fadd)" : "HW (C chained through the MMAs)", rn_mx ? "RN" : "HW");
  g_empty_us = time_us([] { empty_kernel<<<1, 32>>>(); }, 50);
  {
    uint8_t* buf = dalloc<uint8_t>(64ull << 20);
    const double us = time_us([&] { stream_kernel<<<48 * 8, 256>>>(reinterpret_cast<uint4*>(buf), (64ull << 20) / 16, g_sink); }, 20);
    printf("harness: empty kernel (flush + events) %.1f us; streaming read of 64 MiB %.1f us = %.1f GB/s; byte floors use B = %.0f GB/s\n", g_empty_us, us,
           (64ull << 20) / us / 1e3, BW);
    cudaFree(buf);
  }
  if (has("probe")) run_probe();
  W w = load(dir);
  if (has("moe")) run_moe(w, trials, reps);
  if (has("dense")) run_dense(w, reps);
  if (has("hc")) run_hc(w, reps);
  if (has("head")) run_head(std::max(5, reps / 3));
  if (has("prow")) run_probe_rows();
  if (has("seg")) run_seg(reps);
  if (has("engdir")) {
    tc_rows_warm();
    run_dir(w, reps);
  }
  if (has("eng16")) {
    tc_rows_warm();
    run_eng16(w, reps);
  }
  if (has("eng")) {
    tc_rows_warm();
    run_eng(w, reps);
  }
  printf("\nSUMMARY name,T,cur_us,tc_us,bytes_MB,cur_pctB,tc_pctB,union\n");
  for (auto& r : g_rows) {
    const double fl = r.bytes / (BW * 1e3);
    printf("CSV %s,%d,%.1f,%.1f,%.2f,%.1f,%.1f,%.1f\n", r.name.c_str(), r.T, r.cur_us, r.tc_us, r.bytes / 1e6, 100 * fl / r.cur_us, 100 * fl / r.tc_us,
           r.union_mean);
  }
  return 0;
}
