// Routed-expert prefill: device-side routing (CUB stable radix sort by expert, no host sync),
// per-(row, expert) NVFP4 activation quantisation, grouped NVFP4 W4A4 GEMMs on kind::mxf4nvf4 mma with fused
// SwiGLU + re-quantisation (w13) and scatter (w2), and the finalize kernel (combine + shared gate + HC combine).
// Rounding points follow the reference moe_block (A4 mode) exactly; only the fp32 summation order differs.
#include <cub/device/device_radix_sort.cuh>

#include <cstdlib>
#include <stdexcept>

#include "engine_q4m/dequant.cuh"
#include "engine_q4m/mma_sm121.cuh"
#include "engine_q4m/pf_q4m_ops.hpp"
#include "engine_q4m/quant.cuh"
#include "loader/common.hpp"

namespace q4m {
namespace {

__global__ void iota_kernel(int32_t* v, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) v[i] = i;
}
__global__ void moe_inv_kernel(const int32_t* vals_out, int n, int32_t* inv) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r < n) inv[vals_out[r]] = r;
}

__device__ __forceinline__ int lower_bound_dev(const int32_t* keys, int n, int e) {
  int lo = 0, hi = n;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (keys[mid] < e) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

// 1 block of 512 threads: seg_off (lower bounds), 64-row tile list per expert, tile count.
__global__ void moe_tiles_kernel(const int32_t* keys, int n, int bm, int32_t* seg_off, int32_t* tile_e, int32_t* tile_r0,
                                 int32_t* tile_rows, int32_t* ntiles) {
  __shared__ int sc[PF_NE];
  const int e = threadIdx.x;
  const int lo = lower_bound_dev(keys, n, e);
  const int hi = e + 1 < PF_NE ? lower_bound_dev(keys, n, e + 1) : n;
  seg_off[e] = lo;
  if (e == PF_NE - 1) seg_off[PF_NE] = n;
  const int cnt = hi - lo, mt = (cnt + bm - 1) / bm;
  sc[e] = mt;
  __syncthreads();
  for (int o = 1; o < PF_NE; o <<= 1) {  // inclusive Hillis-Steele scan
    int v = e >= o ? sc[e - o] : 0;
    __syncthreads();
    sc[e] += v;
    __syncthreads();
  }
  const int base = sc[e] - mt;
  for (int j = 0; j < mt; ++j) {
    tile_e[base + j] = e;
    tile_r0[base + j] = lo + bm * j;
    tile_rows[base + j] = min(bm, cnt - bm * j);
  }
  if (e == PF_NE - 1) ntiles[0] = sc[e];
}

// grid T, 128 threads (one per 16-group of 2048): quantise bi[t] once per slot expert (per-(row, expert) global scale).
__global__ void moe_quant_a4_kernel(const bf16* bi, const int32_t* ids, const int32_t* inv, const float* in_scale,
                                    uint8_t* a4q, uint8_t* a4s) {
  const int t = blockIdx.x, g = threadIdx.x;
  float v[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = ldbf(bi + (size_t)t * 2048 + g * 16 + i);
  for (int j = 0; j < PF_TOPK; ++j) {
    const int e = ids[t * PF_TOPK + j], r = inv[t * PF_TOPK + j];
    const float gs = 1.0f / fmaxf(in_scale[e * 3], in_scale[e * 3 + 1]);
    uint32_t pk[2];
    uint8_t sb;
    nvfp4_quant_group_codes(v, gs, pk, sb);
    *reinterpret_cast<uint2*>(a4q + (size_t)r * 1024 + g * 8) = make_uint2(pk[0], pk[1]);
    a4s[(size_t)r * 128 + g] = sb;
  }
}

constexpr int NTHR = 256;
// CTA tile BM x 128 (w13: 64 gate + 64 up weight rows; w2: 128 rows), BK = 128 e2m1 (64 bytes per row and stage), 8 warps
// as 2 (M) x 4 (N). BM = 64: warp tile 32x32, 3 stages, 2 CTAs / SM. BM = 128: warp tile 64x32, 4 stages, 1 CTA / SM: the
// same weight tile serves twice the rows, which cuts the L2 -> SM bytes per MAC by a third. Every output is accumulated by
// the same k-ordered chain of mma instructions at either size, so the results are bitwise identical.
template <int BM>
struct MoeCfg {
  static constexpr int MI = BM / 32;  // m16 tiles per warp
  static constexpr int STAGES = BM == 128 ? 4 : 3;
  static constexpr int A_B = BM * 64, B_B = 128 * 64, SF_B = (BM + 128) * 8, STG = A_B + B_B + SF_B;
  static constexpr int SMEM = STAGES * STG > BM * 512 ? STAGES * STG : BM * 512;  // pipeline or w13 epilogue staging
};

__device__ __forceinline__ void l2_prefetch_bulk(const void* p, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");
}

__device__ __forceinline__ int swz64(int row, int ch) { return row * 64 + ((ch ^ ((row >> 1) & 3)) << 4); }

// W13: SWIGLU_A4 (NT = 10), W2: SCATTER (NT = 20)
template <bool W13, int BM>
__global__ void __launch_bounds__(NTHR, BM == 128 ? 1 : 2)
    pg_moe_kernel(PfMoeW w, const int32_t* tile_e, const int32_t* tile_r0, const int32_t* tile_rows,
                  const int32_t* ntiles, const uint8_t* aq, const uint8_t* as, int a_ld, int as_ld,
                  const int32_t* vals_out, int up_which, int h_mode, uint8_t* h4q, uint8_t* h4s, bf16* y) {
  using Cfg = MoeCfg<BM>;
  constexpr int NT = W13 ? 8 : 16;
  constexpr int K = W13 ? 2048 : 512;
  constexpr int NK = K / 128;
  constexpr int W_ROW = K / 2, S_ROW = K / 16;  // bytes per weight row / scale row
  constexpr int ROWS_E = W13 ? 1024 : 2048;
  constexpr int MI = Cfg::MI, STAGES = Cfg::STAGES, STG = Cfg::STG, A_B = Cfg::A_B, B_B = Cfg::B_B;
  constexpr int NA = (BM + 63) / 64;  // A cp.async chunks per thread and stage
  extern __shared__ __align__(128) uint8_t smem[];
  const int tile = blockIdx.x, mt = tile / NT, nt = tile % NT;
  if (mt >= ntiles[0]) return;
  const int e = tile_e[mt], r0 = tile_r0[mt], nrows = tile_rows[mt];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 2, wn = warp & 3;

  // loader state
  const int ach = tid & 3;
  const uint8_t* abase[NA];
  uint32_t adst[NA];
  bool avalid[NA], aon[NA];
#pragma unroll
  for (int i = 0; i < NA; ++i) {
    const int arow = (tid >> 2) + 64 * i;
    avalid[i] = arow < nrows && arow < BM;
    abase[i] = aq + (size_t)(r0 + (avalid[i] ? arow : 0)) * a_ld + ach * 16;
    adst[i] = swz64(arow, ach);
    aon[i] = arow < BM;
  }
  const uint8_t* bbase[2];
  uint32_t bdst[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int i = tid + NTHR * r, row = i >> 2, ch = i & 3;
    int wrow;
    if (W13) wrow = row < 64 ? 64 * nt + row : 512 + 64 * nt + (row - 64);
    else wrow = 128 * nt + row;
    bbase[r] = (W13 ? w.w13 : w.w2) + ((size_t)e * ROWS_E + wrow) * W_ROW + ch * 16;
    bdst[r] = swz64(row, ch);
  }
  // scale loader: threads 0..BM-1 A scale rows, BM..BM+127 B scale rows (8 bytes per stage each)
  const uint8_t* sbase = nullptr;
  if (tid < BM) {
    sbase = as + (size_t)(r0 + min(tid, nrows - 1)) * as_ld;
  } else if (tid < BM + 128) {
    const int row = tid - BM;
    int wrow;
    if (W13) wrow = row < 64 ? 64 * nt + row : 512 + 64 * nt + (row - 64);
    else wrow = 128 * nt + row;
    sbase = (W13 ? w.s13 : w.s2) + ((size_t)e * ROWS_E + wrow) * S_ROW;
  }
  auto load_tile = [&](int kt, int stage) {
    uint8_t* sa = smem + stage * STG;
    uint8_t* sb = sa + A_B;
    uint8_t* ss = sb + B_B;
#pragma unroll
    for (int i = 0; i < NA; ++i)
      if (aon[i]) mma::cp_async16_zfill(sa + adst[i], abase[i] + (size_t)kt * 64, avalid[i] ? 16 : 0);
#pragma unroll
    for (int r = 0; r < 2; ++r) mma::cp_async16(sb + bdst[r], bbase[r] + (size_t)kt * 64);
    if (tid < BM + 128) mma::cp_async8(ss + tid * 8, sbase + (size_t)kt * 8);
  };

  // The CTA's weight tile is contiguous in memory (w13: gate rows 64nt.. and up rows 640+64nt.. of the expert; w2: 128
  // rows): prefetch it into L2 with bulk requests so DRAM sees long sequential streams instead of 64 B row pieces.
  if (tid == 0) {
    if (W13) {
      const size_t g0 = ((size_t)e * ROWS_E + 64 * nt), u0 = ((size_t)e * ROWS_E + 512 + 64 * nt);
      l2_prefetch_bulk(w.w13 + g0 * W_ROW, 64 * W_ROW);
      l2_prefetch_bulk(w.w13 + u0 * W_ROW, 64 * W_ROW);
      l2_prefetch_bulk(w.s13 + g0 * S_ROW, 64 * S_ROW);
      l2_prefetch_bulk(w.s13 + u0 * S_ROW, 64 * S_ROW);
    } else {
      const size_t r0w = ((size_t)e * ROWS_E + 128 * nt);
      l2_prefetch_bulk(w.w2 + r0w * W_ROW, 128 * W_ROW);
      l2_prefetch_bulk(w.s2 + r0w * S_ROW, 128 * S_ROW);
    }
  }
  float acc[MI][4][4];
#pragma unroll
  for (int i = 0; i < MI; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int k = 0; k < 4; ++k) acc[i][j][k] = 0.f;

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < NK) load_tile(s, s);
    mma::cp_async_commit();
  }
  const int a_lrow = (lane & 7) + ((lane >> 3) & 1) * 8, a_lch = lane >> 4;
  const int b_lrow = (lane & 7) + (lane >> 4) * 8, b_lch = (lane >> 3) & 1;
  constexpr int WROWS = BM / 2;  // rows of the M warp tile
  for (int kt = 0; kt < NK; ++kt) {
    mma::cp_async_wait<STAGES - 2>();
    __syncthreads();
    {
      const int nxt = kt + STAGES - 1;
      if (nxt < NK) load_tile(nxt, nxt % STAGES);
      mma::cp_async_commit();
    }
    const uint8_t* sa = smem + (kt % STAGES) * STG;
    const uint8_t* sb = sa + A_B;
    const uint8_t* ss = sb + B_B;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      uint32_t bfr[4][2];
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t r4[4];
        mma::ldmatrix_x4(r4, sb + swz64(wn * 32 + np * 16 + b_lrow, 2 * j + b_lch));
        bfr[2 * np][0] = r4[0];
        bfr[2 * np][1] = r4[1];
        bfr[2 * np + 1][0] = r4[2];
        bfr[2 * np + 1][1] = r4[3];
      }
      uint32_t sfb[4];
#pragma unroll
      for (int n = 0; n < 4; ++n)
        sfb[n] = *reinterpret_cast<const uint32_t*>(ss + (BM + wn * 32 + n * 8 + (lane >> 2)) * 8 + 4 * j);
#pragma unroll
      for (int m = 0; m < MI; ++m) {
        uint32_t af[4];
        mma::ldmatrix_x4(af, sa + swz64(wm * WROWS + m * 16 + a_lrow, 2 * j + a_lch));
        const uint32_t sfa =
            *reinterpret_cast<const uint32_t*>(ss + (wm * WROWS + m * 16 + (lane & 1) * 8 + (lane >> 2)) * 8 + 4 * j);
#pragma unroll
        for (int n = 0; n < 4; ++n) mma::mma_nvf4_16864(acc[m][n], af, bfr[n], sfa, sfb[n]);
      }
    }
  }

  const int g = lane >> 2, q = lane & 3;
  if constexpr (W13) {
    mma::cp_async_wait<0>();
    __syncthreads();
    float* st = reinterpret_cast<float*>(smem);  // [BM][64] up values (bf16-rounded)
    float* stg = st + BM * 64;                     // [BM][64] gate values
    const float gs1 = 1.0f / fmaxf(w.in_scale[e * 3], w.in_scale[e * 3 + 1]);
    const float alpha_g = w.ws2[e * 3 + 0] / gs1, alpha_u = w.ws2[e * 3 + up_which] / gs1;
    // gate half (wn 0,1) -> stg as bf16-rounded floats; up half (wn 2,3) -> st as bf16-rounded floats
#pragma unroll
    for (int m = 0; m < MI; ++m)
#pragma unroll
      for (int n = 0; n < 4; ++n)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r = wm * WROWS + m * 16 + g + h * 8, c = wn * 32 + n * 8 + 2 * q;
          if (wn < 2) {
            stg[r * 64 + c] = bf16r(acc[m][n][2 * h] * alpha_g);
            stg[r * 64 + c + 1] = bf16r(acc[m][n][2 * h + 1] * alpha_g);
          } else {
            st[r * 64 + c - 64] = bf16r(acc[m][n][2 * h] * alpha_u);
            st[r * 64 + c - 64 + 1] = bf16r(acc[m][n][2 * h + 1] * alpha_u);
          }
        }
    __syncthreads();
    // thread per (row, 16-group): h = silu(g) * u (a4_h_mode), then NVFP4 codes with the expert's down input scale
#pragma unroll
    for (int p = 0; p < NA; ++p) {
      const int r = (tid >> 2) + 64 * p, grp = tid & 3;
      if (r >= BM) continue;
      float hv[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const float gv = stg[r * 64 + grp * 16 + i], uv = st[r * 64 + grp * 16 + i];
        const float sg = siluf_(gv);
        if (h_mode == 0) hv[i] = sg * uv;
        else if (h_mode == 1) hv[i] = bf16r(bf16r(sg) * uv);
        else hv[i] = bf16r(sg * uv);
      }
      if (r < nrows) {
        const float gs2 = 1.0f / w.in_scale[e * 3 + 2];
        uint32_t pk[2];
        uint8_t sb;
        nvfp4_quant_group_codes(hv, gs2, pk, sb);
        *reinterpret_cast<uint2*>(h4q + (size_t)(r0 + r) * 256 + 32 * nt + grp * 8) = make_uint2(pk[0], pk[1]);
        h4s[(size_t)(r0 + r) * 32 + 4 * nt + grp] = sb;
      }
    }
  } else {
    const float gs2 = 1.0f / w.in_scale[e * 3 + 2];
    const float alpha2 = w.ws2[e * 3 + 2] / gs2;
    // stage the bf16 tile in smem, then write each row as 256 contiguous bytes (16 B per lane)
    mma::cp_async_wait<0>();
    __syncthreads();
    bf16* st = reinterpret_cast<bf16*>(smem);  // [BM][136]
#pragma unroll
    for (int m = 0; m < MI; ++m)
#pragma unroll
      for (int n = 0; n < 4; ++n)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r = wm * WROWS + m * 16 + g + h * 8, c = wn * 32 + n * 8 + 2 * q;
          *reinterpret_cast<__nv_bfloat162*>(st + r * 136 + c) =
              __floats2bfloat162_rn(acc[m][n][2 * h] * alpha2, acc[m][n][2 * h + 1] * alpha2);
        }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < BM / 16; ++i) {
      const int idx = tid + NTHR * i, r = idx >> 4, ch = idx & 15;
      if (r >= nrows) continue;
      const int slot = vals_out[r0 + r];
      *reinterpret_cast<uint4*>(y + (size_t)slot * 2048 + 128 * nt + ch * 8) =
          *reinterpret_cast<const uint4*>(st + r * 136 + ch * 8);
    }
  }
}

// One block per token, 256 threads x 8 channels. routed = bf16(sum over the 8 slots in ascending expert id of bf16(y) * w) (the Q2
// moe_accum order, fp32 mul and add separately rounded); o = routed + sigmoid(gate) * shared (fp32, deferred shared expert);
// Xout[t][s*2048+c] = bf16(Xm + o * 2 sigmoid(inj[t][s] / 4)), one rounding (hc_combine_moe).
__global__ void __launch_bounds__(256) moe_finalize_kernel(PfFinalize f) {
  __shared__ int ord[PF_TOPK];
  __shared__ float wo[PF_TOPK], mm[4];
  const int t = blockIdx.x, tid = threadIdx.x;
  if (tid == 0) {
    int e[PF_TOPK], o[PF_TOPK];
    for (int j = 0; j < PF_TOPK; ++j) {
      e[j] = f.ids[t * PF_TOPK + j];
      o[j] = j;
    }
    for (int a = 1; a < PF_TOPK; ++a) {  // insertion sort by expert id
      const int ea = e[a], oa = o[a];
      int b = a - 1;
      while (b >= 0 && e[b] > ea) {
        e[b + 1] = e[b];
        o[b + 1] = o[b];
        --b;
      }
      e[b + 1] = ea;
      o[b + 1] = oa;
    }
    for (int j = 0; j < PF_TOPK; ++j) {
      ord[j] = o[j];
      wo[j] = f.wts[t * PF_TOPK + o[j]];
    }
    for (int s = 0; s < 4; ++s) mm[s] = __fmul_rn(2.0f, sigmoidf_(__fdiv_rn(ldbf(f.inj + (size_t)t * 4 + s), 4.0f)));
  }
  __syncthreads();
  const int c0 = tid * 8;
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.f;
  for (int j = 0; j < PF_TOPK; ++j) {
    const uint4 v = *reinterpret_cast<const uint4*>(f.y + ((size_t)t * PF_TOPK + ord[j]) * 2048 + c0);
    const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc[2 * i] = __fadd_rn(acc[2 * i], __fmul_rn(__uint_as_float(u[i] << 16), wo[j]));
      acc[2 * i + 1] = __fadd_rn(acc[2 * i + 1], __fmul_rn(__uint_as_float(u[i] & 0xffff0000u), wo[j]));
    }
  }
  const float sg = sigmoidf_(ldbf(f.sgl + t));
  const uint4 sv = *reinterpret_cast<const uint4*>(f.sd + (size_t)t * 2048 + c0);
  const uint32_t su[4] = {sv.x, sv.y, sv.z, sv.w};
  float o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float shv = (i & 1) ? __uint_as_float(su[i >> 1] & 0xffff0000u) : __uint_as_float(su[i >> 1] << 16);
    const float r = bf16r(acc[i]);
    o[i] = __fadd_rn(r, __fmul_rn(sg, shv));
    if (f.routed_out) f.routed_out[(size_t)t * 2048 + c0 + i] = __float2bfloat16_rn(acc[i]);
    if (f.moe_out) f.moe_out[(size_t)t * 2048 + c0 + i] = __float2bfloat16_rn(o[i]);
  }
  if (!f.Xout) return;
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const size_t base = (size_t)t * 8192 + s * 2048 + c0;
    const uint4 xv = *reinterpret_cast<const uint4*>(f.Xm + base);
    const uint32_t xu[4] = {xv.x, xv.y, xv.z, xv.w};
    uint32_t outw[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float a0 = __uint_as_float(xu[i] << 16), a1 = __uint_as_float(xu[i] & 0xffff0000u);
      const __nv_bfloat162 b2 = __floats2bfloat162_rn(__fadd_rn(a0, __fmul_rn(o[2 * i], mm[s])),
                                                      __fadd_rn(a1, __fmul_rn(o[2 * i + 1], mm[s])));
      outw[i] = *reinterpret_cast<const uint32_t*>(&b2);
    }
    *reinterpret_cast<uint4*>(f.Xout + base) = make_uint4(outw[0], outw[1], outw[2], outw[3]);
  }
}

}  // namespace

size_t pf_moe_route_tmp_bytes(int max_n) {
  size_t b = 0;
  cub::DeviceRadixSort::SortPairs(nullptr, b, (const uint32_t*)nullptr, (uint32_t*)nullptr, (const int32_t*)nullptr,
                                  (int32_t*)nullptr, max_n, 0, 8, (cudaStream_t)0);
  return b;
}

static int g_force_bm = [] {
  const char* v = getenv("DGXI_PF_MOE_BM");
  return v ? atoi(v) : 0;
}();
void pf_moe_force_bm(int bm) { g_force_bm = bm; }

int moe_pick_bm(int n) {
  if (g_force_bm == 64 || g_force_bm == 96 || g_force_bm == 128) return g_force_bm;
  return n >= PF_NE * 96 ? 96 : 64;  // >= ~96 rows per expert on average: the 96-row tile pays off
}

void pf_moe_route(const int32_t* ids, int n, PfMoeBufs& b, cudaStream_t s) {
  b.bm = moe_pick_bm(n);
  iota_kernel<<<(n + 255) / 256, 256, 0, s>>>(b.vals_in, n);
  size_t tb = b.cub_tmp_bytes;
  CUDA_CHECK(cub::DeviceRadixSort::SortPairs(b.cub_tmp, tb, reinterpret_cast<const uint32_t*>(ids),
                                             reinterpret_cast<uint32_t*>(b.keys_out), b.vals_in, b.vals_out, n, 0, 8, s));
  moe_inv_kernel<<<(n + 255) / 256, 256, 0, s>>>(b.vals_out, n, b.inv);
  moe_tiles_kernel<<<1, PF_NE, 0, s>>>(b.keys_out, n, b.bm, b.seg_off, b.tile_e, b.tile_r0, b.tile_rows, b.ntiles);
  CUDA_CHECK(cudaGetLastError());
}

void pf_moe_quant_a4(const bf16* bi, const int32_t* ids, const float* in_scale, int T, PfMoeBufs& b, cudaStream_t s) {
  moe_quant_a4_kernel<<<T, 128, 0, s>>>(bi, ids, b.inv, in_scale, b.a4q, b.a4s);
  CUDA_CHECK(cudaGetLastError());
}

template <bool W13, int BM>
static void launch_moe(const PfMoeW& w, PfMoeBufs& b, int n, int up_which, int h_mode, cudaStream_t s) {
  static bool attr = false;
  if (!attr) {
    CUDA_CHECK(cudaFuncSetAttribute(pg_moe_kernel<W13, BM>, cudaFuncAttributeMaxDynamicSharedMemorySize, MoeCfg<BM>::SMEM));
    attr = true;
  }
  constexpr int NT = W13 ? 8 : 16;
  const unsigned tiles = (unsigned)((n / BM + PF_NE) * NT);
  if (W13)
    pg_moe_kernel<true, BM><<<tiles, NTHR, MoeCfg<BM>::SMEM, s>>>(w, b.tile_e, b.tile_r0, b.tile_rows, b.ntiles, b.a4q, b.a4s,
                                                                  1024, 128, b.vals_out, up_which, h_mode, b.h4q, b.h4s, nullptr);
  else
    pg_moe_kernel<false, BM><<<tiles, NTHR, MoeCfg<BM>::SMEM, s>>>(w, b.tile_e, b.tile_r0, b.tile_rows, b.ntiles, b.h4q, b.h4s,
                                                                   256, 32, b.vals_out, 0, 0, nullptr, nullptr, b.y);
  CUDA_CHECK(cudaGetLastError());
}

void pg_moe_gemm_w13(const PfMoeW& w, PfMoeBufs& b, int n, int up_which, int h_mode, cudaStream_t s) {
  if (b.bm == 128) launch_moe<true, 128>(w, b, n, up_which, h_mode, s);
  else if (b.bm == 96) launch_moe<true, 96>(w, b, n, up_which, h_mode, s);
  else launch_moe<true, 64>(w, b, n, up_which, h_mode, s);
}

void pg_moe_gemm_w2(const PfMoeW& w, PfMoeBufs& b, int n, cudaStream_t s) {
  if (b.bm == 128) launch_moe<false, 128>(w, b, n, 0, 0, s);
  else if (b.bm == 96) launch_moe<false, 96>(w, b, n, 0, 0, s);
  else launch_moe<false, 64>(w, b, n, 0, 0, s);
}

void pf_moe_finalize(const PfFinalize& f, int T, cudaStream_t s) {
  moe_finalize_kernel<<<T, 256, 0, s>>>(f);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace q4m
