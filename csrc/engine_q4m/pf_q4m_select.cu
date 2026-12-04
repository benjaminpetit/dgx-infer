// Indexer top-512 block selection for prefill rows (specialised copy of csrc/engine qsa_select.cuh, qsa_select_long.cu and the
// pfq_select_rows part of pf_attn.cu; dimension free: 4 indexer heads x 128, blocks of 4 keys). The selection is the exact one of the Q2
// reference (score chain, relu, head sum from 0.f; ties to the lowest block id; dense up to 512 blocks), so Q2 and the fast path pick the
// same sets. Layout of a sel row: [0, 2048) selected keys (4 per block, ascending block order), [2048, 2051) tail keys (-1 padded),
// [2051] count; nb <= 512: dense row sel[i] = i for i <= p. Rows beyond 4096 blocks (positions > 16386) use the tiled long-context
// kernels with a global score workspace.
#include <algorithm>
#include <climits>
#include <stdexcept>

#include "engine_q4m/dequant.cuh"
#include "engine_q4m/pf_q4m_ops.hpp"
#include "loader/common.hpp"

namespace q4m {
namespace {
__device__ __forceinline__ uint4 ldg16(const void* p) {
  uint4 r;
  asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
constexpr int PFQ_SEL_MAX = 2051;
constexpr int PFQ_SEL_LD = 2052;
constexpr int PFQ_LONG_NB = 4097;  // rows with nb >= this cannot use the on-chip select

// Exclusive prefix sum of one int per thread over 1024 threads; total in `total`.
__device__ __forceinline__ int pfq_excl_scan(int v, int* wsum /*[33]*/, int& total) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  int x = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += y;
  }
  if (lane == 31) wsum[w] = x;
  __syncthreads();
  if (w == 0) {
    int s = wsum[lane];
    int t = s;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_up_sync(0xffffffffu, t, o);
      if (lane >= o) t += y;
    }
    wsum[lane] = t - s;  // exclusive warp offsets
    if (lane == 31) wsum[32] = t;
  }
  __syncthreads();
  total = wsum[32];
  const int r = wsum[w] + x - v;
  __syncthreads();  // wsum is reused by the next scan
  return r;
}

__device__ __forceinline__ void pfq_select_row(const bf16* iq_row, const bf16* ck, int p, int* nsparse,
                                               int32_t* sel_row) {
  __shared__ float qs[512];
  __shared__ int hist[256];
  __shared__ int wsum[33];
  __shared__ int pick[2];
  const int tid = threadIdx.x;
  const int nb = (p + 1) / 4;
  const int tail0 = 4 * nb, ntail = p + 1 - 4 * nb;
  if (nb <= 512) {  // dense: every key
    for (int i = tid; i < PFQ_SEL_MAX; i += 1024) sel_row[i] = i < p + 1 ? i : -1;
    if (tid == 0) sel_row[PFQ_SEL_MAX] = p + 1;
    return;
  }
  if (tid < 512) qs[tid] = ldbf(iq_row + tid);
  __syncthreads();

  // ---- scores: thread owns blocks 4*tid .. 4*tid+3 (same arithmetic as qsa_select_kernel: per head a sequential
  // fma chain over d, relu, summed over the heads in order)
  uint32_t key[4];
  bool valid[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int b = tid * 4 + j;
    valid[j] = b < nb;
    key[j] = 0;
    if (valid[j]) {
      const uint4* row = reinterpret_cast<const uint4*>(ck + (size_t)b * 128);
      float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll
      for (int half = 0; half < 2; ++half) {  // 8 x 16 B in flight at a time (64 registers per thread at 1024 threads)
        uint4 w[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) w[c] = ldg16(row + half * 8 + c);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          const uint32_t u[4] = {w[c].x, w[c].y, w[c].z, w[c].w};
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float k0 = __uint_as_float(u[e] << 16), k1 = __uint_as_float(u[e] & 0xffff0000u);
            const int dd = (half * 8 + c) * 8 + 2 * e;
            d0 = fmaf(qs[dd], k0, d0);
            d1 = fmaf(qs[128 + dd], k0, d1);
            d2 = fmaf(qs[256 + dd], k0, d2);
            d3 = fmaf(qs[384 + dd], k0, d3);
            d0 = fmaf(qs[dd + 1], k1, d0);
            d1 = fmaf(qs[128 + dd + 1], k1, d1);
            d2 = fmaf(qs[256 + dd + 1], k1, d2);
            d3 = fmaf(qs[384 + dd + 1], k1, d3);
          }
        }
      }
      float s = 0.f;
      s += fmaxf(d0, 0.f);
      s += fmaxf(d1, 0.f);
      s += fmaxf(d2, 0.f);
      s += fmaxf(d3, 0.f);
      key[j] = __float_as_uint(s);
    }
  }

  // ---- radix select of the 512th largest key
  uint32_t prefix = 0;
  int remaining = 512;
#pragma unroll 1
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - 8 * pass;
    const uint32_t mask = pass == 0 ? 0u : (0xffffffffu << (shift + 8));
    if (tid < 256) hist[tid] = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (valid[j] && (key[j] & mask) == prefix) atomicAdd(&hist[(key[j] >> shift) & 255u], 1);
    __syncthreads();
    // suffix sums over the bins: thread r holds bin 255 - r
    int c = tid < 256 ? hist[255 - tid] : 0;
    int tot;
    const int ex = pfq_excl_scan(c, wsum, tot);
    if (tid < 256 && ex < remaining && ex + c >= remaining) {
      pick[0] = 255 - tid;  // digit
      pick[1] = ex;         // count of keys with a larger digit
    }
    __syncthreads();
    prefix |= (uint32_t)pick[0] << shift;
    remaining -= pick[1];
    __syncthreads();
  }
  // keys > prefix are all selected; `remaining` of the keys == prefix, lowest block index first

  int neq = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) neq += valid[j] && key[j] == prefix;
  int tot;
  int eq_before = pfq_excl_scan(neq, wsum, tot);
  bool chosen[4];
  int nch = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    bool c = false;
    if (valid[j]) {
      if (key[j] > prefix) c = true;
      else if (key[j] == prefix) c = (eq_before++) < remaining;
    }
    chosen[j] = c;
    nch += c;
  }
  const int slot0 = pfq_excl_scan(nch, wsum, tot);
  int slot = slot0;
#pragma unroll
  for (int j = 0; j < 4; ++j)
    if (chosen[j]) {
      const int b = tid * 4 + j;
      *reinterpret_cast<int4*>(sel_row + 4 * slot) = make_int4(4 * b, 4 * b + 1, 4 * b + 2, 4 * b + 3);
      ++slot;
    }
  if (tid < 3) sel_row[2048 + tid] = tid < ntail ? tail0 + tid : -1;
  if (tid == 0) {
    atomicAdd(nsparse, 1);
    sel_row[PFQ_SEL_MAX] = 2048 + ntail;
  }
}

constexpr int CAND_CAP = 4096;  // keys of the threshold bin kept in shared memory

struct RowPos {    // row r of a launch is at min(base + r, max_seq - 1), base = *pos_dev or the host base
  int base;
  const int* pos_dev;
  int max_seq;
  int stride = 0;    // QB: != 0 -> row r is at min(pos_dev[r * stride], max_seq - 1) (every row has its own position: the rows of a batched cycle)
  __device__ __forceinline__ int pos(int r) const {
    return stride ? min(pos_dev[(size_t)r * stride], max_seq - 1) : min((pos_dev ? *pos_dev : base) + r, max_seq - 1);
  }
};

// One CTA (1024 threads) per row; scores of row r at score + r * ld, output sel + r * PFQ_SEL_LD.
__global__ void __launch_bounds__(1024) long_select_kernel(const float* score, int ld, RowPos rp, int min_nb,
                                                           int* nsparse, int32_t* sel) {
  __shared__ int hist[2048];
  __shared__ uint32_t cand[CAND_CAP];
  __shared__ int wsum[33];
  __shared__ int pick[2];
  __shared__ int ncand_s;
  const int r = blockIdx.x, tid = threadIdx.x;
  const int p = rp.pos(r);
  const int nb = (p + 1) / 4;
  if (nb < min_nb) return;  // block-uniform: the on-chip kernel owns this row
  const uint32_t* srow = reinterpret_cast<const uint32_t*>(score + (size_t)r * ld);
  int32_t* out = sel + (size_t)r * PFQ_SEL_LD;

  // ---- pass 1: bits 30..20
  for (int i = tid; i < 2048; i += 1024) hist[i] = 0;
  if (tid == 0) ncand_s = 0;
  __syncthreads();
  const uint4* srow4 = reinterpret_cast<const uint4*>(srow);
  const int nb4 = nb >> 2;
  // warp-aggregated increments: real rows put many keys into a few bins (e.g. exact zeros), where plain shared atomics
  // serialise; one atomic per distinct bin per warp gives the same counts
  const int lane = tid & 31;
  auto add_bin = [&](uint32_t bin, bool valid) {
    const uint32_t key = valid ? bin : 0xffffffffu;
    const uint32_t peers = __match_any_sync(0xffffffffu, key);
    if (valid && lane == __ffs(peers) - 1) atomicAdd(&hist[bin], __popc(peers));
  };
  for (int i0 = 0; i0 < nb4; i0 += 1024) {  // warp-uniform trip count (all lanes reach __match_any_sync)
    const int i = i0 + tid;
    const bool ok = i < nb4;
    const uint4 v = ok ? srow4[i] : make_uint4(0, 0, 0, 0);
    add_bin((v.x >> 20) & 2047u, ok);
    add_bin((v.y >> 20) & 2047u, ok);
    add_bin((v.z >> 20) & 2047u, ok);
    add_bin((v.w >> 20) & 2047u, ok);
  }
  if (tid < (nb & 3)) atomicAdd(&hist[(srow[4 * nb4 + tid] >> 20) & 2047u], 1);
  __syncthreads();
  {
    const int hi = 2047 - 2 * tid;  // thread tid holds bins hi, hi - 1 (descending order)
    const int ch = hist[hi], cl = hist[hi - 1];
    int tot;
    const int ex = pfq_excl_scan(ch + cl, wsum, tot);
    if (ex < 512 && ex + ch + cl >= 512) {
      if (ex + ch >= 512) {
        pick[0] = hi;
        pick[1] = ex;
      } else {
        pick[0] = hi - 1;
        pick[1] = ex + ch;
      }
    }
  }
  __syncthreads();
  uint32_t prefix = (uint32_t)pick[0] << 20, mask = 0xfff00000u;
  int remaining = 512 - pick[1];
  const int nbin = hist[pick[0]];
  const bool in_smem = nbin <= CAND_CAP;
  __syncthreads();
  if (in_smem) {
    for (int i = tid; i < nb4; i += 1024) {
      const uint4 v = srow4[i];
      const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int e = 0; e < 4; ++e)
        if ((u[e] & mask) == prefix) cand[atomicAdd(&ncand_s, 1)] = u[e];
    }
    if (tid < (nb & 3)) {
      const uint32_t u = srow[4 * nb4 + tid];
      if ((u & mask) == prefix) cand[atomicAdd(&ncand_s, 1)] = u;
    }
    __syncthreads();
  }
  // ---- passes 2-4: bits 19..12, 11..4, 3..0 of the keys in the threshold bin
#pragma unroll 1
  for (int pass = 0; pass < 3; ++pass) {
    const int shift = pass == 0 ? 12 : pass == 1 ? 4 : 0;
    const uint32_t dm = pass == 2 ? 0xfu : 0xffu;
    if (tid < 256) hist[tid] = 0;
    __syncthreads();
    if (in_smem) {
      for (int i = tid; i < nbin; i += 1024) {
        const uint32_t u = cand[i];
        if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & dm], 1);
      }
    } else {
      for (int i = tid; i < nb; i += 1024) {
        const uint32_t u = srow[i];
        if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & dm], 1);
      }
    }
    __syncthreads();
    const int c = tid < 256 ? hist[255 - tid] : 0;  // suffix order: thread q holds digit 255 - q
    int tot;
    const int ex = pfq_excl_scan(c, wsum, tot);
    if (tid < 256 && ex < remaining && ex + c >= remaining) {
      pick[0] = 255 - tid;
      pick[1] = ex;
    }
    __syncthreads();
    prefix |= (uint32_t)pick[0] << shift;
    mask |= dm << shift;
    remaining -= pick[1];
    __syncthreads();
  }
  // prefix = the 512th largest key; keys > prefix are selected, plus the first `remaining` keys == prefix by index

  // ---- emission in ascending block order: thread tid owns blocks [i0, i1)
  const int K = ((nb + 1023) / 1024 + 3) & ~3;  // a multiple of 4: 16 B aligned ranges
  const int i0 = min(nb, tid * K), i1 = min(nb, i0 + K);
  int ngt = 0, neq = 0;
  {
    int i = i0;
    for (; i + 4 <= i1; i += 4) {
      const uint4 v = *reinterpret_cast<const uint4*>(srow + i);
      ngt += (v.x > prefix) + (v.y > prefix) + (v.z > prefix) + (v.w > prefix);
      neq += (v.x == prefix) + (v.y == prefix) + (v.z == prefix) + (v.w == prefix);
    }
    for (; i < i1; ++i) {
      const uint32_t u = srow[i];
      ngt += u > prefix;
      neq += u == prefix;
    }
  }
  int tot;
  const int eq_before = pfq_excl_scan(neq, wsum, tot);
  const int take_eq = max(0, min(neq, remaining - eq_before));
  int slot = pfq_excl_scan(ngt + take_eq, wsum, tot);
  int eq_seen = 0;
  for (int i = i0; i < i1; ++i) {
    const uint32_t u = srow[i];
    bool c = u > prefix;
    if (u == prefix) c = (eq_seen++) < take_eq;
    if (c) {
      *reinterpret_cast<int4*>(out + 4 * slot) = make_int4(4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3);
      ++slot;
    }
  }
  const int tail0 = 4 * nb, ntail = p + 1 - 4 * nb;
  if (tid < 3) out[2048 + tid] = tid < ntail ? tail0 + tid : -1;
  if (tid == 0) {
    atomicAdd(nsparse, 1);
    out[PFQ_SEL_MAX] = 2048 + ntail;
  }
}

// Prefill scoring: CTA (x, y) = blocks [128 x, 128 x + 128) x rows [32 y, 32 y + 32) of the row-chunk (row r at position
// pos_base + r). Thread (ty, tx) = rows 2ty, 2ty + 1 x blocks 4tx .. 4tx + 3 and 64 + 4tx .. 64 + 4tx + 3, all 4 heads:
// 64 fp32 accumulators, each one (row, head, block) chain, advanced d by d through 4 shared-memory chunks of 32 d.
constexpr int PT_R = 32, PT_B = 128, PT_D = 32;
__global__ void __launch_bounds__(256, 2) long_pf_score_kernel(const bf16* iq, const bf16* ck, int pos_base, int R,
                                                               float* score, int ld) {
  __shared__ __align__(16) float Qs[PT_D][PT_R * 4];  // [d][row * 4 + head]
  __shared__ __align__(16) float Ks[PT_D][PT_B];      // [d][block]
  const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
  const int r0 = blockIdx.y * PT_R, b0 = blockIdx.x * PT_B;
  const int r_last = min(R, r0 + PT_R) - 1;
  const int nb_last = (pos_base + r_last + 1) / 4;  // the largest block count of the tile's rows
  if (b0 >= nb_last) return;
  float acc[2][4][8];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int h = 0; h < 4; ++h)
#pragma unroll
      for (int j = 0; j < 8; ++j) acc[i][h][j] = 0.f;
  // The next d-chunk's operands are loaded into registers while the current one is computed (one smem buffer).
  uint4 pk[2], pq[2];
  auto gload = [&](int dc) {
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int j = tid + 256 * k;
      const int bb = j & 127, part = j >> 7, b = b0 + bb;  // K: 128 blocks x 4 x 8 d
      pk[k] = b < nb_last ? ldg16(ck + (size_t)b * 128 + dc + part * 8) : make_uint4(0, 0, 0, 0);
      const int rr = bb >> 2, h = bb & 3;  // Q: 32 rows x 4 heads (rh = bb) x 4 x 8 d
      pq[k] = r0 + rr < R ? ldg16(iq + (size_t)(r0 + rr) * 512 + h * 128 + dc + part * 8) : make_uint4(0, 0, 0, 0);
    }
  };
  gload(0);
#pragma unroll 1
  for (int dc = 0; dc < 128; dc += PT_D) {
    __syncthreads();  // the previous chunk's reads of Ks / Qs are done
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int j = tid + 256 * k, bb = j & 127, part = j >> 7;
      const uint32_t uk[4] = {pk[k].x, pk[k].y, pk[k].z, pk[k].w};
      const uint32_t uq[4] = {pq[k].x, pq[k].y, pq[k].z, pq[k].w};
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        Ks[part * 8 + 2 * e][bb] = __uint_as_float(uk[e] << 16);
        Ks[part * 8 + 2 * e + 1][bb] = __uint_as_float(uk[e] & 0xffff0000u);
        Qs[part * 8 + 2 * e][bb] = __uint_as_float(uq[e] << 16);
        Qs[part * 8 + 2 * e + 1][bb] = __uint_as_float(uq[e] & 0xffff0000u);
      }
    }
    __syncthreads();
    if (dc + PT_D < 128) gload(dc + PT_D);
#pragma unroll 8
    for (int d = 0; d < PT_D; ++d) {
      const float4 qa = *reinterpret_cast<const float4*>(&Qs[d][8 * ty]);
      const float4 qb = *reinterpret_cast<const float4*>(&Qs[d][8 * ty + 4]);
      const float4 ka = *reinterpret_cast<const float4*>(&Ks[d][4 * tx]);
      const float4 kb = *reinterpret_cast<const float4*>(&Ks[d][64 + 4 * tx]);
      const float q[2][4] = {{qa.x, qa.y, qa.z, qa.w}, {qb.x, qb.y, qb.z, qb.w}};
      const float k[8] = {ka.x, ka.y, ka.z, ka.w, kb.x, kb.y, kb.z, kb.w};
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int h = 0; h < 4; ++h)
#pragma unroll
          for (int j = 0; j < 8; ++j) acc[i][h][j] = fmaf(q[i][h], k[j], acc[i][h][j]);
    }
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int r = r0 + 2 * ty + i;
    if (r >= R) continue;
    const int nb = (pos_base + r + 1) / 4;
    float* o = score + (size_t)r * ld;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int b = b0 + (j < 4 ? 4 * tx + j : 64 + 4 * tx + (j - 4));
      if (b < nb) {
        float s = 0.f;
        s += fmaxf(acc[i][0][j], 0.f);
        s += fmaxf(acc[i][1][j], 0.f);
        s += fmaxf(acc[i][2][j], 0.f);
        s += fmaxf(acc[i][3][j], 0.f);
        o[b] = s;
      }
    }
  }
}
__global__ void __launch_bounds__(1024) pfq_select_rows_kernel(const bf16* iq, const bf16* ck, int pos0, int T,
                                                               int* nsparse, int32_t* sel) {
  const int t = T - 1 - blockIdx.x;  // longest rows first
  pfq_select_row(iq + (size_t)t * 512, ck, pos0 + t, nsparse, sel + (size_t)t * PFQ_SEL_LD);
}

// ---- LX (1M context): T = 1 decode / verify / drafter select beyond the on-chip kernel's 16384 blocks. One thread per block scores it with the
// same arithmetic as the on-chip kernel (per head a sequential fma chain over d, relu, head sum from 0.f), the row goes to a global score
// vector and long_select_kernel (the exact same kernel as the prefill rows, R = 1, position read from the device control block) picks
// the top 512. Rows with fewer than min_nb blocks return in both kernels (the on-chip kernel owns them).
__global__ void __launch_bounds__(256) dec_score_kernel(const bf16* iqq, const bf16* ck, const int* pos_dev, int max_seq, int min_nb,
                                                        float* score) {
  __shared__ float qs[512];
  const int tid = threadIdx.x;
  const int p = min(*pos_dev, max_seq - 1);
  const int nb = (p + 1) / 4;
  if (nb < min_nb) return;  // block-uniform
  for (int i = tid; i < 512; i += 256) qs[i] = ldbf(iqq + i);
  __syncthreads();
  const int b = blockIdx.x * 256 + tid;
  if (b >= nb) return;
  const uint4* row = reinterpret_cast<const uint4*>(ck + (size_t)b * 128);
  float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    uint4 w[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) w[c] = ldg16(row + half * 8 + c);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const uint32_t u[4] = {w[c].x, w[c].y, w[c].z, w[c].w};
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float k0 = __uint_as_float(u[e] << 16), k1 = __uint_as_float(u[e] & 0xffff0000u);
        const int dd = (half * 8 + c) * 8 + 2 * e;
        d0 = fmaf(qs[dd], k0, d0);
        d1 = fmaf(qs[128 + dd], k0, d1);
        d2 = fmaf(qs[256 + dd], k0, d2);
        d3 = fmaf(qs[384 + dd], k0, d3);
        d0 = fmaf(qs[dd + 1], k1, d0);
        d1 = fmaf(qs[128 + dd + 1], k1, d1);
        d2 = fmaf(qs[256 + dd + 1], k1, d2);
        d3 = fmaf(qs[384 + dd + 1], k1, d3);
      }
    }
  }
  float s = 0.f;
  s += fmaxf(d0, 0.f);
  s += fmaxf(d1, 0.f);
  s += fmaxf(d2, 0.f);
  s += fmaxf(d3, 0.f);
  score[b] = s;
}

}  // namespace

void pf_qsa_select_dec_long(const bf16* iqq, const bf16* ck, const int* pos_dev, int max_seq, int min_nb, float* ws, int32_t* sel,
                            cudaStream_t s) {
  const int ld = pf_dec_ws_ld(max_seq);
  const int nbmax = max_seq / 4 + 1;
  dec_score_kernel<<<(nbmax + 255) / 256, 256, 0, s>>>(iqq, ck, pos_dev, max_seq, min_nb, ws);
  CUDA_CHECK(cudaGetLastError());
  long_select_kernel<<<1, 1024, 0, s>>>(ws, ld, RowPos{0, pos_dev, max_seq}, min_nb, reinterpret_cast<int*>(ws + ld), sel);
  CUDA_CHECK(cudaGetLastError());
}
// QS hook (fast_attn_onepass.cu): the long select of T consecutive rows whose scores are already in the workspace.
void pf_qsa_select_dec_rows(const float* score, int ld, const int* pos_dev, int T, int max_seq, int32_t* sel, int* nsparse, cudaStream_t s) {
  long_select_kernel<<<T, 1024, 0, s>>>(score, ld, RowPos{0, pos_dev, max_seq}, 513, nsparse, sel);
  CUDA_CHECK(cudaGetLastError());
}
void pf_qsa_select_dec_rows_ctl(const float* score, int ld, const int* pos_dev, int pos_stride, int rows, int max_seq, int32_t* sel, int* nsparse, cudaStream_t s) {
  long_select_kernel<<<rows, 1024, 0, s>>>(score, ld, RowPos{0, pos_dev, max_seq, pos_stride}, 513, nsparse, sel);  // QB
  CUDA_CHECK(cudaGetLastError());
}
int pf_dec_ws_ld(int max_seq) { return (max_seq / 4 + 1 + 3) / 4 * 4; }
size_t pf_dec_ws_bytes(int max_seq) { return ((size_t)pf_dec_ws_ld(max_seq) + 64) * 4; }

static const int g_long_pass_mb = 12;  // prefill: scores per pass kept within this many MB (L2 is 24 MB on GB10)
static void qsa_long_rows(const bf16* iq, const bf16* ck, int pos0, int T, const LongSel& ws, int* nsparse, int32_t* sel,
                   cudaStream_t s) {
  if (T <= 0) return;
  if ((pos0 + 1) / 4 < 513) throw std::runtime_error("qsa_long_rows: rows must have more than 512 blocks");
  if (!ws.score || ws.rows < 1 || (pos0 + T) / 4 > ws.max_nb || ws.max_nb > ws.ld || (ws.ld & 3) ||
      (reinterpret_cast<uintptr_t>(ws.score) & 15))  // H1/D4: uint4 reads need ld % 4 == 0 and a 16 B aligned base
    throw std::runtime_error("qsa_long_rows: the workspace does not cover the rows");
  // Rows per pass: the pass's scores (rows x a compact stride of the call's largest block count) stay within
  // g_long_pass_mb, so the select kernel reads them back from L2 instead of DRAM; a multiple of 32 rows, at most ws.rows.
  const int ldp = ((pos0 + T) / 4 + 3) & ~3;
  int rp = (int)(((size_t)g_long_pass_mb << 18) / (size_t)ldp) / 32 * 32;
  rp = std::min(ws.rows, std::max(32, rp));  // H1/D4: never more rows than the workspace holds
  if ((size_t)rp * ldp > (size_t)ws.rows * ws.ld) rp = ws.rows;  // ldp <= ws.ld, so rp = ws.rows always fits
  for (int t0 = 0; t0 < T; t0 += rp) {
    const int R = std::min(rp, T - t0), pb = pos0 + t0;
    const int nb_last = (pb + R) / 4;
    if (!(0)) {
      long_pf_score_kernel<<<dim3((nb_last + PT_B - 1) / PT_B, (R + PT_R - 1) / PT_R), 256, 0, s>>>(
          iq + (size_t)t0 * 512, ck, pb, R, ws.score, ldp);
      CUDA_CHECK(cudaGetLastError());
    }
    if (!(0)) {
      long_select_kernel<<<R, 1024, 0, s>>>(ws.score, ldp, RowPos{pb, nullptr, INT_MAX}, 513, nsparse,
                                            sel + (size_t)t0 * PFQ_SEL_LD);
      CUDA_CHECK(cudaGetLastError());
    }
  }
}

void pf_qsa_select_rows(const bf16* iq, const bf16* ck, int pos0, int T, int32_t* sel, int* nsparse, cudaStream_t s,
                     const LongSel* lw, int long_min_nb) {
  if (T <= 0) return;
  if (!lw) {
    if (pos0 + T > 16384) throw std::runtime_error("pf_qsa_select_rows: positions beyond 16384 need the long-context workspace");
    pfq_select_rows_kernel<<<T, 1024, 0, s>>>(iq, ck, pos0, T, nsparse, sel);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  // 8.2: positions are host-known, so the rows split on the host: [0, t_split) on chip (nb < long_min_nb <= 4097),
  // [t_split, T) through the long-context kernels (bitwise the same selection).
  if (long_min_nb < 513 || long_min_nb > PFQ_LONG_NB) throw std::runtime_error("pf_qsa_select_rows: bad long_min_nb");
  const int t_split = std::max(0, std::min(T, 4 * long_min_nb - 1 - pos0));  // first row with (p + 1) / 4 >= long_min_nb
  if (t_split > 0) {
    pfq_select_rows_kernel<<<t_split, 1024, 0, s>>>(iq, ck, pos0, t_split, nsparse, sel);
    CUDA_CHECK(cudaGetLastError());
  }
  if (t_split < T)
    qsa_long_rows(iq + (size_t)t_split * 512, ck, pos0 + t_split, T - t_split, *lw, nsparse,
                  sel + (size_t)t_split * PFQ_SEL_LD, s);
}


}  // namespace q4m
