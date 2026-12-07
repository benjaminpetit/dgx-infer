// MoE down-projection layout microbenchmark (feasibility study, standalone; the production engine is not touched).
// Loads ONE real layer's routed-expert w2 (NVFP4 codes [256][2048][256 B], plain E4M3 scales [256][2048][32]) and the shared down (bf16 [2048][512])
// from the dumps of moe_layout_extract.py, and times variants of the multi-row down kernel (csrc/engine_q4m/spec_moe.cu rmoe_down_nv_kernel) and of the
// T = 1 kernel (fast_moe.cu moe_down_combine_kernel) on realistic expert unions after an L2 flush. The arithmetic (dn_chunk / dot_nvfp4_chunk, the 16-lane
// butterfly, the shared-expert dot) is copied unchanged; only the load addressing / the work mapping changes. Outputs of every variant are compared
// bitwise (memcmp) to the baseline kernel. Not modelled: the h requantisation prologue (build_hs) and the per-row combine epilogue (finish): y values
// are stored straight to global memory.
//   build:  nvcc -O3 -std=c++17 -arch=sm_121a -I csrc tools/q4m_cuda/moe_layout_bench.cu -o moe_layout_bench
//   run:    moe_layout_bench <dump_dir> [trials_per_T=6] [reps=60]
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "engine_q4m/fast_common.cuh"

using namespace q4m;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

constexpr int NSL = TOPK + 1;
constexpr int HQB = INTER + INTER / 32 * 8;  // 640
constexpr int HQS = INTER / 32 * 36;         // 576 floats (T = 1 kernel)
constexpr int REC = 288;                     // co-located record: 256 B codes + 32 B scales
constexpr int TILE = 1152;                   // 4 rows: 1024 B codes + 128 B scales

__device__ __forceinline__ int pb(int k) { return k + (k >> 5) * 8; }
__device__ __forceinline__ float lo_(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float hi_(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }
__device__ __forceinline__ float dbf(uint4 w, const bf16* xp, float acc) {
  float f[8];
  bf16x8_to_f32(w, f);
  const uint4 x = *reinterpret_cast<const uint4*>(xp);
  const uint32_t xw[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    acc = fmaf(lo_(xw[j]), f[2 * j], acc);
    acc = fmaf(hi_(xw[j]), f[2 * j + 1], acc);
  }
  return acc;
}

struct BArgs {
  const uint8_t* w;   // LAY 0: codes [e][r][256]; LAY 1: records [e][r][288]; LAY 2: tiles [e][r/4][1152]
  const uint8_t* s;   // LAY 0 only: scales [e][r][32]
  const bf16* shd;    // [2048][512]
  const bf16* hin;    // [T][9][640] padded bf16 activations (the h of the previous kernel)
  const float* hinf;  // [9][576] the same, float (T = 1 kernel)
  int nu;
  const int* u_exp;
  const uint32_t* u_mask;
  const int8_t* u_slot;  // [64][8]
  const float* al2;      // [256]
  float* out;            // [T*8][H] y values (bf16-rounded, as floats)
  float* outsh;          // [T][H]
  uint32_t* sink;
};

template <int LAY>
__device__ __forceinline__ const uint8_t* code_ptr(const BArgs& a, int e, int r, int c) {
  if (LAY == 0) return a.w + ((size_t)e * H + r) * 256 + c * 16;
  if (LAY == 1) return a.w + ((size_t)e * H + r) * REC + c * 16;
  return a.w + ((size_t)e * (H / 4) + (r >> 2)) * TILE + (r & 3) * 256 + c * 16;
}
template <int LAY>
__device__ __forceinline__ const uint8_t* sc_ptr(const BArgs& a, int e, int r, int c) {
  if (LAY == 0) return a.s + ((size_t)e * H + r) * 32 + c * 2;
  if (LAY == 1) return a.w + ((size_t)e * H + r) * REC + 256 + c * 2;
  return a.w + ((size_t)e * (H / 4) + (r >> 2)) * TILE + 1024 + (r & 3) * 32 + c * 2;
}

// ---- copied unchanged from spec_moe.cu (y goes to global instead of the smem ywl) -------------------------------------------------------------------
template <int NR>
__device__ __forceinline__ void dn_chunk(const uint4 w, const float s0, const float s1, const bf16* hb, const int t0, const int t1, const int t2, const int t3,
                                         const uint32_t mask, const uint8_t* sl, const float al2, float* out, const int r, const int c) {
  const int tq[4] = {t0, t1, t2, t3};
  const bf16* xp[NR];
  int slot[NR];
  bool on[NR];
  float acc[NR];
#pragma unroll
  for (int q = 0; q < NR; ++q) {
    on[q] = (mask >> tq[q]) & 1u;
    slot[q] = on[q] ? (int)sl[tq[q]] : 0;
    xp[q] = hb + (size_t)(tq[q] * NSL + slot[q]) * HQB;
    acc[q] = 0.f;
  }
  const uint32_t words[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
  for (int wi = 0; wi < 4; ++wi) {
    const float sc = wi < 2 ? s0 : s1;
    float wf[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) wf[j] = e2m1_fast((words[wi] >> (4 * j)) & 15u) * sc;
#pragma unroll
    for (int q = 0; q < NR; ++q) {
      const uint4 x = *reinterpret_cast<const uint4*>(xp[q] + 8 * wi);
      const float xv[8] = {lo_(x.x), hi_(x.x), lo_(x.y), hi_(x.y), lo_(x.z), hi_(x.z), lo_(x.w), hi_(x.w)};
#pragma unroll
      for (int j = 0; j < 8; ++j) acc[q] = fmaf(xv[j], wf[j], acc[q]);
    }
  }
#pragma unroll
  for (int o = 8; o > 0; o >>= 1)
#pragma unroll
    for (int q = 0; q < NR; ++q) acc[q] += __shfl_xor_sync(0xffffffffu, acc[q], o);
#pragma unroll
  for (int q = 0; q < NR; ++q)
    if (on[q] && c == 0) out[(size_t)(tq[q] * 8 + slot[q]) * H + r] = bf16r(__fmul_rn(acc[q], al2));
}

// all rows of the pair's masks against one weight chunk (the while(rem) loop of the production kernel)
template <bool NOCOMP>
__device__ __forceinline__ void do_expert(const uint4 w, uint32_t s2, uint32_t rem, const int uc, const bool valid, const uint32_t* s_mask, const float* s_al2,
                                          const uint8_t* s_slot, const bf16* hb, float* out, const int r, const int c, uint32_t& sink) {
  if (NOCOMP) {
    sink ^= w.x ^ w.y ^ w.z ^ w.w ^ s2;
    return;
  }
  const uint32_t mask = valid ? s_mask[uc] : 0u;
  const float al2 = s_al2[uc];
  const uint8_t* sl = s_slot + uc * 8;
  const float s0 = e4m3_to_f32((uint8_t)(s2 & 0xff)), s1 = e4m3_to_f32((uint8_t)(s2 >> 8));
  while (rem) {
    const int t0 = __ffs(rem) - 1;
    rem &= rem - 1;
    int t1 = 0, t2 = 0, t3 = 0, n = 1;
    if (rem) { t1 = __ffs(rem) - 1; rem &= rem - 1; n = 2; }
    if (rem) { t2 = __ffs(rem) - 1; rem &= rem - 1; n = 3; }
    if (rem) { t3 = __ffs(rem) - 1; rem &= rem - 1; n = 4; }
    switch (n) {
      case 1: dn_chunk<1>(w, s0, s1, hb, t0, t1, t2, t3, mask, sl, al2, out, r, c); break;
      case 2: dn_chunk<2>(w, s0, s1, hb, t0, t1, t2, t3, mask, sl, al2, out, r, c); break;
      case 3: dn_chunk<3>(w, s0, s1, hb, t0, t1, t2, t3, mask, sl, al2, out, r, c); break;
      default: dn_chunk<4>(w, s0, s1, hb, t0, t1, t2, t3, mask, sl, al2, out, r, c); break;
    }
  }
}

template <int TT>
__device__ __forceinline__ void shared_dots(const uint4 sh0, const uint4 sh1, const bf16* hsb, const int lane, const int r, float* outsh) {
  float ash[TT];
#pragma unroll
  for (int t = 0; t < TT; ++t) {
    ash[t] = dbf(sh0, hsb + (size_t)(t * NSL + TOPK) * HQB + pb(lane * 8), 0.f);
    ash[t] = dbf(sh1, hsb + (size_t)(t * NSL + TOPK) * HQB + pb((lane + 32) * 8), ash[t]);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
#pragma unroll
    for (int t = 0; t < TT; ++t) ash[t] += __shfl_xor_sync(0xffffffffu, ash[t], o);
  if (lane == 0)
#pragma unroll
    for (int t = 0; t < TT; ++t) outsh[(size_t)t * H + r] = bf16r(ash[t]);
}

struct DownRow {
  uint4 w2v[4];
  uint32_t s2v[4];
  uint4 shv[2];
};

// MAP 0: the production mapping (a warp owns output rows gw, gw + nw, ...; per row, groups of 8 experts, 4 per half-warp).
template <int TT, int LAY, bool NOCOMP>
__global__ void __launch_bounds__(512, 1) down_map0(const BArgs a) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nthr = blockDim.x, nwarp = nthr >> 5;
  bf16* hsb = reinterpret_cast<bf16*>(smem_raw);
  float* s_al2 = reinterpret_cast<float*>(hsb + (size_t)TT * NSL * HQB);
  uint32_t* s_mask = reinterpret_cast<uint32_t*>(s_al2 + 64);
  uint8_t* s_slot = reinterpret_cast<uint8_t*>(s_mask + 64);
  const int half = lane >> 4, c = lane & 15;
  const int gw = blockIdx.x * nwarp + warp, nw = gridDim.x * nwarp;
  const int nu = a.nu;
  const int ng = (nu + 7) >> 3;
  const int nrw = gw < H ? (H - gw + nw - 1) / nw : 0;
  const int total = nrw * ng;
  auto load = [&](DownRow& R, int i) {
    const int m = i / ng, g = i % ng;
    const int r = gw + m * nw;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int u = g * 8 + 2 * j + half;
      if (u < nu) {
        const int e = a.u_exp[u];
        R.w2v[j] = ldg16(code_ptr<LAY>(a, e, r, c));
        R.s2v[j] = ldg_u16(sc_ptr<LAY>(a, e, r, c));
      } else {
        R.w2v[j] = make_uint4(0, 0, 0, 0);
        R.s2v[j] = 0;
      }
    }
    if (g == ng - 1) {
#pragma unroll
      for (int k = 0; k < 2; ++k) R.shv[k] = ldg16(a.shd + (size_t)r * INTER + (size_t)(lane + 32 * k) * 8);
    }
  };
  DownRow cur, nxt;
  if (total > 0) load(cur, 0);
  for (int i = tid; i < nu; i += nthr) {
    s_mask[i] = a.u_mask[i];
    s_al2[i] = a.al2[a.u_exp[i]];
  }
  for (int i = tid; i < nu * 8; i += nthr) s_slot[i] = (uint8_t)a.u_slot[i];
  for (int i = tid; i < TT * NSL * HQB / 8; i += nthr) reinterpret_cast<uint4*>(hsb)[i] = reinterpret_cast<const uint4*>(a.hin)[i];
  __syncthreads();
  uint32_t sink = 0;
  for (int i = 0; i < total; ++i) {
    if (i + 1 < total) load(nxt, i + 1);
    const int m = i / ng, g = i % ng;
    const int r = gw + m * nw;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int ub = g * 8 + 2 * j;
      uint32_t rem = (ub < nu ? s_mask[ub] : 0u) | (ub + 1 < nu ? s_mask[ub + 1] : 0u);
      if (!rem) continue;
      const int u = ub + half;
      const int uc = u < nu ? u : 0;
      do_expert<NOCOMP>(cur.w2v[j], cur.s2v[j], rem, uc, u < nu, s_mask, s_al2, s_slot, hsb + c * 40, a.out, r, c, sink);
    }
    if (g == ng - 1) {
      __syncwarp();
      if (NOCOMP) sink ^= cur.shv[0].x ^ cur.shv[1].y;
      else shared_dots<TT>(cur.shv[0], cur.shv[1], hsb, lane, r, a.outsh);
      __syncwarp();
    }
    cur = nxt;
  }
  if (NOCOMP) a.sink[(size_t)gw * 32 + lane] = sink;
}

struct Unit {
  uint4 w[4];
  uint32_t s[4];
  uint4 sh[4];
};

// MAP 1: row-block mapping. A unit = (4 consecutive output rows 4b..4b+3, one expert pair: half-warp h takes expert 2q + h) or (the shared expert of the
// 4 rows, full-warp per row). A half-warp therefore reads the 4 rows of its expert back to back (4 x 256 B of codes + 4 x 32 B of scales). The k-chunk
// assignment, the dot and the butterfly per (row, expert) are unchanged, so every y is bitwise that of MAP 0. ORD 0: unit = q * 512 + b (adjacent warps
// read adjacent row blocks of one expert); ORD 1: unit = b * (nq + 1) + q.
template <int TT, int LAY, bool NOCOMP, int ORD>
__global__ void __launch_bounds__(512, 1) down_map1(const BArgs a) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nthr = blockDim.x, nwarp = nthr >> 5;
  bf16* hsb = reinterpret_cast<bf16*>(smem_raw);
  float* s_al2 = reinterpret_cast<float*>(hsb + (size_t)TT * NSL * HQB);
  uint32_t* s_mask = reinterpret_cast<uint32_t*>(s_al2 + 64);
  uint8_t* s_slot = reinterpret_cast<uint8_t*>(s_mask + 64);
  const int half = lane >> 4, c = lane & 15;
  const int gw = blockIdx.x * nwarp + warp, nw = gridDim.x * nwarp;
  const int nu = a.nu;
  const int nq = (nu + 1) >> 1;
  const int nb = H / 4;
  const int nunits = nb * (nq + 1);
  const int total = gw < nunits ? (nunits - gw + nw - 1) / nw : 0;
  auto decode = [&](int i, int& b, int& q) {
    const int uidx = gw + i * nw;
    if (ORD == 0) { q = uidx / nb; b = uidx % nb; }
    else { b = uidx / (nq + 1); q = uidx % (nq + 1); }
  };
  auto load = [&](Unit& R, int i) {
    int b, q;
    decode(i, b, q);
    if (q < nq) {
      const int u = 2 * q + half;
      const int e = u < nu ? a.u_exp[u] : 0;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (u < nu) {
          R.w[j] = ldg16(code_ptr<LAY>(a, e, 4 * b + j, c));
          R.s[j] = ldg_u16(sc_ptr<LAY>(a, e, 4 * b + j, c));
        } else {
          R.w[j] = make_uint4(0, 0, 0, 0);
          R.s[j] = 0;
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        R.w[j] = ldg16(a.shd + (size_t)(4 * b + j) * INTER + (size_t)lane * 8);
        R.sh[j] = ldg16(a.shd + (size_t)(4 * b + j) * INTER + (size_t)(lane + 32) * 8);
      }
    }
  };
  Unit cur, nxt;
  if (total > 0) load(cur, 0);
  for (int i = tid; i < nu; i += nthr) {
    s_mask[i] = a.u_mask[i];
    s_al2[i] = a.al2[a.u_exp[i]];
  }
  for (int i = tid; i < nu * 8; i += nthr) s_slot[i] = (uint8_t)a.u_slot[i];
  for (int i = tid; i < TT * NSL * HQB / 8; i += nthr) reinterpret_cast<uint4*>(hsb)[i] = reinterpret_cast<const uint4*>(a.hin)[i];
  __syncthreads();
  uint32_t sink = 0;
  for (int i = 0; i < total; ++i) {
    if (i + 1 < total) load(nxt, i + 1);
    int b, q;
    decode(i, b, q);
    if (q < nq) {
      const int ub = 2 * q;
      const uint32_t rem0 = (ub < nu ? s_mask[ub] : 0u) | (ub + 1 < nu ? s_mask[ub + 1] : 0u);
      if (rem0) {
        const int u = ub + half;
        const int uc = u < nu ? u : 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) do_expert<NOCOMP>(cur.w[j], cur.s[j], rem0, uc, u < nu, s_mask, s_al2, s_slot, hsb + c * 40, a.out, 4 * b + j, c, sink);
      }
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        __syncwarp();
        if (NOCOMP) sink ^= cur.w[j].x ^ cur.sh[j].y;
        else shared_dots<TT>(cur.w[j], cur.sh[j], hsb, lane, 4 * b + j, a.outsh);
        __syncwarp();
      }
    }
    cur = nxt;
  }
  if (NOCOMP) a.sink[(size_t)gw * 32 + lane] = sink;
}

// T = 1 kernel (fast_moe.cu moe_down_combine_kernel without the combine): 8 experts (4 per half-warp), grid 2 x SMs x 256 threads, float smem activations.
template <int LAY>
__global__ void __launch_bounds__(256, 2) down_t1(const BArgs a) {
  __shared__ __align__(16) float hs[NSL * HQS];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int half = lane >> 4, c = lane & 15;
  const int gw = blockIdx.x * 8 + warp, nw = gridDim.x * 8;
  int e[4];
  float al2[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    e[j] = a.u_exp[2 * j + half];
    al2[j] = a.al2[e[j]];
  }
  auto load = [&](DownRow& R, int r) {
    if (r >= H) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      R.w2v[j] = ldg16(code_ptr<LAY>(a, e[j], r, c));
      R.s2v[j] = ldg_u16(sc_ptr<LAY>(a, e[j], r, c));
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) R.shv[k] = ldg16(a.shd + (size_t)r * INTER + (size_t)(lane + 32 * k) * 8);
  };
  DownRow cur, nxt;
  load(cur, gw);
  load(nxt, gw + nw);
  for (int i = tid; i < NSL * HQS; i += 256) hs[i] = a.hinf[i];
  __syncthreads();
  for (int r = gw; r < H; r += nw) {
    float y[TOPK];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float acc = dot_nvfp4_chunk(cur.w2v[j], cur.s2v[j], hs + (2 * j + half) * HQS + c * 36, 0.f);
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
      const float yv = bf16r(__fmul_rn(acc, al2[j]));
      y[2 * j] = __shfl_sync(0xffffffffu, yv, 0);
      y[2 * j + 1] = __shfl_sync(0xffffffffu, yv, 16);
    }
    float ash = 0.f;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int cc = lane + 32 * k;
      ash = dot_bf16_chunk(cur.shv[k], hs + TOPK * HQS + (cc >> 2) * 36 + (cc & 3) * 8, ash);
    }
    const float ysh = bf16r(warp_sum(ash));
    if (lane == 0) {
#pragma unroll
      for (int j = 0; j < TOPK; ++j) a.out[(size_t)j * H + r] = y[j];
      a.outsh[r] = ysh;
    }
    cur = nxt;
    load(nxt, r + 2 * nw);
  }
}

// flat streaming read of nbytes (16 B per lane, grid-stride): the bandwidth the harness itself can reach
__global__ void stream_read(const uint4* p, size_t n16, uint32_t* sink) {
  uint32_t x = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.x * blockDim.x) {
    const uint4 v = ldg16(p + i);
    x ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (x == 0x12345678u) sink[0] = x;
}
__global__ void flush_read(const uint4* p, size_t n16, uint32_t* sink) {
  uint32_t x = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.x * blockDim.x) {
    const uint4 v = p[i];
    x += v.x ^ v.w;
  }
  if (x == 0x12345678u) sink[0] = x;
}

// ------------------------------------------------------------------------------------------------------------------------------------------ host
static std::vector<uint8_t> read_file(const std::string& p, size_t expect) {
  FILE* f = fopen(p.c_str(), "rb");
  if (!f) { perror(p.c_str()); exit(1); }
  std::vector<uint8_t> v(expect);
  if (fread(v.data(), 1, expect, f) != expect) { fprintf(stderr, "short read %s\n", p.c_str()); exit(1); }
  fclose(f);
  return v;
}
template <class T>
static T* dev_copy(const std::vector<T>& v) {
  T* d;
  CK(cudaMalloc(&d, v.size() * sizeof(T)));
  CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return d;
}

struct Union {
  int T, nu;
  std::vector<int> exp;
  std::vector<uint32_t> mask;
  std::vector<int8_t> slot;  // [64][8]
};
// T rows route to 8 distinct experts each (ascending ids; slot = rank), the union has nu_target experts (first appearance order, as the production top-k)
static Union make_union(int T, int nu_target, std::mt19937& rng, bool contiguous) {
  for (;;) {
    std::vector<int> pool(256);
    for (int i = 0; i < 256; ++i) pool[i] = i;
    std::shuffle(pool.begin(), pool.end(), rng);
    pool.resize(nu_target);
    if (contiguous) { int s0 = rng() % (256 - nu_target); for (int i = 0; i < nu_target; ++i) pool[i] = s0 + i; }
    std::vector<std::set<int>> rows(T);
    bool ok = true;
    for (int i = 0; i < nu_target; ++i) {
      int t = (T == 1) ? 0 : (int)(rng() % T);
      int tries = 0;
      while (rows[t].size() >= 8 && tries++ < 4 * T) t = rng() % T;
      if (rows[t].size() >= 8) { ok = false; break; }
      rows[t].insert(pool[i]);
    }
    if (!ok) continue;
    for (int t = 0; t < T && ok; ++t) {
      int guard = 0;
      while (rows[t].size() < 8 && guard++ < 1000) rows[t].insert(pool[rng() % nu_target]);
      if (rows[t].size() < 8) ok = false;
    }
    if (!ok) continue;
    Union U;
    U.T = T;
    U.slot.assign(64 * 8, 0);
    std::vector<int> first;
    for (int t = 0; t < T; ++t)
      for (int e : rows[t])
        if (std::find(first.begin(), first.end(), e) == first.end()) first.push_back(e);
    U.nu = (int)first.size();
    if (U.nu != nu_target) continue;
    U.exp = first;
    U.mask.assign(64, 0);
    for (int t = 0; t < T; ++t) {
      int rk = 0;
      for (int e : rows[t]) {
        const int u = (int)(std::find(first.begin(), first.end(), e) - first.begin());
        U.mask[u] |= 1u << t;
        U.slot[u * 8 + t] = (int8_t)rk++;
      }
    }
    if (T == 1) {  // the T = 1 kernel indexes experts by ascending id: sort the union and re-derive slots
      std::sort(U.exp.begin(), U.exp.end());
      for (int u = 0; u < U.nu; ++u) { U.mask[u] = 1; U.slot[u * 8] = (int8_t)u; }
    }
    return U;
  }
}

static float rnd_bf(std::mt19937& rng, float scale) {
  std::uniform_real_distribution<float> d(-scale, scale);
  return d(rng);
}
static uint16_t f2bf(float x) {
  uint32_t u;
  memcpy(&u, &x, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}
static float bf2f(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

struct Ctx {
  uint8_t *w0, *s0, *w1, *w2t;
  bf16* shd;
  bf16* hin;
  float* hinf;
  int* u_exp;
  uint32_t* u_mask;
  int8_t* u_slot;
  float* al2;
  float *out, *outsh;
  uint32_t* sink;
  uint4* flush;
  size_t flush16;
  int nsm;
};

template <class K>
static int blocks_for(K k, int thr, size_t smem, int nsm) {
  CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  int nb = 1;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k, thr, smem) != cudaSuccess || nb < 1) nb = 1;
  return nb * nsm;
}
static size_t mr_smem(int T) { return (size_t)T * NSL * HQB * 2 + 64 * 4 + 64 * 4 + 64 * 8; }
static int mr_thr(int T) { return T >= 5 ? 512 : 256; }

template <int TT, int MAP, int LAY, bool NOCOMP, int ORD>
static void run_mr(const BArgs& a, Ctx& x) {
  const int thr = mr_thr(TT);
  const size_t sm = mr_smem(TT);
  if (MAP == 0) {
    auto k = down_map0<TT, LAY, NOCOMP>;
    k<<<blocks_for(k, thr, sm, x.nsm), thr, sm>>>(a);
  } else {
    auto k = down_map1<TT, LAY, NOCOMP, ORD>;
    k<<<blocks_for(k, thr, sm, x.nsm), thr, sm>>>(a);
  }
}
template <int LAY>
static void run_t1(const BArgs& a, Ctx& x) {
  down_t1<LAY><<<2 * x.nsm, 256>>>(a);
}

using Fn = void (*)(const BArgs&, Ctx&);
struct Variant {
  std::string name;
  int lay;
  std::map<int, Fn> fn;
  bool nocomp;
};

template <int MAP, int LAY, bool NOCOMP, int ORD>
static Variant mk(const std::string& name) {
  Variant v;
  v.name = name;
  v.lay = LAY;
  v.nocomp = NOCOMP;
  if (MAP == 2) v.fn[1] = run_t1<LAY>;
  else v.fn[1] = run_mr<1, MAP, LAY, NOCOMP, ORD>;
  v.fn[4] = run_mr<4, (MAP == 2 ? 0 : MAP), LAY, NOCOMP, ORD>;
  v.fn[8] = run_mr<8, (MAP == 2 ? 0 : MAP), LAY, NOCOMP, ORD>;
  return v;
}

int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: %s <dump_dir> [trials] [reps]\n", argv[0]); return 1; }
  const std::string dir = argv[1];
  const int trials = argc > 2 ? atoi(argv[2]) : 6;
  const int reps = argc > 3 ? atoi(argv[3]) : 60;
  Ctx x{};
  CK(cudaDeviceGetAttribute(&x.nsm, cudaDevAttrMultiProcessorCount, 0));
  auto w0 = read_file(dir + "/w2.bin", (size_t)256 * H * 256);
  auto s0 = read_file(dir + "/s2.bin", (size_t)256 * H * 32);
  auto shd = read_file(dir + "/shd.bin", (size_t)H * INTER * 2);
  std::vector<uint8_t> w1((size_t)256 * H * REC), w2t((size_t)256 * (H / 4) * TILE);
  for (int e = 0; e < 256; ++e)
    for (int r = 0; r < H; ++r) {
      memcpy(&w1[((size_t)e * H + r) * REC], &w0[((size_t)e * H + r) * 256], 256);
      memcpy(&w1[((size_t)e * H + r) * REC + 256], &s0[((size_t)e * H + r) * 32], 32);
      uint8_t* t = &w2t[((size_t)e * (H / 4) + (r >> 2)) * TILE];
      memcpy(t + (r & 3) * 256, &w0[((size_t)e * H + r) * 256], 256);
      memcpy(t + 1024 + (r & 3) * 32, &s0[((size_t)e * H + r) * 32], 32);
    }
  x.w0 = dev_copy(w0); x.s0 = dev_copy(s0); x.w1 = dev_copy(w1); x.w2t = dev_copy(w2t);
  x.shd = (bf16*)dev_copy(shd);
  std::vector<float> al(256);
  std::mt19937 rng(12345);
  for (auto& v : al) v = 0.01f + 0.01f * (rng() % 100) / 100.f;
  x.al2 = dev_copy(al);
  CK(cudaMalloc(&x.out, (size_t)64 * H * 4));
  CK(cudaMalloc(&x.outsh, (size_t)8 * H * 4));
  CK(cudaMalloc(&x.sink, (size_t)1024 * 512 * 4));
  CK(cudaMalloc(&x.u_exp, 64 * 4)); CK(cudaMalloc(&x.u_mask, 64 * 4)); CK(cudaMalloc(&x.u_slot, 512));
  const size_t flush_bytes = 512ull << 20;
  CK(cudaMalloc(&x.flush, flush_bytes));
  CK(cudaMemset(x.flush, 1, flush_bytes));
  x.flush16 = flush_bytes / 16;
  CK(cudaMalloc(&x.hin, 8 * NSL * HQB * 2));
  CK(cudaMalloc(&x.hinf, NSL * HQS * 4));
  // activations: random bf16, padded layout; the T = 1 kernel gets the same values as floats (row t = 0)
  std::vector<uint16_t> hin(8 * NSL * HQB, 0);
  for (int t = 0; t < 8; ++t)
    for (int s = 0; s < NSL; ++s)
      for (int k = 0; k < INTER; ++k) hin[(size_t)(t * NSL + s) * HQB + (k + (k >> 5) * 8)] = f2bf(rnd_bf(rng, 1.0f));
  std::vector<float> hinf(NSL * HQS, 0.f);
  for (int s = 0; s < NSL; ++s)
    for (int k = 0; k < INTER; ++k) hinf[s * HQS + (k >> 5) * 36 + (k & 31)] = bf2f(hin[(size_t)s * HQB + (k + (k >> 5) * 8)]);
  CK(cudaMemcpy(x.hin, hin.data(), hin.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(x.hinf, hinf.data(), hinf.size() * 4, cudaMemcpyHostToDevice));

  std::vector<Variant> vars;
  vars.push_back(mk<0, 0, false, 0>("V0 baseline (production mapping, [e][r][256]+[e][r][32])"));
  vars.push_back(mk<0, 1, false, 0>("V1 map0 + scales co-located (288 B records)"));
  vars.push_back(mk<1, 0, false, 0>("V2 row-block map (4 rows / half-warp), baseline layout"));
  vars.push_back(mk<1, 2, false, 0>("V3 row-block map + 1152 B tiles (codes + scales of 4 rows)"));
  vars.push_back(mk<1, 2, false, 1>("V3b as V3, unit order b-major"));
  vars.push_back(mk<0, 0, true, 0>("L0 load-only, map0, baseline layout (no compute)"));
  vars.push_back(mk<1, 2, true, 0>("L3 load-only, row-block + tiles (no compute)"));
  vars.push_back(mk<2, 0, false, 0>("T1 kernel (fast_moe), baseline layout; T=4/8 cols: V0"));
  vars.push_back(mk<2, 1, false, 0>("T1 kernel, co-located records; T=4/8 cols: V1"));

  const int Ts[3] = {1, 4, 8};
  const int NUs[3] = {8, 21, 35};
  std::vector<std::array<double, 3>> res(vars.size(), {0, 0, 0});
  std::vector<std::array<int, 3>> bitok(vars.size(), {1, 1, 1});
  double stream_us[3] = {0, 0, 0}, contig_us[3] = {0, 0, 0}, bytes_mb[3] = {0, 0, 0};
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));
  std::vector<float> ref_out(64 * (size_t)H), ref_sh(8 * (size_t)H), cur_out(64 * (size_t)H), cur_sh(8 * (size_t)H);
  auto timeit = [&](auto&& launch, int nreps) {
    std::vector<float> ts;
    for (int i = 0; i < nreps + 3; ++i) {
      flush_read<<<512, 256>>>(x.flush, x.flush16, x.sink);
      CK(cudaEventRecord(e0));
      launch();
      CK(cudaEventRecord(e1));
      CK(cudaEventSynchronize(e1));
      CK(cudaGetLastError());
      float ms;
      CK(cudaEventElapsedTime(&ms, e0, e1));
      if (i >= 3) ts.push_back(ms * 1000.f);
    }
    std::sort(ts.begin(), ts.end());
    return (double)ts[ts.size() / 2];
  };
  for (int ti = 0; ti < 3; ++ti) {
    const int T = Ts[ti];
    std::mt19937 r2(1000 + T);
    for (int tr = 0; tr < trials; ++tr) {
      Union U = make_union(T, NUs[ti], r2, false);
      CK(cudaMemcpy(x.u_exp, U.exp.data(), U.nu * 4, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(x.u_mask, U.mask.data(), 64 * 4, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(x.u_slot, U.slot.data(), 512, cudaMemcpyHostToDevice));
      const double bytes = (double)U.nu * H * 288 + (double)H * INTER * 2;
      bytes_mb[ti] += bytes / 1e6 / trials;
      for (size_t vi = 0; vi < vars.size(); ++vi) {
        BArgs a{};
        a.w = vars[vi].lay == 0 ? x.w0 : vars[vi].lay == 1 ? x.w1 : x.w2t;
        a.s = x.s0; a.shd = x.shd; a.hin = x.hin; a.hinf = x.hinf; a.nu = U.nu; a.u_exp = x.u_exp; a.u_mask = x.u_mask; a.u_slot = x.u_slot;
        a.al2 = x.al2; a.out = x.out; a.outsh = x.outsh; a.sink = x.sink;
        Fn fn = vars[vi].fn[T];
        CK(cudaMemset(x.out, 0, (size_t)64 * H * 4));
        CK(cudaMemset(x.outsh, 0, (size_t)8 * H * 4));
        fn(a, x);
        CK(cudaDeviceSynchronize());
        CK(cudaGetLastError());
        if (!vars[vi].nocomp) {
          CK(cudaMemcpy(cur_out.data(), x.out, cur_out.size() * 4, cudaMemcpyDeviceToHost));
          CK(cudaMemcpy(cur_sh.data(), x.outsh, cur_sh.size() * 4, cudaMemcpyDeviceToHost));
          if (vi == 0) { ref_out = cur_out; ref_sh = cur_sh; }
          else if (memcmp(ref_out.data(), cur_out.data(), cur_out.size() * 4) || memcmp(ref_sh.data(), cur_sh.data(), (size_t)T * H * 4)) bitok[vi][ti] = 0;
        }
        res[vi][ti] += timeit([&] { fn(a, x); }, reps) / trials;
      }
      // the same bytes read flat (the harness bandwidth), and V0 on contiguous experts
      const size_t n16 = (size_t)(bytes / 16);
      stream_us[ti] += timeit([&] { stream_read<<<x.nsm * 8, 256>>>((const uint4*)x.w1, n16, x.sink); }, reps) / trials;
      {
        Union C = make_union(T, NUs[ti], r2, true);
        CK(cudaMemcpy(x.u_exp, C.exp.data(), C.nu * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(x.u_mask, C.mask.data(), 64 * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(x.u_slot, C.slot.data(), 512, cudaMemcpyHostToDevice));
        BArgs a{};
        a.w = x.w0; a.s = x.s0; a.shd = x.shd; a.hin = x.hin; a.hinf = x.hinf; a.nu = C.nu; a.u_exp = x.u_exp; a.u_mask = x.u_mask; a.u_slot = x.u_slot;
        a.al2 = x.al2; a.out = x.out; a.outsh = x.outsh; a.sink = x.sink;
        Fn fn = vars[0].fn[T];
        contig_us[ti] += timeit([&] { fn(a, x); }, reps) / trials;
      }
    }
  }
  printf("# SMs %d, trials %d, reps %d (median per trial), cold L2 (512 MiB read flush)\n", x.nsm, trials, reps);
  printf("# bytes per launch (MB, codes+scales+shared): T=1 %.2f  T=4 %.2f  T=8 %.2f\n", bytes_mb[0], bytes_mb[1], bytes_mb[2]);
  printf("# flat streaming read of the same bytes (us / GB/s): ");
  for (int i = 0; i < 3; ++i) printf("T=%d %.1f / %.1f   ", Ts[i], stream_us[i], bytes_mb[i] * 1e6 / (stream_us[i] * 1e-6) / 1e9);
  printf("\n# V0 with contiguous experts (us): T=1 %.1f  T=4 %.1f  T=8 %.1f\n", contig_us[0], contig_us[1], contig_us[2]);
  printf("%-66s | %-24s | %-24s | %-24s\n", "variant", "T=1 us (%B234, bitwise)", "T=4 us (%B234, bitwise)", "T=8 us (%B234, bitwise)");
  for (size_t vi = 0; vi < vars.size(); ++vi) {
    printf("%-66s", vars[vi].name.c_str());
    for (int ti = 0; ti < 3; ++ti) {
      const double floor_us = bytes_mb[ti] * 1e6 / 234.0e9 * 1e6;
      printf(" | %7.1f (%5.1f%%, %s)  ", res[vi][ti], 100.0 * floor_us / res[vi][ti], vars[vi].nocomp ? "n/a" : bitok[vi][ti] ? "yes" : "NO");
    }
    printf("\n");
  }
  return 0;
}
