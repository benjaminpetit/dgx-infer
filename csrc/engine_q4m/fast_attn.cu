// T=1 decode QSA kernels for qwen4_moe: 16 q heads, 2 kv heads (8 q per kv),
// head dim 256, partial neox rope (64 dims), indexer with 4 x 128 q heads and compressed keys (groups of 4), FP8 KV with per-layer scales.
//   attn_prep_kernel    q / k rms + rope, k / v cache store (bf16, or e4m3 of bf16(x) / scale), indexer q rms + rope, raw indexer key store and
//                       the incremental compressed key of the completed group (pool -> rms -> rope at the group start).
//   qsa_select_kernel   one block of 1024 threads: dense (every key) up to 512 compressed blocks, else the top-512 blocks by score (ties to the
//                       lowest block id: radix select + prefix scan, same set and order as the reference idx_select) plus the open tail.
//   attn_split / combine split-K flash decode over the selected keys, fixed-order merge, `* sigmoid(gate)`.
// Numerics follow ops_seq.cu: every element-wise step and rounding of the reference; the scores and the PV sums use per-lane partials
// (butterfly reduction) and a split softmax, so only fp32 summation order differs.
#include <climits>
#include <stdexcept>

#include "engine_q4m/fast.hpp"
#include "engine_q4m/fast_common.cuh"
#include "engine_q4m/pf_q4m_ops.hpp"

namespace q4m {
namespace {
constexpr int HPK = NQ / NKV;  // 8
constexpr int MAX_SEL = 2051;
constexpr int NS = ATTN_SPLITS;
constexpr int CH = (MAX_SEL + NS - 1) / NS;
constexpr int NPT = 16;  // compressed blocks per thread of the select kernel (<= 16384 blocks = 65535 tokens)

// rms (reference rms_kernel arithmetic) of D values held in `sm` (floats = bf16 values), weights bf16 w[D]; result bf16-rounded floats in sm.
// 256 threads. Called by all threads.
template <int D>
__device__ __forceinline__ void rms_smem(float* sm, const bf16* w, float eps, float* red) {
  const int tid = threadIdx.x;
  float ss = 0.f;
  for (int i = tid; i < D; i += 256) {
    const float v = sm[i];
    ss += v * v;
  }
  ss = block_sum<256>(ss, red);
  const float r = rsqrtf(__fadd_rn(__fdiv_rn(ss, (float)D), eps));
  for (int i = tid; i < D; i += 256) {
    float yv = __fmul_rn(sm[i], r);
    yv = __fadd_rn(yv, __fmul_rn(yv, b2f_(w[i])));
    sm[i] = bf16r(yv);
  }
  __syncthreads();
}
__device__ __forceinline__ void rope_smem(float* sm, int pos) {  // threads < 32
  const int i = threadIdx.x;
  if (i < ROT / 2) {
    bf16 o1, o2;
    rope_pair(sm[i], sm[i + ROT / 2], i, pos, o1, o2);
    sm[i] = b2f_(o1);
    sm[i + ROT / 2] = b2f_(o2);
  }
  __syncthreads();
}

// phase V (mRoPE): rope with the row's (t, h, w) position, frequency i reads component i % 3
__device__ __forceinline__ void rope_smem3(float* sm, const int32_t* p3) {  // threads < 32
  const int i = threadIdx.x;
  if (i < ROT / 2) {
    bf16 o1, o2;
    rope_pair(sm[i], sm[i + ROT / 2], i, p3[i % 3], o1, o2);
    sm[i] = b2f_(o1);
    sm[i + ROT / 2] = b2f_(o2);
  }
  __syncthreads();
}

// compressed key of group b: mean of 4 raw keys (sequential fp32 sum, / 4, bf16) -> rms (ik_norm) -> rope at position 4b
// (phase V: at the rope position of row 4b: p3[4b] for a prompt row of an image sequence, else 4b + off; text-only: off = 0, p3 = null)
__device__ __forceinline__ void ck_block(const bf16* raw, int b, const bf16* ik_norm, bf16* ck, float* sm, float* red, int off = 0,
                                         const int32_t* p3 = nullptr, int nrows = 0) {
  const int tid = threadIdx.x;
  if (tid < IDX_D) {
    float s = 0.f;
#pragma unroll
    for (int g = 0; g < IDX_G; ++g) s += b2f_(raw[(size_t)(b * IDX_G + g) * IDX_D + tid]);
    sm[tid] = bf16r(__fdiv_rn(s, (float)IDX_G));
  }
  __syncthreads();
  rms_smem<IDX_D>(sm, ik_norm, 1e-6f, red);
  if (p3 != nullptr && b * IDX_G < nrows) rope_smem3(sm, p3 + (size_t)b * IDX_G * 3);
  else rope_smem(sm, b * IDX_G + off);
  if (tid < IDX_D) ck[(size_t)b * IDX_D + tid] = f2b_(sm[tid]);
}

// Speed hunt (attention lanes): the same kernel bodies run for up to ATTN_LANES independent rows in one launch (blockIdx.z = lane, each lane with its own
// argument block = its sequence's caches / position / scratch). A lane executes exactly the single-row kernel (same blockIdx.x / .y roles), so its results are
// bitwise those of the per-row launch. Rows of one launch must not depend on each other (rows of different sequences, or one row per sequence).
__device__ __forceinline__ const AttnPrepArgs& lane_of(const AttnPrepArgs& a) { return a; }
__device__ __forceinline__ const AttnPrepArgs& lane_of(const AttnPrepLanes& l) { return l.a[blockIdx.z]; }
__device__ __forceinline__ const SelArgs& lane_of(const SelArgs& a) { return a; }
__device__ __forceinline__ const SelArgs& lane_of(const SelLanes& l) { return l.a[blockIdx.z]; }
__device__ __forceinline__ const AttnArgs& lane_of(const AttnArgs& a) { return a; }
__device__ __forceinline__ const AttnArgs& lane_of(const AttnLanes& l) { return l.a[blockIdx.z]; }

template <class A>
__global__ void __launch_bounds__(256) attn_prep_kernel(const A ax) {
  const AttnPrepArgs& a = lane_of(ax);
  __shared__ float red[32];
  __shared__ float sm[256];
  const int tid = threadIdx.x, blk = blockIdx.x;
  // constants before the PDL wait are the norm weights only; everything else is a producer output
  pdl_wait();
  const int pos = a.ctl->pos;
  const int roff = a.ctl->pad;  // phase V: rope position = row + roff (0 for a text-only sequence)
  const int rpos = pos + roff;
  pdl_trigger();
  if (blk < NQ) {  // q head: rms (q_norm) + rope; gate copy
    const bf16* src = a.qg + (size_t)blk * 2 * HD;
    sm[tid] = b2f_(src[tid]);
    a.gate[blk * HD + tid] = src[HD + tid];
    __syncthreads();
    rms_smem<HD>(sm, a.q_norm, 1e-6f, red);
    rope_smem(sm, rpos);
    a.qn[blk * HD + tid] = f2b_(sm[tid]);
  } else if (blk < NQ + NKV) {  // k head: rms (k_norm) + rope + store; v store
    const int g = blk - NQ;
    sm[tid] = b2f_(a.k[g * HD + tid]);
    __syncthreads();
    rms_smem<HD>(sm, a.k_norm, 1e-6f, red);
    rope_smem(sm, rpos);
    const bf16 kb = f2b_(sm[tid]);
    const bf16 vb = a.v[g * HD + tid];
    const size_t dst = ((size_t)pos * NKV + g) * HD + tid;
    if (a.fp8) {
      static_cast<uint8_t*>(a.kc)[dst] = kv_q_s(kb, a.ks);
      static_cast<uint8_t*>(a.vc)[dst] = kv_q_s(vb, a.vs);
    } else {
      static_cast<bf16*>(a.kc)[dst] = kb;
      static_cast<bf16*>(a.vc)[dst] = vb;
    }
    if (a.dbg_k) a.dbg_k[g * HD + tid] = kb;
  } else if (blk < NQ + NKV + IDX_H) {  // indexer q head
    const int hh = blk - NQ - NKV;
    if (tid < IDX_D) sm[tid] = b2f_(a.iq[hh * IDX_D + tid]);
    __syncthreads();
    rms_smem<IDX_D>(sm, a.iq_norm, 1e-6f, red);
    rope_smem(sm, rpos);
    if (tid < IDX_D) a.iqq[hh * IDX_D + tid] = f2b_(sm[tid]);
  } else {  // raw indexer key store + the compressed key of a completed group
    if (tid < IDX_D) a.raw[(size_t)pos * IDX_D + tid] = a.iq[IDX_H * IDX_D + tid];
    __syncthreads();
    if ((pos + 1) % IDX_G == 0) ck_block(a.raw, (pos + 1) / IDX_G - 1, a.ik_norm, a.ck, sm, red, roff);
  }
}

__global__ void __launch_bounds__(256) ck_build_kernel(const bf16* raw, const bf16* ik_norm, bf16* ck, const int32_t* p3, int nrows, int off) {
  __shared__ float red[32];
  __shared__ float sm[256];
  ck_block(raw, blockIdx.x, ik_norm, ck, sm, red, off, p3, nrows);
}

// ---------------------------------------------------------------------------------------------------- selection
constexpr int SEL_LD = 2052;

__device__ __forceinline__ int block_excl_scan(int v, int* wsum /*[33]*/, int& total) {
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
    wsum[lane] = t - s;
    if (lane == 31) wsum[32] = t;
  }
  __syncthreads();
  total = wsum[32];
  const int r = wsum[w] + x - v;
  __syncthreads();
  return r;
}

template <class A>
__global__ void __launch_bounds__(1024, 1) qsa_select_kernel(const A ax) {
  const SelArgs& a = lane_of(ax);
  __shared__ float qs[512];
  __shared__ int hist[256];
  __shared__ int wsum[33];
  __shared__ int pick[2];
  const int tid = threadIdx.x;
  pdl_wait();
  const int p = min(a.ctl->pos, a.max_seq - 1);
  int32_t* sel_row = a.sel;
  const int nb = (p + 1) / 4;
  if (nb > NPT * 1024) return;  // LX: rows beyond 16384 blocks belong to pf_qsa_select_dec_long (same selection, global score workspace)
  const int tail0 = 4 * nb, ntail = p + 1 - 4 * nb;
  if (nb <= IDX_BUDGET_BLOCKS) {  // dense: every key
    for (int i = tid; i < MAX_SEL; i += 1024) sel_row[i] = i < p + 1 ? i : -1;
    if (tid == 0) sel_row[MAX_SEL] = p + 1;
    return;
  }
  if (tid < 512) qs[tid] = ldbf(a.iqq + tid);
  __syncthreads();
  pdl_trigger();

  // Block b = j * 1024 + tid (strided: a short context spreads its few blocks over many threads instead of loading one warp).
  const int NJ = (nb + 1023) >> 10;  // rounds, block-uniform
  const int lane = tid & 31;
  uint32_t key[NPT];
  bool valid[NPT];
#pragma unroll
  for (int j = 0; j < NPT; ++j) {
    const int b = j * 1024 + tid;
    valid[j] = j < NJ && b < nb;
    key[j] = 0;
    if (valid[j]) {
      const uint4* row = reinterpret_cast<const uint4*>(a.ck + (size_t)b * 128);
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
      s = __fadd_rn(s, fmaxf(d0, 0.f));
      s = __fadd_rn(s, fmaxf(d1, 0.f));
      s = __fadd_rn(s, fmaxf(d2, 0.f));
      s = __fadd_rn(s, fmaxf(d3, 0.f));
      key[j] = __float_as_uint(s);
    }
  }

  // radix select of the 512th largest key (scores are >= 0: bit patterns order like integers); warp-aggregated histogram (the scores share
  // their top bytes, so plain shared atomics would serialise on one or two bins)
  uint32_t prefix = 0;
  int remaining = IDX_BUDGET_BLOCKS;
#pragma unroll 1
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - 8 * pass;
    const uint32_t mask = pass == 0 ? 0u : (0xffffffffu << (shift + 8));
    if (tid < 256) hist[tid] = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < NPT; ++j) {
      if (j >= NJ) break;
      const bool m = valid[j] && (key[j] & mask) == prefix;
      const unsigned msk = __ballot_sync(0xffffffffu, m);
      if (m) {
        const uint32_t bin = (key[j] >> shift) & 255u;
        const unsigned peers = __match_any_sync(msk, bin);
        if (lane == __ffs(peers) - 1) atomicAdd(&hist[bin], __popc(peers));
      }
    }
    __syncthreads();
    int c = tid < 256 ? hist[255 - tid] : 0;
    int tot;
    const int ex = block_excl_scan(c, wsum, tot);
    if (tid < 256 && ex < remaining && ex + c >= remaining) {
      pick[0] = 255 - tid;
      pick[1] = ex;
    }
    __syncthreads();
    prefix |= (uint32_t)pick[0] << shift;
    remaining -= pick[1];
    __syncthreads();
  }
  // keys > prefix are all selected; the first `remaining` keys == prefix in block order. Per round j one scan of (gt, eq) counts packed in one
  // int gives every element its rank among the chosen ones: slot = (gt before) + min(eq before, remaining).
  int base_g = 0, base_e = 0;
#pragma unroll
  for (int j = 0; j < NPT; ++j) {
    if (j >= NJ) break;
    const bool gt = valid[j] && key[j] > prefix, eq = valid[j] && key[j] == prefix;
    int tot;
    const int ex = block_excl_scan((int)gt + ((int)eq << 16), wsum, tot);
    const int Gb = base_g + (ex & 0xffff), Eb = base_e + (ex >> 16);
    if (gt || (eq && Eb < remaining)) {
      const int b = j * 1024 + tid;
      *reinterpret_cast<int4*>(sel_row + 4 * (Gb + min(Eb, remaining))) = make_int4(4 * b, 4 * b + 1, 4 * b + 2, 4 * b + 3);
    }
    base_g += tot & 0xffff;
    base_e += tot >> 16;
  }
  if (tid < 3) sel_row[2048 + tid] = tid < ntail ? tail0 + tid : -1;
  if (tid == 0) sel_row[MAX_SEL] = 2048 + ntail;
}

// ------------------------------------------------------------------------------------------------------ attention
template <bool FP8, class A>
__global__ void __launch_bounds__(256) attn_split_kernel(const A ax) {
  const AttnArgs& a = lane_of(ax);
  const bf16* kcb = static_cast<const bf16*>(a.kc);
  const bf16* vcb = static_cast<const bf16*>(a.vc);
  const uint8_t* k8 = static_cast<const uint8_t*>(a.kc);
  const uint8_t* v8 = static_cast<const uint8_t*>(a.vc);
  auto kload = [&](int idx) -> uint4 {
    if constexpr (FP8) return kv_dq8_bf16(*reinterpret_cast<const uint2*>(k8 + (size_t)idx * 512 + blockIdx.x * 256 + (threadIdx.x & 31) * 8));
    else return *reinterpret_cast<const uint4*>(kcb + (size_t)idx * 512 + blockIdx.x * 256 + (threadIdx.x & 31) * 8);
  };
  auto vload = [&](int idx) -> float {
    if constexpr (FP8) return kv_dq(v8[(size_t)idx * 512 + blockIdx.x * 256 + threadIdx.x]);
    else return ldbf(vcb + (size_t)idx * 512 + blockIdx.x * 256 + threadIdx.x);
  };
  __shared__ float sc[HPK][CH + 2];
  __shared__ int idxs[CH + 2];
  const int kvh = blockIdx.x, split = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  pdl_wait();
  const int cnt = a.sel[MAX_SEL];
  const int chunk = (cnt + NS - 1) / NS;
  const int j0 = split * chunk;
  const int n = max(0, min(cnt, j0 + chunk) - j0);
  for (int i = tid; i < n; i += 256) idxs[i] = a.sel[j0 + i];
  float qf[HPK][8];
#pragma unroll
  for (int hh = 0; hh < HPK; ++hh) {
    const uint4 w = *reinterpret_cast<const uint4*>(a.q + (size_t)(kvh * HPK + hh) * HD + lane * 8);
    const uint32_t u[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float f0 = __uint_as_float(u[j] << 16), f1 = __uint_as_float(u[j] & 0xffff0000u);
      if (FP8) {  // Q is cast to e4m3 (scale 1) in the fp8-KV mode
        f0 = kv_dq(kv_q(f2b_(f0)));
        f1 = kv_dq(kv_q(f2b_(f1)));
      }
      qf[hh][2 * j] = f0;
      qf[hh][2 * j + 1] = f1;
    }
  }
  __syncthreads();
  pdl_trigger();

  uint4 kk = make_uint4(0, 0, 0, 0);
  if (warp < n) kk = kload(idxs[warp]);
  for (int i = warp; i < n; i += 8) {
    const uint4 cur = kk;
    if (i + 8 < n) kk = kload(idxs[i + 8]);
    const uint32_t u[4] = {cur.x, cur.y, cur.z, cur.w};
    float kf[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      kf[2 * j] = __uint_as_float(u[j] << 16);
      kf[2 * j + 1] = __uint_as_float(u[j] & 0xffff0000u);
    }
    float part[HPK];
#pragma unroll
    for (int hh = 0; hh < HPK; ++hh) {
      float p = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) p = fmaf(qf[hh][e], kf[e], p);
      part[hh] = p;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
#pragma unroll
      for (int hh = 0; hh < HPK; ++hh) part[hh] += __shfl_xor_sync(0xffffffffu, part[hh], o);
    if (lane == 0) {
#pragma unroll
      for (int hh = 0; hh < HPK; ++hh) sc[hh][i] = __fmul_rn(part[hh], a.scale);
    }
  }
  __syncthreads();

  float* part_out = a.part + ((size_t)(kvh * NS + split) * HPK) * 258;
  for (int hh = warp; hh < HPK; hh += 8) {
    float m = -INFINITY;
    for (int i = lane; i < n; i += 32) m = fmaxf(m, sc[hh][i]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float l = 0.f;
    for (int i = lane; i < n; i += 32) {
      const float p = expf(__fsub_rn(sc[hh][i], m));
      sc[hh][i] = p;
      l += p;
    }
    l = warp_sum(l);
    if (lane == 0) {
      part_out[hh * 258] = m;
      part_out[hh * 258 + 1] = l;
    }
  }
  __syncthreads();

  float acc[HPK];
#pragma unroll
  for (int hh = 0; hh < HPK; ++hh) acc[hh] = 0.f;
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    float v[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) v[u] = vload(idxs[i + u]);
#pragma unroll
    for (int u = 0; u < 4; ++u)
#pragma unroll
      for (int hh = 0; hh < HPK; ++hh) acc[hh] = fmaf(sc[hh][i + u], v[u], acc[hh]);
  }
  for (; i < n; ++i) {
    const float v = vload(idxs[i]);
#pragma unroll
    for (int hh = 0; hh < HPK; ++hh) acc[hh] = fmaf(sc[hh][i], v, acc[hh]);
  }
#pragma unroll
  for (int hh = 0; hh < HPK; ++hh) part_out[hh * 258 + 2 + tid] = acc[hh];
}

template <class A>
__global__ void __launch_bounds__(256) attn_combine_kernel(const A ax) {
  const AttnArgs& a = lane_of(ax);
  const int h = blockIdx.x, kvh = h / HPK, hh = h % HPK, d = threadIdx.x;
  pdl_wait();
  const float* base = a.part + ((size_t)(kvh * NS) * HPK + hh) * 258;
  float M = -INFINITY;
#pragma unroll
  for (int s = 0; s < NS; ++s) M = fmaxf(M, base[(size_t)s * HPK * 258]);
  float l = 0.f, acc = 0.f;
#pragma unroll
  for (int s = 0; s < NS; ++s) {
    const float* p = base + (size_t)s * HPK * 258;
    const float w = expf(__fsub_rn(p[0], M));  // empty split: m = -inf, w = 0
    l += p[1] * w;
    acc = fmaf(p[2 + d], w, acc);
  }
  const float g = sigmoidf_(ldbf(a.gate + h * HD + d));
  const float o1 = bf16r(__fmul_rn(__fdiv_rn(acc, l), a.vs));
  a.ao[h * HD + d] = __float2bfloat16_rn(__fmul_rn(o1, g));
}
}  // namespace

void attn_prep(const AttnPrepArgs& a, cudaStream_t s) { launch_pdl(attn_prep_kernel<AttnPrepArgs>, dim3(NQ + NKV + IDX_H + 1), dim3(256), 0, s, a); }
static_assert(NPT * 1024 == QSA_ONCHIP_MAX_NB, "NPT");
static bool g_sel_long = true;  // Q9b
void qsa_select_set_long(bool on) { g_sel_long = on; }
void qsa_select(const SelArgs& a, cudaStream_t s) {
  launch_pdl(qsa_select_kernel<SelArgs>, dim3(1), dim3(1024), 0, s, a);
  if (g_sel_long && a.max_seq / 4 + 1 > QSA_ONCHIP_MAX_NB) {  // LX
    if (!a.ws) throw std::runtime_error("qsa_select: max_seq beyond 65536 tokens needs the long-select workspace");
    pf_qsa_select_dec_long(a.iqq, a.ck, &a.ctl->pos, a.max_seq, QSA_ONCHIP_MAX_NB + 1, a.ws, a.sel, s);
  }
}
void attn_decode(const AttnArgs& a, cudaStream_t s) {
  if (a.fp8) launch_pdl(attn_split_kernel<true, AttnArgs>, dim3(NKV, NS), dim3(256), 0, s, a);
  else launch_pdl(attn_split_kernel<false, AttnArgs>, dim3(NKV, NS), dim3(256), 0, s, a);
  launch_pdl(attn_combine_kernel<AttnArgs>, dim3(NQ), dim3(256), 0, s, a);
}
// attention lanes: one launch per phase for l.n independent rows
bool qsa_select_long_on() { return g_sel_long; }
void attn_prep_lanes(const AttnPrepLanes& l, cudaStream_t s) {
  if (l.n < 1 || l.n > ATTN_LANES) throw std::runtime_error("attn_prep_lanes: 1..ATTN_LANES rows");
  launch_pdl(attn_prep_kernel<AttnPrepLanes>, dim3(NQ + NKV + IDX_H + 1, 1, l.n), dim3(256), 0, s, l);
}
void qsa_select_lanes(const SelLanes& l, cudaStream_t s) {  // on-chip select only: every row below 65,536 tokens (the caller's short-select variant)
  if (l.n < 1 || l.n > ATTN_LANES) throw std::runtime_error("qsa_select_lanes: 1..ATTN_LANES rows");
  if (g_sel_long && l.a[0].max_seq / 4 + 1 > QSA_ONCHIP_MAX_NB) throw std::runtime_error("qsa_select_lanes: only for the short-select variant");
  launch_pdl(qsa_select_kernel<SelLanes>, dim3(1, 1, l.n), dim3(1024), 0, s, l);
}
void attn_decode_lanes(const AttnLanes& l, cudaStream_t s) {
  if (l.n < 1 || l.n > ATTN_LANES) throw std::runtime_error("attn_decode_lanes: 1..ATTN_LANES rows");
  for (int i = 1; i < l.n; ++i)
    if (l.a[i].fp8 != l.a[0].fp8) throw std::runtime_error("attn_decode_lanes: mixed KV formats");
  if (l.a[0].fp8) launch_pdl(attn_split_kernel<true, AttnLanes>, dim3(NKV, NS, l.n), dim3(256), 0, s, l);
  else launch_pdl(attn_split_kernel<false, AttnLanes>, dim3(NKV, NS, l.n), dim3(256), 0, s, l);
  launch_pdl(attn_combine_kernel<AttnLanes>, dim3(NQ, 1, l.n), dim3(256), 0, s, l);
}
void ck_build(const bf16* raw, int nb, const bf16* ik_norm, bf16* ck, cudaStream_t s, const int32_t* p3, int nrows, int off) {
  if (nb > 0) ck_build_kernel<<<nb, 256, 0, s>>>(raw, ik_norm, ck, p3, nrows, off);
}

}  // namespace q4m
