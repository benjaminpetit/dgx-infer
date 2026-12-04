// Fast-prefill QSA attention for qwen4_moe plus the
// QSA glue kernels written against the Q2 reference arithmetic (prepare: q / k / indexer norms, rope, gate split, KV store with real FP8
// scales; compress: pooled indexer keys).
//
// attn_prefill_kernel: one block = 8 consecutive tokens x one kv head = 64 query rows (row r = tok * 8 + head-in-group, 8 q heads per kv
// head). Warp w (4 warps) owns rows 16w..16w+15. The union of the 8 tokens' key blocks (4 keys each) is iterated ascending in tiles of 32
// keys; S = Q K^T (bf16 mma, fp32 accumulate) is masked per token (causal + the token's own selection), softmax is the usual online one in
// fp32 (exp2 with log2(e) * kscale / 16 folded in), P is rounded to bf16 and O += P V. The epilogue: o / l * vscale -> bf16, * sigmoid(gate)
// -> bf16 and the MXFP8 quantisation of the o_proj input. The groups of 8 tokens start at the chunk start (a multiple of 64), so the
// result of a row does not depend on the chunk size.
#include <algorithm>
#include <stdexcept>

#include "engine_q4m/dequant.cuh"
#include "engine_q4m/kv_fp8.cuh"
#include "engine_q4m/mma_sm121.cuh"
#include "engine_q4m/pf_q4m_ops.hpp"
#include "engine_q4m/quant.cuh"
#include "loader/common.hpp"

namespace q4m {
using namespace mma;

namespace {
constexpr int HD = 256, NTH = 128, NWARP = 4, QR = 64;  // head dim, threads, warps, query rows per block
constexpr int SEL_LD = 2052;
constexpr int UL = 4112;  // union list capacity (8 tokens x (512 selected + 1 tail) = 4104 blocks)
// LEGACY (5d): bitmap words per token (>= 4096 blocks + 1)
constexpr int BW = 136;
constexpr size_t ATTN_SMEM_LEGACY = 65536 + 2 * UL + 4 * (9 * BW) + 4 * 16 + 4 * 24 + 4 * 8;
// 8.3: membership words per token over the union entries; union bitmap words (block ids < 65536)
constexpr int MW = UL / 32 + 1;
// LX (1M context): the union bitmap holds UW_MAX words (32 block ids each) in the K/V staging area (32 KiB = 8192 words) plus UW_PAD words
// of padding up to positions 1048576 + 64 (the engine's margin rows); the word offsets are kept per PAIR of words as uint16 (the union has
// at most 4104 entries) and the union list is uint32 (block ids reach 262160, beyond uint16). For positions below 262144 the list, the
// membership bits and every result are identical to the 8.3 kernel (same ascending order).
constexpr int UW_STAGE = 32 * 32 * 16 * 2 / 4;  // 8192 words in the K / V staging area
constexpr int UW_PAD = 64;
constexpr int UW_MAX = UW_STAGE + UW_PAD;
constexpr int ATTN_MAX_POS = UW_MAX * 128;  // 1,056,768 positions (128 per bitmap word)
constexpr size_t ATTN_SMEM = 65536 + 4 * UW_PAD + 4 * UL + 4 * (8 * MW) + 4 * 16 + 4 * 24 + 4 * 8 + UW_MAX;


__device__ __forceinline__ uint32_t pk_bf16(float a, float b) {
  __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&v);
}

// 8.9a FP8: e4m3 k / v cache. The K / V tiles are loaded into registers one tile ahead (6 x 8 bytes per thread each),
// dequantised exactly to bf16 and stored into the same swizzled smem tiles the bf16 path fills with cp.async (zeros for
// the slots the bf16 path zero-fills), so the mma loop sees the bf16 path's operands on the dequantised cache.
template <bool PSPLIT, bool LEGACY, bool FP8>
__global__ void __launch_bounds__(NTH, 1)
    attn_prefill_kernel(const bf16* __restrict__ q, const bf16* __restrict__ gate, const void* __restrict__ kc_,
                        const void* __restrict__ vc_, const int32_t* __restrict__ sel, int pos0, int T,
                        float kscale, float vscale, bf16* __restrict__ o_out, uint8_t* __restrict__ oq,
                        uint8_t* __restrict__ os, int ldos) {
  const bf16* kc = static_cast<const bf16*>(kc_);
  const bf16* vc = static_cast<const bf16*>(vc_);
  const uint8_t* k8 = static_cast<const uint8_t*>(kc_);
  const uint8_t* v8 = static_cast<const uint8_t*>(vc_);
  extern __shared__ __align__(16) uint8_t smem_raw[];
  uint4* Qs = reinterpret_cast<uint4*>(smem_raw);  // [64][32 chunks], chunk ^= row & 7
  uint4* Ks = Qs + QR * 32;                        // [32][32]
  uint4* Vs = Ks + 32 * 32;
  uint32_t* list = reinterpret_cast<uint32_t*>(Vs + 32 * 32) + UW_PAD;  // union block ids, ascending (UW_PAD words of staging overflow first)
  // LEGACY: tokbits [8][BW] block bitmaps, ubits [BW] after them. 8.3: tokbits [8][MW] membership bits over the union
  // entries; ubits [UW_MAX] (union block bitmap) and wbase [UW_MAX] (its exclusive popcount prefix per word) live in the
  // K/V staging area, which the prologue owns until the first tile load.
  uint32_t* tokbits = reinterpret_cast<uint32_t*>(list + UL);
  uint32_t* ubits = LEGACY ? tokbits + 8 * BW : reinterpret_cast<uint32_t*>(Ks);
  uint32_t* maskw = LEGACY ? ubits + BW : tokbits + 8 * MW;  // [2][8]
  int* info = reinterpret_cast<int*>(maskw + 16);  // p[8], nb[8], kind[8] (0 invalid, 1 dense, 2 sparse)
  int* misc = info + 24;
  uint16_t* wbase2 = reinterpret_cast<uint16_t*>(misc + 8);  // LX: exclusive popcount prefix per PAIR of union bitmap words (UW_MAX / 2 entries)

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, qd = lane & 3;
  const int nbx = (T + 7) >> 3;
  const int t0 = (nbx - 1 - (int)blockIdx.x) * 8;  // heaviest blocks first
  const int kvh = blockIdx.y;
  const int p_hi = pos0 + min(t0 + 7, T - 1);
  const int nw = LEGACY ? BW : (p_hi >> 7) + 1;  // union bitmap words: blocks 0 .. p_hi >> 2

  // ---- Q tile (async), per-token info, bitmaps
  for (int c = tid; c < QR * 32; c += NTH) {
    const int r = c >> 5, ch = c & 31, tok = r >> 3, hl = r & 7, t = t0 + tok;
    const bool ok = t < T;
    const bf16* src = q + (size_t)(ok ? t : 0) * 4096 + (kvh * 8 + hl) * 256 + ch * 8;
    cp_async16_zfill(&Qs[r * 32 + (ch ^ (r & 7))], src, ok ? 16 : 0);
  }
  cp_async_commit();
  if (tid < 8) {
    const int t = t0 + tid, p = pos0 + t, nb = (p + 1) >> 2;
    info[tid] = t < T ? p : -1;
    info[8 + tid] = nb;
    info[16 + tid] = t >= T ? 0 : (nb <= 512 ? 1 : 2);
  }
  if (LEGACY) {
    for (int i = tid; i < 9 * BW; i += NTH) tokbits[i] = 0;
  } else {
    for (int i = tid; i < nw; i += NTH) ubits[i] = 0;
    for (int i = tid; i < 8 * MW; i += NTH) tokbits[i] = 0;
  }
  __syncthreads();
  for (int tok = 0; tok < 8; ++tok) {
    const int kind = info[16 + tok];
    if (kind == 2) {
      const int32_t* row = sel + (size_t)(t0 + tok) * SEL_LD;
      for (int i = tid; i < 512; i += NTH) {
        const int blk = row[4 * i] >> 2;
        const uint32_t bit = 1u << (blk & 31);
        if (LEGACY) atomicOr(&tokbits[tok * BW + (blk >> 5)], bit);
        atomicOr(&ubits[blk >> 5], bit);
      }
      if (tid == 0 && ((info[tok] + 1) & 3)) {  // the token's tail block
        const int blk = info[8 + tok];
        atomicOr(&ubits[blk >> 5], 1u << (blk & 31));
      }
    } else if (kind == 1) {
      const int hi = info[tok] >> 2;
      for (int w = tid; w <= (hi >> 5); w += NTH) {
        const uint32_t m = (w == (hi >> 5)) ? (0xffffffffu >> (31 - (hi & 31))) : 0xffffffffu;
        atomicOr(&ubits[w], m);
      }
    }
  }
  __syncthreads();
  // ---- compaction of the union bitmap into an ascending block list (LEGACY: thread = word, 128 words; 8.3: each
  // thread owns a contiguous word range; the order is the same: ascending word, then ascending bit)
  {
    const int per = LEGACY ? 1 : (((nw + NTH - 1) / NTH) + 1) & ~1;  // LX: even, so every thread's range starts on a word pair
    const int w0 = LEGACY ? tid : min(nw, tid * per);
    const int w1 = LEGACY ? (tid < 128 ? tid + 1 : tid) : min(nw, w0 + per);
    int pc = 0;
    for (int w = w0; w < w1; ++w) pc += __popc(ubits[w]);
    int x = pc;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_up_sync(0xffffffffu, x, o);
      if (lane >= o) x += y;
    }
    if (lane == 31) misc[1 + warp] = x;
    __syncthreads();
    int base = 0, total = 0;
#pragma unroll
    for (int w = 0; w < NWARP; ++w) {
      if (w < warp) base += misc[1 + w];
      total += misc[1 + w];
    }
    int off = base + x - pc;
    for (int w = w0; w < w1; ++w) {
      uint32_t bits = ubits[w];
      if (!LEGACY && !(w & 1)) wbase2[w >> 1] = (uint16_t)off;
      while (bits) {
        const int b = __ffs(bits) - 1;
        list[off++] = (uint32_t)(w * 32 + b);
        bits &= bits - 1;
      }
    }
    if (tid == 0) misc[0] = total;
  }
  __syncthreads();
  if (!LEGACY) {  // ---- 8.3: membership of each sparse token's selected blocks, as bits over the union entries
    for (int tok = 0; tok < 8; ++tok) {
      if (info[16 + tok] != 2) continue;
      const int32_t* row = sel + (size_t)(t0 + tok) * SEL_LD;
      for (int i = tid; i < 512; i += NTH) {
        const int blk = row[4 * i] >> 2, w = blk >> 5;
        const int u = (int)wbase2[w >> 1] + ((w & 1) ? __popc(ubits[w - 1]) : 0) + __popc(ubits[w] & ((1u << (blk & 31)) - 1u));
        atomicOr(&tokbits[tok * MW + (u >> 5)], 1u << (u & 31));
      }
    }
    __syncthreads();  // the K/V staging area is free again
  }
  const int n_u = misc[0];
  const int ntiles = (n_u + 7) >> 3;

  auto key_of = [&](int ti, int slot, bool& ok) -> int {
    const int bi = ti * 8 + (slot >> 2);
    ok = bi < n_u;
    const int key = ok ? (int)list[bi] * 4 + (slot & 3) : 0;
    ok = ok && key <= p_hi;
    return key;
  };
  auto load_tile = [&](uint4* dst, const bf16* src, int ti) {
    for (int c = tid; c < 32 * 32; c += NTH) {
      const int r = c >> 5, ch = c & 31;
      bool ok;
      const int key = key_of(ti, r, ok);
      cp_async16_zfill(&dst[r * 32 + (ch ^ (r & 7))], src + (size_t)key * 512 + kvh * 256 + ch * 8, ok ? 16 : 0);
    }
  };
  constexpr int NR8 = (32 * 32 + NTH - 1) / NTH;  // 8-byte chunks per thread per FP8 tile
  auto gload8 = [&](uint2* r, const uint8_t* src, int ti) {
#pragma unroll
    for (int i = 0; i < NR8; ++i) {
      const int c = tid + NTH * i;
      uint2 v = make_uint2(0u, 0u);
      if (c < 32 * 32) {
        bool ok;
        const int key = key_of(ti, c >> 5, ok);
        if (ok) v = *reinterpret_cast<const uint2*>(src + (size_t)key * 512 + kvh * 256 + (c & 31) * 8);
      }
      r[i] = v;
    }
  };
  auto sstore8 = [&](uint4* dst, const uint2* r) {
#pragma unroll
    for (int i = 0; i < NR8; ++i) {
      const int c = tid + NTH * i;
      if (c < 32 * 32) {
        const int rr = c >> 5, ch = c & 31;
        dst[rr * 32 + (ch ^ (rr & 7))] = kv_dq8_bf16(r[i]);
      }
    }
  };
  uint2 rk[FP8 ? NR8 : 1], rv[FP8 ? NR8 : 1];
  auto build_mask = [&](int ti, int par) {  // warp 0: lane = key slot; one ballot per token
    bool ok;
    const int key = key_of(ti, lane, ok);
    const int blk = key >> 2, bi = ti * 8 + (lane >> 2);  // block id, union entry
#pragma unroll
    for (int tok = 0; tok < 8; ++tok) {
      const int kind = info[16 + tok];
      bool al = ok && kind != 0 && key <= info[tok];
      if (al && kind == 2 && blk < info[8 + tok])
        al = LEGACY ? (tokbits[tok * BW + (blk >> 5)] >> (blk & 31)) & 1u : (tokbits[tok * MW + (bi >> 5)] >> (bi & 31)) & 1u;
      const uint32_t m = __ballot_sync(0xffffffffu, al);
      if (lane == 0) maskw[par * 8 + tok] = m;
    }
  };

  const int rA = 16 * warp + g, rB = rA + 8;
  const int tokA = rA >> 3, tokB = rB >> 3;
  float o[32][4];
#pragma unroll
  for (int i = 0; i < 32; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  float mrA = -INFINITY, mrB = -INFINITY, lA = 0.f, lB = 0.f;
  const float SL2 = 0.0625f * kscale * 1.4426950408889634f;

  if (ntiles > 0) {
    if (warp == 0) build_mask(0, 0);
    if constexpr (FP8) {
      gload8(rk, k8, 0);
      gload8(rv, v8, 0);
      sstore8(Ks, rk);
      sstore8(Vs, rv);
      if (ntiles > 1) {
        gload8(rk, k8, 1);
        gload8(rv, v8, 1);
      }
    } else {
      load_tile(Ks, kc, 0);
      cp_async_commit();
      load_tile(Vs, vc, 0);
      cp_async_commit();
    }
  }
  for (int ti = 0; ti < ntiles; ++ti) {
    const int par = ti & 1;
    if constexpr (FP8) cp_async_wait<0>();  // Q landed
    else cp_async_wait<1>();  // Q, K_ti landed (V_ti may be in flight)
    __syncthreads();
    float sc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) sc[i][0] = sc[i][1] = sc[i][2] = sc[i][3] = 0.f;
#pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
      uint32_t a[4];
      ldmatrix_x4(a, &Qs[(16 * warp + (lane & 15)) * 32 + ((2 * ks + (lane >> 4)) ^ (lane & 7))]);
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        const int sub = lane >> 3;
        uint32_t b[4];
        ldmatrix_x4(b, &Ks[(8 * (2 * np + (sub >> 1)) + (lane & 7)) * 32 + ((2 * ks + (sub & 1)) ^ (lane & 7))]);
        mma_bf16_16816(sc[2 * np], a, b);
        mma_bf16_16816(sc[2 * np + 1], a, b + 2);
      }
    }
    __syncthreads();  // K free
    if constexpr (FP8) {
      if (ti + 1 < ntiles) {
        sstore8(Ks, rk);
        if (ti + 2 < ntiles) gload8(rk, k8, ti + 2);
      }
    } else {
      if (ti + 1 < ntiles) load_tile(Ks, kc, ti + 1);
      cp_async_commit();
    }
    if (warp == 0 && ti + 1 < ntiles) build_mask(ti + 1, par ^ 1);

    // ---- masked online softmax
    const uint32_t mkA = maskw[par * 8 + tokA], mkB = maskw[par * 8 + tokB];
    float mxA = -INFINITY, mxB = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c0 = 8 * nt + 2 * qd;
      sc[nt][0] = ((mkA >> c0) & 1u) ? sc[nt][0] : -INFINITY;
      sc[nt][1] = ((mkA >> (c0 + 1)) & 1u) ? sc[nt][1] : -INFINITY;
      sc[nt][2] = ((mkB >> c0) & 1u) ? sc[nt][2] : -INFINITY;
      sc[nt][3] = ((mkB >> (c0 + 1)) & 1u) ? sc[nt][3] : -INFINITY;
      mxA = fmaxf(mxA, fmaxf(sc[nt][0], sc[nt][1]));
      mxB = fmaxf(mxB, fmaxf(sc[nt][2], sc[nt][3]));
    }
#pragma unroll
    for (int off = 1; off < 4; off <<= 1) {
      mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, off));
      mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, off));
    }
    const float mnA = fmaxf(mrA, mxA), mnB = fmaxf(mrB, mxB);
    const float alA = mnA == -INFINITY ? 1.f : exp2f((mrA - mnA) * SL2);
    const float alB = mnB == -INFINITY ? 1.f : exp2f((mrB - mnB) * SL2);
    mrA = mnA;
    mrB = mnB;
    float sA = 0.f, sB = 0.f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float mn = e < 2 ? mnA : mnB;
        const float pv = mn == -INFINITY ? 0.f : exp2f((sc[nt][e] - mn) * SL2);
        sc[nt][e] = pv;
        (e < 2 ? sA : sB) += pv;
      }
    }
    lA = lA * alA + sA;
    lB = lB * alB + sB;
#pragma unroll
    for (int dn = 0; dn < 32; ++dn) {
      o[dn][0] *= alA;
      o[dn][1] *= alA;
      o[dn][2] *= alB;
      o[dn][3] *= alB;
    }
    uint32_t ph[2][4], pl[2][4];
#pragma unroll
    for (int kv = 0; kv < 2; ++kv) {
      ph[kv][0] = pk_bf16(sc[2 * kv][0], sc[2 * kv][1]);
      ph[kv][1] = pk_bf16(sc[2 * kv][2], sc[2 * kv][3]);
      ph[kv][2] = pk_bf16(sc[2 * kv + 1][0], sc[2 * kv + 1][1]);
      ph[kv][3] = pk_bf16(sc[2 * kv + 1][2], sc[2 * kv + 1][3]);
      if (PSPLIT) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float x0 = sc[2 * kv + (j >> 1)][2 * (j & 1)], x1 = sc[2 * kv + (j >> 1)][2 * (j & 1) + 1];
          pl[kv][j] = pk_bf16(x0 - bf16r(x0), x1 - bf16r(x1));
        }
      }
    }
    if constexpr (!FP8) cp_async_wait<1>();  // V_ti landed (K_{ti+1} may be in flight)
    __syncthreads();
#pragma unroll
    for (int kv = 0; kv < 2; ++kv) {
#pragma unroll
      for (int dp = 0; dp < 16; ++dp) {
        const int sub = lane >> 3;
        uint32_t b[4];
        ldmatrix_x4_trans(b, &Vs[(16 * kv + 8 * (sub & 1) + (lane & 7)) * 32 + ((2 * dp + (sub >> 1)) ^ (lane & 7))]);
        mma_bf16_16816(o[2 * dp], ph[kv], b);
        mma_bf16_16816(o[2 * dp + 1], ph[kv], b + 2);
        if (PSPLIT) {
          mma_bf16_16816(o[2 * dp], pl[kv], b);
          mma_bf16_16816(o[2 * dp + 1], pl[kv], b + 2);
        }
      }
    }
    __syncthreads();  // V free
    if constexpr (FP8) {
      if (ti + 1 < ntiles) {
        sstore8(Vs, rv);
        if (ti + 2 < ntiles) gload8(rv, v8, ti + 2);
      }
    } else {
      if (ti + 1 < ntiles) load_tile(Vs, vc, ti + 1);
      cp_async_commit();
    }
  }
  cp_async_wait<0>();
  __syncthreads();  // Q region is reused as the output staging tile

  // ---- epilogue: r = acc / l, gate, bf16 rounding exactly as qsa_attn_kernel
#pragma unroll
  for (int off = 1; off < 4; off <<= 1) {
    lA += __shfl_xor_sync(0xffffffffu, lA, off);
    lB += __shfl_xor_sync(0xffffffffu, lB, off);
  }
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int r = half ? rB : rA, tok = half ? tokB : tokA, hl = r & 7, t = t0 + tok;
    const float l = half ? lB : lA;
    const bool ok = t < T;
    const bf16* grow = gate + (size_t)(ok ? t : 0) * 4096 + (kvh * 8 + hl) * 256;
#pragma unroll
    for (int dn = 0; dn < 32; ++dn) {
      const int d = 8 * dn + 2 * qd;
      uint32_t w = 0;
      if (ok) {
        const uint32_t gg = *reinterpret_cast<const uint32_t*>(grow + d);
        float v0 = bf16r(o[dn][2 * half] / l * vscale), v1 = bf16r(o[dn][2 * half + 1] / l * vscale);
        w = pk_bf16(v0 * sigmoidf_(__uint_as_float(gg << 16)), v1 * sigmoidf_(__uint_as_float(gg & 0xffff0000u)));
      }
      reinterpret_cast<uint32_t*>(&Qs[r * 32 + (dn ^ (r & 7))])[qd] = w;
    }
  }
  __syncthreads();
  // one warp per (row, 32-element group): the producer-side quantiser of mxfp8_quant_rows
  for (int u = warp; u < QR * 8; u += NWARP) {
    const int r = u >> 3, gq = u & 7, tok = r >> 3, hl = r & 7, t = t0 + tok;
    if (t >= T) continue;
    const int d = gq * 32 + lane, h = kvh * 8 + hl;
    const bf16 ob = reinterpret_cast<const bf16*>(&Qs[r * 32 + ((d >> 3) ^ (r & 7))])[d & 7];
    if (o_out) o_out[(size_t)t * 4096 + h * 256 + d] = ob;
    uint8_t qb, sb;
    mxfp8_quant_lane(__bfloat162float(ob), qb, sb);
    oq[(size_t)t * 4096 + h * 256 + d] = qb;
    if (lane == 0) os[(size_t)t * ldos + h * 8 + gq] = sb;
  }
}
}  // namespace

static bool g_psplit = false;
void pf_attn_set_psplit(bool v) { g_psplit = v; }  // Q4-LC experiment: P as hi + lo bf16 (about fp32) in the PV product
void pf_attn_prefill(const bf16* q, const bf16* gate, const void* kc, const void* vc, const int32_t* sel, int pos0, int T, bool fp8,
                     float kscale, float vscale, bf16* o_out, uint8_t* oq, uint8_t* os, int ldos, cudaStream_t s) {
  if (T <= 0) return;
  if (pos0 < 0 || pos0 + T > ATTN_MAX_POS) throw std::runtime_error("pf_attn_prefill: positions beyond ATTN_MAX_POS");
  static bool set = false;
  if (!set) {
    CUDA_CHECK(cudaFuncSetAttribute(attn_prefill_kernel<false, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ATTN_SMEM));
    CUDA_CHECK(cudaFuncSetAttribute(attn_prefill_kernel<false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ATTN_SMEM));
    CUDA_CHECK(cudaFuncSetAttribute(attn_prefill_kernel<true, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ATTN_SMEM));
    CUDA_CHECK(cudaFuncSetAttribute(attn_prefill_kernel<true, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ATTN_SMEM));
    set = true;
  }
  dim3 grid((T + 7) / 8, 2);
  auto k = g_psplit ? (fp8 ? attn_prefill_kernel<true, false, true> : attn_prefill_kernel<true, false, false>)
                    : (fp8 ? attn_prefill_kernel<false, false, true> : attn_prefill_kernel<false, false, false>);
  k<<<grid, NTH, ATTN_SMEM, s>>>(q, gate, kc, vc, sel, pos0, T, fp8 ? kscale : 1.f, fp8 ? vscale : 1.f, o_out, oq, os, ldos);
  CUDA_CHECK(cudaGetLastError());
}
}  // namespace q4m
