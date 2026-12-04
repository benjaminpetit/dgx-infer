// Segment-table roofline GEMV for qwen4_moe (docs/qwen4_plan.md Q3). One warp per output row,
// grid-stride over the concatenated rows of up to four segments (different weights, formats and epilogues share one launch), all of a
// row's weight loads in flight before any arithmetic; a warp's first row is requested before the activation prologue.
//
// Formats: MXFP8 weights (K = 2048 or 4096; e4m3 * 2^(s-127) against the MXFP8 qdq activation, exact products) and BF16 weights (K = 2048;
// raw bf16 activation). Products accumulate with fmaf into per-lane partials over ascending 16 B chunks and a fixed butterfly reduction:
// only the summation order differs from the reference gemm (ops_dense.cu); the bf16 rounding of the output is the reference's.
// PRO_GDNNORM (GDN out_proj, K = 4096): the prologue computes the gated RMSNorm of the recurrence output itself (reference
// gdn_gate_norm_kernel arithmetic: block_sum<128> order) and MXFP8-quantises it, so no separate norm launch exists.
#include <algorithm>
#include <climits>
#include <stdexcept>
#include <string>

#include "engine_q4m/fast.hpp"
#include "engine_q4m/fast_common.cuh"
#include "engine_q4m/tc_rows_dispatch.hpp"  // TC1

namespace q4m {
namespace {

struct SegSel {
  const uint8_t* wb;
  const uint8_t* sb;
  bf16* y;
  int n, fmt, epi, aq;
};

__device__ __forceinline__ SegSel select_seg(const GemvParams& p, int r) {
  int sg = 0;
  SegSel g{p.seg[0].w, p.seg[0].sc, p.seg[0].y, 0, p.seg[0].fmt, p.seg[0].epi, p.seg[0].aq};
#pragma unroll
  for (int s = 1; s < 4; ++s)
    if (s < p.nseg && r >= p.row0[s]) {
      sg = s;
      g = SegSel{p.seg[s].w, p.seg[s].sc, p.seg[s].y, 0, p.seg[s].fmt, p.seg[s].epi, p.seg[s].aq};
    }
  g.n = r - p.row0[sg];
  return g;
}

template <int K>
struct RowRegs {
  uint4 w[8];  // MXFP8: K / 512 chunks per lane (4 or 8); BF16 (K = 2048): 8
  uint32_t s[8];
};

template <int K>
__device__ __forceinline__ void load_row(RowRegs<K>& R, const SegSel& g, int lane) {
  if (g.fmt == GFMT_MXFP8) {
    constexpr int NC = K / 512;
    const uint8_t* wr = g.wb + (size_t)g.n * K;
    const uint8_t* sr = g.sb + (size_t)g.n * (K / 32);
#pragma unroll
    for (int i = 0; i < NC; ++i) {
      const int c = lane + 32 * i;
      R.w[i] = ldg16(wr + c * 16);
      R.s[i] = ldg_u8(sr + (c >> 1));
    }
  } else if constexpr (K == 2048) {
    const uint8_t* wr = g.wb + (size_t)g.n * K * 2;
#pragma unroll
    for (int i = 0; i < 8; ++i) R.w[i] = ldg16(wr + (size_t)(lane + 32 * i) * 16);
  }
}

template <int K>
__global__ void __launch_bounds__(256, 2) gemv_kernel(const GemvParams p) {
  constexpr int KP = K + K / 32 * 4;
  extern __shared__ __align__(16) float smem[];
  __shared__ float red_v[8];
  __shared__ int red_i[8];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  const int total = p.row0[p.nseg];
  const int stride = gridDim.x * 8;
  const int r_first = blockIdx.x * 8 + warp;

  bool need_raw = false, need_q = false;
#pragma unroll
  for (int s = 0; s < 4; ++s)
    if (s < p.nseg) (p.seg[s].aq ? need_q : need_raw) = true;
  const bool gnorm = p.pro == PRO_GDNNORM;

  constexpr int NG = K / 32 / 8;  // 32-element groups per warp
  float vx[NG];
  auto load_x = [&]() {
    if (!gnorm) {
#pragma unroll
      for (int j = 0; j < NG; ++j) vx[j] = ldbf(p.x + (warp + 8 * j) * 32 + lane);
    }
  };
  RowRegs<K> R;
  SegSel g{};
  if (!p.pdl) load_x();
  if (r_first < total) {
    g = select_seg(p, r_first);
    load_row<K>(R, g, lane);
  }
  if (p.pdl) {
    pdl_wait();
    load_x();
  }

  float* xr = smem;                              // raw bf16 activations as f32 (aq = 0 segments)
  float* xqs = smem + (need_raw ? KP : 0);       // qdq MXFP8 activations as f32 (aq segments)

  if (gnorm) {  // gated RMSNorm of the GDN core output + MXFP8 qdq (K = 4096 = 32 heads x 128)
    float nwv[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) nwv[q] = ldbf(p.gnorm_w + q * 32 + lane);
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
      const int h = warp + 8 * jj;
      float xv[4], zv[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        xv[q] = ldbf(p.x + h * 128 + q * 32 + lane);
        zv[q] = ldbf(p.z + h * 128 + q * 32 + lane);
      }
      float ss = 0.f;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        float v = xv[q] * xv[q];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        ss += v;  // warp partials in order, as block_sum<128>
      }
      const float r = rsqrtf(__fadd_rn(__fdiv_rn(ss, 128.f), p.eps));
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        float v = __fmul_rn(__fmul_rn(xv[q], r), nwv[q]);
        v = __fmul_rn(v, sigmoidf_(zv[q]));
        const bf16 yb = __float2bfloat16_rn(v);
        const float yf = __bfloat162float(yb);
        if (p.dbg_y && blockIdx.x == 0) p.dbg_y[h * 128 + q * 32 + lane] = yb;
        uint8_t qq, sb;
        xqs[padk(h * 128 + q * 32 + lane)] = mxfp8_quant_lane(yf, qq, sb);
      }
    }
  } else {
#pragma unroll
    for (int j = 0; j < NG; ++j) {
      const int gg = warp + 8 * j;
      const float v = vx[j];
      if (need_raw) xr[padk(gg * 32 + lane)] = v;
      if (need_q) {
        uint8_t q, sb;
        xqs[padk(gg * 32 + lane)] = mxfp8_quant_lane(v, q, sb);
      }
    }
  }
  __syncthreads();
  pdl_trigger();

  float bv = -INFINITY;
  int bi = INT_MAX;
  for (int r = r_first; r < total; r += stride) {
    if (r != r_first) {
      g = select_seg(p, r);
      load_row<K>(R, g, lane);
    }
    const int n = g.n, epi = g.epi;

    // epilogue operands issued early (independent of the weights)
    float cw[4] = {0.f, 0.f, 0.f, 0.f}, st3[3] = {0.f, 0.f, 0.f};
    float xres[4] = {0.f, 0.f, 0.f, 0.f}, injv[4] = {0.f, 0.f, 0.f, 0.f};
    if (epi == EPI_GDNCONV) {
#pragma unroll
      for (int k = 0; k < 4; ++k) cw[k] = ldbf(p.conv_w + (size_t)n * 4 + k);
#pragma unroll
      for (int k = 0; k < 3; ++k) st3[k] = ldbf(p.conv_state + (size_t)k * 8192 + n);
    } else if (epi == EPI_COMBINE) {
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        xres[s] = ldbf(p.Xres + s * 2048 + n);
        injv[s] = ldbf(p.inj + s);
      }
    }

    float acc = 0.f;
    if (g.fmt == GFMT_MXFP8) {
      constexpr int NC = K / 512;
      const float* xb = g.aq ? xqs : xr;
#pragma unroll
      for (int i = 0; i < NC; ++i) {
        const int c = lane + 32 * i;
        acc = dot_mxfp8_chunk(R.w[i], ue8m0_pow2(R.s[i]), xb + padk(c * 16), acc);
      }
    } else if constexpr (K == 2048) {  // BF16
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int c = lane + 32 * i;
        acc = dot_bf16_chunk(R.w[i], xr + padk(c * 8), acc);
      }
    }

    const float a0 = warp_sum(acc);
    if (lane == 0) {
      bf16* y = g.y;
      if (epi == EPI_STORE) {
        y[n] = __float2bfloat16_rn(a0);
      } else if (epi == EPI_GDNCONV) {
        // reference gdn_conv_kernel: bf16-rounded tap products, fp32 sum in tap order, silu, bf16; state [oldest..newest]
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
          const float m = __fmul_rn(2.0f, sigmoidf_(__fdiv_rn(injv[s], 4.0f)));
          p.Xout[s * 2048 + n] = __float2bfloat16_rn(__fadd_rn(xres[s], __fmul_rn(of, m)));
        }
      } else {  // EPI_ARGMAX
        const bf16 bb = __float2bfloat16_rn(a0);
        y[n] = bb;
        const float v = __bfloat162float(bb);
        if (v > bv) {  // rows ascend per warp: the first maximum (lowest index) wins
          bv = v;
          bi = n;
        }
      }
    }
  }

  if (p.am_val) {
    if (lane == 0) {
      red_v[warp] = bv;
      red_i[warp] = bi;
    }
    __syncthreads();
    if (tid == 0) {
      float mv = red_v[0];
      int mi = red_i[0];
      for (int w = 1; w < 8; ++w)
        if (red_v[w] > mv || (red_v[w] == mv && red_i[w] < mi)) {
          mv = red_v[w];
          mi = red_i[w];
        }
      p.am_val[blockIdx.x] = mv;
      p.am_idx[blockIdx.x] = mi;
    }
  }
}

int num_sms() {
  static int n = 0;
  if (!n) {
    cudaError_t e = cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, 0);
    if (e != cudaSuccess) throw std::runtime_error("gemv: device attribute");
  }
  return n;
}

template <int K>
int occupancy(bool nr, bool nq, size_t smem) {
  static int cached[4] = {0, 0, 0, 0};
  int& nb = cached[(nr ? 1 : 0) | (nq ? 2 : 0)];
  if (!nb) {
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, gemv_kernel<K>, 256, smem) != cudaSuccess || nb < 1) nb = 1;
  }
  return nb;
}

template <int K>
int launch(const GemvParams& p, cudaStream_t s, int total) {
  constexpr int KP = K + K / 32 * 4;
  bool nr = false, nq = false;
  for (int i = 0; i < p.nseg; ++i) (p.seg[i].aq ? nq : nr) = true;
  if (p.pro == PRO_GDNNORM) nr = false, nq = true;
  const size_t smem = (size_t)((nr ? 1 : 0) + (nq ? 1 : 0)) * KP * sizeof(float);
  const int nb = occupancy<K>(nr, nq, smem);
  const int warps = nb * num_sms() * 8;
  const int per_warp = std::max(1, (total + warps - 1) / warps);
  const int blocks = (total + 8 * per_warp - 1) / (8 * per_warp);
  if (p.am_val && blocks > 4096) throw std::runtime_error("gemv: too many argmax partials");
  GemvParams pp = p;
  pp.pdl = g_pdl;
  launch_pdl(gemv_kernel<K>, dim3(blocks), dim3(256), smem, s, pp);
  return blocks;
}
}  // namespace

int gemv(const GemvParams& p, cudaStream_t s) {
  if (tc_rows_on()) {  // TC1
    int nb;
    if (tc_try_gemv(p, s, &nb)) return nb;
  }
  if (p.nseg < 1 || p.nseg > 4) throw std::runtime_error("gemv: bad segment count");
  for (int i = 0; i < p.nseg; ++i) {
    if (p.seg[i].fmt == GFMT_BF16 && (p.K != 2048 || p.seg[i].aq)) throw std::runtime_error("gemv: BF16 segments need K = 2048 and aq = 0");
    if (p.seg[i].fmt == GFMT_MXFP8 && !p.seg[i].aq) throw std::runtime_error("gemv: MXFP8 segments are W8A8 (aq = 1)");
  }
  if (p.pro == PRO_GDNNORM && p.K != 4096) throw std::runtime_error("gemv: PRO_GDNNORM needs K = 4096");
  const int total = p.row0[p.nseg];
  int blocks;
  if (p.K == 2048) blocks = launch<2048>(p, s, total);
  else if (p.K == 4096) blocks = launch<4096>(p, s, total);
  else throw std::runtime_error("gemv: unsupported K");
  return blocks;
}

// Fills the occupancy caches (host-side queries are not allowed to first run inside a stream capture on some drivers).
void gemv_warm() {
  num_sms();
  for (int m = 0; m < 4; ++m) {
    const bool nr = m & 1, nq = m & 2;
    occupancy<2048>(nr, nq, (size_t)((nr ? 1 : 0) + (nq ? 1 : 0)) * (2048 + 256) * sizeof(float));
    occupancy<4096>(nr, nq, (size_t)((nr ? 1 : 0) + (nq ? 1 : 0)) * (4096 + 512) * sizeof(float));
  }
}

}  // namespace q4m
