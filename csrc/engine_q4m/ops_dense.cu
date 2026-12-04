// q4m dense reference ops: GEMM (BF16 / MXFP8 weights), MXFP8 activation qdq, embedding, norms, rope, hyperconnection elementwise parts.
#include "engine_q4m/dequant.cuh"
#include "engine_q4m/ops.hpp"
#include "engine_q4m/quant.cuh"
#include "loader/common.hpp"

namespace q4m {
namespace {

__device__ __forceinline__ float b2f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ bf16 f2b(float x) { return __float2bfloat16_rn(x); }

// C[M,N] = A[M,K] * W[N,K]^T. 64x64 tile, 16-deep k slices, 256 threads, 4x4 outputs per thread, fp32 FMA accumulation in k order.
template <bool MX>
__global__ void __launch_bounds__(256)
    gemm_kernel(const bf16* __restrict__ A, const uint8_t* __restrict__ Wb, const uint8_t* __restrict__ Sc, int M, int N, int K,
                bf16* __restrict__ C) {
  __shared__ float As[16][65];
  __shared__ float Ws[16][65];
  const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
  const long m0 = (long)blockIdx.y * 64, n0 = (long)blockIdx.x * 64;
  float acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;
  const int lr = threadIdx.x >> 2, lk = (threadIdx.x & 3) * 4;
  const long gm = m0 + lr, gn = n0 + lr;
  for (int k0 = 0; k0 < K; k0 += 16) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      As[lk + j][lr] = gm < M ? b2f(A[(size_t)gm * K + k0 + lk + j]) : 0.f;
      float w = 0.f;
      if (gn < N) {
        if (MX) w = mxfp8_value(Wb[(size_t)gn * K + k0 + lk + j], Sc[(size_t)gn * (K / 32) + (k0 + lk + j) / 32]);
        else w = b2f(reinterpret_cast<const bf16*>(Wb)[(size_t)gn * K + k0 + lk + j]);
      }
      Ws[lk + j][lr] = w;
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
      float a[4], b[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        a[i] = As[kk][ty * 4 + i];
        b[i] = Ws[kk][tx * 4 + i];
      }
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const long r = m0 + ty * 4 + i;
    if (r >= M) continue;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const long c = n0 + tx * 4 + j;
      if (c < N) C[(size_t)r * N + c] = f2b(acc[i][j]);
    }
  }
}

__global__ void mx_qdq_kernel(const bf16* x, long nblocks, bf16* y) {
  const long wb = (long)blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (wb >= nblocks) return;
  float v = b2f(x[wb * 32 + lane]);
  uint8_t q, s;
  float d = mxfp8_quant_lane(v, q, s);
  y[wb * 32 + lane] = f2b(d);
}

__global__ void embed_streams_kernel(const bf16* E, const int64_t* ids, int T, bf16* X) {
  const int t = blockIdx.x;
  const bf16* e = E + (size_t)ids[t] * H;
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    bf16 v = e[i];
#pragma unroll
    for (int s = 0; s < S; ++s) X[(size_t)t * H4 + s * H + i] = v;
  }
}
__global__ void gather_embed_kernel(const bf16* E, const int64_t* ids, int T, bf16* o) {
  const int t = blockIdx.x;
  const bf16* e = E + (size_t)ids[t] * H;
  for (int i = threadIdx.x; i < H; i += blockDim.x) o[(size_t)t * H + i] = e[i];
}

__global__ void __launch_bounds__(256)
    rms_kernel(const bf16* x, int heads, int D, long tin, long hin, bf16* y, long tout, long hout, const bf16* wb, const float* wf,
               bool per_head, float eps) {
  __shared__ float red[32];
  const long row = blockIdx.x;
  const long t = row / heads;
  const int h = (int)(row % heads);
  const bf16* xp = x + t * tin + (long)h * hin;
  bf16* yp = y + t * tout + (long)h * hout;
  const int wo = per_head ? h * D : 0;
  float ss = 0.f;
  for (int i = threadIdx.x; i < D; i += 256) {
    float v = b2f(xp[i]);
    ss += v * v;
  }
  ss = block_sum<256>(ss, red);
  const float r = rsqrtf(__fadd_rn(__fdiv_rn(ss, (float)D), eps));
  for (int i = threadIdx.x; i < D; i += 256) {
    float yv = __fmul_rn(b2f(xp[i]), r);
    float w = wf ? wf[wo + i] : b2f(wb[wo + i]);
    yv = __fadd_rn(yv, __fmul_rn(yv, w));
    yp[i] = f2b(yv);
  }
}

__global__ void rope_kernel(bf16* x, int heads, long tstride, long hstride, int pos0, int pos_stride) {
  const long row = blockIdx.x;
  const long t = row / heads;
  const int h = (int)(row % heads);
  const int i = threadIdx.x;  // 0..ROT/2-1
  bf16* p = x + t * tstride + (long)h * hstride;
  const float inv = 1.0f / powf(1.0e7f, (float)(2 * i) / (float)ROT);
  const float fr = (float)(pos0 + (int)t * pos_stride) * inv;
  const float c = cosf(fr), s = sinf(fr);
  const float x1 = b2f(p[i]), x2 = b2f(p[i + ROT / 2]);
  p[i] = f2b(__fsub_rn(__fmul_rn(x1, c), __fmul_rn(x2, s)));
  p[i + ROT / 2] = f2b(__fadd_rn(__fmul_rn(x2, c), __fmul_rn(x1, s)));
}

__global__ void hc_silu_low_kernel(const bf16* d, long n, bf16* low) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  low[i] = f2b(siluf_(__fdiv_rn(b2f(d[i]), 4.0f)));
}
__global__ void hc_block_kernel(const bf16* g, const bf16* xn, int T, bf16* blk) {
  long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (long)T * H) return;
  const long t = idx / H;
  const int i = (int)(idx % H);
  float acc = 0.f;
#pragma unroll
  for (int s = 0; s < S; ++s) {
    const size_t o = (size_t)t * H4 + s * H + i;
    acc += __fmul_rn(sigmoidf_(b2f(g[o])), b2f(xn[o]));
  }
  blk[idx] = f2b(__fdiv_rn(acc, (float)S));
}
__global__ void hc_combine_kernel(const bf16* X, const bf16* out, const bf16* inj, int T, bf16* Xo) {
  long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (long)T * H) return;
  const long t = idx / H;
  const int i = (int)(idx % H);
  const float o = b2f(out[idx]);
#pragma unroll
  for (int s = 0; s < S; ++s) {
    const float w = __fmul_rn(2.0f, sigmoidf_(__fdiv_rn(b2f(inj[t * S + s]), (float)S)));
    const size_t p = (size_t)t * H4 + s * H + i;
    Xo[p] = f2b(__fadd_rn(b2f(X[p]), __fmul_rn(o, w)));
  }
}
// blk_out = routed + sigmoid(gl) * shared in fp32 (deferred shared expert), one rounding in the combine
__global__ void hc_combine_moe_kernel(const bf16* X, const bf16* routed, const bf16* shared, const bf16* gl, const bf16* inj, int T,
                                      bf16* Xo, bf16* moe_out) {
  long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (long)T * H) return;
  const long t = idx / H;
  const int i = (int)(idx % H);
  const float o = __fadd_rn(b2f(routed[idx]), __fmul_rn(sigmoidf_(b2f(gl[t])), b2f(shared[idx])));
  if (moe_out) moe_out[idx] = f2b(o);
#pragma unroll
  for (int s = 0; s < S; ++s) {
    const float w = __fmul_rn(2.0f, sigmoidf_(__fdiv_rn(b2f(inj[t * S + s]), (float)S)));
    const size_t p = (size_t)t * H4 + s * H + i;
    Xo[p] = f2b(__fadd_rn(b2f(X[p]), __fmul_rn(o, w)));
  }
}
__global__ void mtp_merge_kernel(const bf16* h, const bf16* e, int T, bf16* X) {
  long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (long)T * H4) return;
  const long t = idx / H4;
  const int i = (int)(idx % H);
  X[idx] = f2b(__fadd_rn(b2f(h[idx]), b2f(e[t * H + i])));
}
__global__ void f32_to_bf16_kernel(const float* x, long n, bf16* y) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = f2b(x[i]);
}
__global__ void shared_act_kernel(const bf16* g, const bf16* u, long n, bf16* h) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float sg = bf16r(siluf_(b2f(g[i])));
  h[i] = f2b(__fmul_rn(sg, b2f(u[i])));
}
__global__ void gather_rows_kernel(const bf16* x, const int32_t* rows, int R, int K, bf16* out) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long)R * K) return;
  const long r = i / K;
  out[i] = x[(size_t)rows[r] * K + (i % K)];
}

inline unsigned blocks(long n, int t) { return (unsigned)((n + t - 1) / t); }
}  // namespace

void gemm_bf16(const bf16* x, int M, const bf16* w, int N, int K, bf16* y) {
  if (M == 0) return;
  dim3 g((N + 63) / 64, (M + 63) / 64);
  gemm_kernel<false><<<g, 256>>>(x, reinterpret_cast<const uint8_t*>(w), nullptr, M, N, K, y);
  CUDA_CHECK(cudaGetLastError());
}
void gemm_mxfp8(const bf16* x, int M, const uint8_t* w, const uint8_t* sc, int N, int K, bf16* y) {
  if (M == 0) return;
  dim3 g((N + 63) / 64, (M + 63) / 64);
  gemm_kernel<true><<<g, 256>>>(x, w, sc, M, N, K, y);
  CUDA_CHECK(cudaGetLastError());
}
void mx_qdq(const bf16* x, long rows, int K, bf16* y) {
  const long nb = rows * (K / 32);
  if (nb == 0) return;
  mx_qdq_kernel<<<blocks(nb, 8), 256>>>(x, nb, y);
  CUDA_CHECK(cudaGetLastError());
}
void embed_streams(const bf16* E, const int64_t* ids, int T, bf16* X) {
  embed_streams_kernel<<<T, 256>>>(E, ids, T, X);
  CUDA_CHECK(cudaGetLastError());
}
void gather_embed(const bf16* E, const int64_t* ids, int T, bf16* e) {
  gather_embed_kernel<<<T, 256>>>(E, ids, T, e);
  CUDA_CHECK(cudaGetLastError());
}
void rms_gemma(const bf16* x, int T, int heads, int D, long tin, long hin, bf16* y, long tout, long hout, const bf16* wb,
               const float* wf, bool per_head_w, float eps) {
  if (T == 0) return;
  rms_kernel<<<(unsigned)((long)T * heads), 256>>>(x, heads, D, tin, hin, y, tout, hout, wb, wf, per_head_w, eps);
  CUDA_CHECK(cudaGetLastError());
}
void rope(bf16* x, int T, int heads, long tstride, long hstride, int pos0, int pos_stride) {
  if (T == 0) return;
  rope_kernel<<<(unsigned)((long)T * heads), ROT / 2>>>(x, heads, tstride, hstride, pos0, pos_stride);
  CUDA_CHECK(cudaGetLastError());
}
void hc_silu_low(const bf16* d, long n, bf16* low) {
  hc_silu_low_kernel<<<blocks(n, 256), 256>>>(d, n, low);
  CUDA_CHECK(cudaGetLastError());
}
void hc_block(const bf16* g, const bf16* xn, int T, bf16* blk) {
  hc_block_kernel<<<blocks((long)T * H, 256), 256>>>(g, xn, T, blk);
  CUDA_CHECK(cudaGetLastError());
}
void hc_combine(const bf16* X, const bf16* out, const bf16* inj, int T, bf16* Xo) {
  hc_combine_kernel<<<blocks((long)T * H, 256), 256>>>(X, out, inj, T, Xo);
  CUDA_CHECK(cudaGetLastError());
}
void hc_combine_moe(const bf16* X, const bf16* routed, const bf16* shared, const bf16* gl, const bf16* inj, int T, bf16* Xo, bf16* moe_out) {
  hc_combine_moe_kernel<<<blocks((long)T * H, 256), 256>>>(X, routed, shared, gl, inj, T, Xo, moe_out);
  CUDA_CHECK(cudaGetLastError());
}
void mtp_merge(const bf16* h, const bf16* e, int T, bf16* X) {
  mtp_merge_kernel<<<blocks((long)T * H4, 256), 256>>>(h, e, T, X);
  CUDA_CHECK(cudaGetLastError());
}
void f32_to_bf16(const float* x, long n, bf16* y) {
  f32_to_bf16_kernel<<<blocks(n, 256), 256>>>(x, n, y);
  CUDA_CHECK(cudaGetLastError());
}
void shared_act(const bf16* g, const bf16* u, long n, bf16* h) {
  shared_act_kernel<<<blocks(n, 256), 256>>>(g, u, n, h);
  CUDA_CHECK(cudaGetLastError());
}
void gather_rows(const bf16* x, const int32_t* rows, int R, int K, bf16* out) {
  if (R == 0) return;
  gather_rows_kernel<<<blocks((long)R * K, 256), 256>>>(x, rows, R, K, out);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace q4m
