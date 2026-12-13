// q4m MoE reference ops: router (256 experts, top-8), NVFP4 W4A4 expert GEMMs through the sm_121 block-scaled FP4 MMA
// (mma.sync kind::mxf4nvf4 m16n8k64, ue4m3 scales per 16 k) and an fp32 emulation of the same quantised operands, plus helpers.
#include "engine_q4m/dequant.cuh"
#include "engine_q4m/mma_sm121.cuh"
#include "engine_q4m/ops.hpp"
#include "engine_q4m/quant.cuh"
#include "loader/common.hpp"

namespace q4m {
namespace {
__device__ __forceinline__ float b2f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ bf16 f2b(float x) { return __float2bfloat16_rn(x); }
inline unsigned blocks(long n, int t) { return (unsigned)((n + t - 1) / t); }

// One block per token: softmax over 256 logits in fp32, top-8 by (probability desc, expert id asc), renormalise.
__global__ void __launch_bounds__(256) router_kernel(const bf16* logits, int32_t* ids, float* wout) {
  __shared__ float red[32];
  __shared__ float p[NE];
  const int t = blockIdx.x, e = threadIdx.x;
  const float l = b2f(logits[(size_t)t * NE + e]);
  const float m = block_max<256>(l, red);
  const float ex = expf(__fsub_rn(l, m));
  const float sum = block_sum<256>(ex, red);
  p[e] = __fdiv_rn(ex, sum);
  if (!(p[e] >= 0.f)) p[e] = -1.f;  // review 4 (H16): NaN logits (any finite softmax is >= 0, so nothing else changes) still select 8 distinct experts
  __syncthreads();
  if (e == 0) {
    float wv[TOPK];
    for (int r = 0; r < TOPK; ++r) {
      float best = -1.5f;
      int bi = 0;
      for (int i = 0; i < NE; ++i)
        if (p[i] > best) {
          best = p[i];
          bi = i;
        }
      p[bi] = -2.f;
      ids[t * TOPK + r] = bi;
      wv[r] = best;
    }
    float tot = 0.f;
    for (int r = 0; r < TOPK; ++r) tot = __fadd_rn(tot, wv[r]);
    for (int r = 0; r < TOPK; ++r) wout[t * TOPK + r] = __fdiv_rn(wv[r], tot);
  }
}

__global__ void nvfp4_quant_kernel(const bf16* x, const int32_t* rows, int R, int K, float gs, uint8_t* codes, uint8_t* sc) {
  const long gi = (long)blockIdx.x * blockDim.x + threadIdx.x;
  const int G = K / 16;
  if (gi >= (long)R * G) return;
  const long r = gi / G;
  const int g = (int)(gi % G);
  const long src = rows ? rows[r] : r;
  float v[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = b2f(x[(size_t)src * K + g * 16 + i]);
  uint32_t packed[2];
  uint8_t sb;
  nvfp4_quant_group_codes(v, gs, packed, sb);
  *reinterpret_cast<uint2*>(codes + (size_t)r * (K / 2) + g * 8) = make_uint2(packed[0], packed[1]);
  sc[(size_t)r * G + g] = sb;
}

__device__ __forceinline__ uint32_t ld32(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }

// y[r][n] = bf16(alpha * sum_k A[r][k] W[n][k]) with A, W NVFP4 (e2m1 + e4m3 scale per 16 k). One warp = one 16x8 output tile,
// 4 warps per block along n. Operands are read straight from global memory in the m16n8k64 fragment layout (mma_sm121.cuh).
__global__ void __launch_bounds__(128)
    fp4_gemm_mma_kernel(const uint8_t* A, const uint8_t* As, int R, const uint8_t* W, const uint8_t* Ws, int N, int K, float alpha, bf16* y) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
  const int m0 = blockIdx.y * 16, n0 = blockIdx.x * 32 + warp * 8;
  if (n0 >= N) return;
  const size_t rowB = K / 2;
  const int sg = K / 16;
  const uint8_t* a0p = A + (size_t)min(m0 + g, R - 1) * rowB;
  const uint8_t* a1p = A + (size_t)min(m0 + g + 8, R - 1) * rowB;
  const uint8_t* bp = W + (size_t)(n0 + g) * rowB;
  const uint8_t* asp = As + (size_t)min(m0 + (lane & 1) * 8 + (lane >> 2), R - 1) * sg;
  const uint8_t* bsp = Ws + (size_t)(n0 + (lane >> 2)) * sg;
  float c[4] = {0.f, 0.f, 0.f, 0.f};
  for (int ks = 0; ks < K / 64; ++ks) {
    uint32_t a[4], b[2];
    a[0] = ld32(a0p + ks * 32 + 4 * q);
    a[1] = ld32(a1p + ks * 32 + 4 * q);
    a[2] = ld32(a0p + ks * 32 + 16 + 4 * q);
    a[3] = ld32(a1p + ks * 32 + 16 + 4 * q);
    b[0] = ld32(bp + ks * 32 + 4 * q);
    b[1] = ld32(bp + ks * 32 + 16 + 4 * q);
    mma::mma_nvf4_16864(c, a, b, ld32(asp + ks * 4), ld32(bsp + ks * 4));
  }
  const int r0 = m0 + g, r1 = r0 + 8, cn = n0 + 2 * q;
  if (r0 < R) {
    y[(size_t)r0 * N + cn] = f2b(__fmul_rn(c[0], alpha));
    y[(size_t)r0 * N + cn + 1] = f2b(__fmul_rn(c[1], alpha));
  }
  if (r1 < R) {
    y[(size_t)r1 * N + cn] = f2b(__fmul_rn(c[2], alpha));
    y[(size_t)r1 * N + cn + 1] = f2b(__fmul_rn(c[3], alpha));
  }
}

// Same operands, exact fp32 arithmetic: dequantise both sides (exact products), accumulate sequentially in k with fp32 FMA.
__global__ void __launch_bounds__(128)
    fp4_gemm_emu_kernel(const uint8_t* A, const uint8_t* As, int R, const uint8_t* W, const uint8_t* Ws, int N, int K, float alpha, bf16* y) {
  extern __shared__ float arow[];  // dequantised A row [K]
  const int r = blockIdx.y;
  const size_t rowB = K / 2;
  const int G = K / 16;
  for (int i = threadIdx.x; i < K; i += 128) {
    const uint8_t b = A[(size_t)r * rowB + i / 2];
    const float v = e2m1_to_f32((i & 1) ? (b >> 4) : (b & 15));
    arow[i] = __fmul_rn(v, e4m3_to_f32(As[(size_t)r * G + i / 16]));
  }
  __syncthreads();
  const int n = blockIdx.x * 128 + threadIdx.x;
  if (n >= N) return;
  float acc = 0.f;
  for (int j = 0; j < G; ++j) {
    const float sw = e4m3_to_f32(Ws[(size_t)n * G + j]);
    for (int i = 0; i < 16; ++i) {
      const int k = j * 16 + i;
      const uint8_t b = W[(size_t)n * rowB + k / 2];
      const float w = __fmul_rn(e2m1_to_f32((k & 1) ? (b >> 4) : (b & 15)), sw);
      acc = fmaf(arow[k], w, acc);
    }
  }
  y[(size_t)r * N + n] = f2b(__fmul_rn(acc, alpha));
}

__global__ void moe_act_kernel(const bf16* y, int R, bf16* h) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long)R * INTER) return;
  const long r = i / INTER;
  const int c = (int)(i % INTER);
  const float g = b2f(y[r * 2 * INTER + c]), u = b2f(y[r * 2 * INTER + INTER + c]);
  h[i] = f2b(__fmul_rn(siluf_(g), u));
}
__global__ void moe_accum_kernel(const bf16* o, const int32_t* rows, const float* w, int R, float* acc) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long)R * H) return;
  const long r = i / H;
  const int c = (int)(i % H);
  float* a = acc + (size_t)rows[r] * H + c;
  *a = __fadd_rn(*a, __fmul_rn(b2f(o[i]), w[r]));
}
}  // namespace

void router_topk(const bf16* logits, int T, int32_t* ids, float* w) {
  router_kernel<<<T, 256>>>(logits, ids, w);
  CUDA_CHECK(cudaGetLastError());
}
void nvfp4_quant(const bf16* x, const int32_t* rows, int R, int K, float gs, uint8_t* codes, uint8_t* sc) {
  if (R == 0) return;
  nvfp4_quant_kernel<<<blocks((long)R * (K / 16), 128), 128>>>(x, rows, R, K, gs, codes, sc);
  CUDA_CHECK(cudaGetLastError());
}
void fp4_gemm_mma(const uint8_t* A, const uint8_t* As, int R, const uint8_t* W, const uint8_t* Ws, int N, int K, float alpha, bf16* y) {
  if (R == 0) return;
  fp4_gemm_mma_kernel<<<dim3(N / 32, (R + 15) / 16), 128>>>(A, As, R, W, Ws, N, K, alpha, y);
  CUDA_CHECK(cudaGetLastError());
}
void fp4_gemm_emu(const uint8_t* A, const uint8_t* As, int R, const uint8_t* W, const uint8_t* Ws, int N, int K, float alpha, bf16* y) {
  if (R == 0) return;
  fp4_gemm_emu_kernel<<<dim3((N + 127) / 128, R), 128, K * sizeof(float)>>>(A, As, R, W, Ws, N, K, alpha, y);
  CUDA_CHECK(cudaGetLastError());
}
void moe_act(const bf16* y, int R, bf16* h) {
  if (R == 0) return;
  moe_act_kernel<<<blocks((long)R * INTER, 256), 256>>>(y, R, h);
  CUDA_CHECK(cudaGetLastError());
}
void moe_accum(const bf16* o, const int32_t* rows, const float* w, int R, float* acc) {
  if (R == 0) return;
  moe_accum_kernel<<<blocks((long)R * H, 256), 256>>>(o, rows, w, R, acc);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace q4m
