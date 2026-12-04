// Q4 prefill glue kernels for the QSA layers, written against the Q2 reference arithmetic (ops_dense.cu rms_kernel / rope_kernel,
// ops_seq.cu kv_store / idx_pool): RMSNorm (1 + w) as `y = x * r; y += y * w` rounded to bf16, neox rope on the first 64 dims with fp32
// cos / sin of the position, FP8 KV with the layer scales.
#include "engine_q4m/dequant.cuh"
#include "engine_q4m/kv_fp8.cuh"
#include "engine_q4m/pf_q4m_ops.hpp"
#include "loader/common.hpp"

namespace q4m {
namespace {
__device__ __forceinline__ float b2f(bf16 x) { return __bfloat162float(x); }

__global__ void rope_table_kernel(int max_seq, float* cs) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;  // pos * 32 + freq
  if (i >= max_seq * 32) return;
  const int pos = i / 32, f = i % 32;
  const float inv = 1.0f / powf(1.0e7f, (float)(2 * f) / (float)64);
  const float fr = (float)pos * inv;
  cs[(size_t)pos * 64 + f] = cosf(fr);
  cs[(size_t)pos * 64 + 32 + f] = sinf(fr);
}

// Units per token: 0..15 q heads (+ gate copy), 16..17 k heads, 18..21 indexer q heads, 22 = v + raw indexer key.
__global__ void __launch_bounds__(256) qsa_prepare_kernel(PfQsaPrep p) {
  __shared__ float red[32];
  __shared__ float ys[256];
  const int t = blockIdx.x, u = blockIdx.y, d = threadIdx.x;
  const int pos = p.pos0 + t;
  if (u == 22) {
    for (int i = d; i < 512; i += 256) {
      const bf16 v = p.vv[(size_t)t * p.ldv + i];
      if (p.fp8) static_cast<uint8_t*>(p.vc)[(size_t)pos * 512 + i] = kv_q_s(v, p.vscale);
      else static_cast<bf16*>(p.vc)[(size_t)pos * 512 + i] = v;
    }
    if (d < 128) p.rawc[(size_t)pos * 128 + d] = p.iqk[(size_t)t * p.ldi + 512 + d];
    return;
  }
  const bf16 *src, *w;
  int D;
  if (u < 16) {
    src = p.qg + (size_t)t * p.ldq + u * 512;
    w = p.q_norm;
    D = 256;
    p.gate[(size_t)t * 4096 + u * 256 + d] = src[256 + d];
  } else if (u < 18) {
    src = p.kk + (size_t)t * p.ldk + (u - 16) * 256;
    w = p.k_norm;
    D = 256;
  } else {
    src = p.iqk + (size_t)t * p.ldi + (u - 18) * 128;
    w = p.iq_norm;
    D = 128;
  }
  const float x = d < D ? b2f(src[d]) : 0.f;
  const float ss = block_sum<256>(x * x, red);
  const float r = rsqrtf(__fadd_rn(__fdiv_rn(ss, (float)D), p.eps));
  if (d < D) {
    float y = __fmul_rn(x, r);
    y = __fadd_rn(y, __fmul_rn(y, b2f(w[d])));
    ys[d] = bf16r(y);
  }
  __syncthreads();
  if (d >= D) return;
  float val;
  if (d < 32) {  // neox rope on the first 64 dims: pairs (d, d + 32)
    const float x1 = ys[d], x2 = ys[d + 32];
    const float c = p.rope_cs[(size_t)pos * 64 + d], s = p.rope_cs[(size_t)pos * 64 + 32 + d];
    const bf16 r1 = __float2bfloat16_rn(__fsub_rn(__fmul_rn(x1, c), __fmul_rn(x2, s)));
    const bf16 r2 = __float2bfloat16_rn(__fadd_rn(__fmul_rn(x2, c), __fmul_rn(x1, s)));
    // store both halves of the pair from thread d
    const int base = d;
    if (u < 16) {
      bf16* dst = p.q + (size_t)t * 4096 + u * 256;
      if (p.fp8) {
        dst[base] = __float2bfloat16_rn(kv_dq(kv_q(r1)));
        dst[base + 32] = __float2bfloat16_rn(kv_dq(kv_q(r2)));
      } else {
        dst[base] = r1;
        dst[base + 32] = r2;
      }
    } else if (u < 18) {
      const size_t o = (size_t)pos * 512 + (u - 16) * 256;
      if (p.fp8) {
        static_cast<uint8_t*>(p.kc)[o + base] = kv_q_s(r1, p.kscale);
        static_cast<uint8_t*>(p.kc)[o + base + 32] = kv_q_s(r2, p.kscale);
      } else {
        static_cast<bf16*>(p.kc)[o + base] = r1;
        static_cast<bf16*>(p.kc)[o + base + 32] = r2;
      }
    } else {
      bf16* dst = p.iq + (size_t)t * 512 + (u - 18) * 128;
      dst[base] = r1;
      dst[base + 32] = r2;
    }
    return;
  }
  if (d < 64) return;  // handled by the pair above
  val = ys[d];
  const bf16 vb = __float2bfloat16_rn(val);
  if (u < 16) {
    p.q[(size_t)t * 4096 + u * 256 + d] = p.fp8 ? __float2bfloat16_rn(kv_dq(kv_q(vb))) : vb;
  } else if (u < 18) {
    const size_t o = (size_t)pos * 512 + (u - 16) * 256 + d;
    if (p.fp8) static_cast<uint8_t*>(p.kc)[o] = kv_q_s(vb, p.kscale);
    else static_cast<bf16*>(p.kc)[o] = vb;
  } else {
    p.iq[(size_t)t * 512 + (u - 18) * 128 + d] = vb;
  }
}

// One block (128 threads) per compressed block b: mean of the 4 raw keys (fp32 sum / 4 -> bf16), RMSNorm (1 + w), rope at position 4b.
__global__ void __launch_bounds__(128) qsa_compress_kernel(const bf16* rawc, const bf16* ik_norm, const float* cs, int b0, float eps, bf16* ck) {
  __shared__ float red[32];
  __shared__ float ys[128];
  const int b = b0 + blockIdx.x, d = threadIdx.x;
  float sum = 0.f;
#pragma unroll
  for (int g = 0; g < 4; ++g) sum += b2f(rawc[(size_t)(b * 4 + g) * 128 + d]);
  const float x = bf16r(__fdiv_rn(sum, 4.0f));
  const float ss = block_sum<128>(x * x, red);
  const float r = rsqrtf(__fadd_rn(__fdiv_rn(ss, 128.f), eps));
  float y = __fmul_rn(x, r);
  y = __fadd_rn(y, __fmul_rn(y, b2f(ik_norm[d])));
  ys[d] = bf16r(y);
  __syncthreads();
  bf16* dst = ck + (size_t)b * 128;
  const int pos = 4 * b;
  if (d < 32) {
    const float x1 = ys[d], x2 = ys[d + 32];
    const float c = cs[(size_t)pos * 64 + d], s = cs[(size_t)pos * 64 + 32 + d];
    dst[d] = __float2bfloat16_rn(__fsub_rn(__fmul_rn(x1, c), __fmul_rn(x2, s)));
    dst[d + 32] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(x2, c), __fmul_rn(x1, s)));
  } else if (d >= 64) {
    dst[d] = __float2bfloat16_rn(ys[d]);
  }
}
}  // namespace

void pf_rope_table(int max_seq, float* cs, cudaStream_t s) {
  rope_table_kernel<<<(max_seq * 32 + 255) / 256, 256, 0, s>>>(max_seq, cs);
  CUDA_CHECK(cudaGetLastError());
}
void pf_qsa_prepare(const PfQsaPrep& p, cudaStream_t s) {
  if (p.T <= 0) return;
  qsa_prepare_kernel<<<dim3(p.T, 23), 256, 0, s>>>(p);
  CUDA_CHECK(cudaGetLastError());
}
void pf_qsa_compress(const bf16* rawc, const bf16* ik_norm, const float* rope_cs, int b0, int b1, float eps, bf16* ck, cudaStream_t s) {
  if (b1 <= b0) return;
  qsa_compress_kernel<<<b1 - b0, 128, 0, s>>>(rawc, ik_norm, rope_cs, b0, eps, ck);
  CUDA_CHECK(cudaGetLastError());
}
}  // namespace q4m
