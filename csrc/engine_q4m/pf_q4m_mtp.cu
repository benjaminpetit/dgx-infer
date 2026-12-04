// Q8: K / V / raw indexer key store of the drafter prefill. The arithmetic is that of qsa_prepare_kernel (pf_q4m_misc.cu), restricted to the units the
// drafter's later steps read (k heads and the v / raw-key unit); the q heads, the gate and the indexer q heads of the prefill rows are not needed.
#include "engine_q4m/dequant.cuh"
#include "engine_q4m/kv_fp8.cuh"
#include "engine_q4m/pf_q4m_mtp.hpp"
#include "loader/common.hpp"

namespace q4m {
namespace {
__device__ __forceinline__ float b2f(bf16 x) { return __bfloat162float(x); }

// grid (T, 3): unit 0 / 1 = k head, unit 2 = v + raw indexer key.
__global__ void __launch_bounds__(256) mtp_kv_prepare_kernel(PfMtpKv p) {
  __shared__ float red[32];
  __shared__ float ys[256];
  const int t = blockIdx.x, u = blockIdx.y, d = threadIdx.x;
  const int pos = p.pos0 + t;
  const bf16* row = p.kvi + (size_t)t * p.ld;
  if (u == 2) {
    for (int i = d; i < 512; i += 256) {
      const bf16 v = row[512 + i];
      if (p.fp8) static_cast<uint8_t*>(p.vc)[(size_t)pos * 512 + i] = kv_q_s(v, p.vscale);
      else static_cast<bf16*>(p.vc)[(size_t)pos * 512 + i] = v;
    }
    if (d < 128) p.rawc[(size_t)pos * 128 + d] = row[1024 + 512 + d];
    return;
  }
  const bf16* src = row + u * 256;
  const float x = b2f(src[d]);
  const float ss = block_sum<256>(x * x, red);
  const float r = rsqrtf(__fadd_rn(__fdiv_rn(ss, 256.f), p.eps));
  float y = __fmul_rn(x, r);
  y = __fadd_rn(y, __fmul_rn(y, b2f(p.k_norm[d])));
  ys[d] = bf16r(y);
  __syncthreads();
  const size_t o = (size_t)pos * 512 + u * 256;
  if (d < 32) {  // neox rope on the first 64 dims: pairs (d, d + 32)
    const float x1 = ys[d], x2 = ys[d + 32];
    const float c = p.rope_cs[(size_t)pos * 64 + d], s = p.rope_cs[(size_t)pos * 64 + 32 + d];
    const bf16 r1 = __float2bfloat16_rn(__fsub_rn(__fmul_rn(x1, c), __fmul_rn(x2, s)));
    const bf16 r2 = __float2bfloat16_rn(__fadd_rn(__fmul_rn(x2, c), __fmul_rn(x1, s)));
    if (p.fp8) {
      static_cast<uint8_t*>(p.kc)[o + d] = kv_q_s(r1, p.kscale);
      static_cast<uint8_t*>(p.kc)[o + d + 32] = kv_q_s(r2, p.kscale);
    } else {
      static_cast<bf16*>(p.kc)[o + d] = r1;
      static_cast<bf16*>(p.kc)[o + d + 32] = r2;
    }
    return;
  }
  if (d < 64) return;
  const bf16 vb = __float2bfloat16_rn(ys[d]);
  if (p.fp8) static_cast<uint8_t*>(p.kc)[o + d] = kv_q_s(vb, p.kscale);
  else static_cast<bf16*>(p.kc)[o + d] = vb;
}
}  // namespace

void pf_mtp_kv_prepare(const PfMtpKv& p, cudaStream_t s) {
  if (p.T <= 0) return;
  mtp_kv_prepare_kernel<<<dim3(p.T, 3), 256, 0, s>>>(p);
  CUDA_CHECK(cudaGetLastError());
}
}  // namespace q4m
