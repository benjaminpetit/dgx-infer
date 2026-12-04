// Fused T=1 Gated DeltaNet recurrence for qwen4_moe: 32 value heads (key head = h / 2),
// 128 x 128 fp32 state per head in the reference layout S[h][k][v].
// The state of a head is 64 KB: one CTA per head would leave 16 of the 48 SMs idle (the plan's perf trap), so the value dimension is split
// over two CTAs per head (64 columns each, 64 CTAs) and the key dimension over four thread groups inside the CTA (256 threads, 32 state
// elements per thread, coalesced 128 B per warp and k). The state rows are requested before anything else (PDL rule: only the kernel's
// own persistent state before griddepcontrol.wait).
// Numerics: per element exactly the reference gdn_rec_kernel (explicit fp32 ops, no fma); the two 128-long dot products over k are summed
// in four ordered 32-element groups instead of sequentially (the only difference).
#include "engine_q4m/fast.hpp"
#include "engine_q4m/fast_common.cuh"
#include "loader/common.hpp"

namespace q4m {
namespace {
constexpr int DK = 128;

__global__ void __launch_bounds__(256, 2) gdn_step_kernel(const GdnStepArgs a) {
  __shared__ float qs[DK], ks[DK];
  __shared__ float pr[8];
  __shared__ float xch[2][4][64];
  const int h = blockIdx.x >> 1, half = blockIdx.x & 1, kh = h >> 1;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int jl = tid & 63, kg = tid >> 6;

  float* Sg = a.S + (size_t)h * DK * 128 + half * 64 + jl;
  float st[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) st[i] = Sg[(size_t)(kg * 32 + i) * 128];
  const float A_log = a.A_log[h], dtb = a.dt_bias[h];

  pdl_wait();  // everything below reads the producers' outputs (conv_out, a, b)

  float x = 0.f;
  {  // warps 0-3 normalise q, warps 4-7 normalise k (block_sum<128> order per head half)
    const int d = tid & 127;
    x = ldbf(a.conv_out + (warp >= 4 ? 2048 : 0) + kh * DK + d);
    float v = x * x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) pr[warp] = v;
  }
  const float vr = ldbf(a.conv_out + 4096 + h * 128 + half * 64 + jl);
  const float av = __fadd_rn(ldbf(a.a + h), dtb);
  const float sp = av > 20.f ? av : log1pf(expf(av));
  const float g = __fmul_rn(-expf(A_log), sp);
  const float beta = sigmoidf_(ldbf(a.b + h));
  const float eg = expf(g);
  __syncthreads();
  {
    const bool isk = warp >= 4;
    const int d = tid & 127, base = isk ? 4 : 0;
    float ss = 0.f;
    ss += pr[base + 0];
    ss += pr[base + 1];
    ss += pr[base + 2];
    ss += pr[base + 3];
    const float r = rsqrtf(ss + 1e-6f);
    if (isk) ks[d] = __fmul_rn(x, r);
    else qs[d] = __fmul_rn(__fmul_rn(x, r), 0.08838834764831845f);
  }
  __syncthreads();
  pdl_trigger();

  float kv = 0.f;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    st[i] = __fmul_rn(st[i], eg);
    kv = __fadd_rn(kv, __fmul_rn(st[i], ks[kg * 32 + i]));
  }
  xch[0][kg][jl] = kv;
  __syncthreads();
  float kvt = 0.f;
#pragma unroll
  for (int q = 0; q < 4; ++q) kvt = __fadd_rn(kvt, xch[0][q][jl]);
  const float delta = __fmul_rn(__fsub_rn(vr, kvt), beta);
  float o = 0.f;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    st[i] = __fadd_rn(st[i], __fmul_rn(ks[kg * 32 + i], delta));
    o = __fadd_rn(o, __fmul_rn(st[i], qs[kg * 32 + i]));
  }
  xch[1][kg][jl] = o;
#pragma unroll
  for (int i = 0; i < 32; ++i) Sg[(size_t)(kg * 32 + i) * 128] = st[i];
  __syncthreads();
  if (kg == 0) {
    float ot = 0.f;
#pragma unroll
    for (int q = 0; q < 4; ++q) ot = __fadd_rn(ot, xch[1][q][jl]);
    a.core[h * 128 + half * 64 + jl] = __float2bfloat16_rn(ot);
  }
}
}  // namespace

void gdn_step(const GdnStepArgs& a, cudaStream_t s) { launch_pdl(gdn_step_kernel, dim3(2 * GDN_NV), dim3(256), 0, s, a); }

void gdn_rec_seq(const bf16* conv, const bf16* aa, const bf16* bb, const float* A_log, const float* dt_bias, float* S, int T, bf16* core,
                 cudaStream_t s) {
  for (int t = 0; t < T; ++t) {
    GdnStepArgs a{conv + (size_t)t * GDN_C, bb + (size_t)t * GDN_NV, aa + (size_t)t * GDN_NV, A_log, dt_bias, S, core + (size_t)t * 4096};
    // review 4 (C4): step t + 1 loads the state that step t stores: a plain launch (no programmatic overlap), the kernel reads S before its pdl_wait
    gdn_step_kernel<<<dim3(2 * GDN_NV), dim3(256), 0, s>>>(a);
    CUDA_CHECK(cudaGetLastError());
  }
}

}  // namespace q4m
