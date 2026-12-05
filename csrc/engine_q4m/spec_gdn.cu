// Multi-row Gated DeltaNet for the verify pass (copy of fast_gdn.cu): the same two-CTAs-per-head kernel, with the state kept in registers across
// T sequential rows (one state read, one write) and a device parity that selects the input / output state buffer, so a partly accepted
// cycle replays only the accepted rows from the untouched input state. Per row the arithmetic is gdn_step_kernel's.
#include <algorithm>

#include "engine_q4m/fast_common.cuh"
#include "engine_q4m/spec.hpp"

namespace q4m {
namespace {
constexpr int DK = 128;

__device__ __forceinline__ void rgdn_rec_body(const RGdnArgs& a) {
  __shared__ float qs[DK], ks[DK];
  __shared__ float pr[8];
  __shared__ float xch[2][4][64];
  const int h = blockIdx.x >> 1, half = blockIdx.x & 1, kh = h >> 1;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int jl = tid & 63, kg = tid >> 6;

  const int par = a.par ? *a.par : 0;  // written by the previous cycle's commit (a kernel of an earlier graph launch)
  const float* Sin = par ? a.Sb : a.Sa;
  float* Sout = par ? a.Sa : a.Sb;
  const size_t so = (size_t)h * DK * 128 + half * 64 + jl;
  float st[32];
  if (!a.nrow) {  // verify: the state (this kernel's own persistent data) is requested before the producers finish
#pragma unroll
    for (int i = 0; i < 32; ++i) st[i] = Sin[so + (size_t)(kg * 32 + i) * 128];
  }
  const float A_log = a.A_log[h], dtb = a.dt_bias[h];

  pdl_wait();
  int nr = a.T;
  if (a.nrow) {  // replay after a partial accept: only if fewer than T rows were committed (otherwise Sout already holds the full result)
    nr = max(*a.nrow, 0);
    if (nr >= a.T) return;
#pragma unroll
    for (int i = 0; i < 32; ++i) st[i] = Sin[so + (size_t)(kg * 32 + i) * 128];
  }

  for (int t = 0; t < nr; ++t) {
    const bf16* conv = a.conv_out + (size_t)t * 8192;
    float x = 0.f;
    {
      const int d = tid & 127;
      x = ldbf(conv + (warp >= 4 ? 2048 : 0) + kh * DK + d);
      float v = x * x;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) pr[warp] = v;
    }
    const float vr = ldbf(conv + 4096 + h * 128 + half * 64 + jl);
    const float av = __fadd_rn(ldbf(a.ba + (size_t)t * 64 + 32 + h), dtb);
    const float sp = av > 20.f ? av : log1pf(expf(av));
    const float g = __fmul_rn(-expf(A_log), sp);
    const float beta = sigmoidf_(ldbf(a.ba + (size_t)t * 64 + h));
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
    if (t == 0) pdl_trigger();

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
    __syncthreads();
    if (kg == 0) {
      float ot = 0.f;
#pragma unroll
      for (int q = 0; q < 4; ++q) ot = __fadd_rn(ot, xch[1][q][jl]);
      a.core[(size_t)t * 4096 + h * 128 + half * 64 + jl] = __float2bfloat16_rn(ot);
    }
    __syncthreads();  // xch / pr / qs / ks are reused by the next row
  }
  if (nr == 0) pdl_trigger();
#pragma unroll
  for (int i = 0; i < 32; ++i) Sout[so + (size_t)(kg * 32 + i) * 128] = st[i];
}

__global__ void __launch_bounds__(256, 2) rgdn_rec_kernel(const RGdnArgs a) { rgdn_rec_body(a); }
__global__ void __launch_bounds__(256, 2) rgdn_rec_batch_kernel(const RGdnBatch b) { rgdn_rec_body(b.a[blockIdx.y]); }

// conv rows: window x_{t-3..t} of the sequence [hist0, hist1, hist2, qkv_0 ..]; taps products rounded to bf16, summed in tap order, silu
__device__ __forceinline__ void rgdn_conv_body(const RConvArgs& a) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  const int t = blockIdx.y;
  pdl_wait();
  if (n >= 8192 || t >= a.T) return;
  float cw[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) cw[k] = ldbf(a.conv_w + (size_t)n * 4 + k);
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int j = t + k;  // index into [hist0, hist1, hist2, qkv_0, ...]
    const float v = j < 3 ? ldbf(a.hist + (size_t)j * 8192 + n) : ldbf(a.qkv + (size_t)(j - 3) * 8192 + n);
    s += bf16r(__fmul_rn(v, cw[k]));
  }
  a.conv_out[(size_t)t * 8192 + n] = __float2bfloat16_rn(siluf_(s));
}
__global__ void rgdn_conv_kernel(const RConvArgs a) { rgdn_conv_body(a); }
__global__ void rgdn_conv_batch_kernel(const RConvBatch b) { rgdn_conv_body(b.a[blockIdx.z]); }
}  // namespace

void rgdn_rec(const RGdnArgs& a, cudaStream_t s) { launch_pdl(rgdn_rec_kernel, dim3(2 * GDN_NV), dim3(256), 0, s, a); }
void rgdn_conv(const RConvArgs& a, cudaStream_t s) { launch_pdl(rgdn_conv_kernel, dim3(8192 / 256, a.T), dim3(256), 0, s, a); }
void rgdn_rec_b(const RGdnBatch& b, cudaStream_t s) { launch_pdl(rgdn_rec_batch_kernel, dim3(2 * GDN_NV, b.n), dim3(256), 0, s, b); }
void rgdn_conv_b(const RConvBatch& b, cudaStream_t s) {
  int tmax = 1;
  for (int i = 0; i < b.n; ++i) tmax = std::max(tmax, b.a[i].T);
  launch_pdl(rgdn_conv_batch_kernel, dim3(8192 / 256, tmax, b.n), dim3(256), 0, s, b);
}

}  // namespace q4m
