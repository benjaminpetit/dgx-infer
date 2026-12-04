// q4m PLE reference ops: FP8 table rows (E4M3 x scalar BF16 scale), gate and the dilation-3 depthwise conv.
#include "engine_q4m/dequant.cuh"
#include "engine_q4m/ops.hpp"
#include "loader/common.hpp"

namespace q4m {
namespace {
__device__ __forceinline__ float b2f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ bf16 f2b(float x) { return __float2bfloat16_rn(x); }

// out[n][128] = bf16( bf16(e4m3) * bf16(weight_scale) ); one block of 128 threads per row (16 rows per token)
__global__ void ple_lookup_kernel(const uint8_t* table, const int64_t* gid, float scale, bf16* out) {
  const int n = blockIdx.x, d = threadIdx.x;
  const int64_t id = gid[n];
  const float v = bf16r(e4m3_to_f32(table[(size_t)id * 128 + d]));
  out[(size_t)n * 128 + d] = f2b(__fmul_rn(v, scale));
}

// g = <key_n, q_n> / sqrt(H) per (token, stream); g = sign(g) sqrt(max(|g|, 1e-6)); gv = bf16(sigmoid(g) * value)
__global__ void __launch_bounds__(256) ple_gate_kernel(const bf16* key_n, const bf16* q_n, const bf16* value, bf16* gv) {
  __shared__ float red[32];
  const int t = blockIdx.x / S, s = blockIdx.x % S;
  float d = 0.f;
  for (int i = threadIdx.x; i < H; i += 256) d += __fmul_rn(b2f(key_n[(size_t)t * H4 + s * H + i]), b2f(q_n[(size_t)t * H4 + s * H + i]));
  d = block_sum<256>(d, red);
  float g = __fdiv_rn(d, 45.254833995939045f);
  const float sign = g > 0.f ? 1.f : (g < 0.f ? -1.f : 0.f);
  g = __fmul_rn(sqrtf(fmaxf(fabsf(g), 1e-6f)), sign);
  const float sg = sigmoidf_(g);
  for (int i = threadIdx.x; i < H; i += 256) gv[(size_t)t * H4 + s * H + i] = f2b(__fmul_rn(sg, b2f(value[(size_t)t * H + i])));
}

// seq = [hist(9); gvn(T)], dilation 3, kernel 4: out_t = sum_k seq[t + 3k] * w[c][k] (each product rounded to bf16)
__global__ void ple_conv_kernel(const bf16* gv, const bf16* gvn, const bf16* hist, const bf16* w, const bf16* X, int T, bf16* out_delta, bf16* Xo) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int t = blockIdx.y;
  if (c >= H4) return;
  float acc = 0.f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = t + 3 * k;
    const bf16 v = i < 9 ? hist[(size_t)i * H4 + c] : gvn[(size_t)(i - 9) * H4 + c];
    acc += bf16r(__fmul_rn(b2f(v), b2f(w[(size_t)c * 4 + k])));
  }
  const float cv = bf16r(siluf_(acc));
  const float od = bf16r(__fadd_rn(b2f(gv[(size_t)t * H4 + c]), cv));
  out_delta[(size_t)t * H4 + c] = f2b(od);
  Xo[(size_t)t * H4 + c] = f2b(__fadd_rn(b2f(X[(size_t)t * H4 + c]), od));
}
__global__ void ple_hist_kernel(const bf16* gvn, const bf16* hist, int T, bf16* nh) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= H4) return;
  for (int i = 0; i < 9; ++i) {
    const int j = T + i;
    nh[(size_t)i * H4 + c] = j < 9 ? hist[(size_t)j * H4 + c] : gvn[(size_t)(j - 9) * H4 + c];
  }
}
}  // namespace

void ple_lookup(const uint8_t* table, const int64_t* gid, int n, float scale, bf16* out) {
  ple_lookup_kernel<<<n, 128>>>(table, gid, scale, out);
  CUDA_CHECK(cudaGetLastError());
}
void ple_gate(const bf16* key_n, const bf16* q_n, const bf16* value, int T, bf16* gv) {
  ple_gate_kernel<<<T * S, 256>>>(key_n, q_n, value, gv);
  CUDA_CHECK(cudaGetLastError());
}
void ple_conv(const bf16* gv, const bf16* gvn, const bf16* hist, const bf16* w, const bf16* X, int T, bf16* out_delta, bf16* Xo, bf16* new_hist) {
  ple_conv_kernel<<<dim3(H4 / 256, T), 256>>>(gv, gvn, hist, w, X, T, out_delta, Xo);
  CUDA_CHECK(cudaGetLastError());
  ple_hist_kernel<<<H4 / 256, 256>>>(gvn, hist, T, new_hist);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace q4m
