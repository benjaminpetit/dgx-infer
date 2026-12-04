// q4m skeleton translation unit: pulls in the dimension-free device headers copied from csrc/engine (dequant.cuh, quant.cuh,
// mma_sm121.cuh, pdl.cuh, kv_fp8.cuh) so that they are compiled with the q4m toolchain from Q1 on, and holds the one
// device probe the loader tests use. The dimension-bound kernels (fast_*, pf_*, ops_*) are copied and specialised in Q2+.
#include "engine_q4m/dequant.cuh"
#include "engine_q4m/kv_fp8.cuh"
#include "engine_q4m/mma_sm121.cuh"
#include "engine_q4m/pdl.cuh"
#include "engine_q4m/quant.cuh"

namespace q4m {

// Decodes `n` PLE FP8 table bytes with the q4m class-level rule: bf16(bf16(e4m3 -> bf16) * bf16(weight_scale)), one multiply.
__global__ void ple_fp8_decode_probe(const uint8_t* __restrict__ rows, int n, float scale_bf16_as_f32, __nv_bfloat16* out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  __nv_bfloat16 v = __float2bfloat16(e4m3_to_f32(rows[i]));
  out[i] = __float2bfloat16(__bfloat162float(v) * scale_bf16_as_f32);
}

void ple_fp8_decode(const uint8_t* rows, int n, float scale, __nv_bfloat16* out, cudaStream_t s) {
  ple_fp8_decode_probe<<<(n + 255) / 256, 256, 0, s>>>(rows, n, scale, out);
}

}  // namespace q4m
