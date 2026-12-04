#pragma once
// The FP8 E4M3 k / v cache format (EngineOpts.kv_fmt 1).
//
// vLLM's `kv_cache_dtype fp8` semantics for this model (qsa.py,
// ops/qsa_prepare.py `_to_dst_dtype`, ops/qsa.py; the checkpoint has no k / v scale tensors and
// `kv_cache_quant_algo` null, so `_k_scale_float` = `_v_scale_float` = 1.0 from `set_default_quant_scales`):
//   store: the head value rounded to bf16 (exactly as the bf16 cache), then fp32 / 1.0, then e4m3fn by Triton's
//          fp32 -> fp8e4nv cast (cvt.rn.satfinite: round to nearest even, saturate to +-448);
//   load:  e4m3 -> bf16 / fp16 is exact, and the attention inner products run as before.
// So the FP8 cache equals the bf16 cache passed through kv_q, and every attention kernel run on an FP8 cache gives the
// bits it gives on a bf16 cache holding kv_dq(kv_q(x)) (checked by Ops.kv_fp8_synth).
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

// ---- q4m addition (qwen4_moe, docs/qwen4_results.md 1.3): real per-layer k / v scales.
// Store: bf16 head value, fp32 IEEE division by the scale, e4m3 RN satfinite. The attention kernel does not dequantise by the scale:
// it multiplies the softmax scale by k_scale and the PV result by v_scale. Q is rounded to e4m3 with scale 1 (kv_q).
__device__ __forceinline__ uint8_t kv_q_s(__nv_bfloat16 x, float scale) {
  return (uint8_t)__nv_cvt_float_to_fp8(__fdiv_rn(__bfloat162float(x), scale), __NV_SATFINITE, __NV_E4M3);
}

// bf16 -> e4m3 byte (RN, satfinite; scale 1).
__device__ __forceinline__ uint8_t kv_q(__nv_bfloat16 x) {
  return (uint8_t)__nv_cvt_float_to_fp8(__bfloat162float(x), __NV_SATFINITE, __NV_E4M3);
}
// e4m3 byte -> f32 (exact).
__device__ __forceinline__ float kv_dq(uint8_t b) {
  __half_raw h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3);
  return __half2float(__half(h));
}
// Two e4m3 bytes (low byte = first element) -> f32 x2 (exact).
__device__ __forceinline__ float2 kv_dq2(uint32_t w16) {
  __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w16 & 0xffffu), __NV_E4M3);
  return __half22float2(*reinterpret_cast<__half2*>(&h));
}
// Eight e4m3 bytes (uint2, little endian) -> eight bf16 packed in a uint4 (exact), the bf16 cache's 16-byte chunk.
__device__ __forceinline__ uint4 kv_dq8_bf16(uint2 w) {
  const uint32_t u[2] = {w.x, w.y};
  uint32_t o[4];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float2 f = kv_dq2(u[i] >> (16 * j));
      __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
      o[2 * i + j] = *reinterpret_cast<uint32_t*>(&b);
    }
  }
  return make_uint4(o[0], o[1], o[2], o[3]);
}
