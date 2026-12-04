#pragma once
// Activation quantisers shared by the reference kernels (ops_misc.cu) and the fast-decode kernels. These are the
// ONLY implementations: the fast path must produce bit-identical quantised activations.
// Plain IEEE arithmetic; no fast-math, no ftz (except the explicit rcp.approx.ftz that mirrors vLLM's NVFP4 quant).
#include <cfloat>

#include "engine_q4m/dequant.cuh"

__device__ __forceinline__ float rcp_approx(float a) {
  float b;
  asm volatile("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(b) : "f"(a));
  return b;
}

__device__ __forceinline__ float cast_to_fp4(float x) {
  float sgn = x > 0.f ? 1.f : (x < 0.f ? -1.f : 0.f);
  float a = fabsf(x), r;
  if (a <= 0.25f) r = 0.f;
  else if (a < 0.75f) r = 0.5f;
  else if (a <= 1.25f) r = 1.0f;
  else if (a < 1.75f) r = 1.5f;
  else if (a <= 2.5f) r = 2.0f;
  else if (a < 3.5f) r = 3.0f;
  else if (a <= 5.0f) r = 4.0f;
  else r = 6.0f;
  return r * sgn;
}

// vLLM _mxfp8_e4m3_quantize_torch + dequant, one 32-element block per (full) warp, one element per lane.
// All 32 lanes must call. Returns the dequantised value (fp32; the reference rounds it to bf16, which is exact);
// q = e4m3 byte, sbyte = ue8m0 block scale byte.
__device__ __forceinline__ float mxfp8_quant_lane(float v, uint8_t& q, uint8_t& sbyte) {
  float amax = fabsf(v);
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  amax = fmaxf(amax, FLT_MIN);
  float sb = ceilf(log2f(amax / 448.0f)) + 127.0f;
  sb = fminf(fmaxf(sb, 0.f), 254.f);
  float descale = ldexpf(1.0f, (int)sb - 127);
  float xs = v / descale;
  __nv_fp8_storage_t qq = __nv_cvt_float_to_fp8(xs, __NV_SATFINITE, __NV_E4M3);
  __half_raw hr = __nv_cvt_fp8_to_halfraw(qq, __NV_E4M3);
  q = (uint8_t)qq;
  sbyte = (uint8_t)(int)sb;
  return __half2float(*reinterpret_cast<__half*>(&hr)) * descale;
}

// Shared core of the NVFP4 group quantisers: block scale byte (e4m3), the multiplier applied to the values before the
// e2m1 rounding, and the dequantisation block scale. gs = 1/input_scale (IEEE division by the caller).
__device__ __forceinline__ void nvfp4_group_core(const float* v, float gs, uint8_t& sbyte, float& output_scale,
                                                 float& blockscale) {
  float vmax = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) vmax = fmaxf(vmax, fabsf(v[i]));
  // Mirrors vLLM csrc/quantization/fp4/nvfp4_utils.cuh (cvt_warp_fp16_to_fp4): rcp.approx.ftz reciprocals.
  float scale = gs * (vmax * rcp_approx(6.0f));
  scale = fminf(fmaxf(scale, -448.f), 448.f);
  __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(scale, __NV_SATFINITE, __NV_E4M3);
  sbyte = (uint8_t)q;
  __half_raw hr = __nv_cvt_fp8_to_halfraw(q, __NV_E4M3);
  scale = __half2float(*reinterpret_cast<__half*>(&hr));
  output_scale = scale != 0.f ? rcp_approx(scale * rcp_approx(gs)) : 0.f;
  blockscale = scale / gs;
}

// vLLM ref_nvfp4_quant + dequant for one 16-element group (one thread): out[i] = fp4(v[i]) * blockscale, fp32.
// gs = 1/input_scale (IEEE division by the caller).
__device__ __forceinline__ void nvfp4_quant_group(const float* v, float gs, float* out) {
  uint8_t sbyte;
  float output_scale, blockscale;
  nvfp4_group_core(v, gs, sbyte, output_scale, blockscale);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    float sx = fminf(fmaxf(v[i] * output_scale, -6.f), 6.f);
    out[i] = cast_to_fp4(sx) * blockscale;
  }
}

// e2m1 nibble -> f32 without a table: place the 3 magnitude bits at fp32 exponent-low/mantissa-top and rescale by
// 2^126 (subnormal arithmetic is exact; the build never uses ftz). Equal to kE2M1[nib&7] with the sign applied.
__device__ __forceinline__ float e2m1_fast(uint32_t nib) {
  return __uint_as_float(((nib & 7u) << 22) | ((nib & 8u) << 28)) * 0x1p126f;
}

// 2^(s-127) as ldexpf(1, s-127) computes it, for the ue8m0 scale byte s (s >= 1 is a plain exponent field).
__device__ __forceinline__ float ue8m0_pow2(uint32_t s) {
  return s ? __uint_as_float(s << 23) : ldexpf(1.0f, -127);
}

// 4g load-time quantisers. e2m1 code (sign in bit 3) of x by round-to-nearest-even onto {0, .5, 1, 1.5, 2, 3, 4, 6}:
// the same decision thresholds as cast_to_fp4 above (ties go to the even mantissa), returning the nibble instead of
// the value. Magnitudes beyond 6 saturate; a value that rounds to zero is +0.
__device__ __forceinline__ uint32_t e2m1_code_rne(float x) {
  const float a = fabsf(x);
  uint32_t c;
  if (a <= 0.25f) c = 0;
  else if (a < 0.75f) c = 1;
  else if (a <= 1.25f) c = 2;
  else if (a < 1.75f) c = 3;
  else if (a <= 2.5f) c = 4;
  else if (a < 3.5f) c = 5;
  else if (a <= 5.0f) c = 6;
  else c = 7;
  return (x < 0.f && c) ? (c | 8u) : c;
}

// Prefill (5b): the same group quantiser emitting the packed e2m1 codes (low nibble = even index, 8 bytes in two words)
// and the e4m3 block-scale byte instead of the dequantised values. Codes decode (e2m1_to_f32) to exactly
// cast_to_fp4(sx), so code * e4m3(sbyte) / gs == the nvfp4_quant_group output.
__device__ __forceinline__ void nvfp4_quant_group_codes(const float* v, float gs, uint32_t packed[2], uint8_t& sbyte) {
  float output_scale, blockscale;
  nvfp4_group_core(v, gs, sbyte, output_scale, blockscale);
  uint32_t lo = 0, hi = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float sx0 = fminf(fmaxf(v[2 * i] * output_scale, -6.f), 6.f);
    float sx1 = fminf(fmaxf(v[2 * i + 1] * output_scale, -6.f), 6.f);
    const uint32_t byte = e2m1_code_rne(sx0) | (e2m1_code_rne(sx1) << 4);
    if (i < 4) lo |= byte << (8 * i);
    else hi |= byte << (8 * (i - 4));
  }
  packed[0] = lo;
  packed[1] = hi;
}
