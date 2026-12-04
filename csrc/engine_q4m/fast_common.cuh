#pragma once
// Device helpers shared by the q4m fast-decode kernels (the NVFP4 chunk dot takes the
// reference's code formulation; weight_scale_2 and the activation input scale are applied by the caller through `alpha`).
#include "engine_q4m/dequant.cuh"
#include "engine_q4m/kv_fp8.cuh"
#include "engine_q4m/ops.hpp"
#include "engine_q4m/pdl.cuh"
#include "engine_q4m/quant.cuh"

namespace q4m {

__device__ __forceinline__ uint4 ldg16(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint32_t ldg_u16(const void* p) {
  unsigned short r;
  asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(r) : "l"(p));
  return r;
}
__device__ __forceinline__ uint32_t ldg_u8(const void* p) { return __ldg(reinterpret_cast<const unsigned char*>(p)); }

__device__ __forceinline__ float b2f_(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ bf16 f2b_(float x) { return __float2bfloat16_rn(x); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// Four e4m3 bytes (little-endian in w) -> f32 (exact).
__device__ __forceinline__ void e4m3x4(uint32_t w, float* f) {
  __half2_raw lo = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w & 0xffffu), __NV_E4M3);
  __half2_raw hi = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w >> 16), __NV_E4M3);
  float2 a = __half22float2(*reinterpret_cast<__half2*>(&lo));
  float2 b = __half22float2(*reinterpret_cast<__half2*>(&hi));
  f[0] = a.x;
  f[1] = a.y;
  f[2] = b.x;
  f[3] = b.y;
}

// Padded smem activation row: +4 floats per 32 elements (conflict-free float4 reads).
__device__ __forceinline__ int padk(int k) { return k + (k >> 5) * 4; }

__device__ __forceinline__ void bf16x8_to_f32(const uint4& w, float* f) {
  const uint32_t u[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    f[2 * j] = __uint_as_float(u[j] << 16);
    f[2 * j + 1] = __uint_as_float(u[j] & 0xffff0000u);
  }
}

// 32 k of NVFP4 weights (16 B, low nibble = even k) against smem activations xp[0..31] (already decoded floats); sc2 = two e4m3 scale
// bytes (one per 16 k). w = e2m1 * e4m3(sc) (exact); acc = fma(x, w, acc) in k order. No weight_scale_2 (the caller's alpha).
__device__ __forceinline__ float dot_nvfp4_chunk(uint4 w, uint32_t sc2, const float* xp, float acc, int sw = 0) {
  const float s[2] = {e4m3_to_f32((uint8_t)(sc2 & 0xff)), e4m3_to_f32((uint8_t)(sc2 >> 8))};
  const uint32_t words[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
  for (int wi = 0; wi < 4; ++wi) {
    const float sc = s[wi >> 1];
    const float4 xa = *reinterpret_cast<const float4*>(xp + 4 * ((2 * wi) ^ sw));
    const float4 xb = *reinterpret_cast<const float4*>(xp + 4 * ((2 * wi + 1) ^ sw));
    const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
    for (int j = 0; j < 8; ++j) acc = fmaf(xv[j], e2m1_fast((words[wi] >> (4 * j)) & 15u) * sc, acc);
  }
  return acc;
}

// 16 k of MXFP8 weights (16 B) with block scale factor pw = 2^(s-127) against smem activations xp[0..15].
__device__ __forceinline__ float dot_mxfp8_chunk(uint4 w, float pw, const float* xp, float acc) {
  const uint32_t words[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
  for (int wi = 0; wi < 4; ++wi) {
    float f[4];
    e4m3x4(words[wi], f);
    const float4 xa = *reinterpret_cast<const float4*>(xp + 4 * wi);
    acc = fmaf(xa.x, f[0] * pw, acc);
    acc = fmaf(xa.y, f[1] * pw, acc);
    acc = fmaf(xa.z, f[2] * pw, acc);
    acc = fmaf(xa.w, f[3] * pw, acc);
  }
  return acc;
}

// 8 k of BF16 weights (16 B) against 8 smem floats.
__device__ __forceinline__ float dot_bf16_chunk(uint4 w, const float* xp, float acc) {
  float f[8];
  bf16x8_to_f32(w, f);
  const float4 xa = *reinterpret_cast<const float4*>(xp);
  const float4 xb = *reinterpret_cast<const float4*>(xp + 4);
  acc = fmaf(xa.x, f[0], acc);
  acc = fmaf(xa.y, f[1], acc);
  acc = fmaf(xa.z, f[2], acc);
  acc = fmaf(xa.w, f[3], acc);
  acc = fmaf(xb.x, f[4], acc);
  acc = fmaf(xb.y, f[5], acc);
  acc = fmaf(xb.z, f[6], acc);
  acc = fmaf(xb.w, f[7], acc);
  return acc;
}

// Neox rope of the first ROT=64 dims at position pos, applied to bf16 values in place in smem-resident floats: the reference rope_kernel
// (bf16 inputs, explicit fp32 ops, bf16 outputs). i in [0, 32).
__device__ __forceinline__ void rope_pair(float x1, float x2, int i, int pos, bf16& o1, bf16& o2) {
  const float inv = 1.0f / powf(1.0e7f, (float)(2 * i) / (float)ROT);
  const float fr = (float)pos * inv;
  const float c = cosf(fr), s = sinf(fr);
  o1 = f2b_(__fsub_rn(__fmul_rn(x1, c), __fmul_rn(x2, s)));
  o2 = f2b_(__fadd_rn(__fmul_rn(x2, c), __fmul_rn(x1, s)));
}

}  // namespace q4m
