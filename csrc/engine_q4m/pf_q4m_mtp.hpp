#pragma once
// Q8 fast drafter (MTP) prefill: kernel API. The prefill of the drafter only has to produce the state the later drafter steps read: K, V and the
// raw indexer keys of the MTP layer (the compressed keys are rebuilt from the raw keys by ck_build). See pf_q4m_mtp.cpp.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace q4m {
using bf16 = __nv_bfloat16;
struct PfMtpKv {
  const __nv_bfloat16* kvi;  // [T][ld]: k [0,512) | v [512,1024) | indexer [1024,1664) (512 q columns, then the 128-wide raw key)
  int ld;
  const __nv_bfloat16* k_norm;  // bf16[256]
  const float* rope_cs;         // f32 [max_seq][64]
  int pos0, T;
  float eps;
  bool fp8;
  float kscale, vscale;
  void *kc, *vc;
  __nv_bfloat16* rawc;
};
// k_norm (1 + w) + neox rope + K store (bf16 or e4m3), V store, raw indexer key store; the arithmetic of qsa_prepare_kernel (units 16 / 17 / 22).
void pf_mtp_kv_prepare(const PfMtpKv&, cudaStream_t);
}  // namespace q4m
