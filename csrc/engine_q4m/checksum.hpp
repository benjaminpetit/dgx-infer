#pragma once
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

// Position-weighted word checksum used by the q4m weight loader to prove that the bytes in device memory equal the bytes in
// the safetensors file. sum_i w_i * pos_weight(i) (pos_weight(i) = ((i + 1) * 0x9E3779B97F4A7C15) | 1, review fixes L2; was i % 1000003 + 1) over the little-endian u64 words w_i of the tensor (wrapping), plus the
// n % 8 tail bytes weighted by (j + 1). Host and device versions are bit-identical by construction.
namespace q4m {
uint64_t host_checksum(const void* p, size_t n);
// Adds the checksum of [d, d+n) into *slot (a zero-initialised u64 in device memory). Asynchronous on `s`.
void device_checksum(const void* d, size_t n, uint64_t* slot, cudaStream_t s);
// ---- review fixes (M1): test seam of the fatal-error latch. Launches a kernel that writes through an invalid address and synchronises: a sticky
// CUDA error (illegal address) that poisons the context, exactly what the Runner's latch must detect. Only reachable through Runner control job 2,
// which the Runner refuses unless DGXI_Q4M_FAULT_INJECT=1.
void fault_inject_illegal_address();
}  // namespace q4m
