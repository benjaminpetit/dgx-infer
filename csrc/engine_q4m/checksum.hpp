#pragma once
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

// Position-weighted word checksum used by the q4m weight loader to prove that the bytes in device memory equal the bytes in
// the safetensors file. sum_i w_i * (i % 1000003 + 1) over the little-endian u64 words w_i of the tensor (wrapping), plus the
// n % 8 tail bytes weighted by (j + 1). Host and device versions are bit-identical by construction.
namespace q4m {
uint64_t host_checksum(const void* p, size_t n);
// Adds the checksum of [d, d+n) into *slot (a zero-initialised u64 in device memory). Asynchronous on `s`.
void device_checksum(const void* d, size_t n, uint64_t* slot, cudaStream_t s);
}  // namespace q4m
