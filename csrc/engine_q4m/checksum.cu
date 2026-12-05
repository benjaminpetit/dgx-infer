#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "engine_q4m/checksum.hpp"

namespace q4m {
namespace {
// review fixes (L2): the weight of word i used to be (i % 1000003) + 1, so words 8 MB apart were interchangeable. Now a distinct odd 64-bit
// multiplier per word (one multiply): swapping or moving words anywhere changes the sum unless the difference vanishes mod 2^64.
__host__ __device__ inline uint64_t pos_weight(uint64_t i) { return ((i + 1) * 0x9E3779B97F4A7C15ULL) | 1ULL; }

__global__ void checksum_kernel(const uint8_t* __restrict__ p, size_t words, size_t n, uint64_t* slot) {
  uint64_t acc = 0;
  const uint64_t* w = reinterpret_cast<const uint64_t*>(p);
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < words; i += (size_t)gridDim.x * blockDim.x)
    acc += w[i] * pos_weight(i);
  if (blockIdx.x == 0 && threadIdx.x == 0)
    for (size_t j = 0; j < (n & 7); ++j) acc += (uint64_t)p[words * 8 + j] * (uint64_t)(j + 1);
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
  __shared__ uint64_t part[32];
  if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = acc;
  __syncthreads();
  if (threadIdx.x < 32) {
    uint64_t v = threadIdx.x < (blockDim.x >> 5) ? part[threadIdx.x] : 0;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if (threadIdx.x == 0) atomicAdd(reinterpret_cast<unsigned long long*>(slot), (unsigned long long)v);
  }
}

uint64_t host_range(const uint8_t* p, size_t w0, size_t w1) {
  uint64_t acc = 0;
  for (size_t i = w0; i < w1; ++i) {
    uint64_t w;
    std::memcpy(&w, p + i * 8, 8);
    acc += w * pos_weight(i);
  }
  return acc;
}
}  // namespace

uint64_t host_checksum(const void* ptr, size_t n) {
  const uint8_t* p = static_cast<const uint8_t*>(ptr);
  size_t words = n / 8;
  uint64_t acc = 0;
  if (words < (1u << 20)) {
    acc = host_range(p, 0, words);
  } else {
    unsigned nt = std::min(8u, std::max(1u, std::thread::hardware_concurrency()));
    std::vector<uint64_t> part(nt, 0);
    std::vector<std::thread> th;
    for (unsigned t = 0; t < nt; ++t)
      th.emplace_back([&, t] { part[t] = host_range(p, words * t / nt, words * (t + 1) / nt); });
    for (auto& x : th) x.join();
    for (auto v : part) acc += v;
  }
  for (size_t j = 0; j < (n & 7); ++j) acc += (uint64_t)p[words * 8 + j] * (uint64_t)(j + 1);
  return acc;
}

void device_checksum(const void* d, size_t n, uint64_t* slot, cudaStream_t s) {
  size_t words = n / 8;
  int blocks = (int)std::min<size_t>(1024, std::max<size_t>(1, (words + 255) / 256));
  // the u64 loads need 8-byte alignment: every q4m destination offset is a multiple of 8 (static_asserted in weights.cpp use)
  checksum_kernel<<<blocks, 256, 0, s>>>(static_cast<const uint8_t*>(d), words, n, slot);
}

}  // namespace q4m

// ---- review fixes (M1): sticky-error injection (see checksum.hpp)
namespace q4m {
namespace {
__global__ void fault_kernel(volatile int* p) { *p = 1; }
}  // namespace
void fault_inject_illegal_address() {
  fault_kernel<<<1, 1>>>(reinterpret_cast<volatile int*>(0x10));
  const cudaError_t e = cudaDeviceSynchronize();
  if (e != cudaSuccess) throw std::runtime_error(std::string("fault injection: CUDA error: ") + cudaGetErrorString(e));
}
}  // namespace q4m
