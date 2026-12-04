#pragma once
#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#define CUDA_CHECK(x)                                                                   \
  do {                                                                                  \
    cudaError_t err__ = (x);                                                            \
    if (err__ != cudaSuccess) {                                                         \
      throw std::runtime_error(std::string(__FILE__) + ":" + std::to_string(__LINE__) + \
                               ": CUDA error: " + cudaGetErrorString(err__) +           \
                               " in " #x);                                              \
    }                                                                                   \
  } while (0)

// H1/D1: a pair of timing events that cannot leak when a CUDA_CHECK between create and destroy throws.
struct EventPair {
  cudaEvent_t a = nullptr, b = nullptr;
  EventPair() {
    CUDA_CHECK(cudaEventCreate(&a));
    if (cudaEventCreate(&b) != cudaSuccess) {
      cudaEventDestroy(a);
      throw std::runtime_error("cudaEventCreate failed");
    }
  }
  ~EventPair() {
    if (a) cudaEventDestroy(a);
    if (b) cudaEventDestroy(b);
  }
  EventPair(const EventPair&) = delete;
  EventPair& operator=(const EventPair&) = delete;
};

// Phase 8.0 memory audit (csrc/loader/devmem.cpp): every DeviceBuffer allocation is recorded with the calling thread's
// current tag (set by a DevMemTag scope; "other" outside any scope). Bookkeeping only: no allocation behaviour changes.
void devmem_note(void* p, size_t n, bool alloc, bool host = false);
struct DevMemTag {  // RAII: allocations made by this thread inside the scope carry `tag` (a string literal)
  explicit DevMemTag(const char* tag);
  ~DevMemTag();
  DevMemTag(const DevMemTag&) = delete;
  DevMemTag& operator=(const DevMemTag&) = delete;
  const char* prev;
};
struct DevMemRec {
  std::string tag;
  size_t bytes;
  bool host;  // pinned host memory (cudaMallocHost; the same physical pool on GB10)
};
std::vector<DevMemRec> devmem_live();  // every live recorded allocation

// Move-only owner of a device allocation.
struct DeviceBuffer {
  void* ptr = nullptr;
  size_t bytes = 0;

  DeviceBuffer() = default;
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& o) noexcept : ptr(o.ptr), bytes(o.bytes) {
    o.ptr = nullptr;
    o.bytes = 0;
  }
  DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
    if (this != &o) {
      reset();
      ptr = o.ptr;
      bytes = o.bytes;
      o.ptr = nullptr;
      o.bytes = 0;
    }
    return *this;
  }
  ~DeviceBuffer() { reset(); }

  void reset() {
    if (ptr) {
      devmem_note(ptr, bytes, false);
      cudaFree(ptr);
    }
    ptr = nullptr;
    bytes = 0;
  }

  static DeviceBuffer alloc(size_t n) {
    DeviceBuffer b;
    if (n == 0) return b;
    CUDA_CHECK(cudaMalloc(&b.ptr, n));
    b.bytes = n;
    devmem_note(b.ptr, n, true);
    return b;
  }

  template <class T>
  T* as() const {
    return static_cast<T*>(ptr);
  }
};
