#pragma once
#include <cstdint>

#include "loader/common.hpp"
#include "loader/safetensors.hpp"

// Pinned double-buffered host->device copier for mmap'd (pageable) sources.
class DeviceUploader {
 public:
  explicit DeviceUploader(size_t chunk = 64u << 20);
  ~DeviceUploader();
  DeviceUploader(const DeviceUploader&) = delete;
  DeviceUploader& operator=(const DeviceUploader&) = delete;

  // The source is memcpy'd synchronously into pinned staging, so it may be released as soon
  // as this returns. The device copies are asynchronous: synchronize `stream` before using dst.
  void upload(void* dst, const uint8_t* src, size_t n, cudaStream_t stream);

 private:
  void release();
  size_t chunk_;
  uint8_t* stage_[2] = {nullptr, nullptr};
  cudaEvent_t ev_[2] = {nullptr, nullptr};
  unsigned i_ = 0;
};

DeviceBuffer upload_tensor(const TensorView& t, DeviceUploader& up, cudaStream_t stream,
                           size_t byte_off = 0, size_t nbytes = SIZE_MAX);

// Same as upload_tensor but writes into caller-owned device memory `dst` (>= the copied bytes).
// Returns the number of bytes copied. Asynchronous w.r.t. `stream` (see DeviceUploader::upload).
size_t upload_tensor_into(const TensorView& t, DeviceUploader& up, void* dst, cudaStream_t stream,
                          size_t byte_off = 0, size_t nbytes = SIZE_MAX);
