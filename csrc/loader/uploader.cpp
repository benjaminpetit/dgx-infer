#include "loader/uploader.hpp"

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>

DeviceUploader::DeviceUploader(size_t chunk) : chunk_(chunk) {
  try {
    for (int k = 0; k < 2; ++k) {
      CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&stage_[k]), chunk_));
      devmem_note(stage_[k], chunk_, true, true);
      CUDA_CHECK(cudaEventCreateWithFlags(&ev_[k], cudaEventDisableTiming));
    }
  } catch (...) {  // H1/D1: a throwing constructor runs no destructor: release what was created
    release();
    throw;
  }
}

DeviceUploader::~DeviceUploader() { release(); }

void DeviceUploader::release() {
  for (int k = 0; k < 2; ++k) {
    if (ev_[k]) {
      cudaEventSynchronize(ev_[k]);  // H1/D1: the last copy out of stage_[k] may still be in flight
      cudaEventDestroy(ev_[k]);
      ev_[k] = nullptr;
    }
    if (stage_[k]) {
      devmem_note(stage_[k], chunk_, false, true);
      cudaFreeHost(stage_[k]);
      stage_[k] = nullptr;
    }
  }
}

void DeviceUploader::upload(void* dst, const uint8_t* src, size_t n, cudaStream_t stream) {
  const uintptr_t page = sysconf(_SC_PAGESIZE);
  size_t off = 0;
  while (off < n) {
    unsigned k = i_++ & 1;
    size_t len = std::min(chunk_, n - off);
    // The previous copy out of this staging buffer must have finished.
    CUDA_CHECK(cudaEventSynchronize(ev_[k]));
    uintptr_t b = reinterpret_cast<uintptr_t>(src + off) & ~(page - 1);
    uintptr_t e = (reinterpret_cast<uintptr_t>(src + off + len) + page - 1) & ~(page - 1);
    madvise(reinterpret_cast<void*>(b), e - b, MADV_WILLNEED);
    std::memcpy(stage_[k], src + off, len);
    CUDA_CHECK(cudaMemcpyAsync(static_cast<uint8_t*>(dst) + off, stage_[k], len,
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaEventRecord(ev_[k], stream));
    off += len;
  }
}

size_t upload_tensor_into(const TensorView& t, DeviceUploader& up, void* dst, cudaStream_t stream,
                          size_t byte_off, size_t nbytes) {
  if (byte_off > t.nbytes) throw std::runtime_error("upload offset past end: " + t.name);
  size_t n = std::min(nbytes, t.nbytes - byte_off);
  if (n) up.upload(dst, t.data + byte_off, n, stream);
  return n;
}

DeviceBuffer upload_tensor(const TensorView& t, DeviceUploader& up, cudaStream_t stream,
                           size_t byte_off, size_t nbytes) {
  if (byte_off > t.nbytes) throw std::runtime_error("upload offset past end: " + t.name);
  size_t n = std::min(nbytes, t.nbytes - byte_off);
  DeviceBuffer b = DeviceBuffer::alloc(n);
  if (n) up.upload(b.ptr, t.data + byte_off, n, stream);
  return b;
}
