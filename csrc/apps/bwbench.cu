// Memory-bandwidth probe. B = read_best_gbs is the bandwidth reference the speed gates divide by.
//   bwbench [--json out.json] [--gib 8] [--runs 20] [--quick]
// Sweeps a read-reduce kernel (16 B ld.global.nc.L1::no_allocate, grid-stride) over grid x block x unroll, then
// measures GEMV-shaped row reads (one warp per 2560 B / 5120 B row), a copy kernel and cudaMemcpy D2D.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CK(x)                                                                              \
  do {                                                                                     \
    cudaError_t err__ = (x);                                                               \
    if (err__ != cudaSuccess) {                                                            \
      fprintf(stderr, "%s:%d: CUDA error %s in %s\n", __FILE__, __LINE__, cudaGetErrorString(err__), #x); \
      exit(1);                                                                             \
    }                                                                                      \
  } while (0)

__device__ __forceinline__ uint4 ld_nc(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
  return r;
}

template <int U>
__global__ void read_kernel(const uint4* __restrict__ p, size_t n16, uint32_t* sink) {
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t acc = 0;
  for (; i + (size_t)(U - 1) * stride < n16; i += stride * U) {
    uint4 v[U];
#pragma unroll
    for (int u = 0; u < U; ++u) v[u] = ld_nc(p + i + (size_t)u * stride);
#pragma unroll
    for (int u = 0; u < U; ++u) acc += v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
  }
  if (acc == 0x9e3779b9u) sink[0] = acc;  // keeps the loads alive
}

// One warp per row of ROW16 uint4 (row bytes / 16); all of a row's loads are issued before any use.
template <int ROW16>
__global__ void gemv_kernel(const uint4* __restrict__ p, size_t nrows, uint32_t* sink) {
  const size_t warps = (size_t)gridDim.x * (blockDim.x / 32);
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  uint32_t acc = 0;
  constexpr int PER = (ROW16 + 31) / 32;
  for (; row < nrows; row += warps) {
    uint4 v[PER];
#pragma unroll
    for (int c = 0; c < PER; ++c) {
      const int idx = lane + 32 * c;
      if (idx < ROW16) v[c] = ld_nc(p + row * ROW16 + idx);
    }
#pragma unroll
    for (int c = 0; c < PER; ++c)
      if (lane + 32 * c < ROW16) acc += v[c].x ^ v[c].y ^ v[c].z ^ v[c].w;
  }
  if (acc == 0x9e3779b9u) sink[0] = acc;
}

__global__ void copy_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n16) {
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += stride) dst[i] = ld_nc(src + i);
}

__global__ void fill_kernel(uint32_t* p, size_t n) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    p[i] = (uint32_t)(i * 2654435761u);
}

template <class F>
static double best_ms(int runs, F&& f) {
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  f();  // warm-up
  CK(cudaDeviceSynchronize());
  double best = 1e30;
  for (int r = 0; r < runs; ++r) {
    CK(cudaEventRecord(a));
    f();
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float ms;
    CK(cudaEventElapsedTime(&ms, a, b));
    best = std::min(best, (double)ms);
  }
  CK(cudaEventDestroy(a));
  CK(cudaEventDestroy(b));
  return best;
}

int main(int argc, char** argv) {
  std::string json;
  double gib = 8;
  int runs = 20;
  bool quick = false;
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--json") && i + 1 < argc) json = argv[++i];
    else if (!strcmp(argv[i], "--gib") && i + 1 < argc) gib = atof(argv[++i]);
    else if (!strcmp(argv[i], "--runs") && i + 1 < argc) runs = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--quick")) quick = true;
  }
  CK(cudaSetDevice(0));
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  const int sms = prop.multiProcessorCount;
  const size_t bytes = (size_t)(gib * (1ull << 30)) & ~(size_t)4095;
  const size_t n16 = bytes / 16;
  void* buf;
  uint32_t* sink;
  CK(cudaMalloc(&buf, bytes));
  CK(cudaMalloc(&sink, 64));
  fill_kernel<<<sms * 8, 256>>>((uint32_t*)buf, bytes / 4);
  CK(cudaDeviceSynchronize());
  printf("device %s, %d SMs, buffer %.2f GiB, best of %d runs\n", prop.name, sms, bytes / double(1 << 30), runs);

  const int grids[] = {1, 2, 4, 8, 16};
  const int blocks[] = {256, 512, 1024};
  const int unrolls[] = {1, 2, 4, 8};
  double best = 0;
  std::string best_cfg;
  const int sweep_runs = quick ? 3 : runs;
  for (int g : grids)
    for (int b : blocks)
      for (int u : unrolls) {
        const unsigned nb = (unsigned)g * sms;
        auto launch = [&]() {
          switch (u) {
            case 1: read_kernel<1><<<nb, b>>>((const uint4*)buf, n16, sink); break;
            case 2: read_kernel<2><<<nb, b>>>((const uint4*)buf, n16, sink); break;
            case 4: read_kernel<4><<<nb, b>>>((const uint4*)buf, n16, sink); break;
            default: read_kernel<8><<<nb, b>>>((const uint4*)buf, n16, sink); break;
          }
        };
        const double ms = best_ms(sweep_runs, launch);
        CK(cudaGetLastError());
        const double gbs = bytes / (ms * 1e6);
        printf("read grid=%2dxSM block=%4d unroll=%d: %.1f GB/s\n", g, b, u, gbs);
        if (gbs > best) {
          best = gbs;
          char c[96];
          snprintf(c, sizeof c, "grid=%dxSM block=%d unroll=%d", g, b, u);
          best_cfg = c;
        }
      }
  // Re-measure the winner with the full run count.
  {
    int g = 0, b = 0, u = 0;
    sscanf(best_cfg.c_str(), "grid=%dxSM block=%d unroll=%d", &g, &b, &u);
    const unsigned nb = (unsigned)g * sms;
    auto launch = [&]() {
      switch (u) {
        case 1: read_kernel<1><<<nb, b>>>((const uint4*)buf, n16, sink); break;
        case 2: read_kernel<2><<<nb, b>>>((const uint4*)buf, n16, sink); break;
        case 4: read_kernel<4><<<nb, b>>>((const uint4*)buf, n16, sink); break;
        default: read_kernel<8><<<nb, b>>>((const uint4*)buf, n16, sink); break;
      }
    };
    best = std::max(best, bytes / (best_ms(runs, launch) * 1e6));
  }
  printf("READ best %.1f GB/s (%s)\n", best, best_cfg.c_str());

  auto gemv_best = [&](int row_bytes) {
    double bb = 0;
    for (int g : {2, 4, 8, 16})
      for (int b : {256, 512}) {
        const unsigned nb = (unsigned)g * sms;
        const size_t nrows = bytes / row_bytes;
        auto launch = [&]() {
          if (row_bytes == 2560) gemv_kernel<160><<<nb, b>>>((const uint4*)buf, nrows, sink);
          else gemv_kernel<320><<<nb, b>>>((const uint4*)buf, nrows, sink);
        };
        const double ms = best_ms(quick ? 3 : std::min(runs, 10), launch);
        bb = std::max(bb, (nrows * (double)row_bytes) / (ms * 1e6));
      }
    return bb;
  };
  const double g2560 = gemv_best(2560), g5120 = gemv_best(5120);
  printf("GEMV rows 2560 B: %.1f GB/s, 5120 B: %.1f GB/s\n", g2560, g5120);

  // Copy: first half -> second half (read + write counted).
  const size_t half16 = n16 / 2;
  double copy = 0;
  for (int g : {4, 8, 16}) {
    const unsigned nb = (unsigned)g * sms;
    const double ms = best_ms(quick ? 3 : std::min(runs, 10),
                              [&]() { copy_kernel<<<nb, 512>>>((const uint4*)buf, (uint4*)buf + half16, half16); });
    copy = std::max(copy, 2.0 * half16 * 16 / (ms * 1e6));
  }
  const double memcpy_gbs = 2.0 * half16 * 16 /
                            (best_ms(quick ? 3 : std::min(runs, 10),
                                     [&]() { CK(cudaMemcpyAsync((char*)buf + half16 * 16, buf, half16 * 16,
                                                                cudaMemcpyDeviceToDevice)); }) * 1e6);
  printf("copy kernel %.1f GB/s, cudaMemcpy D2D %.1f GB/s (read+write)\n", copy, memcpy_gbs);

  if (!json.empty()) {
    FILE* f = fopen(json.c_str(), "w");
    if (!f) {
      perror("json");
      return 1;
    }
    fprintf(f,
            "{\"read_best_gbs\": %.2f, \"read_cfg\": \"%s\", \"gemv_row2560_gbs\": %.2f, \"gemv_row5120_gbs\": %.2f, "
            "\"copy_gbs\": %.2f, \"memcpy_d2d_gbs\": %.2f, \"sms\": %d, \"buffer_gib\": %.2f, \"device\": \"%s\"}\n",
            best, best_cfg.c_str(), g2560, g5120, copy, memcpy_gbs, sms, bytes / double(1 << 30), prop.name);
    fclose(f);
    printf("wrote %s\n", json.c_str());
  }
  return 0;
}
