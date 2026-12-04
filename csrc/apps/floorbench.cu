// Speed floors for the long-context select design.
//   floorbench [--json out.json] [--runs 20]
// 1. fp32 FMA throughput on the CUDA cores: every thread runs 8 independent fmaf chains (grid x block sweep).
// 2. Read bandwidth by working-set size (4 MB .. 1 GiB): 16 B ld.global.cg (L2-cached, L1 bypassed), grid-stride, the
//    buffer re-read in a loop. 16 MB is the compressed keys of one QSA layer at 256K (65536 blocks x 256 B).
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CK(x)                                                                                            \
  do {                                                                                                   \
    cudaError_t err__ = (x);                                                                             \
    if (err__ != cudaSuccess) {                                                                          \
      fprintf(stderr, "%s:%d: CUDA error %s in %s\n", __FILE__, __LINE__, cudaGetErrorString(err__), #x); \
      exit(1);                                                                                           \
    }                                                                                                    \
  } while (0)

constexpr int kChains = 8;

__global__ void fma_kernel(int iters, float a, float b, float* sink) {
  float x[kChains];
#pragma unroll
  for (int c = 0; c < kChains; ++c) x[c] = threadIdx.x * 1e-7f + c;
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int c = 0; c < kChains; ++c) x[c] = fmaf(x[c], a, b);
  }
  float s = 0.f;
#pragma unroll
  for (int c = 0; c < kChains; ++c) s += x[c];
  if (s == 1234.5f) sink[0] = s;  // keeps the chains alive
}

__device__ __forceinline__ uint4 ld_cg(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}

__global__ void reread_kernel(const uint4* __restrict__ p, size_t n16, int passes, uint32_t* sink) {
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  uint32_t acc = 0;
  for (int k = 0; k < passes; ++k)
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += stride) {
      const uint4 v = ld_cg(p + i);
      acc += v.x ^ v.y ^ v.z ^ v.w;
    }
  if (acc == 0x9e3779b9u) sink[0] = acc;
}

template <class F>
double best_ms(int runs, F&& f) {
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
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, a, b));
    best = std::min(best, (double)ms);
  }
  CK(cudaEventDestroy(a));
  CK(cudaEventDestroy(b));
  return best;
}

int main(int argc, char** argv) {
  std::string json;
  int runs = 20;
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--json") && i + 1 < argc) json = argv[++i];
    else if (!strcmp(argv[i], "--runs") && i + 1 < argc) runs = atoi(argv[++i]);
  }
  CK(cudaSetDevice(0));
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  const int sms = prop.multiProcessorCount;
  int clk_khz = 0;
  CK(cudaDeviceGetAttribute(&clk_khz, cudaDevAttrClockRate, 0));
  printf("device %s, %d SMs, L2 %d KB, clock %d MHz (best of %d runs)\n", prop.name, sms, prop.l2CacheSize / 1024,
         clk_khz / 1000, runs);
  float* fsink;
  uint32_t* usink;
  CK(cudaMalloc(&fsink, 64));
  CK(cudaMalloc(&usink, 64));

  // ---- fp32 FMA
  double fma_best = 0;
  std::string fma_cfg;
  const int iters = 8192;
  for (int g : {4, 8, 16, 32})
    for (int b : {128, 256, 512, 1024}) {
      const unsigned nb = (unsigned)g * sms;
      const double ms = best_ms(runs, [&]() { fma_kernel<<<nb, b>>>(iters, 0.999999f, 1e-7f, fsink); });
      CK(cudaGetLastError());
      const double tf = 2.0 * kChains * iters * (double)nb * b / (ms * 1e9);
      printf("fma grid=%2dxSM block=%4d: %.2f TFLOPS\n", g, b, tf);
      if (tf > fma_best) {
        fma_best = tf;
        char c[64];
        snprintf(c, sizeof c, "grid=%dxSM block=%d", g, b);
        fma_cfg = c;
      }
    }
  printf("FMA best %.2f TFLOPS fp32 (%s)\n", fma_best, fma_cfg.c_str());

  // ---- read bandwidth by working set
  const size_t big = (size_t)1 << 30;
  void* buf;
  CK(cudaMalloc(&buf, big));
  CK(cudaMemset(buf, 0x5a, big));
  CK(cudaDeviceSynchronize());
  struct Row {
    size_t bytes;
    double gbs;
  };
  std::vector<Row> rows;
  for (size_t mb : {4, 8, 16, 24, 32, 64, 256, 1024}) {
    const size_t bytes = mb << 20;
    const size_t n16 = bytes / 16;
    const int passes = (int)std::max<size_t>(1, ((size_t)512 << 20) / bytes);  // about 512 MB read per launch
    double best = 0;
    for (int g : {1, 2, 4, 8})
      for (int b : {256, 512, 1024}) {
        const unsigned nb = (unsigned)g * sms;
        const double ms = best_ms(runs, [&]() { reread_kernel<<<nb, b>>>((const uint4*)buf, n16, passes, usink); });
        CK(cudaGetLastError());
        best = std::max(best, (double)bytes * passes / (ms * 1e6));
      }
    printf("read working set %5zu MB: %.1f GB/s\n", mb, best);
    rows.push_back({bytes, best});
  }
  if (!json.empty()) {
    FILE* f = fopen(json.c_str(), "w");
    if (!f) {
      perror("json");
      return 1;
    }
    fprintf(f, "{\"device\": \"%s\", \"sms\": %d, \"l2_bytes\": %d, \"fma_tflops\": %.3f, \"fma_cfg\": \"%s\", \"read\": [",
            prop.name, sms, prop.l2CacheSize, fma_best, fma_cfg.c_str());
    for (size_t i = 0; i < rows.size(); ++i)
      fprintf(f, "%s{\"bytes\": %zu, \"gbs\": %.2f}", i ? ", " : "", rows[i].bytes, rows[i].gbs);
    fprintf(f, "]}\n");
    fclose(f);
    printf("wrote %s\n", json.c_str());
  }
  return 0;
}
