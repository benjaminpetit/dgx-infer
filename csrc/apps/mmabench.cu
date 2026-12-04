// Tensor-core peak probe for sm_121a. One kernel per mma.sync instruction (bf16 k16,
// tf32 k8, mxf8 k32, nvf4 k64): 8 independent accumulator chains per warp, 1 block of 256 threads per SM.
//   mmabench [--json out.json] [--iters 1048576] [--reps 5]
// Prints TFLOPS (2*M*N*K per mma) and writes {"bf16":..,"tf32":..,"mxf8":..,"nvf4":..} (TFLOPS) plus metadata.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "engine_q4m/mma_sm121.cuh"

#define CK(x)                                                                                             \
  do {                                                                                                    \
    cudaError_t err__ = (x);                                                                              \
    if (err__ != cudaSuccess) {                                                                           \
      fprintf(stderr, "%s:%d: CUDA error %s in %s\n", __FILE__, __LINE__, cudaGetErrorString(err__), #x); \
      exit(1);                                                                                            \
    }                                                                                                     \
  } while (0)

enum { K_BF16, K_TF32, K_MXF8, K_NVF4 };

template <int KIND>
__global__ void __launch_bounds__(256) bench_kernel(int iters, float* sink) {
  uint32_t a[4], b[2];
  uint32_t sfa, sfb;
  const uint32_t t = threadIdx.x;
  if (KIND == K_BF16) {
    a[0] = a[1] = a[2] = a[3] = 0x3f803f80u + (t & 1);
    b[0] = b[1] = 0x3f803f80u;
    sfa = sfb = 0;
  } else if (KIND == K_TF32) {
    a[0] = a[1] = a[2] = a[3] = 0x3f800000u;
    b[0] = b[1] = 0x3f800000u + (t & 1) * 0x2000u;
    sfa = sfb = 0;
  } else if (KIND == K_MXF8) {
    a[0] = a[1] = a[2] = a[3] = 0x38383838u;
    b[0] = b[1] = 0x38383838u;
    sfa = sfb = 127;
  } else {
    a[0] = a[1] = a[2] = a[3] = 0x22222222u;
    b[0] = b[1] = 0x22222222u;
    sfa = sfb = 0x38383838u;
  }
  float c[8][4];
#pragma unroll
  for (int i = 0; i < 8; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) c[i][j] = 0.f;
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (KIND == K_BF16) mma::mma_bf16_16816(c[i], a, b);
      else if (KIND == K_TF32) mma::mma_tf32_1688(c[i], a, b);
      else if (KIND == K_MXF8) mma::mma_mxf8_16832(c[i], a, b, sfa, sfb);
      else mma::mma_nvf4_16864(c[i], a, b, sfa, sfb);
    }
  }
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) s += c[i][0] + c[i][1] + c[i][2] + c[i][3];
  if (s == 1.2345e30f) sink[0] = s;
}

template <int KIND>
double run(int sms, int iters, int reps, float* sink) {
  bench_kernel<KIND><<<sms, 256>>>(64, sink);  // warm-up
  CK(cudaDeviceSynchronize());
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));
  double best = 1e30;
  for (int r = 0; r < reps; ++r) {
    CK(cudaEventRecord(e0));
    bench_kernel<KIND><<<sms, 256>>>(iters, sink);
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float ms;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    best = std::min(best, (double)ms);
  }
  const double flop_per_mma = KIND == K_BF16   ? 2.0 * 16 * 8 * 16
                              : KIND == K_TF32 ? 2.0 * 16 * 8 * 8
                              : KIND == K_MXF8 ? 2.0 * 16 * 8 * 32
                                               : 2.0 * 16 * 8 * 64;
  const double total = flop_per_mma * 8.0 /*chains*/ * 8.0 /*warps*/ * (double)iters * sms;
  return total / (best * 1e-3) / 1e12;
}

int main(int argc, char** argv) {
  std::string json;
  int iters = 1 << 20, reps = 5;
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--json") && i + 1 < argc) json = argv[++i];
    else if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
  }
  cudaDeviceProp p;
  CK(cudaGetDeviceProperties(&p, 0));
  int clk_khz = 0;
  cudaDeviceGetAttribute(&clk_khz, cudaDevAttrClockRate, 0);
  float* sink;
  CK(cudaMalloc(&sink, 4));
  printf("%s sm_%d%d SMs=%d clock=%.0f MHz L2=%.1f MB\n", p.name, p.major, p.minor, p.multiProcessorCount,
         clk_khz / 1e3, p.l2CacheSize / 1048576.0);
  const int sms = p.multiProcessorCount;
  double bf = run<K_BF16>(sms, iters, reps, sink);
  double tf = run<K_TF32>(sms, iters, reps, sink);
  double m8 = run<K_MXF8>(sms, iters, reps, sink);
  double n4 = run<K_NVF4>(sms, iters, reps, sink);
  printf("bf16 %.2f TFLOPS\ntf32 %.2f TFLOPS\nmxf8 %.2f TFLOPS\nnvf4 %.2f TFLOPS\n", bf, tf, m8, n4);
  if (!json.empty()) {
    FILE* f = fopen(json.c_str(), "w");
    fprintf(f,
            "{\"bf16\": %.3f, \"tf32\": %.3f, \"mxf8\": %.3f, \"nvf4\": %.3f, \"sms\": %d, \"clock_mhz\": %.0f, "
            "\"l2_mb\": %.2f, \"iters\": %d}\n",
            bf, tf, m8, n4, sms, clk_khz / 1e3, p.l2CacheSize / 1048576.0, iters);
    fclose(f);
  }
  return 0;
}
