// K2 (docs/qwen4_results.md "K2: sampler"): bitwise check and microbenchmark of the production sample_rows kernel (csrc/engine_q4m/spec_sample.cu).
// Build twice, once against the reference spec_sample.cu (main) and once against the new one, run `dump` with the same arguments, `cmp` the files.
//   nvcc -O3 -std=c++20 -gencode arch=compute_121a,code=sm_121a -I csrc -o k2_samp_<tag> tools/q4m_cuda/k2_samp_test.cu csrc/engine_q4m/spec_sample.cu
//   ./k2_samp dump OUT.bin [N_CASES] [SEED]     deterministic synthetic cases (ties, NaN / inf rows, penalties, top_k / top_p / min_p, M1 q rows, T = 1..8)
//   ./k2_samp bench [REPS]                      us per sample_rows launch on realistic rows
// The dump holds, per case, pacc / res / full of every row and an FNV-1a hash of the processed distribution (pdump) of every row.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include "engine_q4m/spec.hpp"

using namespace q4m;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(2); } } while (0)

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 12345) {}
  uint64_t next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  double u() { return (double)(next() >> 11) * (1.0 / 9007199254740992.0); }
  int below(int n) { return (int)(next() % (uint64_t)n); }
  double normal() {
    double a = u() + 1e-300, b = u();
    return std::sqrt(-2.0 * std::log(a)) * std::cos(6.283185307179586 * b);
  }
};

struct Dev {
  int Vmax = 0;
  bf16* logits = nullptr;
  float* scr = nullptr;
  float* q = nullptr;
  float* pdump = nullptr;
  int32_t* counts = nullptr;
  uint32_t* pbits = nullptr;
  int32_t* vtok = nullptr;
  SampDev* sp = nullptr;
  float* pacc = nullptr;
  int32_t* res = nullptr;
  int32_t* full = nullptr;
  void init(int V) {
    Vmax = V;
    CK(cudaMalloc(&logits, (size_t)8 * V * 2));
    CK(cudaMalloc(&scr, (size_t)8 * V * 4));
    CK(cudaMalloc(&q, (size_t)8 * V * 4));
    CK(cudaMalloc(&pdump, (size_t)8 * V * 4));
    CK(cudaMalloc(&counts, (size_t)V * 4));
    CK(cudaMalloc(&pbits, (size_t)(V / 32 + 2) * 4));
    CK(cudaMalloc(&vtok, 16 * 4));
    CK(cudaMalloc(&sp, sizeof(SampDev)));
    CK(cudaMalloc(&pacc, 8 * 4));
    CK(cudaMalloc(&res, 8 * 4));
    CK(cudaMalloc(&full, 8 * 4));
  }
};

struct Case {
  int V, T;
  SampDev sp;
  int pos;
  bool useq, dump;
  int kind = -1;
  std::vector<bf16> lg;       // [T][V]
  std::vector<int32_t> counts, vtok;
  std::vector<uint32_t> pbits;
  std::vector<float> q;       // [T][V] or empty
};

static bf16 tobf(float x) { return __float2bfloat16_rn(x); }

// Realistic LM-like row: bulk N(0, sigma) around mu, a few dozen heavy entries (peaks) with an exponential tail below the maximum.
static void gen_row(Rng& r, int kind, int V, bf16* out, std::vector<int>& peaks) {
  const double sig = 1.0 + 2.0 * r.u();
  const double mu = -2.0 + 4.0 * r.u();
  for (int i = 0; i < V; ++i) out[i] = tobf((float)(mu + sig * r.normal()));
  peaks.clear();
  int np = 5 + r.below(60);
  double top = 15.0 + 12.0 * r.u();
  for (int j = 0; j < np; ++j) {
    int p = r.below(V);
    peaks.push_back(p);
    out[p] = tobf((float)(top - (j == 0 ? 0.0 : -std::log(r.u() + 1e-9) * 2.0 * (r.u() < 0.5 ? 1 : 3))));
  }
  switch (kind) {
    case 0: break;                                            // realistic
    case 1:                                                    // flat-ish: tiny sigma
      for (int i = 0; i < V; ++i) out[i] = tobf((float)(0.3 * r.normal()));
      break;
    case 2:                                                    // ties: quantised values, many equal maxima
      for (int i = 0; i < V; ++i) out[i] = tobf((float)(std::floor(r.normal() * 2.0) * 0.5));
      for (int j = 0; j < 40; ++j) out[r.below(V)] = tobf(8.0f);
      break;
    case 3:                                                    // all equal
      for (int i = 0; i < V; ++i) out[i] = tobf(1.5f);
      break;
    case 4:                                                    // NaN entries
      for (int j = 0; j < 1 + r.below(6); ++j) out[r.below(V)] = tobf(NAN);
      break;
    case 5:                                                    // +-inf entries
      for (int j = 0; j < 1 + r.below(4); ++j) out[r.below(V)] = tobf(r.u() < 0.5 ? INFINITY : -INFINITY);
      break;
    case 6:                                                    // all -inf
      for (int i = 0; i < V; ++i) out[i] = tobf(-INFINITY);
      break;
    case 7:                                                    // huge magnitudes: overflow after / temperature
      for (int i = 0; i < V; ++i) out[i] = tobf((float)(3e37 * r.normal()));
      break;
    case 8:                                                    // wide: sigma 6 (few entries near the max)
      for (int i = 0; i < V; ++i) out[i] = tobf((float)(6.0 * r.normal()));
      break;
    case 9:                                                    // heavy middle: thousands of entries within 20 of the max (overflows the 2048 window)
      for (int i = 0; i < V; ++i) out[i] = tobf((float)(5.0 * r.normal() + 8.0));
      break;
    default: break;
  }
}

static Case make_case(uint64_t seed, int idx) {
  Rng r(seed * 1000003ull + (uint64_t)idx);
  Case c;
  const int Vs[] = {248320, 248320, 248320, 248320, 100000, 50000, 4097, 1500, 1024, 1023, 257, 64};
  c.V = Vs[r.below(12)];
  c.T = 1 + r.below(8);
  if (r.u() < 0.4) c.T = 4;
  const int kinds[] = {0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9};
  const int kind = kinds[r.below(15)];
  c.kind = kind;
  memset(&c.sp, 0, sizeof c.sp);
  const float temps[] = {0.3f, 0.5f, 0.7f, 1.0f, 1.0f, 1.0f, 1.3f, 1.5f};
  c.sp.temperature = temps[r.below(8)];
  const int ks[] = {0, 1, 20, 20, 50, 0, 20, c.V + 5};
  c.sp.top_k = ks[r.below(8)];
  const float ps[] = {1.0f, 0.95f, 0.95f, 0.5f, 1.0f, 0.9f};
  c.sp.top_p = ps[r.below(6)];
  const float mps[] = {0.f, 0.f, 0.f, 0.02f, 0.1f};
  c.sp.min_p = mps[r.below(5)];
  c.sp.rep = r.u() < 0.3 ? 1.1f : 1.0f;
  c.sp.pres = r.u() < 0.3 ? 0.5f : 0.f;
  c.sp.freq = r.u() < 0.3 ? 0.3f : 0.f;
  c.sp.v_valid = r.u() < 0.7 ? c.V : std::max(1, c.V - 1 - r.below(std::max(1, c.V / 50)));
  c.sp.flags = 0;
  if (r.u() < 0.1) c.sp.flags |= SAMP_F_FULL_RADIX;
  const bool pen = c.sp.rep != 1.0f || c.sp.pres != 0.f || c.sp.freq != 0.f;
  if (pen && r.u() < 0.15) {  // temperature 0 with penalties
    c.sp.flags |= SAMP_F_GREEDY_PEN;
    c.sp.temperature = 0.f;
  }
  c.sp.seed = r.next();
  c.pos = r.below(5000);
  c.lg.resize((size_t)c.T * c.V);
  std::vector<std::vector<int>> pk(c.T);
  for (int t = 0; t < c.T; ++t) gen_row(r, kind, c.V, c.lg.data() + (size_t)t * c.V, pk[t]);
  c.counts.assign(c.V, 0);
  for (int j = 0; j < 200; ++j) c.counts[r.below(c.V)] = 1 + r.below(5);
  c.pbits.assign(c.V / 32 + 2, 0u);
  for (int j = 0; j < 500; ++j) {
    int i = r.below(c.V);
    c.pbits[i >> 5] |= 1u << (i & 31);
  }
  if (pen)
    for (int t = 0; t < c.T; ++t)
      for (int p : pk[t])
        if (r.u() < 0.3) c.counts[p] = 1 + r.below(3);
  c.vtok.assign(8, -1);
  for (int t = 0; t < c.T; ++t) {
    int tok;
    const double u = r.u();
    if (u < 0.5 && !pk[t].empty()) tok = pk[t][r.below((int)pk[t].size())];
    else if (u < 0.6) tok = 0;
    else tok = r.below(c.V);
    c.vtok[t] = t == 0 ? r.below(c.V) : tok;
  }
  // vtok[t + 1] is the draft judged by row t; make the draft of row t a peak of row t
  for (int t = 0; t + 1 < c.T; ++t)
    if (!pk[t].empty() && r.u() < 0.7) c.vtok[t + 1] = pk[t][r.below((int)pk[t].size())];
  c.useq = r.u() < 0.35;
  c.dump = true;
  if (c.useq) {
    c.q.assign((size_t)c.T * c.V, 0.f);
    for (int t = 0; t + 1 < c.T; ++t) {
      float* qr = c.q.data() + (size_t)t * c.V;
      const int mode = r.below(4);
      const int x = c.vtok[t + 1];
      if (mode == 0) {  // one-hot at the draft
        qr[x] = 1.f;
      } else {
        const int n = mode == 1 ? 3 : mode == 2 ? 60 : 3000;
        double sum = 0;
        std::vector<int> ids;
        for (int j = 0; j < n; ++j) ids.push_back(j < (int)pk[t].size() && r.u() < 0.8 ? pk[t][j] : r.below(c.V));
        ids.push_back(x);
        std::vector<double> w(ids.size());
        for (size_t j = 0; j < ids.size(); ++j) {
          w[j] = std::exp(-3.0 * r.u());
          sum += w[j];
        }
        for (size_t j = 0; j < ids.size(); ++j) qr[ids[j]] = (float)(w[j] / sum);
        if (r.u() < 0.2) qr[x] = 0.f;  // q(x) = 0
      }
    }
  }
  return c;
}

static uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
  const uint8_t* b = (const uint8_t*)p;
  for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
  return h;
}

static void run_case(Dev& d, const Case& c, bool want_dump, std::vector<float>* pd) {
  CK(cudaMemcpy(d.logits, c.lg.data(), (size_t)c.T * c.V * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d.counts, c.counts.data(), (size_t)c.V * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d.pbits, c.pbits.data(), c.pbits.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d.vtok, c.vtok.data(), 8 * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d.sp, &c.sp, sizeof c.sp, cudaMemcpyHostToDevice));
  if (c.useq) CK(cudaMemcpy(d.q, c.q.data(), (size_t)c.T * c.V * 4, cudaMemcpyHostToDevice));
  CK(cudaMemset(d.pacc, 0xFF, 8 * 4));
  CK(cudaMemset(d.res, 0xFF, 8 * 4));
  CK(cudaMemset(d.full, 0xFF, 8 * 4));
  CK(cudaMemset(d.scr, 0, (size_t)8 * c.V * 4));
  CK(cudaMemset(d.pdump, 0, (size_t)8 * c.V * 4));
  SampArgs a{};
  a.logits = d.logits;
  a.V = c.V;
  a.sp = d.sp;
  a.counts = d.counts;
  a.pbits = d.pbits;
  a.vtok = d.vtok;
  a.T = c.T;
  a.dev_ctr = nullptr;
  a.pos_fixed = c.pos;
  a.scr = d.scr;
  a.pacc = d.pacc;
  a.res = d.res;
  a.full = d.full;
  a.pdump = want_dump ? d.pdump : nullptr;
  a.q = c.useq ? d.q : nullptr;
  a.qstride = c.V;
  sample_rows(a, 0);
  CK(cudaDeviceSynchronize());
  if (pd) {
    pd->resize((size_t)c.T * c.V);
    CK(cudaMemcpy(pd->data(), d.pdump, (size_t)c.T * c.V * 4, cudaMemcpyDeviceToHost));
  }
}

static int cmd_dump(int argc, char** argv) {
  if (argc < 3) return 1;
  FILE* f = fopen(argv[2], "wb");
  const int N = argc > 3 ? atoi(argv[3]) : 600;
  const uint64_t seed = argc > 4 ? strtoull(argv[4], 0, 10) : 1;
  Dev d;
  d.init(248320);
  std::vector<float> pd;
  for (int i = 0; i < N; ++i) {
    Case c = make_case(seed, i);
    if (getenv("K2_FORCE_FULL")) c.sp.flags |= SAMP_F_FULL_RADIX;
    run_case(d, c, true, &pd);
    float pacc[8];
    int32_t res[8], full[8];
    CK(cudaMemcpy(pacc, d.pacc, 32, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(res, d.res, 32, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(full, d.full, 32, cudaMemcpyDeviceToHost));
    uint64_t hh[8] = {0};
    for (int t = 0; t < c.T; ++t) hh[t] = fnv(pd.data() + (size_t)t * c.V, (size_t)c.V * 4);
    int32_t hdr[4] = {i, c.V, c.T, (int32_t)c.sp.flags & ~SAMP_F_FULL_RADIX};
    fwrite(hdr, 4, 4, f);
    fwrite(pacc, 4, 8, f);
    fwrite(res, 4, 8, f);
    fwrite(full, 4, 8, f);
    fwrite(hh, 8, 8, f);
    if (getenv("K2_VERBOSE")) printf("case %d kind=%d V=%d T=%d flags=%d q=%d\n", i, c.kind, c.V, c.T, c.sp.flags, (int)c.useq);
    if (i % 100 == 0) {
      printf("case %d V=%d T=%d top_k=%d top_p=%.2f min_p=%.2f temp=%.1f flags=%d q=%d res0=%d full=%d\n", i, c.V, c.T, c.sp.top_k, c.sp.top_p, c.sp.min_p,
             c.sp.temperature, c.sp.flags, (int)c.useq, res[0], full[c.T - 1]);
      fflush(stdout);
    }
  }
  fclose(f);
  return 0;
}


// ---- pinned corner cases (review K2): each `which` x 3 seeds / positions. `dump_pinned OUT [full]`: full forces SAMP_F_FULL_RADIX on every case.
static Case base_case(Rng& r, int T, std::vector<std::vector<int>>& pk) {
  Case c;
  c.V = 248320;
  c.T = T;
  memset(&c.sp, 0, sizeof c.sp);
  c.sp.temperature = 1.0f;
  c.sp.top_k = 20;
  c.sp.top_p = 0.95f;
  c.sp.rep = 1.0f;
  c.sp.v_valid = 248044;
  pk.assign(T, {});
  c.lg.resize((size_t)T * c.V);
  for (int t = 0; t < T; ++t) gen_row(r, 0, c.V, c.lg.data() + (size_t)t * c.V, pk[t]);
  c.counts.assign(c.V, 0);
  for (int j = 0; j < 100; ++j) c.counts[r.below(c.V)] = 1;
  c.pbits.assign(c.V / 32 + 2, 0u);
  c.vtok.assign(8, -1);
  c.vtok[0] = r.below(c.V);
  for (int t = 0; t + 1 < T; ++t) c.vtok[t + 1] = pk[t][r.below((int)pk[t].size())];
  c.useq = false;
  c.dump = true;
  return c;
}
static const int kPinned = 17;
static const char* kPinnedName[kPinned] = {"NaN at the draft token (no q)", "NaN elsewhere", "temperature 1e-3", "temperature 1e-30", "temperature 100",
                                           "v_valid 10 top_k 20", "top_k = V - 1", "top_p 1e-6", "top_p 0", "+-0 ties", "large ties at the top_p threshold",
                                           "all-equal rows min_p 0.5", "all-equal rows min_p 1.0", "T = 8 with q rows", "T = 8 with q rows, top_k 0 top_p 0.5",
                                           "top_k 20 with 5000 ties at the k-th value", "min_p 0.5 realistic"};
static Case make_pinned(int idx, bool full) {
  const int which = idx / 3;
  Rng r(777 + idx);
  std::vector<std::vector<int>> pk;
  Case c = base_case(r, which >= 13 && which <= 14 ? 8 : 4, pk);
  const int V = c.V;
  switch (which) {
    case 0:
      for (int t = 0; t + 1 < c.T; ++t) c.lg[(size_t)t * V + c.vtok[t + 1]] = tobf(NAN);
      break;
    case 1:
      for (int t = 0; t < c.T; ++t) c.lg[(size_t)t * V + r.below(V)] = tobf(NAN);
      break;
    case 2: c.sp.temperature = 1e-3f; break;
    case 3: c.sp.temperature = 1e-30f; break;
    case 4: c.sp.temperature = 100.f; break;
    case 5: c.sp.v_valid = 10; break;
    case 6: c.sp.top_k = V - 1; break;
    case 7: c.sp.top_p = 1e-6f; break;
    case 8: c.sp.top_p = 0.f; break;
    case 9:
      for (int t = 0; t < c.T; ++t)
        for (int i = 0; i < V; ++i) c.lg[(size_t)t * V + i] = tobf(r.u() < 0.4 ? 0.f : r.u() < 0.5 ? -0.f : 1.f);
      c.sp.top_p = 0.9f;
      break;
    case 10:
      for (int t = 0; t < c.T; ++t) {
        for (int i = 0; i < V; ++i) c.lg[(size_t)t * V + i] = tobf(-5.f);
        for (int j = 0; j < 5000; ++j) c.lg[(size_t)t * V + r.below(V)] = tobf(5.f);
        for (int j = 0; j < 8; ++j) c.lg[(size_t)t * V + r.below(V)] = tobf(9.f + j);
      }
      c.sp.top_k = 0;
      c.sp.top_p = r.u() < 0.5 ? 0.5f : 0.95f;
      break;
    case 11:
    case 12:
      for (auto& v : c.lg) v = tobf(2.f);
      c.sp.min_p = which == 11 ? 0.5f : 1.0f;
      break;
    case 13:
    case 14:
      c.useq = true;
      c.q.assign((size_t)c.T * V, 0.f);
      for (int t = 0; t + 1 < c.T; ++t) {
        float* qr = c.q.data() + (size_t)t * V;
        for (int j = 0; j < 40; ++j) qr[pk[t][j % pk[t].size()]] += 1.f / 40.f;
        qr[c.vtok[t + 1]] += 0.05f;
      }
      if (which == 14) {
        c.sp.top_k = 0;
        c.sp.top_p = 0.5f;
      }
      break;
    case 15:
      for (int t = 0; t < c.T; ++t) {
        for (int i = 0; i < V; ++i) c.lg[(size_t)t * V + i] = tobf(-5.f);
        for (int j = 0; j < 5000; ++j) c.lg[(size_t)t * V + r.below(V)] = tobf(5.f);
        for (int j = 0; j < 10; ++j) c.lg[(size_t)t * V + r.below(V)] = tobf(9.f + j);
      }
      c.sp.top_p = 1.0f;
      break;
    case 16: c.sp.min_p = 0.5f; break;
    default: break;
  }
  c.sp.seed = r.next();
  c.pos = r.below(5000);
  if (full) c.sp.flags |= SAMP_F_FULL_RADIX;
  return c;
}
static int cmd_dump_pinned(int argc, char** argv) {
  if (argc < 3) return 1;
  const bool full = argc > 3 && !strcmp(argv[3], "full");
  FILE* f = fopen(argv[2], "wb");
  Dev d;
  d.init(248320);
  std::vector<float> pd;
  for (int i = 0; i < kPinned * 3; ++i) {
    Case c = make_pinned(i, full);
    run_case(d, c, true, &pd);
    float pacc[8];
    int32_t res[8], fl[8];
    CK(cudaMemcpy(pacc, d.pacc, 32, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(res, d.res, 32, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(fl, d.full, 32, cudaMemcpyDeviceToHost));
    uint64_t hh[8] = {0};
    for (int t = 0; t < c.T; ++t) hh[t] = fnv(pd.data() + (size_t)t * c.V, (size_t)c.V * 4);
    int32_t hdr[4] = {i, c.V, c.T, (int32_t)c.sp.flags & ~SAMP_F_FULL_RADIX};
    fwrite(hdr, 4, 4, f);
    fwrite(pacc, 4, 8, f);
    fwrite(res, 4, 8, f);
    fwrite(fl, 4, 8, f);
    fwrite(hh, 8, 8, f);
    printf("pinned %2d.%d %-48s res0=%d full=%d\n", i / 3, i % 3, kPinnedName[i / 3], res[0], fl[c.T - 1]);
  }
  fclose(f);
  return 0;
}

static int cmd_bench(int argc, char** argv) {
  const int reps = argc > 2 ? atoi(argv[2]) : 200;
  Dev d;
  d.init(248320);
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  struct Cfg { const char* name; int kind; int T; float temp, p, minp; int k; bool q; float rep; };
  const Cfg cfgs[] = {
      {"realistic T=4 temp1 k20 p.95", 0, 4, 1.0f, 0.95f, 0.f, 20, false, 1.0f},
      {"realistic T=4 temp1 k20 p.95 +q", 0, 4, 1.0f, 0.95f, 0.f, 20, true, 1.0f},
      {"realistic T=1 temp1 k20 p.95", 0, 1, 1.0f, 0.95f, 0.f, 20, false, 1.0f},
      {"realistic T=8 temp1 k20 p.95", 0, 8, 1.0f, 0.95f, 0.f, 20, false, 1.0f},
      {"realistic T=4 temp.7 p.9", 0, 4, 0.7f, 0.9f, 0.f, 0, false, 1.0f},
      {"realistic T=4 temp1.3 k50 minp.02", 0, 4, 1.3f, 1.0f, 0.02f, 50, false, 1.0f},
      {"realistic T=4 temp1 k20 p.95 rep1.1", 0, 4, 1.0f, 0.95f, 0.f, 20, false, 1.1f},
      {"heavy-mid T=4 temp1 k20 p.95 (overflow 2048 window)", 9, 4, 1.0f, 0.95f, 0.f, 20, false, 1.0f},
      {"heavy-mid T=4 temp1 k0 p1 (plain softmax)", 9, 4, 1.0f, 1.0f, 0.f, 0, false, 1.0f},
      {"realistic T=4 temp1 k0 p1 (plain softmax)", 0, 4, 1.0f, 1.0f, 0.f, 0, false, 1.0f},
  };
  for (const Cfg& g : cfgs) {
    Case c = make_case(7, 0);  // base arrays; then overwrite the knobs
    Rng r(99);
    c.V = 248320;
    c.T = g.T;
    c.lg.resize((size_t)c.T * c.V);
    std::vector<int> pk;
    for (int t = 0; t < c.T; ++t) gen_row(r, g.kind, c.V, c.lg.data() + (size_t)t * c.V, pk);
    c.counts.assign(c.V, 0);
    for (int j = 0; j < 300; ++j) c.counts[r.below(c.V)] = 1;
    c.pbits.assign(c.V / 32 + 2, 0u);
    c.vtok.assign(8, -1);
    for (int t = 0; t < c.T; ++t) c.vtok[t] = r.below(c.V);
    memset(&c.sp, 0, sizeof c.sp);
    c.sp.temperature = g.temp;
    c.sp.top_k = g.k;
    c.sp.top_p = g.p;
    c.sp.min_p = g.minp;
    c.sp.rep = g.rep;
    c.sp.v_valid = 248044;
    c.sp.seed = 1234;
    c.pos = 100;
    c.useq = g.q;
    if (g.q) {
      c.q.assign((size_t)c.T * c.V, 0.f);
      for (int t = 0; t + 1 < c.T; ++t)
        for (int j = 0; j < 300; ++j) c.q.data()[(size_t)t * c.V + r.below(c.V)] = 1.f / 300.f;
    }
    run_case(d, c, false, nullptr);  // uploads + warm-up
    SampArgs a{};
    a.logits = d.logits; a.V = c.V; a.sp = d.sp; a.counts = d.counts; a.pbits = d.pbits; a.vtok = d.vtok; a.T = c.T; a.pos_fixed = c.pos;
    a.scr = d.scr; a.pacc = d.pacc; a.res = d.res; a.full = d.full; a.q = c.useq ? d.q : nullptr; a.qstride = c.V;
    for (int i = 0; i < 20; ++i) sample_rows(a, 0);
    cudaEventRecord(e0);
    for (int i = 0; i < reps; ++i) sample_rows(a, 0);
    cudaEventRecord(e1);
    CK(cudaEventSynchronize(e1));
    float ms;
    cudaEventElapsedTime(&ms, e0, e1);
    printf("%-58s %9.1f us/launch\n", g.name, ms * 1000.f / reps);
  }
  return 0;
}

int main(int argc, char** argv) {
  if (argc >= 2 && !strcmp(argv[1], "dump")) return cmd_dump(argc, argv);
  if (argc >= 2 && !strcmp(argv[1], "dump_pinned")) return cmd_dump_pinned(argc, argv);
  if (argc >= 2 && !strcmp(argv[1], "bench")) return cmd_bench(argc, argv);
  fprintf(stderr, "usage: dump OUT [N] [SEED] | bench [REPS]\n");
  return 1;
}
