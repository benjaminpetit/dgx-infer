// LX (1M context) gate seams, no engine weights needed: synthetic indexer keys / K / V at positions up to 1M, compared against the Q2
// reference kernels (idx_scores + idx_select, attn_scores + softmax + pv). Plan gates G2.2 (long select exact against the slow reference
// beyond 262144, prefill rows and the T = 1 decode / verify kernel) and G3.2 (prefill attention against the reference on the same sel).
#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine_q4m/fast.hpp"
#include "engine_q4m/ops.hpp"
#include "engine_q4m/pf_q4m_ops.hpp"
#include "loader/common.hpp"

namespace q4m {
namespace {
__device__ __forceinline__ uint32_t hash32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352dU;
  x ^= x >> 15;
  x *= 0x846ca68bU;
  x ^= x >> 16;
  return x;
}
// mode 0: ~N(0, sigma) (sum of 4 uniforms); mode 1: values from {-1, 0, 1} * sigma (many exact score ties); mode 2: constant rows (all scores equal)
__global__ void fill_bf16(bf16* p, size_t n, uint32_t seed, int mode, float sigma) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float v;
  if (mode == 0) {
    float s = 0.f;
    for (int k = 0; k < 4; ++k) s += (float)(hash32((uint32_t)i * 4u + k + seed * 0x9e3779b9u) >> 8) * (1.0f / 16777216.0f) - 0.5f;
    v = s * 1.7320508f * sigma;  // var of the sum of 4 U(-.5,.5) is 1/3
  } else if (mode == 1) {
    v = ((int)(hash32((uint32_t)i + seed * 0x9e3779b9u) % 3u) - 1) * sigma;
  } else {
    v = 0.5f * sigma;
  }
  p[i] = __float2bfloat16_rn(v);
}
void fill(bf16* p, size_t n, uint32_t seed, int mode, float sigma) {
  fill_bf16<<<(unsigned)((n + 255) / 256), 256>>>(p, n, seed, mode, sigma);
  CUDA_CHECK(cudaGetLastError());
}
__global__ void set_pos(FastCtl* c, int pos) {
  c->pos = pos;
  c->pad = 0;  // phase V: rope offset (text)
}

struct SelCtx {
  int N, T, pos0, nb;
  DeviceBuffer iq, ck, sel, nsp, ws_pf, ws_dec, sc, mask, ctl;
};
}  // namespace

// N = number of keys in the cache (rows are the last T positions: pos0 = N - T), data mode as above. Returns counts.
std::map<std::string, double> lx_select_check(int N, int T, uint32_t seed, int mode, int pf_min_nb) {
  if (N < 4 * 513 + T || T < 1 || T > 64) throw std::runtime_error("lx_select_check: need N >= 2052 + T and 1 <= T <= 64");
  const int pos0 = N - T, nb = N / 4, max_seq = N + 64;
  DeviceBuffer iq = DeviceBuffer::alloc((size_t)T * 512 * 2), ck = DeviceBuffer::alloc((size_t)nb * 128 * 2);
  DeviceBuffer sel = DeviceBuffer::alloc((size_t)T * 2052 * 4), nsp = DeviceBuffer::alloc(256);
  DeviceBuffer sc = DeviceBuffer::alloc((size_t)T * nb * 4), mask = DeviceBuffer::alloc((size_t)T * nb);
  const float sg = mode == 0 ? 1.0f : 0.25f;
  fill(iq.as<bf16>(), (size_t)T * 512, seed * 2 + 1, mode, sg);
  fill(ck.as<bf16>(), (size_t)nb * 128, seed * 2 + 2, mode, sg);
  CUDA_CHECK(cudaDeviceSynchronize());
  // reference: Q2 idx_scores (-inf for incomplete groups) + idx_select (ties to the lowest block id)
  idx_scores(iq.as<bf16>(), T, pos0, ck.as<bf16>(), nb, sc.as<float>());
  CUDA_CHECK(cudaDeviceSynchronize());
  idx_select(sc.as<float>(), T, pos0, nb, mask.as<uint8_t>());
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<uint8_t> ref((size_t)T * nb);
  CUDA_CHECK(cudaMemcpy(ref.data(), mask.ptr, ref.size(), cudaMemcpyDeviceToHost));

  std::map<std::string, double> r;
  auto check_rows = [&](const std::vector<int32_t>& h, int row0, int rows, const char* tag, int& bad_rows) {
    for (int t = 0; t < rows; ++t) {
      const int32_t* row = h.data() + (size_t)t * 2052;
      const int p = pos0 + row0 + t, nbt = (p + 1) / 4;
      if (nbt <= 512) continue;
      std::vector<int> blocks;
      bool ok = true;
      for (int i = 0; i < 512; ++i) {
        const int k0 = row[4 * i];
        if (k0 < 0 || (k0 & 3) || row[4 * i + 1] != k0 + 1 || row[4 * i + 2] != k0 + 2 || row[4 * i + 3] != k0 + 3) ok = false;
        blocks.push_back(k0 >> 2);
      }
      for (int i = 1; i < 512; ++i) ok = ok && blocks[i] > blocks[i - 1];  // ascending order, no duplicates
      const uint8_t* m = ref.data() + (size_t)(row0 + t) * nb;
      int cnt = 0;
      for (int b = 0; b < nb; ++b) cnt += m[b];
      ok = ok && cnt == 512;
      for (int b : blocks) ok = ok && b < nb && m[b];
      const int ntail = p + 1 - 4 * nbt;
      for (int j = 0; j < 3; ++j) ok = ok && row[2048 + j] == (j < ntail ? 4 * nbt + j : -1);
      ok = ok && row[2051] == 2048 + ntail;
      if (!ok) ++bad_rows;
    }
  };
  // ---- prefill rows (pf_qsa_select_rows, the tiled long kernels from pf_min_nb blocks on)
  {
    LongSel l;
    l.max_nb = max_seq / 4 + 1;
    l.ld = (l.max_nb + 3) / 4 * 4;
    l.rows = std::min(8192, std::max(64, (int)(((size_t)1 << 26) / (size_t)max_seq) / 64 * 64));
    DeviceBuffer ws = DeviceBuffer::alloc((size_t)l.rows * l.ld * 4);
    l.score = ws.as<float>();
    CUDA_CHECK(cudaMemset(sel.ptr, 0xff, sel.bytes));
    pf_qsa_select_rows(iq.as<bf16>(), ck.as<bf16>(), pos0, T, sel.as<int32_t>(), nsp.as<int>(), 0, &l, pf_min_nb);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<int32_t> h((size_t)T * 2052);
    CUDA_CHECK(cudaMemcpy(h.data(), sel.ptr, h.size() * 4, cudaMemcpyDeviceToHost));
    int bad = 0;
    check_rows(h, 0, T, "pf", bad);
    r["pf_rows_bad"] = bad;
  }
  // ---- decode / verify: the T = 1 kernel row by row (qsa_select: on-chip up to 16384 blocks, the long path above)
  {
    DeviceBuffer ctl = DeviceBuffer::alloc(sizeof(FastCtl)), dsel = DeviceBuffer::alloc(2052 * 4);
    SelArgs sa{};
    DeviceBuffer ws;
    if (max_seq / 4 + 1 > QSA_ONCHIP_MAX_NB) ws = DeviceBuffer::alloc(pf_dec_ws_bytes(max_seq));
    int bad = 0;
    for (int t = 0; t < T; ++t) {
      CUDA_CHECK(cudaMemset(dsel.ptr, 0xff, dsel.bytes));
      set_pos<<<1, 1>>>(ctl.as<FastCtl>(), pos0 + t);
      sa.ctl = ctl.as<FastCtl>();
      sa.iqq = iq.as<bf16>() + (size_t)t * 512;
      sa.ck = ck.as<bf16>();
      sa.sel = dsel.as<int32_t>();
      sa.max_seq = max_seq;
      sa.ws = ws.as<float>();
      qsa_select(sa, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<int32_t> h(2052);
      CUDA_CHECK(cudaMemcpy(h.data(), dsel.ptr, 2052 * 4, cudaMemcpyDeviceToHost));
      check_rows(h, t, 1, "dec", bad);
    }
    r["dec_rows_bad"] = bad;
  }
  r["rows"] = T;
  r["nb"] = nb;
  return r;
}

// Prefill attention (pf_attn_prefill) of the last T rows against the reference attention kernels on the same selection. Random bf16 K / V
// [N][2][256], q / gate random, scores scale 1/16. fp8: e4m3 cache (scales 1), q rounded to e4m3 as the pipeline does is not modelled (info only).
std::map<std::string, double> lx_attn_check(int N, int T, uint32_t seed) {
  if (N < 4 * 513 + T || T < 1 || T > 512) throw std::runtime_error("lx_attn_check: need N >= 2052 + T and 1 <= T <= 512");
  const int pos0 = N - T, nb = N / 4, max_seq = N + 64;
  DeviceBuffer iq = DeviceBuffer::alloc((size_t)T * 512 * 2), ck = DeviceBuffer::alloc((size_t)nb * 128 * 2);
  DeviceBuffer kc = DeviceBuffer::alloc((size_t)N * 512 * 2), vc = DeviceBuffer::alloc((size_t)N * 512 * 2);
  DeviceBuffer q = DeviceBuffer::alloc((size_t)T * 4096 * 2), gate = DeviceBuffer::alloc((size_t)T * 4096 * 2);
  fill(iq.as<bf16>(), (size_t)T * 512, seed * 5 + 1, 0, 1.0f);
  fill(ck.as<bf16>(), (size_t)nb * 128, seed * 5 + 2, 0, 1.0f);
  fill(kc.as<bf16>(), (size_t)N * 512, seed * 5 + 3, 0, 1.0f);
  fill(vc.as<bf16>(), (size_t)N * 512, seed * 5 + 4, 0, 1.0f);
  fill(q.as<bf16>(), (size_t)T * 4096, seed * 5 + 5, 0, 1.0f);
  fill(gate.as<bf16>(), (size_t)T * 4096, seed * 5 + 6, 0, 1.0f);
  CUDA_CHECK(cudaDeviceSynchronize());
  DeviceBuffer sel = DeviceBuffer::alloc((size_t)T * 2052 * 4), nsp = DeviceBuffer::alloc(256);
  LongSel l;
  l.max_nb = max_seq / 4 + 1;
  l.ld = (l.max_nb + 3) / 4 * 4;
  l.rows = std::min(8192, std::max(64, (int)(((size_t)1 << 26) / (size_t)max_seq) / 64 * 64));
  DeviceBuffer ws = DeviceBuffer::alloc((size_t)l.rows * l.ld * 4);
  l.score = ws.as<float>();
  pf_qsa_select_rows(iq.as<bf16>(), ck.as<bf16>(), pos0, T, sel.as<int32_t>(), nsp.as<int>(), 0, &l, 513);
  CUDA_CHECK(cudaDeviceSynchronize());
  DeviceBuffer o = DeviceBuffer::alloc((size_t)T * 4096 * 2), oq = DeviceBuffer::alloc((size_t)T * 4096), os = DeviceBuffer::alloc((size_t)T * 128);
  pf_attn_prefill(q.as<bf16>(), gate.as<bf16>(), kc.ptr, vc.ptr, sel.as<int32_t>(), pos0, T, false, 1.f, 1.f, o.as<bf16>(), oq.as<uint8_t>(),
                  os.as<uint8_t>(), 128, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  // reference on the block mask rebuilt from the same sel
  std::vector<int32_t> hs((size_t)T * 2052);
  CUDA_CHECK(cudaMemcpy(hs.data(), sel.ptr, hs.size() * 4, cudaMemcpyDeviceToHost));
  std::vector<uint8_t> hm((size_t)T * nb, 0);
  for (int t = 0; t < T; ++t)
    for (int i = 0; i < 512; ++i) hm[(size_t)t * nb + (hs[(size_t)t * 2052 + 4 * i] >> 2)] = 1;
  DeviceBuffer mask = DeviceBuffer::alloc(hm.size());
  CUDA_CHECK(cudaMemcpy(mask.ptr, hm.data(), hm.size(), cudaMemcpyHostToDevice));
  const int RC = 8;  // rows per reference call (scores [rows][16][N] f32)
  DeviceBuffer scores = DeviceBuffer::alloc((size_t)RC * 16 * N * 4), ref = DeviceBuffer::alloc((size_t)T * 4096 * 2);
  for (int t0 = 0; t0 < T; t0 += RC) {
    const int n = std::min(RC, T - t0);
    attn_scores(q.as<bf16>() + (size_t)t0 * 4096, n, pos0 + t0, kc.ptr, mask.as<uint8_t>() + (size_t)t0 * nb, nb, pos0 + t0 + n, 0.0625f, false,
                scores.as<float>());
    CUDA_CHECK(cudaDeviceSynchronize());
    // the reference kernels index scores with stride Tk and the mask with stride nb; rows t0.. use their own pos; Tk covers the chunk
    attn_softmax(scores.as<float>(), n * 16, pos0 + t0 + n);
    attn_pv(scores.as<float>(), n, pos0 + t0 + n, vc.ptr, false, 1.f, gate.as<bf16>() + (size_t)t0 * 4096, ref.as<bf16>() + (size_t)t0 * 4096);
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  std::vector<uint16_t> a((size_t)T * 4096), b((size_t)T * 4096);
  CUDA_CHECK(cudaMemcpy(a.data(), o.ptr, a.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(b.data(), ref.ptr, b.size() * 2, cudaMemcpyDeviceToHost));
  auto f = [](uint16_t x) {
    uint32_t u = (uint32_t)x << 16;
    float v;
    std::memcpy(&v, &u, 4);
    return (double)v;
  };
  double dd = 0, rr = 0, ab = 0, aa = 0, wb = 0;
  size_t equal = 0, within1 = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double x = f(a[i]), y = f(b[i]);
    dd += (x - y) * (x - y);
    rr += y * y;
    ab += x * y;
    aa += x * x;
    equal += a[i] == b[i];
    within1 += std::abs((int)a[i] - (int)b[i]) <= 1;
    wb = std::max(wb, std::abs(x - y));
  }
  std::map<std::string, double> r;
  r["rr"] = std::sqrt(dd / std::max(rr, 1e-30));
  r["cos"] = ab / std::sqrt(std::max(aa * rr, 1e-30));
  r["bit_equal"] = (double)equal / a.size();
  r["within_1ulp"] = (double)within1 / a.size();
  r["max_abs"] = wb;
  return r;
}
// QS gate: the one-pass select (T <= 8 rows at positions N - T .. N - 1, one score pass + exact select) against the T = 1 qsa_select row by row, BITWISE on the whole
// [T][2052] selection rows, and (with_attn) the lane attention on the one-pass rows against the single-row attention on the old rows, bitwise on the bf16 outputs.
// mode as lx_select_check (0 random, 1 ties {-1,0,1}, 2 constant). Returns the count of differing rows / output words.
__global__ void qs_set_ctl(FastCtl* c, int pos0, int T) {
  const int t = threadIdx.x;
  if (t < T) {
    c[t].tok = 0;
    c[t].pos = pos0 + t;
    c[t].step = 0;
    c[t].pad = 0;
  }
}
std::map<std::string, double> qs_onepass_check(int N, int T, uint32_t seed, int mode, int with_attn) {
  if (N < 8 || T < 1 || T > 8) throw std::runtime_error("qs_onepass_check: N >= 8, 1 <= T <= 8");
  const int pos0 = N - T, nb = N / 4 + 1, max_seq = N + 64;
  DeviceBuffer iq = DeviceBuffer::alloc((size_t)T * 512 * 2), ck = DeviceBuffer::alloc((size_t)nb * 128 * 2);
  const float sg = mode == 0 ? 1.0f : 0.25f;
  fill(iq.as<bf16>(), (size_t)T * 512, seed * 7 + 1, mode, sg);
  fill(ck.as<bf16>(), (size_t)nb * 128, seed * 7 + 2, mode, sg);
  DeviceBuffer ctl = DeviceBuffer::alloc(sizeof(FastCtl) * 8);
  qs_set_ctl<<<1, 32>>>(ctl.as<FastCtl>(), pos0, T);
  DeviceBuffer ws;
  if (max_seq / 4 + 1 > QSA_ONCHIP_MAX_NB) ws = DeviceBuffer::alloc(pf_dec_ws_bytes(max_seq));
  DeviceBuffer selA = DeviceBuffer::alloc((size_t)T * 2052 * 4), selB = DeviceBuffer::alloc((size_t)T * 2052 * 4);
  DeviceBuffer ows = DeviceBuffer::alloc(qsa_onepass_ws_floats(max_seq) * 4);
  CUDA_CHECK(cudaMemset(selA.ptr, 0xff, selA.bytes));
  CUDA_CHECK(cudaMemset(selB.ptr, 0xff, selB.bytes));
  CUDA_CHECK(cudaDeviceSynchronize());
  // old: T = 1 kernels row by row (each with its own one-row control block)
  DeviceBuffer ctl1 = DeviceBuffer::alloc(sizeof(FastCtl));
  for (int t = 0; t < T; ++t) {
    qs_set_ctl<<<1, 32>>>(ctl1.as<FastCtl>(), pos0 + t, 1);
    SelArgs sa{ctl1.as<FastCtl>(), iq.as<bf16>() + (size_t)t * 512, ck.as<bf16>(), selA.as<int32_t>() + (size_t)t * 2052, max_seq, ws.as<float>()};
    qsa_select(sa, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  qsa_select_onepass(QsOnePass{ctl.as<FastCtl>(), iq.as<bf16>(), ck.as<bf16>(), selB.as<int32_t>(), ows.as<float>(), pf_dec_ws_ld(max_seq), T, max_seq}, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<int32_t> a((size_t)T * 2052), b((size_t)T * 2052);
  CUDA_CHECK(cudaMemcpy(a.data(), selA.ptr, a.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(b.data(), selB.ptr, b.size() * 4, cudaMemcpyDeviceToHost));
  std::map<std::string, double> r;
  int bad = 0;
  for (int t = 0; t < T; ++t)
    for (int i = 0; i < 2052; ++i)
      if (a[(size_t)t * 2052 + i] != b[(size_t)t * 2052 + i]) {
        ++bad;
        break;
      }
  int vmin = 1 << 30;  // sanity: valid (>= 0) entries of the first 2048 slots of every one-pass row (2048 for a sparse row, p + 1 for a dense one)
  for (int t = 0; t < T; ++t) {
    int v = 0;
    for (int i = 0; i < 2048; ++i) v += b[(size_t)t * 2052 + i] >= 0;
    vmin = std::min(vmin, v);
  }
  r["rows"] = T;
  r["sel_rows_bad"] = bad;
  r["sel_valid_min"] = vmin;
  r["nblocks"] = N / 4;
  if (with_attn) {
    DeviceBuffer kc = DeviceBuffer::alloc((size_t)N * 512 * 2), vc = DeviceBuffer::alloc((size_t)N * 512 * 2);
    DeviceBuffer q = DeviceBuffer::alloc((size_t)T * 4096 * 2), gate = DeviceBuffer::alloc((size_t)T * 4096 * 2);
    fill(kc.as<bf16>(), (size_t)N * 512, seed * 7 + 3, 0, 1.0f);
    fill(vc.as<bf16>(), (size_t)N * 512, seed * 7 + 4, 0, 1.0f);
    fill(q.as<bf16>(), (size_t)T * 4096, seed * 7 + 5, 0, 1.0f);
    fill(gate.as<bf16>(), (size_t)T * 4096, seed * 7 + 6, 0, 1.0f);
    DeviceBuffer oa = DeviceBuffer::alloc((size_t)T * 4096 * 2), ob = DeviceBuffer::alloc((size_t)T * 4096 * 2);
    DeviceBuffer part = DeviceBuffer::alloc((size_t)8 * ATTN_PART_ROW * 4);
    AttnLanes al{};
    for (int t = 0; t < T; ++t) {
      AttnArgs aa{};
      aa.q = q.as<bf16>() + (size_t)t * 4096;
      aa.gate = gate.as<bf16>() + (size_t)t * 4096;
      aa.kc = kc.ptr;
      aa.vc = vc.ptr;
      aa.sel = selA.as<int32_t>() + (size_t)t * 2052;
      aa.part = part.as<float>();
      aa.fp8 = false;
      aa.scale = 0.0625f;
      aa.vs = 1.f;
      aa.ao = oa.as<bf16>() + (size_t)t * 4096;
      attn_decode(aa, 0);
      aa.sel = selB.as<int32_t>() + (size_t)t * 2052;
      aa.part = part.as<float>() + (size_t)t * ATTN_PART_ROW;
      aa.ao = ob.as<bf16>() + (size_t)t * 4096;
      al.a[t] = aa;
    }
    al.n = T;
    attn_decode_lanes(al, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint16_t> x((size_t)T * 4096), y((size_t)T * 4096);
    CUDA_CHECK(cudaMemcpy(x.data(), oa.ptr, x.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(y.data(), ob.ptr, y.size() * 2, cudaMemcpyDeviceToHost));
    int abad = 0;
    for (size_t i = 0; i < x.size(); ++i) abad += x[i] != y[i];
    r["attn_words_bad"] = abad;
  }
  return r;
}

// QB gate: the batched one-pass select (qsa_select_onepass_b: n <= 4 sequences with their OWN contexts N[i], row counts T[i], keys and queries, rows consecutive in one
// control block, ONE select launch over all rows) against the T = 1 qsa_select row by row on each sequence's own keys, bitwise on the [rows][2052] selection rows, and
// (with_attn) attn_decode_lanes on the one-pass rows (each lane on its sequence's own k / v cache) against the single-row attention on the old rows, bitwise.
struct QbPos { int v[8]; };
__global__ void qb_set_ctl_pos(FastCtl* c, QbPos p, int n) {  // QB gate: arbitrary per-row positions
  const int t = threadIdx.x;
  if (t < n) {
    c[t].tok = 0;
    c[t].pos = p.v[t];
    c[t].step = 0;
    c[t].pad = 0;
  }
}
std::map<std::string, double> qb_onepass_check(const std::vector<int>& Ns, const std::vector<int>& Ts, uint32_t seed, int mode, int with_attn, int pos_mode) {
  const int n = (int)Ns.size();
  if (n < 1 || n > 4 || (int)Ts.size() != n) throw std::runtime_error("qb_onepass_check: 1..4 sequences");
  int rows = 0, maxN = 0;
  for (int i = 0; i < n; ++i) {
    if (Ns[i] < 8 || Ts[i] < 1) throw std::runtime_error("qb_onepass_check: N >= 8, T >= 1");
    rows += Ts[i];
    maxN = std::max(maxN, Ns[i]);
  }
  if (rows > 8) throw std::runtime_error("qb_onepass_check: at most 8 rows");
  const int max_seq = maxN + 64;
  const float sg = mode == 0 ? 1.0f : 0.25f;
  std::vector<DeviceBuffer> iq, ck, kc, vc;
  std::vector<int> row0(n);
  DeviceBuffer ctl = DeviceBuffer::alloc(sizeof(FastCtl) * 8);
  int r0 = 0;
  std::vector<int> rowpos(8, 0);  // pos_mode 0: N - T + t (consecutive); 1: descending; 2: gapped (step 3) ascending; 3: row 0 the largest, the rest ascending below it
  for (int i = 0; i < n; ++i) {
    row0[i] = r0;
    const int nb = Ns[i] / 4 + 1;
    iq.push_back(DeviceBuffer::alloc((size_t)Ts[i] * 512 * 2));
    ck.push_back(DeviceBuffer::alloc((size_t)nb * 128 * 2));
    fill(iq[i].as<bf16>(), (size_t)Ts[i] * 512, seed * 13 + 4 * i + 1, mode, sg);
    fill(ck[i].as<bf16>(), (size_t)nb * 128, seed * 13 + 4 * i + 2, mode, sg);
    for (int t = 0; t < Ts[i]; ++t) {
      const int T = Ts[i], N = Ns[i];
      int p = N - T + t;
      if (pos_mode == 1) p = N - 1 - t;
      else if (pos_mode == 2) p = std::max(0, N - 1 - 3 * (T - 1 - t));
      else if (pos_mode == 4) p = t == 1 ? N - 1 : std::max(0, N - 5 - t);  // the middle row is the largest
      else if (pos_mode == 3) p = t == 0 ? N - 1 : std::max(0, N - 1 - (T - t));
      rowpos[r0 + t] = p;
    }
    r0 += Ts[i];
  }
  QbPos qp;
  for (int k = 0; k < 8; ++k) qp.v[k] = rowpos[k];
  qb_set_ctl_pos<<<1, 32>>>(ctl.as<FastCtl>(), qp, rows);
  DeviceBuffer ws;
  if (max_seq / 4 + 1 > QSA_ONCHIP_MAX_NB) ws = DeviceBuffer::alloc(pf_dec_ws_bytes(max_seq));
  DeviceBuffer selA = DeviceBuffer::alloc((size_t)rows * 2052 * 4), selB = DeviceBuffer::alloc((size_t)rows * 2052 * 4);
  DeviceBuffer ows = DeviceBuffer::alloc(qsa_onepass_ws_floats(max_seq) * 4);
  CUDA_CHECK(cudaMemset(selA.ptr, 0xff, selA.bytes));
  CUDA_CHECK(cudaMemset(selB.ptr, 0xff, selB.bytes));
  CUDA_CHECK(cudaDeviceSynchronize());
  DeviceBuffer ctl1 = DeviceBuffer::alloc(sizeof(FastCtl));
  for (int i = 0; i < n; ++i)
    for (int t = 0; t < Ts[i]; ++t) {
      qs_set_ctl<<<1, 32>>>(ctl1.as<FastCtl>(), rowpos[row0[i] + t], 1);
      SelArgs sa{ctl1.as<FastCtl>(), iq[i].as<bf16>() + (size_t)t * 512, ck[i].as<bf16>(), selA.as<int32_t>() + (size_t)(row0[i] + t) * 2052, max_seq, ws.as<float>()};
      qsa_select(sa, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
    }
  const int ld = pf_dec_ws_ld(max_seq);
  QsOnePassLanes ql{};
  for (int i = 0; i < n; ++i)
    ql.a[ql.n++] = QsOnePass{ctl.as<FastCtl>() + row0[i], iq[i].as<bf16>(), ck[i].as<bf16>(), selB.as<int32_t>() + (size_t)row0[i] * 2052,
                             ows.as<float>() + (size_t)row0[i] * ld, ld, Ts[i], max_seq};
  qsa_select_onepass_b(ql, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<int32_t> a((size_t)rows * 2052), b((size_t)rows * 2052);
  CUDA_CHECK(cudaMemcpy(a.data(), selA.ptr, a.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(b.data(), selB.ptr, b.size() * 4, cudaMemcpyDeviceToHost));
  std::map<std::string, double> r;
  int bad = 0, vmin = 1 << 30, sparse_rows = 0;
  for (int i = 0; i < n; ++i)
    for (int t = 0; t < Ts[i]; ++t) {
      const size_t o = (size_t)(row0[i] + t) * 2052;
      for (int k = 0; k < 2052; ++k)
        if (a[o + k] != b[o + k]) {
          ++bad;
          break;
        }
      if ((rowpos[row0[i] + t] + 1) / 4 > 512) {  // a sparse row must really hold 2048 selected keys
        int v = 0;
        for (int k = 0; k < 2048; ++k) v += b[o + k] >= 0;
        vmin = std::min(vmin, v);
        ++sparse_rows;
      }
    }
  r["rows"] = rows;
  r["sel_rows_bad"] = bad;
  r["sparse_rows"] = sparse_rows;
  r["sel_valid_min"] = sparse_rows ? vmin : 2048;
  if (with_attn) {
    DeviceBuffer q = DeviceBuffer::alloc((size_t)rows * 4096 * 2), gate = DeviceBuffer::alloc((size_t)rows * 4096 * 2);
    fill(q.as<bf16>(), (size_t)rows * 4096, seed * 13 + 9, 0, 1.0f);
    fill(gate.as<bf16>(), (size_t)rows * 4096, seed * 13 + 10, 0, 1.0f);
    for (int i = 0; i < n; ++i) {
      kc.push_back(DeviceBuffer::alloc((size_t)Ns[i] * 512 * 2));
      vc.push_back(DeviceBuffer::alloc((size_t)Ns[i] * 512 * 2));
      fill(kc[i].as<bf16>(), (size_t)Ns[i] * 512, seed * 13 + 4 * i + 3, 0, 1.0f);
      fill(vc[i].as<bf16>(), (size_t)Ns[i] * 512, seed * 13 + 4 * i + 4, 0, 1.0f);
    }
    DeviceBuffer oa = DeviceBuffer::alloc((size_t)rows * 4096 * 2), ob = DeviceBuffer::alloc((size_t)rows * 4096 * 2);
    DeviceBuffer part = DeviceBuffer::alloc((size_t)8 * ATTN_PART_ROW * 4);
    AttnLanes al{};
    for (int i = 0; i < n; ++i)
      for (int t = 0; t < Ts[i]; ++t) {
        const int rr = row0[i] + t;
        AttnArgs aa{};
        aa.q = q.as<bf16>() + (size_t)rr * 4096;
        aa.gate = gate.as<bf16>() + (size_t)rr * 4096;
        aa.kc = kc[i].ptr;
        aa.vc = vc[i].ptr;
        aa.sel = selA.as<int32_t>() + (size_t)rr * 2052;
        aa.part = part.as<float>();
        aa.fp8 = false;
        aa.scale = 0.0625f;
        aa.vs = 1.f;
        aa.ao = oa.as<bf16>() + (size_t)rr * 4096;
        attn_decode(aa, 0);
        aa.sel = selB.as<int32_t>() + (size_t)rr * 2052;
        aa.part = part.as<float>() + (size_t)rr * ATTN_PART_ROW;
        aa.ao = ob.as<bf16>() + (size_t)rr * 4096;
        al.a[rr] = aa;
      }
    al.n = rows;
    attn_decode_lanes(al, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint16_t> x((size_t)rows * 4096), y((size_t)rows * 4096);
    CUDA_CHECK(cudaMemcpy(x.data(), oa.ptr, x.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(y.data(), ob.ptr, y.size() * 2, cudaMemcpyDeviceToHost));
    int abad = 0;
    for (size_t k = 0; k < x.size(); ++k) abad += x[k] != y[k];
    r["attn_words_bad"] = abad;
  }
  return r;
}
}  // namespace q4m
