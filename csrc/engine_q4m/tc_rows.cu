// TC1 launchers, switch, main-weight registry and the conversions from the existing launchers' argument structs (docs/qwen4_tc_stage1_plan.md).
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_set>

#include "engine_q4m/spec.hpp"
#include "engine_q4m/tc_rows.hpp"
#include "engine_q4m/tc_rows_dispatch.hpp"
#include "engine_q4m/tc_rows_k.cuh"

namespace q4m {
namespace {
std::unordered_set<const void*>& reg() {
  static std::unordered_set<const void*> s;
  return s;
}
int sms() {
  static int n = 0;
  if (!n && cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, 0) != cudaSuccess) n = 48;
  return n;
}
template <class K>
int occ(K k, int threads, size_t smem) {
  static std::map<std::pair<const void*, size_t>, int> cache;
  auto key = std::make_pair((const void*)k, smem);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  int nb = 1;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k, threads, smem) != cudaSuccess || nb < 1) {
    cudaGetLastError();
    nb = 1;
  }
  return cache[key] = nb;
}
template <int K, int KS, int NST>
void set_attr() {
  if (cudaFuncSetAttribute(tck::tc_gemv_kernel<K, KS, NST>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)tck::tg_smem<NST>()) != cudaSuccess)
    throw std::runtime_error("tc_gemv: smem attribute");
}
template <class Kn>
void set_attr_k(Kn k, size_t bytes, const char* what) {
  if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes) != cudaSuccess) throw std::runtime_error(std::string(what) + ": smem attribute");
}
bool g_attr_done = false;
void ensure_attrs() {
  if (g_attr_done) return;
  set_attr<2048, 1, 3>();
  set_attr<2048, 1, 8>();
  set_attr<4096, 4, 3>();
  set_attr_k(tck::tc_hc_down_kernel<2>, tck::thd_smem(TMAX, 2), "tc_hc_down");
  set_attr_k(tck::tc_hc_down_kernel<4>, tck::thd_smem(4, 4), "tc_hc_down");
  set_attr_k(tck::tc_hc_up_kernel, tck::THU_SMEM, "tc_hc_up");
  set_attr_k(tck::tc_moe_gu_kernel<2>, tck::tgu_smem(2), "tc_moe_gu");
  set_attr_k(tck::tc_moe_gu_kernel<3>, tck::tgu_smem(3), "tc_moe_gu");
  for (int n = 2; n <= 4; ++n) {
    const size_t b = tck::tdn_smem(TMAX, n);
    if (n == 2) set_attr_k(tck::tc_moe_dn_kernel<2>, b, "tc_moe_dn");
    if (n == 3) set_attr_k(tck::tc_moe_dn_kernel<3>, b, "tc_moe_dn");
    if (n == 4) set_attr_k(tck::tc_moe_dn_kernel<4>, b, "tc_moe_dn");
  }
  g_attr_done = true;
}
}  // namespace

bool tc_rows_on() {
  static const bool on = [] {
    const char* e = std::getenv("DGXI_TC_ROWS");
    return e && e[0] == '1';
  }();
  return on;
}
void tc_register(const void* p) {
  if (p) reg().insert(p);
}
bool tc_registered(const void* p) { return p && reg().count(p); }

// MXFP8 code scratch of the quant pre-pass, one slot per stream (assigned on first use; allocated in tc_rows_warm, never inside a capture).
// Within a stream the pre-pass and its GEMV are ordered, so one slot per stream is enough.
namespace {
constexpr int kScrSlots = 8;
constexpr size_t kScrBytes = (size_t)TMAX * (4096 + 128);
struct ScrSlot {
  cudaStream_t s;
  uint8_t* p;
  bool used;
};
ScrSlot g_scr[kScrSlots];
uint8_t* scratch_for(cudaStream_t s) {
  for (auto& x : g_scr)
    if (x.used && x.s == s) return x.p;
  for (auto& x : g_scr)
    if (!x.used && x.p) {
      x.used = true;
      x.s = s;
      return x.p;
    }
  throw std::runtime_error("TC1: no quant scratch slot left (tc_rows_warm not called, or more than 8 streams)");
}
}  // namespace
void tc_rows_warm() {
  sms();
  ensure_attrs();
  for (auto& x : g_scr)
    if (!x.p && cudaMalloc(&x.p, kScrBytes) != cudaSuccess) throw std::runtime_error("tc_rows_warm: scratch");
  occ(tck::tc_gemv_kernel<2048, 1, 3>, 128, tck::tg_smem<3>());
}

int tc_gemv(const TcGemvP& p0, cudaStream_t s) {
  ensure_attrs();
  TcGemvP p = p0;
  if (p.T < 1 || p.T > TMAX) throw std::runtime_error("tc_gemv: T must be 1..8");
  if (p.nseg < 1 || p.nseg > 4) throw std::runtime_error("tc_gemv: bad segment count");
  bool nq = false, nr = false;
  p.tile0[0] = 0;
  for (int i = 0; i < p.nseg; ++i) {
    (p.seg[i].fmt == GFMT_MXFP8 ? nq : nr) = true;
    p.tile0[i + 1] = p.tile0[i] + (p.seg[i].rows + 15) / 16;
    if (p.seg[i].epi == EPI_GDNCONV && p.T != 1) throw std::runtime_error("tc_gemv: GDNCONV needs T = 1");
    if (p.seg[i].epi == EPI_ARGMAX && p.K != 2048) throw std::runtime_error("tc_gemv: ARGMAX needs K = 2048");
  }
  if (p.pro == PRO_GDNNORM && (p.K != 4096 || nr)) throw std::runtime_error("tc_gemv: PRO_GDNNORM needs K = 4096 MXFP8");
  if (nr && !p.x) throw std::runtime_error("tc_gemv: BF16 segments need the raw rows x");
  if (nq && !p.xc) throw std::runtime_error("tc_gemv: MXFP8 segments need the codes xc (tc_quant_rows / tc_gemv_q)");
  const int ntiles = p.tile0[p.nseg];
  int blocks;
  if (p.K == 2048) {
    const size_t smem = tck::tg_smem<3>();
    if (p.am_val) {  // the argmax head: a persistent grid (few partials)
      const int warps = occ(tck::tc_gemv_kernel<2048, 1, 3>, 128, smem) * sms() * 4;
      const int per_warp = std::max(1, (ntiles + warps - 1) / warps);
      blocks = (ntiles + 4 * per_warp - 1) / (4 * per_warp);
      if (p.am_stride > 0 && blocks > p.am_stride) throw std::runtime_error("tc_gemv: too many argmax partials");
    } else {
      blocks = (ntiles + 3) / 4;  // one tile per warp
    }
    // few tiles (router + shared gate: 17): the warps stream many groups each, so the ring goes 7 groups deep
    if (ntiles <= 64 && !p.am_val) launch_pdl(tck::tc_gemv_kernel<2048, 1, 8>, dim3(blocks), dim3(128), tck::tg_smem<8>(), s, p);
    else launch_pdl(tck::tc_gemv_kernel<2048, 1, 3>, dim3(blocks), dim3(128), smem, s, p);
  } else if (p.K == 4096) {
    if (p.am_val) throw std::runtime_error("tc_gemv: ARGMAX needs K = 2048");
    if (nr) throw std::runtime_error("tc_gemv: K = 4096 takes MXFP8 segments only");
    blocks = ntiles;  // one tile per CTA
    launch_pdl(tck::tc_gemv_kernel<4096, 4, 3>, dim3(blocks), dim3(128), tck::tg_smem<3>(), s, p);
  } else {
    throw std::runtime_error("tc_gemv: unsupported K");
  }
  return blocks;
}
int tc_gemv_q(const TcGemvP& p0, cudaStream_t s) {
  TcGemvP p = p0;
  bool nq = false;
  for (int i = 0; i < p.nseg; ++i) nq |= p.seg[i].fmt == GFMT_MXFP8;
  if (nq && !p.xc) {
    uint8_t* xc = scratch_for(s);
    tc_quant_rows(p, xc, s);
    p.xc = xc;
  }
  return tc_gemv(p, s);
}
void tc_quant_rows(const TcGemvP& p, uint8_t* xc, cudaStream_t s) {
  if (p.K == 4096) launch_pdl(tck::tc_quant_kernel<4096>, dim3(p.pro == PRO_GDNNORM ? 4 : 16, p.T), dim3(256), 0, s, p, xc);
  else if (p.K == 2048) launch_pdl(tck::tc_quant_kernel<2048>, dim3(8, p.T), dim3(256), 0, s, p, xc);
  else throw std::runtime_error("tc_quant_rows: unsupported K");
}
void tc_hc_down(const TcHcP& a, cudaStream_t s) {
  ensure_attrs();
  if (a.T < 1 || a.T > TMAX) throw std::runtime_error("tc_hc_down: T must be 1..8");
  const int tiles = a.inject ? 17 : 16;
  // ring depth: 4 stages up to T = 4 (T = 1 decode step -0.34 ms: b6 against b7), 2 above (3 was slower at T = 8: 64.8 against 56.2 us)
  if (a.T <= 4) launch_pdl(tck::tc_hc_down_kernel<4>, dim3((tiles + 1) / 2, 4), dim3(256), tck::thd_smem(a.T, 4), s, a);
  else launch_pdl(tck::tc_hc_down_kernel<2>, dim3((tiles + 1) / 2, 4), dim3(256), tck::thd_smem(a.T, 2), s, a);
}
void tc_hc_up(const TcHcP& a, cudaStream_t s) {
  ensure_attrs();
  launch_pdl(tck::tc_hc_up_kernel, dim3(H / 16), dim3(256), tck::THU_SMEM, s, a);
}
namespace {
int g_gu_nst = 0, g_dn_nst = 3;  // ring depths of the MoE kernels (tc_moe_set_nst: bench hook); gate/up 0 = auto: 2 at T = 1 (one wave of CTAs), else 3 (bench5: -7 % at T >= 2)
}
void tc_moe_set_nst(int gu, int dn) {
  g_gu_nst = gu;
  g_dn_nst = dn;
}
void tc_moe_gate_up(const TcMoeP& a, cudaStream_t s) {
  ensure_attrs();
  if (a.T < 1 || a.T > TMAX) throw std::runtime_error("tc_moe: T must be 1..8");
  const dim3 g(a.maxu * 8 + 32);
  const int nst = g_gu_nst ? g_gu_nst : (a.T == 1 ? 2 : 3);
  if (nst == 3) launch_pdl(tck::tc_moe_gu_kernel<3>, g, dim3(128), tck::tgu_smem(3), s, a);
  else launch_pdl(tck::tc_moe_gu_kernel<2>, g, dim3(128), tck::tgu_smem(2), s, a);
}
void tc_moe_down(const TcMoeP& a, cudaStream_t s) {
  ensure_attrs();
  const dim3 g(H / 16);
  if (g_dn_nst == 2) launch_pdl(tck::tc_moe_dn_kernel<2>, g, dim3(128), tck::tdn_smem(a.T, 2), s, a);
  else if (g_dn_nst == 4) launch_pdl(tck::tc_moe_dn_kernel<4>, g, dim3(128), tck::tdn_smem(a.T, 4), s, a);
  else launch_pdl(tck::tc_moe_dn_kernel<3>, g, dim3(128), tck::tdn_smem(a.T, 3), s, a);
}

// ------------------------------------------------------------------------------------------------------------- SH2 recompute (TC)
// The exact recompute of the screening head's candidates with the TC lm_head arithmetic: for candidate v the warp runs the 128 k16 MMAs of
// the lm_head kernel (KS = 1, same k order, RN) with v at its own row position v % 16 of the tile and the other 15 A rows zero. An output
// element depends only on its own A row and B column (TC1 probe, both A rows and B columns), so the logit is bitwise the full TC head's.
namespace {
__global__ void __launch_bounds__(256, 1) tc_scr_recompute_kernel(const ScrArgs a) {
  constexpr int K = 2048;
  extern __shared__ __align__(16) uint8_t smx[];
  __shared__ float red_v[TMAX][8];
  __shared__ int red_i[TMAX][8];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3, V = a.V, T = a.T;
  pdl_wait();
  pdl_trigger();
  if (*a.w.fb) return;
  for (int idx = tid; idx < T * (K / 8); idx += 256) {
    const int t = idx / (K / 8), c = idx % (K / 8);
    *reinterpret_cast<uint4*>(smx + t * (2 * K + 16) + c * 16) = *reinterpret_cast<const uint4*>(a.h + (size_t)t * a.hstride + c * 8);
  }
  __syncthreads();
  const bool cv = g < T;
  const uint8_t* br = smx + (cv ? g : 0) * (2 * K + 16) + 4 * q;
  for (int t = 0; t < T; ++t) {
    float bv = -INFINITY;
    int bi = INT_MAX;
    const int n = min(a.w.cnt[t * SCR_G + blockIdx.x], SCR_CAP);
    const int32_t* slab = a.w.slab + ((size_t)t * SCR_G + blockIdx.x) * SCR_CAP;
    for (int j = warp; j < n; j += 8) {
      const int v = slab[j], pr = v & 15;
      const uint8_t* row = reinterpret_cast<const uint8_t*>(a.w16) + (size_t)v * K * 2 + 4 * q;
      const bool v0 = pr < 8 && g == pr, v8 = pr >= 8 && g + 8 == pr;
      float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
      for (int ks = 0; ks < 2 * K / 32; ++ks) {
        uint32_t af[4];
        tck::ldA(af, row, row, v0, v8, ks * 32);
        const uint32_t bb[2] = {cv ? tck::ls32(br + ks * 32) : 0u, cv ? tck::ls32(br + ks * 32 + 16) : 0u};
        tck::mbf(c, af, bb);
      }
      const int src = (pr & 7) * 4 + (t >> 1), ei = (pr >= 8 ? 2 : 0) + (t & 1);
      const float mine = ei == 0 ? c[0] : ei == 1 ? c[1] : ei == 2 ? c[2] : c[3];
      const float a0 = __shfl_sync(0xffffffffu, mine, src);
      if (lane == 0) {
        const bf16 bb = __float2bfloat16_rn(a0);
        a.logits[(size_t)t * V + v] = bb;
        const float val = __bfloat162float(bb);
        if (val > bv || (val == bv && v < bi)) {
          bv = val;
          bi = v;
        }
      }
    }
    if (lane == 0) {
      red_v[t][warp] = bv;
      red_i[t][warp] = bi;
    }
  }
  __syncthreads();
  if (tid < T) {
    const int t = tid;
    float mv = red_v[t][0];
    int mi = red_i[t][0];
    for (int w = 1; w < 8; ++w)
      if (red_v[t][w] > mv || (red_v[t][w] == mv && red_i[t][w] < mi)) {
        mv = red_v[t][w];
        mi = red_i[t][w];
      }
    a.am_val[(size_t)t * a.am_stride + blockIdx.x] = mv;
    a.am_idx[(size_t)t * a.am_stride + blockIdx.x] = mi;
  }
}
}  // namespace
bool tc_try_scr_recompute(const ScrArgs& a, cudaStream_t s) {
  if (!tc_registered(a.w16)) return false;
  launch_pdl(tc_scr_recompute_kernel, dim3(SCR_G), dim3(256), (size_t)a.T * (2 * 2048 + 16), s, a);
  return true;
}

// ------------------------------------------------------------------------------------------------------------- dispatch from the old launchers
namespace {
bool segs_claimed(int nseg, const uint8_t* const* w) {
  int n = 0;
  for (int i = 0; i < nseg; ++i) n += tc_registered(w[i]);
  if (n == 0) return false;
  if (n != nseg) throw std::runtime_error("TC1: a GEMV mixes registered and unregistered weights");
  return true;
}
}  // namespace

bool tc_try_gemv(const GemvParams& g, cudaStream_t s, int* blocks) {
  const uint8_t* w[4];
  for (int i = 0; i < g.nseg; ++i) w[i] = g.seg[i].w;
  if (!segs_claimed(g.nseg, w)) return false;
  TcGemvP p{};
  p.nseg = g.nseg;
  for (int i = 0; i < g.nseg; ++i) p.seg[i] = TcSeg{g.seg[i].w, g.seg[i].sc, g.seg[i].rows, g.seg[i].fmt, g.seg[i].epi, g.seg[i].y, 0};
  p.K = g.K;
  p.T = 1;
  p.x = g.x;
  p.xstride = g.K;
  p.pro = g.pro;
  p.z = g.z;
  p.gnorm_w = g.gnorm_w;
  p.eps = g.eps;
  p.dbg_y = g.dbg_y;
  p.conv_w = g.conv_w;
  p.conv_state = g.conv_state;
  p.conv_out = g.conv_out;
  p.Xres = g.Xres;
  p.inj = g.inj;
  p.Xout = g.Xout;
  p.am_val = g.am_val;
  p.am_idx = g.am_idx;
  p.am_stride = g.am_val ? 4096 : 0;
  *blocks = tc_gemv_q(p, s);
  return true;
}
bool tc_try_rgemv(const RGemvParams& g, cudaStream_t s, int* blocks) {
  const uint8_t* w[4];
  for (int i = 0; i < g.nseg; ++i) w[i] = g.seg[i].w;
  if (!segs_claimed(g.nseg, w)) return false;
  TcGemvP p{};
  p.nseg = g.nseg;
  for (int i = 0; i < g.nseg; ++i) p.seg[i] = TcSeg{g.seg[i].w, g.seg[i].sc, g.seg[i].rows, g.seg[i].fmt, g.seg[i].epi, g.seg[i].y, g.seg[i].ystride};
  p.K = g.K;
  p.T = g.T;
  // TC mode: the kernel quantises the raw rows itself (a pre-quantised bf16 xq does not identify the MXFP8 code / scale pair)
  if (!g.x) throw std::runtime_error("TC1: rgemv on main-model weights needs the raw activation rows (x), not only xq");
  p.x = g.x;
  p.xstride = g.xstride;
  p.pro = g.pro;
  p.z = g.z;
  p.gnorm_w = g.gnorm_w;
  p.eps = g.eps;
  p.Xres = g.Xres;
  p.inj = g.inj;
  p.Xout = g.Xout;
  p.am_val = g.am_val;
  p.am_idx = g.am_idx;
  p.am_stride = g.am_stride;
  p.active = g.active;
  *blocks = tc_gemv_q(p, s);
  return true;
}
bool tc_try_hc_down(const HcFastArgs& a, cudaStream_t s) {
  if (!tc_registered(a.down)) return false;
  TcHcP p{1, a.X, a.norm_w, a.eps, a.down, a.inject, a.up, a.part, a.rr, a.bi, nullptr, a.inj, a.dbg_xn, a.dbg_lowrank};
  tc_hc_down(p, s);
  return true;
}
bool tc_try_hc_up(const HcFastArgs& a, cudaStream_t s) {
  if (!tc_registered(a.down)) return false;
  TcHcP p{1, a.X, a.norm_w, a.eps, a.down, a.inject, a.up, a.part, a.rr, a.bi, nullptr, a.inj, a.dbg_xn, a.dbg_lowrank};
  tc_hc_up(p, s);
  return true;
}
bool tc_try_rhc_down(const RHcArgs& a, cudaStream_t s) {
  if (!tc_registered(a.down)) return false;
  TcHcP p{a.T, a.X, a.norm_w, a.eps, a.down, a.inject, a.up, a.part, a.rr, a.bi, a.bi2, a.inj, nullptr, nullptr};
  tc_hc_down(p, s);
  return true;
}
bool tc_try_rhc_up(const RHcArgs& a, cudaStream_t s) {
  if (!tc_registered(a.down)) return false;
  TcHcP p{a.T, a.X, a.norm_w, a.eps, a.down, a.inject, a.up, a.part, a.rr, a.bi, a.bi2, a.inj, nullptr, nullptr};
  tc_hc_up(p, s);
  return true;
}
namespace {
// the TC intermediate buffers live in the caller's hq buffer (f32-sized [T][9][512]): bf16 h, then the requantised codes and scales
void hq_split(float* hq, int T, TcMoeP& p) {
  p.hq = reinterpret_cast<bf16*>(hq);
  p.hc = reinterpret_cast<uint8_t*>(hq) + (size_t)T * 9 * INTER * 2;
  p.hs = p.hc + (size_t)T * 8 * 256;
}
TcMoeP from_fast(const MoeFastArgs& a) {
  TcMoeP p{};
  p.T = 1;
  p.t1 = true;
  p.maxu = TOPK;
  p.bi = a.bi;
  p.rlog = a.rlog;
  p.rlog_stride = 0;
  p.ids = a.ids;
  p.wts = a.wts;
  p.w13 = a.w13;
  p.s13 = a.s13;
  p.w2 = a.w2;
  p.s2 = a.s2;
  p.qs = a.qs;
  p.shg = a.shg_w;
  p.shu = a.shu_w;
  p.shd = a.shd_w;
  hq_split(a.hq, 1, p);
  p.Xm = a.Xm;
  p.inj = a.inj;
  p.Xout = a.Xout;
  p.moe_out = a.moe_out;
  p.dbg_shared = a.dbg_shared;
  p.dbg_routed = a.dbg_routed;
  return p;
}
TcMoeP from_rows(const RMoeArgs& a) {
  TcMoeP p{};
  p.T = a.T;
  p.t1 = false;
  p.maxu = std::min(64, a.T * TOPK);
  p.bi = a.bi;
  p.rlog = a.rlog;
  p.rlog_stride = 264;
  p.ids = a.ids;
  p.wts = a.wts;
  p.u_exp = a.u_exp;
  p.u_mask = a.u_mask;
  p.u_slot = a.u_slot;
  p.n_u = a.n_u;
  p.w13 = a.w13;
  p.s13 = a.s13;
  p.w2 = a.w2;
  p.s2 = a.s2;
  p.qs = a.qs;
  p.shg = a.shg_w;
  p.shu = a.shu_w;
  p.shd = a.shd_w;
  hq_split(a.hq, a.T, p);
  p.Xm = a.Xm;
  p.inj = a.inj;
  p.Xout = a.Xout;
  return p;
}
}  // namespace
bool tc_try_moe_gate_up(const MoeFastArgs& a, cudaStream_t s) {
  if (!tc_registered(a.w13)) return false;
  tc_moe_gate_up(from_fast(a), s);
  return true;
}
bool tc_try_moe_down(const MoeFastArgs& a, cudaStream_t s) {
  if (!tc_registered(a.w13)) return false;
  tc_moe_down(from_fast(a), s);
  return true;
}
bool tc_try_rmoe_gate_up(const RMoeArgs& a, cudaStream_t s) {
  if (a.bf16_experts || !tc_registered(a.w13)) return false;
  tc_moe_gate_up(from_rows(a), s);
  return true;
}
bool tc_try_rmoe_down(const RMoeArgs& a, cudaStream_t s) {
  if (a.bf16_experts || !tc_registered(a.w13)) return false;
  tc_moe_down(from_rows(a), s);
  return true;
}

}  // namespace q4m
