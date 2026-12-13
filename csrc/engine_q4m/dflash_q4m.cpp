// S2: DFlash2 block drafter inside the q4m speculative cycle (docs/qwen4_dflash_plan.md S2). Weights, the context / query launch sequences, the solo greedy
// cycle (a duplicate of spec_launch_verify with the tap copies and the drafter appended), the prefill taps, the first draft and the test seams.
// The verify rows, accept, replay and commit are the existing kernels unchanged, so greedy output equals non-speculative output whatever the drafter proposes.
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

#include "engine_q4m/dflash_policy.hpp"  // A2
#include "engine_q4m/dflash_q4m.hpp"
#include "engine_q4m/spec.hpp"  // DQ: rmoe_quant_fp4
#include "engine_q4m/dflash_sample.hpp"  // S3
#include "engine_q4m/engine.hpp"
#include "engine_q4m/screen_head.hpp"  // SH2
#include "engine_q4m/fast.hpp"
#include "engine_q4m/fast_ctx.hpp"
#include "engine_q4m/pf_q4m_ops.hpp"  // S4: pg_gemm (the context step over prompt rows)
#include "engine_q4m/spec.hpp"
#include "engine_q4m/spec_ctx.hpp"
#include "engine_q4m/ple_q4m_stage.hpp"

namespace q4m {
namespace {
using clk = std::chrono::steady_clock;
double ms_since(clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); }

std::atomic<int> g_df_default{-1};
constexpr int kTapLayer[DF_TAPS] = {20, 24, 28, 32, 36};  // target_layer_ids [19, 23, 27, 31, 35] + 1 (vLLM's conversion): the entry of these layers

struct StFile {
  int fd = -1;
  uint8_t* map = nullptr;
  size_t size = 0, data0 = 0;
  nlohmann::json hdr;
  explicit StFile(const std::string& path) {
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("dflash: cannot open " + path);
    struct stat st;
    fstat(fd, &st);
    size = (size_t)st.st_size;
    map = (uint8_t*)mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) throw std::runtime_error("dflash: mmap failed");
    uint64_t n;
    if (size < 8) throw std::runtime_error("dflash: safetensors file too small");
    std::memcpy(&n, map, 8);
    if (8 + n > size) throw std::runtime_error("dflash: bad safetensors header");
    hdr = nlohmann::json::parse(std::string((const char*)map + 8, n));
    data0 = 8 + n;
  }
  ~StFile() {
    if (map && map != MAP_FAILED) munmap(map, size);
    if (fd >= 0) ::close(fd);
  }
  const uint8_t* get(const std::string& name, size_t want_bytes, std::vector<int64_t> shape) const {
    if (!hdr.contains(name)) throw std::runtime_error("dflash: tensor missing: " + name);
    const auto& t = hdr[name];
    if (t["dtype"].get<std::string>() != "BF16") throw std::runtime_error("dflash: " + name + " is not BF16");
    std::vector<int64_t> sh = t["shape"].get<std::vector<int64_t>>();
    if (sh != shape) throw std::runtime_error("dflash: bad shape of " + name);
    const size_t b = t["data_offsets"][0].get<size_t>(), e = t["data_offsets"][1].get<size_t>();
    if (e < b || data0 + e > size) throw std::runtime_error("dflash: data offsets of " + name + " lie outside the file");
    if (e - b != want_bytes) throw std::runtime_error("dflash: bad size of " + name);
    return map + data0 + b;
  }
};

DeviceBuffer up(const StFile& f, const std::string& name, std::vector<int64_t> shape) {
  size_t n = 2;
  for (auto d : shape) n *= (size_t)d;
  const uint8_t* p = f.get(name, n, shape);
  DeviceBuffer b = DeviceBuffer::alloc(n);
  CUDA_CHECK(cudaMemcpy(b.ptr, p, n, cudaMemcpyHostToDevice));
  return b;
}
}  // namespace

int df_default_drafter() {
  int v = g_df_default.load();
  if (v < 0) {
    const char* e = std::getenv("DGXI_SPEC_DRAFTER");
    v = (e && std::string(e) == "dflash") ? 1 : 0;
    g_df_default.store(v);
  }
  return v;
}
void set_dflash_default(bool on) { g_df_default.store(on ? 1 : 0); }

// ---------------------------------------------------------------------------------------------------------------------------------- state
struct Engine::DfCtx {
  std::string dir;
  std::vector<DeviceBuffer> keep;
  DfWeights w{};
  DeviceBuffer pool;
  size_t off = 0;
  template <class T>
  T* take(size_t n) {
    const size_t a = (n * sizeof(T) + 255) & ~size_t(255);
    if (off + a > pool.bytes) throw std::runtime_error("dflash pool exhausted");
    T* p = reinterpret_cast<T*>(static_cast<char*>(pool.ptr) + off);
    off += a;
    return p;
  }
  bf16* tapdec[DF_TAPS];  // [8][2048] each: the five tap rows of the verify rows
  bf16* ptap;  // [2048][10240] prefill tap ring
  bf16 *ctx_h, *ctx_n, *kvout;
  bf16 *kring, *vring;
  bf16 *X0, *hn, *res, *coef, *hc1, *qkv, *qbuf, *ao, *ho, *hf, *hn2, *coef2, *hm, *gu, *dn, *hout, *hid;
  float *part_acc, *part_ml;
  bf16* dflog;
  float* pval;
  int32_t* ppos;
  int32_t* cand_tok;
  float* cand_val;
  bf16* gsel;
  float* scores;
  int32_t* widx;
  ~DfCtx() {
    if (hsc) cudaFreeHost(hsc);
    if (hpld) cudaFreeHost(hpld);
  }
  int32_t* hpld = nullptr;  // PLD1: pinned host copy of the PLD drafts (one H2D copy per PLD cycle, before the graph launch)
  float* hsc = nullptr;  // A2: pinned host copy of the walk scores [8][16] (read by the width policy after the cycle's sync)
  int32_t* dpos;
  bool dump = false;
  bool rope_bf16 = false;
  std::vector<DfRound> rounds;
  int skip = 0;  // timing seam (df_set_skip): bit 1 taps, 2 context step, 4 the five layers, 8 head + selector, 16 attention kernels, 32 conv / rmsnorm kernels
};

void Engine::df_load(const std::string& dir) {
  if (df_) return;
  spec_alloc();
  auto c = std::make_shared<DfCtx>();
  DfCtx& D = *c;
  D.dir = dir;
  {
    std::ifstream cf(dir + "/config.json");
    if (!cf) throw std::runtime_error("dflash: cannot read " + dir + "/config.json");
    nlohmann::json j = nlohmann::json::parse(cf);
    try {
      const auto& d = j.at("dflash_config");
      const double theta = j.at("rope_parameters").at("rope_theta").get<double>();
      if (j.at("hidden_size") != 2048 || j.at("num_hidden_layers") != 5 || j.at("num_attention_heads") != 16 || j.at("num_key_value_heads") != 2 ||
          j.at("head_dim") != 128 || j.at("intermediate_size") != 6144 || j.at("sliding_window") != 2048 ||
          d.at("target_layer_ids") != nlohmann::json::array({19, 23, 27, 31, 35}) || d.at("mask_token_id") != DF_MASK_TOKEN || d.at("selector_rank") != 256 ||
          d.at("selector_top_k") != 16 || d.at("conv_kernel_size") != 2 || d.at("conv_group_size") != 16 || theta != 1.0e7 || std::abs(j.at("rms_norm_eps").get<double>() - 1e-6) > 1e-12)
        throw std::runtime_error("dflash: the checkpoint's config is not the DFlash2 drafter this code was written for");
    } catch (const nlohmann::json::exception& ex) {
      throw std::runtime_error(std::string("dflash: config.json is missing a key the loader needs: ") + ex.what());
    }
  }
  StFile f(dir + "/model.safetensors");
  auto keep = [&](DeviceBuffer&& b) {
    const void* p = b.ptr;
    D.keep.push_back(std::move(b));
    return static_cast<const bf16*>(p);
  };
  const int64_t Hh = DF_H;
  // DGXI_DF_WFMT (default mxfp8; bf16 = as shipped): the big matrices (fc, qkv, o, gate / up, down, context K / V) are quantised to e4m3 with ue8m0 block scales at load (W8A16: bf16 activations);
  // the small ones (conv kernel projections, selector projection and codebooks, norms) stay BF16. Proposals only (acceptance), never exactness.
  const char* wf_env = std::getenv("DGXI_DF_WFMT");
  const bool fp8 = !(wf_env && std::string(wf_env) == "bf16");
  auto big = [&](DeviceBuffer&& b, long N, int K, const uint8_t** sc) -> const bf16* {
    if (!fp8) {
      *sc = nullptr;
      return keep(std::move(b));
    }
    DeviceBuffer q = DeviceBuffer::alloc((size_t)N * K), s_ = DeviceBuffer::alloc((size_t)N * (K / 32));
    df_quantize(b.as<bf16>(), N, K, q.as<uint8_t>(), s_.as<uint8_t>(), 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    b.reset();
    *sc = s_.as<uint8_t>();
    D.keep.push_back(std::move(s_));
    return keep(std::move(q));
  };
  const char* fp4_env = std::getenv("DGXI_DF_MLP_FP4");
  const bool fp4 = fp4_env && *fp4_env && std::string(fp4_env) != "0";
  auto fp4q = [&](DeviceBuffer&& b, long N, int K, const uint8_t** w, const uint8_t** sc, float* gs) {
    DeviceBuffer q = DeviceBuffer::alloc((size_t)N * K / 2), s_ = DeviceBuffer::alloc((size_t)N * K / 16), g = DeviceBuffer::alloc(16);
    rmoe_quant_fp4(b.as<bf16>(), 1, N * (long)K, q.as<uint8_t>(), s_.as<uint8_t>(), g.as<float>(), 0, 0);
    CUDA_CHECK(cudaMemcpy(gs, g.ptr, 4, cudaMemcpyDeviceToHost));
    b.reset();
    *w = q.as<uint8_t>();
    *sc = s_.as<uint8_t>();
    D.keep.push_back(std::move(q));
    D.keep.push_back(std::move(s_));
    D.keep.push_back(std::move(g));
  };
  D.w.fc = big(up(f, "fc.weight", {Hh, DF_KTAP}), Hh, DF_KTAP, &D.w.sfc);
  D.w.hidden_norm = keep(up(f, "hidden_norm.weight", {Hh}));
  D.w.norm = keep(up(f, "norm.weight", {Hh}));
  D.w.sel_hp = keep(up(f, "candidate_selector.hidden_projection.weight", {DF_RANK, Hh}));
  D.w.pred = keep(up(f, "candidate_selector.predecessor_codebook", {VOCAB, DF_RANK}));
  D.w.succ = keep(up(f, "candidate_selector.successor_codebook", {VOCAB, DF_RANK}));
  DeviceBuffer wkv = DeviceBuffer::alloc((size_t)DF_L * 512 * Hh * 2);
  for (int l = 0; l < DF_L; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    DfLayerW& L = D.w.L[l];
    DeviceBuffer qkv = DeviceBuffer::alloc((size_t)DF_QKV * Hh * 2);
    const size_t qb = (size_t)2048 * Hh * 2, kb = (size_t)256 * Hh * 2;
    const uint8_t* q = f.get(p + "self_attn.q_proj.weight", qb, {2048, Hh});
    const uint8_t* k = f.get(p + "self_attn.k_proj.weight", kb, {256, Hh});
    const uint8_t* v = f.get(p + "self_attn.v_proj.weight", kb, {256, Hh});
    CUDA_CHECK(cudaMemcpy(qkv.as<uint8_t>(), q, qb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(qkv.as<uint8_t>() + qb, k, kb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(qkv.as<uint8_t>() + qb + kb, v, kb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(wkv.as<uint8_t>() + (size_t)l * 512 * Hh * 2, k, kb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(wkv.as<uint8_t>() + (size_t)l * 512 * Hh * 2 + kb, v, kb, cudaMemcpyHostToDevice));
    L.wqkv = big(std::move(qkv), DF_QKV, DF_H, &L.sqkv);
    L.wo = big(up(f, p + "self_attn.o_proj.weight", {Hh, Hh}), Hh, DF_H, &L.so);
    DeviceBuffer gu = DeviceBuffer::alloc((size_t)2 * DF_INTER * Hh * 2);
    const size_t gb = (size_t)DF_INTER * Hh * 2;
    CUDA_CHECK(cudaMemcpy(gu.as<uint8_t>(), f.get(p + "mlp.gate_proj.weight", gb, {DF_INTER, Hh}), gb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(gu.as<uint8_t>() + gb, f.get(p + "mlp.up_proj.weight", gb, {DF_INTER, Hh}), gb, cudaMemcpyHostToDevice));
    if (fp4) {  // DQ (DGXI_DF_MLP_FP4): the MLP matrices NVFP4 weight-only (gate / up and down; the rest stays W8A16)
      fp4q(std::move(gu), 2 * DF_INTER, DF_H, &L.fgu, &L.fsgu, &L.gsgu);
      fp4q(up(f, p + "mlp.down_proj.weight", {Hh, DF_INTER}), Hh, DF_INTER, &L.fdown, &L.fsdown, &L.gsdown);
      L.wgu = L.wdown = nullptr;
      L.sgu = L.sdown = nullptr;
    } else {
      L.wgu = big(std::move(gu), 2 * DF_INTER, DF_H, &L.sgu);
      L.wdown = big(up(f, p + "mlp.down_proj.weight", {Hh, DF_INTER}), Hh, DF_INTER, &L.sdown);
    }
    L.attn_kp = keep(up(f, p + "attention_conv.kernel_projection.weight", {512, Hh}));
    L.mlp_kp = keep(up(f, p + "mlp_conv.kernel_projection.weight", {512, Hh}));
    L.attn_base = keep(up(f, p + "attention_conv.base_kernel", {2, 2, Hh}));
    L.mlp_base = keep(up(f, p + "mlp_conv.base_kernel", {2, 2, Hh}));
    L.in_ln = keep(up(f, p + "input_layernorm.weight", {Hh}));
    L.post_ln = keep(up(f, p + "post_attention_layernorm.weight", {Hh}));
    L.qn = keep(up(f, p + "self_attn.q_norm.weight", {DF_HD}));
    L.kn = keep(up(f, p + "self_attn.k_norm.weight", {DF_HD}));
  }
  D.w.wkv = big(std::move(wkv), (long)DF_L * 512, DF_H, &D.w.swkv);
  // scratch
  D.pool = DeviceBuffer::alloc((size_t)120 << 20);
  CUDA_CHECK(cudaMemset(D.pool.ptr, 0, D.pool.bytes));
  for (int j = 0; j < DF_TAPS; ++j) D.tapdec[j] = D.take<bf16>((size_t)TMAX * DF_H);
  D.ptap = D.take<bf16>((size_t)DF_CTXMAX * DF_KTAP);
  D.ctx_h = D.take<bf16>((size_t)DF_CTXMAX * DF_H);
  D.ctx_n = D.take<bf16>((size_t)DF_CTXMAX * DF_H);
  D.kvout = D.take<bf16>((size_t)DF_CTXMAX * 2560);
  D.kring = D.take<bf16>((size_t)DF_L * DF_RING * 256);
  D.vring = D.take<bf16>((size_t)DF_L * DF_RING * 256);
  const size_t R = DF_MAXQ;
  D.X0 = D.take<bf16>(R * DF_H);
  D.hn = D.take<bf16>(R * DF_H);
  D.res = D.take<bf16>(R * DF_H);
  D.coef = D.take<bf16>(R * 512);
  D.hc1 = D.take<bf16>(R * DF_H);
  D.qkv = D.take<bf16>(R * DF_QKV);
  D.qbuf = D.take<bf16>(R * DF_H);
  D.ao = D.take<bf16>(R * DF_H);
  D.ho = D.take<bf16>(R * DF_H);
  D.hf = D.take<bf16>(R * DF_H);
  D.hn2 = D.take<bf16>(R * DF_H);
  D.coef2 = D.take<bf16>(R * 512);
  D.hm = D.take<bf16>(R * DF_H);
  D.gu = D.take<bf16>(R * 2 * DF_INTER);
  D.dn = D.take<bf16>(R * DF_H);
  D.hout = D.take<bf16>(R * DF_H);
  D.hid = D.take<bf16>(R * DF_H);
  D.part_acc = D.take<float>((size_t)2 * DF_NCH * 64 * 128);
  D.part_ml = D.take<float>((size_t)2 * DF_NCH * 64 * 2);
  D.dflog = D.take<bf16>((size_t)7 * VOCAB);
  D.pval = D.take<float>((size_t)7 * ((VOCAB + DF_TOPCH - 1) / DF_TOPCH) * DF_KSEL);
  D.ppos = D.take<int32_t>((size_t)7 * ((VOCAB + DF_TOPCH - 1) / DF_TOPCH) * DF_KSEL);
  D.cand_tok = D.take<int32_t>(8 * DF_KSEL);
  D.cand_val = D.take<float>(8 * DF_KSEL);
  D.gsel = D.take<bf16>(R * DF_RANK);
  D.scores = D.take<float>(8 * DF_KSEL);
  D.widx = D.take<int32_t>(8);
  CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&D.hsc), 8 * DF_KSEL * sizeof(float), cudaHostAllocPortable));  // A2 (a few hundred bytes, lives as long as the process)
  CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&D.hpld), 8 * sizeof(int32_t), cudaHostAllocPortable));  // PLD1
  D.dpos = D.take<int32_t>(4);
  df_attn_setup();
  CUDA_CHECK(cudaDeviceSynchronize());
  df_ = c;
}

void Engine::df_autoload() {
  if (df_ || df_default_drafter() != 1) return;
  df_ensure();  // throws: DFlash is the default drafter and must be available
}

bool Engine::df_owner_busy() {
  if (df_owner_slot_ < 0 || df_owner_slot_ == cur_) return false;
  if (df_owner_slot_ >= (int)slots_.size() || !slots_[df_owner_slot_].x) return false;
  const SlotX& x = *slots_[df_owner_slot_].x;
  return x.df && x.active && !x.done;
}

void Engine::df_ensure() {
  if (df_) return;
  const char* e = std::getenv("DGXI_DFLASH_DIR");
  if (!e || !*e) throw std::runtime_error("dflash: drafter requested but no checkpoint loaded (Engine.df_load(dir) or env DGXI_DFLASH_DIR)");
  df_load(e);
}

// ---------------------------------------------------------------------------------------------------------------------------------- launches
// Context step on M rows whose five tap rows are at xs[j] + m * xstride: fc -> hidden_norm -> K / V of the five layers -> rope / k_norm -> ring at positions *posp + m.
void Engine::df_ctx_run(int M, const bf16* const* xs, int xstride, const int32_t* posp) {
  FastCtx& f = *fast_;
  DfCtx& D = *df_;
  cudaStream_t s = f.s;
  DfGemvArgs g;
  g.w = D.w.fc;
  g.sc = D.w.sfc;
  g.N = DF_H;
  g.K = DF_KTAP;
  g.M = M;
  for (int j = 0; j < DF_TAPS; ++j) g.x[j] = xs[j];
  g.kseg = DF_H;
  g.xs = xstride;
  g.y = D.ctx_h;
  g.ys = DF_H;
  df_gemv(g, s);
  df_rmsnorm(D.ctx_h, nullptr, nullptr, D.w.hidden_norm, D.ctx_n, M, c_.eps, s);
  DfGemvArgs kv;
  kv.w = D.w.wkv;
  kv.sc = D.w.swkv;
  kv.N = DF_L * 512;
  kv.K = DF_H;
  kv.M = M;
  kv.x[0] = D.ctx_n;
  kv.kseg = DF_H;
  kv.xs = DF_H;
  kv.y = D.kvout;
  kv.ys = DF_L * 512;
  df_gemv(kv, s);
  DfRopeArgs r;
  r.in = D.kvout;
  r.in_stride = DF_L * 512;
  r.rows = M;
  r.layers = DF_L;
  r.layer_cols = 512;
  r.q_cols = -1;
  r.k_col = 0;
  r.v_col = 256;
  for (int l = 0; l < DF_L; ++l) r.kn[l] = D.w.L[l].kn;
  r.kring = D.kring;
  r.vring = D.vring;
  r.ring_stride = (long)DF_RING * 256;
  r.posp = posp;
  r.eps = c_.eps;
  r.rope_bf16 = D.rope_bf16;
  df_rope_store(r, s);
}

// S4: the context step over prompt rows (M up to 2048) on the prefill tensor-core GEMM (pg_gemm: BF16 activations, MXFP8 or BF16 weights, per-row results independent of M
// and of the tile: a row computed in a batch of 1 or of 2048 is bitwise the same, so a restored request and a cold one fill the ring identically). The GEMV of df_ctx_run re-reads
// the weights for every 4 / 8 rows (about 20 us per row at M = 2048), which cost 100 ms of cold time to first token. `a` = rows of 10240 (the five taps), stride DF_KTAP.
void Engine::df_ctx_run_pg(int M, const bf16* a, const int32_t* posp) {
  FastCtx& f = *fast_;
  DfCtx& D = *df_;
  cudaStream_t s = f.s;
  auto seg = [&](const bf16* w, const uint8_t* sc, int rows, bf16* y, int ldy) {
    PgSeg g;
    g.w = reinterpret_cast<const uint8_t*>(w);
    g.sc = sc;
    g.rows = rows;
    g.wfmt = sc ? PGW_MXFP8 : PGW_BF16;
    g.y = y;
    g.ldy = ldy;
    return g;
  };
  PgParams p;
  p.M = M;
  p.K = DF_KTAP;
  p.a = a;
  p.lda = DF_KTAP;
  p.seg[0] = seg(D.w.fc, D.w.sfc, DF_H, D.ctx_h, DF_H);
  p.col0[1] = DF_H;
  p.nseg = 1;
  pg_gemm(p, s);
  df_rmsnorm(D.ctx_h, nullptr, nullptr, D.w.hidden_norm, D.ctx_n, M, c_.eps, s);
  PgParams q;
  q.M = M;
  q.K = DF_H;
  q.a = D.ctx_n;
  q.lda = DF_H;
  q.seg[0] = seg(D.w.wkv, D.w.swkv, DF_L * 512, D.kvout, DF_L * 512);
  q.col0[1] = DF_L * 512;
  q.nseg = 1;
  pg_gemm(q, s);
  DfRopeArgs r;
  r.in = D.kvout;
  r.in_stride = DF_L * 512;
  r.rows = M;
  r.layers = DF_L;
  r.layer_cols = 512;
  r.q_cols = -1;
  r.k_col = 0;
  r.v_col = 256;
  for (int l = 0; l < DF_L; ++l) r.kn[l] = D.w.L[l].kn;
  r.kring = D.kring;
  r.vring = D.vring;
  r.ring_stride = (long)DF_RING * 256;
  r.posp = posp;
  r.eps = c_.eps;
  r.rope_bf16 = D.rope_bf16;
  df_rope_store(r, s);
}

// Context step over M rows of the prefill tap ring: positions pos_first .. pos_first + M - 1, rows at slot position % 2048 (at most two contiguous pieces)
void Engine::df_ctx_ring(int pos_first, int M) {
  FastCtx& f = *fast_;
  DfCtx& D = *df_;
  int p = pos_first, left = M;
  while (left > 0) {
    const int slot = p % DF_CTXMAX;
    const int m = std::min(left, DF_CTXMAX - slot);
    int32_t pv = p;
    CUDA_CHECK(cudaMemcpyAsync(D.dpos, &pv, 4, cudaMemcpyHostToDevice, f.s));
    CUDA_CHECK(cudaStreamSynchronize(f.s));  // pv is a stack value
    static const bool gemv = std::getenv("DGXI_DF_CTX_GEMV") != nullptr;  // S2 path (A/B, escape hatch)
    if (!gemv) {
      df_ctx_run_pg(m, D.ptap + (size_t)slot * DF_KTAP, D.dpos);  // S4
    } else {
      const bf16* xs[DF_TAPS];
      for (int j = 0; j < DF_TAPS; ++j) xs[j] = D.ptap + (size_t)slot * DF_KTAP + j * DF_H;
      df_ctx_run(m, xs, DF_KTAP, D.dpos);
    }
    p += m;
    left -= m;
  }
}

// ---- A2: adaptive verify width (greedy requests with spec_k <= 0). Config read once from the environment.
namespace {
struct DfAdaptCfg {
  int mode = 2;     // DGXI_DF_ADAPT: 0 = off (fixed k = 3, as before), 1 = P0 (kq 3, verify width <= 4), 2 = P1 (kq = DGXI_DF_KMAX)
  int kmax = 5;     // DGXI_DF_KMAX, 2..7
  float tau = 0.3f; // DGXI_DF_TAU
  // A3: sampled requests (temperature > 0): DGXI_DF_ADAPT_SAMPLED (1 = adaptive width with the max-q feature, 0 = fixed k = 3) and DGXI_DF_TAU_SAMPLED (static; C2).
  int samp = 1;
  float tau_s = 0.3f;  // defaults to DGXI_DF_TAU
  DfAdaptCfg() {
    if (const char* e = std::getenv("DGXI_DF_ADAPT_SAMPLED")) samp = std::atoi(e) != 0;
    if (const char* e = std::getenv("DGXI_DF_ADAPT")) mode = std::max(0, std::min(2, std::atoi(e)));
    if (const char* e = std::getenv("DGXI_DF_KMAX")) kmax = std::max(2, std::min(7, std::atoi(e)));
    if (const char* e = std::getenv("DGXI_DF_TAU")) {
      char* end = nullptr;
      const double v = std::strtod(e, &end);
      if (end == e || *end != 0 || !(v > 0.0 && v < 1.0))
        std::fprintf(stderr, "dgxi: DGXI_DF_TAU=%s is not in (0, 1): tau <= 0 verifies every row, tau >= 1 only the first (used as given)\n", e);
      tau = (float)v;
      if (end == e) tau = 0.3f;
    }
    tau_s = tau;
    if (const char* e = std::getenv("DGXI_DF_TAU_SAMPLED")) {
      char* end = nullptr;
      const double v = std::strtod(e, &end);
      if (end == e || *end != 0 || !(v > 0.0 && v < 1.0))
        std::fprintf(stderr, "dgxi: DGXI_DF_TAU_SAMPLED=%s is not in (0, 1): tau <= 0 verifies every row, tau >= 1 only the first (used as given)\n", e);
      if (end != e) tau_s = (float)v;
    }
  }
};
const DfAdaptCfg& df_adapt_cfg() {
  static const DfAdaptCfg c;
  return c;
}
float df_adapt_tau(const Engine::SpecOpts& o) {
  if (o.tau > 0) return o.tau;
  return o.sample && o.sp.temperature > 0.f ? df_adapt_cfg().tau_s : df_adapt_cfg().tau;
}
}  // namespace
int Engine::df_adapt_kq(const SpecOpts& o) {
  const DfAdaptCfg& c = df_adapt_cfg();
  if (c.mode == 0 || o.k > 0) return 0;                  // explicit k: fixed width, as before
  if (o.sample && o.sp.temperature > 0.f && !c.samp) return 0;  // A3: sampled requests keep the fixed k only when DGXI_DF_ADAPT_SAMPLED=0
  return c.mode == 1 ? 3 : c.kmax;
}

// Query pass: rows k + 1 at positions dev->pos ..; row 0 = the pending token dev->tok, rows 1..k = <|MASK|>. Writes dev->draft[0..k), n_prod = k.
void Engine::df_query(int k) {
  FastCtx& f = *fast_;
  SpecCtx& S = *spec_;
  DfCtx& D = *df_;
  cudaStream_t s = f.s;
  const int nq = k + 1;
  const int32_t* posp = &S.dev->pos;
  df_embed_q(w_.embed.as<bf16>(), &S.dev->tok, D.X0, nq, s);
  const bf16* hin = D.X0;
  for (int l = 0; l < ((D.skip & 4) ? 0 : DF_L); ++l) {
    const DfLayerW& L = D.w.L[l];
    if (!(D.skip & 32)) df_rmsnorm(hin, l == 0 ? nullptr : D.res, D.res, L.in_ln, D.hn, nq, c_.eps, s);
    DfGemvArgs g;
    g.kseg = DF_H;
    g.xs = DF_H;
    g.M = nq;
    g.K = DF_H;
    g.w = L.attn_kp;
    g.N = 512;
    g.x[0] = D.hn;
    g.y = D.coef;
    g.ys = 512;
    df_gemv(g, s);
    if (!(D.skip & 32)) df_conv(D.hn, D.coef, L.attn_base, 0, D.hc1, nq, s);
    g.w = L.wqkv;
    g.sc = L.sqkv;
    g.N = DF_QKV;
    g.x[0] = D.hc1;
    g.y = D.qkv;
    g.ys = DF_QKV;
    df_gemv(g, s);
    DfRopeArgs r;
    r.in = D.qkv;
    r.in_stride = DF_QKV;
    r.rows = nq;
    r.layers = 1;
    r.layer_cols = 0;
    r.q_cols = 0;
    r.k_col = 2048;
    r.v_col = 2304;
    r.qn = L.qn;
    r.kn[0] = L.kn;
    r.qout = D.qbuf;
    r.kring = D.kring + (size_t)l * DF_RING * 256;
    r.vring = D.vring + (size_t)l * DF_RING * 256;
    r.ring_stride = 0;
    r.posp = posp;
    r.eps = c_.eps;
    r.rope_bf16 = D.rope_bf16;
    df_rope_store(r, s);
    DfAttnArgs at;
    at.q = D.qbuf;
    at.kring = r.kring;
    at.vring = r.vring;
    at.posp = posp;
    at.rows = nq;
    at.part_acc = D.part_acc;
    at.part_ml = D.part_ml;
    at.out = D.ao;
    if (!(D.skip & 16)) df_attn(at, s);
    g.w = L.wo;
    g.sc = L.so;
    g.N = DF_H;
    g.x[0] = D.ao;
    g.y = D.ho;
    g.ys = DF_H;
    df_gemv(g, s);
    if (!(D.skip & 32)) df_conv(D.ho, D.coef, L.attn_base, 1, D.hf, nq, s);
    if (!(D.skip & 32)) df_rmsnorm(D.hf, D.res, D.res, L.post_ln, D.hn2, nq, c_.eps, s);
    g.w = L.mlp_kp;
    g.sc = nullptr;
    g.N = 512;
    g.x[0] = D.hn2;
    g.y = D.coef2;
    g.ys = 512;
    df_gemv(g, s);
    if (!(D.skip & 32)) df_conv(D.hn2, D.coef2, L.mlp_base, 0, D.hm, nq, s);
    g.w = L.fgu ? reinterpret_cast<const bf16*>(L.fgu) : L.wgu;
    g.sc = L.sgu;
    g.sc4 = L.fsgu;
    g.gs = L.gsgu;
    g.N = 2 * DF_INTER;
    g.x[0] = D.hm;
    g.y = D.gu;
    g.ys = 2 * DF_INTER;
    df_gemv(g, s);
    DfGemvArgs dw;
    dw.w = L.fdown ? reinterpret_cast<const bf16*>(L.fdown) : L.wdown;
    dw.sc = L.sdown;
    dw.sc4 = L.fsdown;
    dw.gs = L.gsdown;
    dw.N = DF_H;
    dw.K = DF_INTER;
    dw.M = nq;
    df_swiglu(D.gu, nq, s);
    dw.x[0] = D.gu;
    dw.kseg = DF_INTER;
    dw.xs = 2 * DF_INTER;
    dw.y = D.dn;
    dw.ys = DF_H;
    df_gemv(dw, s);
    if (!(D.skip & 32)) df_conv(D.dn, D.coef2, L.mlp_base, 1, D.hout, nq, s);
    hin = D.hout;
  }
  df_rmsnorm((D.skip & 4) ? D.X0 : D.hout, D.res, nullptr, D.w.norm, D.hid, nq, c_.eps, s);
  if (D.skip & 8) return;
  // head over the draft vocabulary for rows 1..k, top-16, selector projection, walk
  const int nd = S.nd;
  RGemvParams lh{};
  lh.T = k;
  lh.K = DF_H;
  lh.x = D.hid + DF_H;
  lh.xstride = DF_H;
  lh.nseg = 1;
  lh.seg[0] = rseg(w_.lm_head, EPI_STORE, D.dflog, nd);
  lh.seg[0].rows = nd;
  if (dv_on(nd)) dq_head_seg(lh.seg[0], nd, true);
  rfinish(lh);
  rgemv(lh, s);
  const int nch = (nd + DF_TOPCH - 1) / DF_TOPCH;
  df_top16_part(D.dflog, nd, k, D.pval, D.ppos, s);
  df_top16_merge(D.pval, D.ppos, nch, dv_map(nd), k, D.cand_tok, D.cand_val, s);
  DfGemvArgs gp;
  gp.w = D.w.sel_hp;
  gp.N = DF_RANK;
  gp.K = DF_H;
  gp.M = k;
  gp.x[0] = D.hid + DF_H;
  gp.kseg = DF_H;
  gp.xs = DF_H;
  gp.y = D.gsel;
  gp.ys = DF_RANK;
  df_gemv(gp, s);
  DfWalkArgs wa;
  wa.pred = D.w.pred;
  wa.succ = D.w.succ;
  wa.g = D.gsel;
  wa.cand_tok = D.cand_tok;
  wa.cand_val = D.cand_val;
  wa.anchor_ptr = &S.dev->tok;
  wa.rows = k;
  wa.draft = S.dev->draft;
  wa.conf = S.dev->conf;
  wa.n_prod = &S.dev->n_prod;
  wa.scores = D.scores;
  wa.idx = D.widx;
  if (S.df && S.sampling) {  // S3: the draft is drawn from q_s (dflash_sample.cu); q rows go to the token-space block the verifier reads (M1's sample_rows)
    CUDA_CHECK(cudaMemsetAsync(S.qtok, 0, (size_t)k * VOCAB * 4, s));
    DfWalkSampArgs sa;
    sa.w = wa;
    sa.sp = S.samp;
    sa.q = S.qtok;
    sa.qstride = VOCAB;
    sa.posp = posp;
    df_walk_sample(sa, s);
    return;
  }
  df_walk(wa, s);
}

// The verify graph of a DFlash cycle: spec_launch_verify with (a) the five tap rows of layers 20 / 24 / 28 / 32 / 36, written by the layer's own attention-side
// HC rhc_up_mix through RHcArgs.bi2 (set via tap_bi_; bitwise B.bi of the layer, before the MLP-side HC reuses B.bi), (b) the context step after the layers (dev->pos is still the position of row 0), (c) the drafter after the commit.
void Engine::df_launch_verify(int arg) {
  const int T = arg & 15, kq = (arg >> 4) & 15;  // A2: verify width T and query width kq (kq = T - 1 when the width is fixed)
  const bool noq = (arg & 256) != 0;               // PLD1: the graph of a PLD cycle that skips the query pass (the next cycle runs it as its own graph unless it is PLD again)
  FastCtx& f = *fast_;
  SpecCtx& S = *spec_;
  DfCtx& D = *df_;
  RowBufs& B = S.rb;
  cudaStream_t s = f.s;
  spec_prep(S.dev, S.ctl, S.vtok, T, s);
  embed_rows(w_.embed.as<bf16>(), S.ctl, S.XA, T, s);
  bf16* cur = S.XA;
  bf16* nxt = S.XB;
  for (int L = 0; L < c_.n_layers; ++L) {
    if (L == c_.ple_layer) spec_launch_ple_rows(T, cur);
    // K1 fix 5: the tap of layer L is the layer's own attn HC output (same X, weights and kernel): that pair writes it into the tap buffer too
    tap_bi_ = nullptr;
    for (int j = 0; j < DF_TAPS; ++j)
      if (L == kTapLayer[j] && !(D.skip & 1)) tap_bi_ = D.tapdec[j];
    bf16* out = L == c_.n_layers - 1 ? S.XF : nxt;
    spec_launch_layer_rows(T, L, cur, out, S.ctl, false, nullptr);
    tap_bi_ = nullptr;
    if (out == nxt) std::swap(cur, nxt);
    else cur = out;
  }
  if (!(D.skip & 2)) {
    const bf16* xs[DF_TAPS];
    for (int j = 0; j < DF_TAPS; ++j) xs[j] = D.tapdec[j];
    df_ctx_run(T, xs, DF_H, &S.dev->pos);
  }
  RHcArgs hf{};
  hf.T = T;
  hf.X = S.XF;
  hf.norm_w = w_.final_hc.norm_w.as<float>();
  hf.eps = c_.eps;
  hf.down = w_.final_hc.down.w.as<bf16>();
  hf.inject = nullptr;
  hf.up = w_.final_hc.up.w.as<bf16>();
  hf.part = B.part;
  hf.rr = B.rr;
  hf.bi = B.bi;
  hf.inj = nullptr;
  rhc_down(hf, s);
  rhc_up_mix(hf, s);
  RGemvParams g{};
  g.T = T;
  g.K = 2048;
  g.x = B.bi;
  g.xstride = H;
  g.nseg = 1;
  g.seg[0] = rseg(w_.lm_head, EPI_ARGMAX, S.logits, VOCAB);
  rfinish(g);
  g.am_val = S.am_val;
  g.am_idx = S.am_idx;
  g.am_stride = AMS;
  const int nblk = scr_cur_ ? scr_verify(g, s, T) : rgemv(g, s);  // SH2: screened lm_head
  if (S.sampling) {  // S3: exact rejection sampling against the walk's q (the kernels of MTP with M1: sample_rows with q, spec_accept_samp)
    SampArgs sa{};
    sa.logits = S.logits;
    sa.V = VOCAB;
    sa.sp = S.samp;
    sa.counts = S.counts;
    sa.pbits = S.pbits;
    sa.vtok = S.vtok;
    sa.T = T;
    sa.dev_ctr = S.dev;
    sa.pos_fixed = -1;
    sa.scr = S.scr;
    sa.pacc = S.sout;
    sa.res = reinterpret_cast<int32_t*>(S.sout) + 8;
    sa.full = reinterpret_cast<int32_t*>(S.sout) + 16;
    sa.q = S.qtok;
    sa.qstride = VOCAB;
    sample_rows(sa, s);
    spec_accept_samp(S.dev, S.vtok, S.am_tok, T, S.samp, S.counts, sa.pacc, sa.res, sa.full, s);
  } else {
    argmax_rows(S.am_val, S.am_idx, nblk, AMS, T, S.am_tok, s);
    spec_accept(S.dev, S.vtok, S.am_tok, T, s);
  }
  RCommitArgs ca{};
  ca.T = T;
  ca.s = S.dev;
  ca.a = S.am_tok;
  ca.vtok = S.vtok;
  ca.n_gdn = NGDN;
  for (int L = 0; L < c_.n_layers; ++L) {
    if (w_.layers[L].is_attn) continue;
    const int gi = S.gi[L];
    const GdnW& gw = w_.layers[L].gdn;
    GdnState& st = gdn_.at(L);
    RGdnArgs ga{};
    ga.T = T;
    ga.conv_out = S.g_conv + (size_t)gi * TMAX * 8192;
    ga.ba = S.g_ba + (size_t)gi * TMAX * 64;
    ga.A_log = gw.A_log.as<float>();
    ga.dt_bias = gw.dt_bias.as<float>();
    ga.Sa = st.S.as<float>();
    ga.Sb = S.S2.at(L).as<float>();
    ga.par = &S.dev->par;
    ga.nrow = &S.dev->c;
    ga.core = B.core;
    rgdn_rec(ga, s);
    ca.conv_hist[gi] = st.hist.as<bf16>();
    ca.conv_rows[gi] = S.g_qkv + (size_t)gi * TMAX * 8192;
  }
  ca.ple_hist = ple_hist_.as<bf16>();
  ca.ple_normed = B.gvn;
  spec_commit(ca, s);
  if (!noq) df_query(kq);
}

void Engine::df_launch_query(int k) { df_query(k); }

// A1 debug dump (env-gated by df_set_dump, never on a production path): the q rows of the drafts just walked (S.qtok holds them after the cycle's sync) and the verifier's pacc.
static void df_dump_extra(Engine::DfRound& r, bool sampling, const float* sout, const float* qtok, const int32_t* draft, int k, bool with_pacc, int T) {
  if (!sampling) return;
  if (with_pacc) {
    float pa[64];
    CUDA_CHECK(cudaMemcpy(pa, sout, sizeof pa, cudaMemcpyDeviceToHost));
    r.pacc.assign(pa, pa + std::max(0, T - 1));
  }
  std::vector<float> row(VOCAB);
  for (int s = 0; s < k; ++s) {
    CUDA_CHECK(cudaMemcpy(row.data(), qtok + (size_t)s * VOCAB, (size_t)VOCAB * 4, cudaMemcpyDeviceToHost));
    float mx = 0.f;
    double sum = 0.0;
    for (int v = 0; v < VOCAB; ++v) {
      mx = std::max(mx, row[v]);
      sum += row[v];
    }
    r.qmax.push_back(mx);
    r.qd.push_back(draft[s] >= 0 && draft[s] < VOCAB ? row[draft[s]] : 0.f);
    r.qsum.push_back((float)sum);
  }
}

std::vector<int32_t> Engine::df_cycle() {
  SpecCtx& S = *spec_;
  FastCtx& f = *fast_;
  DfCtx& D = *df_;
  if (S.done) return {};
  if (S.fatal) throw std::runtime_error("spec_cycle: a staged-row check failed in an earlier cycle of this sequence; its state is desynchronised (start it again)");
  const SpecOpts& o = S.o;
  const auto t0 = clk::now();
  if (S.last.pos + 10 > live_cap()) throw std::runtime_error("spec_cycle: no room left in the sequence");
  // ---- PLD1 (greedy prompt-lookup drafting, DGXI_PLD=1): a lookup hit with total match length >= minlen replaces the DFlash drafts of this cycle (T = 1 + m rows). The host
  // lookup runs here, after the previous cycle's single sync (no new sync); the drafts reach the device in one pinned H2D copy before the graph launch.
  int pm = 0;
  int32_t pd[8] = {0};
  bool pnoq = false;  // skip variant: this PLD cycle's graph has no query pass
  if (S.df && !S.sampling && !D.dump) {
    const PldCfg& pc = pld_cfg();
    const int pf = df_pld_force_.exchange(0, std::memory_order_relaxed);  // warm-up seam (one shot)
    if (pf > 0) {
      pm = std::min(pf & 15, 7);
      for (int i = 0; i < pm; ++i) pd[i] = S.last.tok;  // junk drafts: the target verifies
      pnoq = (pf & 16) != 0;
    } else if (S.pld) {
      pm = S.pld->plan(pc, pd);
      pm = std::min(pm, std::max(0, S.last.max_new - S.last.gen - 1));  // drafts beyond the tokens still to be emitted can only be cut off
      pnoq = pm > 0 && pc.skip;
    }
  }
  if (pm == 0 && S.pld_noq) df_query_flush();  // the previous PLD cycle skipped the query pass and this cycle needs the DFlash block
  const int k = S.df_k;  // drafts per query block = the query width kq (A2: kq >= T - 1)
  const bool adapt = df_adapt_kq(o) > 0;
  const float tau = 0.f;
  std::memcpy(S.pcfg, &tau, 4);
  CUDA_CHECK(cudaMemcpyAsync(&S.dev->conf_tau, S.pcfg, 4, cudaMemcpyHostToDevice, f.s));
  if (ple_) ple_vr_arm();
  const bool shortp = sel_short_ && cfg_.max_seq / 4 + 1 > QSA_ONCHIP_MAX_NB && S.last.pos + 24 < 65536;
  const int vb = shortp ? 256 : 0;
  SelLongGuard sel_guard(!shortp);
  if (S.sampling && S.last.n_prod != k) {  // S3 review: unreachable since S2.8 (a batched cycle drops DFlash); kept as an exact safety net: re-draw a complete block with its q (the old block was never verified)
    df_query(k);
    CUDA_CHECK(cudaMemcpyAsync(S.host, S.dev, sizeof(SpecDev), cudaMemcpyDeviceToHost, f.s));
    CUDA_CHECK(cudaStreamSynchronize(f.s));
    S.last = *S.host;
    // A3 (C1): the width must come from the block that is verified, never from the discarded one (its drafts share the Philox positions of the re-drawn block)
    if (adapt) S.T_next = 1 + df_policy_n_conf(S.last.conf, k, df_adapt_tau(o));
  }
  const int forced = df_force_T_.load(std::memory_order_relaxed);
  // PLD1: T = 1 + m <= 8 at the query width kq (new keys (7, 5), (8, 5); the noq bit 14 (16384) marks the graph without the query pass; DFlash keys stay < 8192)
  const int T = pm > 0 ? 1 + pm : adapt ? std::max(2, std::min(forced > 0 ? forced : S.T_next, k + 1)) : k + 1;  // A2: the width chosen from the scores of the last block
  const SpecDev before = S.last;
  if (pm > 0) {
    std::memcpy(D.hpld, pd, (size_t)pm * 4);
    CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<char*>(S.dev) + offsetof(SpecDev, draft), D.hpld, (size_t)pm * 4, cudaMemcpyHostToDevice, f.s));
  }
  try {
    ScrScope scr_scope_(scr_cur_, scr_ok(S.o, S.sampling));  // SH2
    spec_run_graph(4096 + T + (k != T - 1 ? 16 * k : 0) + vb + (S.sampling ? 2048 : 0) + D.skip * 65536 + (pnoq ? 16384 : 0), o.graph, &Engine::df_launch_verify,
                   T | (k << 4) | (pnoq ? 256 : 0));  // A2: key (T, kq)
  } catch (...) {
    ple_release_late();
    throw;
  }
  if (ple_) {
    SpecDev lastp = S.last;  // PLD1: the rows of this cycle are staged from the drafts it really consumes
    if (pm > 0) std::memcpy(lastp.draft, pd, (size_t)pm * 4);
    try {
      ple_spec_stage(lastp, T);
      ple_verify_post_launch(T);
      ple_early_issue(S.dev, 0, f.s);
    } catch (...) {
      S.fatal = true;  // review 4 (H13): the verify graph is already launched
      throw;
    }
  }
  CUDA_CHECK(cudaMemcpyAsync(S.host, S.dev, sizeof(SpecDev), cudaMemcpyDeviceToHost, f.s));
  if (adapt && !S.sampling && !pnoq) CUDA_CHECK(cudaMemcpyAsync(D.hsc, D.scores, (size_t)k * DF_KSEL * sizeof(float), cudaMemcpyDeviceToHost, f.s));  // A2: same sync, no new one (A3: sampled requests read conf[] of the SpecDev copy above)
  if (ple_) {
    ple_->enqueue_readback(f.s);
    ple_early_poll(k);
  }
  CUDA_CHECK(cudaStreamSynchronize(f.s));
  if (ple_) {
    try {
      ple_consume_check();
    } catch (...) {
      S.fatal = true;
      throw;
    }
  }
  const SpecDev& d = *S.host;
  S.last = d;
  std::vector<int32_t> out(d.emit, d.emit + std::max(0, std::min(d.n_emit, 8)));
  S.done = d.done != 0;
  S.n_cycles += 1;
  S.n_tokens += (int64_t)out.size();
  S.n_rows += T;
  S.ms_cycles += ms_since(t0);
  S.K_next = k;
  // A2: the next cycle's width from the next block's scores. A3 (sampled): from the walk's max q of each row (d.conf, drawn BEFORE d_s, C1) in the same host copy; static tau (C2)
  S.T_next = pnoq ? 2 : adapt ? 1 + (S.sampling ? df_policy_n_conf(d.conf, k, df_adapt_tau(o)) : df_policy_n(D.hsc, k, df_adapt_tau(o))) : T;
  S.pld_noq = pnoq;  // PLD1: the block in S.dev->draft is stale; the next non-PLD cycle runs the query first (df_query_flush)
  if (S.pld) S.pld->commit(out.data(), (int)out.size(), pm);
  if (D.dump) {
    DfRound r;
    r.pos0 = before.pos;
    r.T = T;
    r.c = d.c;
    r.anchor = before.tok;
    r.k = k;
    r.kq = k;
    r.emit = out;
    static const bool notaps = std::getenv("DGXI_DF_DUMP_NOTAPS") != nullptr;
    if (!notaps) r.taps.resize((size_t)T * DF_KTAP);
    for (int j = 0; j < DF_TAPS && !notaps; ++j) {
      std::vector<uint16_t> tmp((size_t)T * DF_H);
      CUDA_CHECK(cudaMemcpy(tmp.data(), D.tapdec[j], tmp.size() * 2, cudaMemcpyDeviceToHost));
      for (int t = 0; t < T; ++t) std::memcpy(&r.taps[(size_t)t * DF_KTAP + j * DF_H], &tmp[(size_t)t * DF_H], DF_H * 2);
    }
    r.draft.assign(d.draft, d.draft + k);
    df_dump_extra(r, S.sampling, S.sout, S.qtok, d.draft, k, true, T);
    r.cand_tok.resize((size_t)k * DF_KSEL);
    r.cand_val.resize((size_t)k * DF_KSEL);
    r.scores.resize((size_t)k * DF_KSEL);
    CUDA_CHECK(cudaMemcpy(r.cand_tok.data(), D.cand_tok, r.cand_tok.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r.cand_val.data(), D.cand_val, r.cand_val.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r.scores.data(), D.scores, r.scores.size() * 4, cudaMemcpyDeviceToHost));
    D.rounds.push_back(std::move(r));
  }
  return out;
}

// PLD1: the DFlash query pass as a graph of its own (key 24576 + kq), run after a PLD cycle that skipped it, when the next cycle is not PLD. One sync (the width policy reads the scores).
void Engine::df_query_flush() {
  SpecCtx& S = *spec_;
  FastCtx& f = *fast_;
  DfCtx& D = *df_;
  const int k = S.df_k;
  const bool adapt = df_adapt_kq(S.o) > 0;
  spec_run_graph(24576 + k, S.o.graph, &Engine::df_launch_query, k);
  CUDA_CHECK(cudaMemcpyAsync(S.host, S.dev, sizeof(SpecDev), cudaMemcpyDeviceToHost, f.s));
  if (adapt) CUDA_CHECK(cudaMemcpyAsync(D.hsc, D.scores, (size_t)k * DF_KSEL * sizeof(float), cudaMemcpyDeviceToHost, f.s));
  CUDA_CHECK(cudaStreamSynchronize(f.s));
  S.last = *S.host;
  S.T_next = adapt ? 1 + df_policy_n(D.hsc, k, df_adapt_tau(S.o)) : 1 + k;
  S.pld_noq = false;
  if (S.pld) S.pld->note_flush();
}

// After the prefill (pf_finish): the context step over the last min(T, 2048) prompt rows (their taps were copied into the tap ring by pf_layer), then the first query block.
void Engine::df_first_draft() {
  SpecCtx& S = *spec_;
  FastCtx& f = *fast_;
  df_ptap_ = false;
  if (S.done) return;
  CUDA_CHECK(cudaDeviceSynchronize());
  const int T = (int)S.last.pos;
  const int M = std::min(T, DF_CTXMAX);
  df_sync_ring(T);  // S4: only the rows not yet in the ring (all of them for a cold request; the tail after a restored ring / the last snapshot)
  static const bool ring_hash_on = std::getenv("DGXI_DF_RING_HASH") != nullptr;
  if (ring_hash_on) df_ring_hash_ = df_window_hash(T);  // S4 test seam: digest of the ring rows of positions [T - 2048, T)
  df_query(S.df_k);
  CUDA_CHECK(cudaMemcpyAsync(S.host, S.dev, sizeof(SpecDev), cudaMemcpyDeviceToHost, f.s));
  if (df_adapt_kq(S.o) > 0 && !S.sampling) CUDA_CHECK(cudaMemcpyAsync(df_->hsc, df_->scores, (size_t)S.df_k * DF_KSEL * sizeof(float), cudaMemcpyDeviceToHost, f.s));  // A2 (A3: sampled reads conf[])
  CUDA_CHECK(cudaStreamSynchronize(f.s));
  const int tok_anchor = S.last.tok;
  S.last = *S.host;
  if (df_->dump) {  // the prefill entry of the dump: T = 0, taps = the last M prompt rows in position order, the first draft's candidates
    DfRound r;
    r.pos0 = T - M;
    r.T = 0;
    r.c = M;
    r.anchor = tok_anchor;
    r.k = S.df_k;
    r.kq = S.df_k;
    static const bool notaps = std::getenv("DGXI_DF_DUMP_NOTAPS") != nullptr;
    if (!notaps) r.taps.resize((size_t)M * DF_KTAP);
    for (int i = 0; i < M && !notaps; ++i)
      CUDA_CHECK(cudaMemcpy(&r.taps[(size_t)i * DF_KTAP], df_->ptap + (size_t)((T - M + i) % DF_CTXMAX) * DF_KTAP, DF_KTAP * 2, cudaMemcpyDeviceToHost));
    r.draft.assign(S.host->draft, S.host->draft + r.k);
    df_dump_extra(r, S.sampling, S.sout, S.qtok, S.host->draft, r.k, false, 0);
    r.cand_tok.resize((size_t)r.k * DF_KSEL);
    r.cand_val.resize((size_t)r.k * DF_KSEL);
    r.scores.resize((size_t)r.k * DF_KSEL);
    CUDA_CHECK(cudaMemcpy(r.cand_tok.data(), df_->cand_tok, r.cand_tok.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r.cand_val.data(), df_->cand_val, r.cand_val.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r.scores.data(), df_->scores, r.scores.size() * 4, cudaMemcpyDeviceToHost));
    df_->rounds.push_back(std::move(r));
  }
  S.K_next = S.df_k;
  S.T_next = df_adapt_kq(S.o) > 0 ? 1 + (S.sampling ? df_policy_n_conf(S.last.conf, S.df_k, df_adapt_tau(S.o)) : df_policy_n(df_->hsc, S.df_k, df_adapt_tau(S.o))) : 1 + S.df_k;  // A2 / A3
}

// ---- S4: the drafter ring in prefix-cache snapshots. The draft K / V row of a position depends only on that position's tap row, so the ring at a prefill chunk
// boundary c is the context step over the tap rows [c - 2048, c) (the rows before the last restore are in the restored ring already).
size_t Engine::df_snap_bytes() const {
  if (!df_ || !spec_ || !spec_->df) return 0;
  return (size_t)2 * DF_L * DF_RING * 256 * sizeof(bf16);
}
bool Engine::df_active() const { return df_ && spec_ && spec_->df; }

void Engine::df_sync_ring(int c) {
  SpecRun& R = spec_->run;
  const int from = std::max(R.df_done, c - DF_CTXMAX);
  if (from < c) df_ctx_ring(from, c - from);
  R.df_done = std::max(R.df_done, c);
}

void Engine::df_snap_save(LightSnap& s) {
  s.has_df = false;
  s.df = DeviceBuffer();
  const size_t nb = df_snap_bytes();
  if (!nb || pos_ <= 0) return;
  df_sync_ring(pos_);
  CUDA_CHECK(cudaDeviceSynchronize());
  s.df = DeviceBuffer::alloc(nb);  // under the caller's "cache_snap" tag
  const size_t half = nb / 2;
  CUDA_CHECK(cudaMemcpyAsync(s.df.as<uint8_t>(), df_->kring, half, cudaMemcpyDeviceToDevice, fast_->s));  // review F4
  CUDA_CHECK(cudaMemcpyAsync(s.df.as<uint8_t>() + half, df_->vring, half, cudaMemcpyDeviceToDevice, fast_->s));
  CUDA_CHECK(cudaStreamSynchronize(fast_->s));
  s.bytes += nb;
  s.has_df = true;
}

// FNV-1a over the K / V ring rows (5 layers, k and v, 256 bf16 each) of positions [T - 2048, T) in position order, masked to 52 bits (exact in a double)
uint64_t Engine::df_window_hash(int T) {
  CUDA_CHECK(cudaDeviceSynchronize());
  const size_t per = (size_t)DF_RING * 256;
  std::vector<uint16_t> h(per * DF_L);
  uint64_t x = 1469598103934665603ull;
  for (int which = 0; which < 2; ++which) {
    CUDA_CHECK(cudaMemcpy(h.data(), which ? df_->vring : df_->kring, per * DF_L * 2, cudaMemcpyDeviceToHost));
    for (int l = 0; l < DF_L; ++l)
      for (int p = std::max(0, T - DF_WIN); p < T; ++p) {
        const uint16_t* row = &h[(size_t)l * per + (size_t)(p % DF_RING) * 256];
        for (int i = 0; i < 256; ++i) x = (x ^ row[i]) * 1099511628211ull;
      }
  }
  return x & ((1ull << 52) - 1);
}

void Engine::df_ring_restore(const DeviceBuffer& b) {
  const size_t nb = (size_t)2 * DF_L * DF_RING * 256 * sizeof(bf16);
  if (b.bytes != nb) throw std::runtime_error("dflash: restored drafter ring has the wrong size");
  CUDA_CHECK(cudaDeviceSynchronize());
  static const bool bad_ring = std::getenv("DGXI_DF_BAD_RING") != nullptr;
  cudaStream_t st = fast_->s;
  if (bad_ring) {  // S4 test seam (negative control of the acceptance gate): the restored request starts with an all-zero drafter ring
    CUDA_CHECK(cudaMemsetAsync(df_->kring, 0, nb / 2, st));
    CUDA_CHECK(cudaMemsetAsync(df_->vring, 0, nb / 2, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    return;
  }
  CUDA_CHECK(cudaMemcpyAsync(df_->kring, b.as<uint8_t>(), nb / 2, cudaMemcpyDeviceToDevice, st));  // review F4: same (non-blocking) stream as the ring writers
  CUDA_CHECK(cudaMemcpyAsync(df_->vring, b.as<uint8_t>() + nb / 2, nb / 2, cudaMemcpyDeviceToDevice, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
}

void Engine::df_prefill_tap(int L, const bf16* bi, int T, int pos0) {
  for (int j = 0; j < DF_TAPS; ++j)
    if (L == kTapLayer[j]) df_tapcopy(bi, T, pos0, j, df_->ptap, 0);
}

// ---------------------------------------------------------------------------------------------------------------------------------- seams
Engine::DfSeamOut Engine::df_test_draft(const uint16_t* taps, int n, int pos0, int anchor, int k, bool reset_ring, int nd) {
  spec_alloc();
  df_ensure();
  SpecCtx& S = *spec_;
  FastCtx& f = *fast_;
  DfCtx& D = *df_;
  if (S.active) throw std::runtime_error("df_test_draft: a speculation is active (it would overwrite the drafter state); spec_end / finish it first");
  if (n < 0 || n > DF_CTXMAX || k < 1 || k > 7) throw std::runtime_error("df_test_draft: n <= 2048, 1 <= k <= 7");
  CUDA_CHECK(cudaDeviceSynchronize());
  if (reset_ring) {
    CUDA_CHECK(cudaMemset(D.kring, 0, (size_t)DF_L * DF_RING * 256 * 2));
    CUDA_CHECK(cudaMemset(D.vring, 0, (size_t)DF_L * DF_RING * 256 * 2));
  }
  for (int i = 0; i < n; ++i) CUDA_CHECK(cudaMemcpy(D.ptap + (size_t)((pos0 + i) % DF_CTXMAX) * DF_KTAP, taps + (size_t)i * DF_KTAP, DF_KTAP * 2, cudaMemcpyHostToDevice));
  SpecDev h{};
  h.tok = anchor;
  h.pos = pos0 + n;
  h.max_seq = live_cap();
  CUDA_CHECK(cudaMemcpy(S.dev, &h, sizeof h, cudaMemcpyHostToDevice));
  const int nd_save = S.nd;
  S.nd = nd > 0 ? std::min(nd, VOCAB) : VOCAB;
  try {
    if (n > 0) df_ctx_ring(pos0, n);
    df_query(k);
  } catch (...) {
    S.nd = nd_save;
    throw;
  }
  CUDA_CHECK(cudaStreamSynchronize(f.s));
  S.nd = nd_save;
  DfSeamOut o;
  CUDA_CHECK(cudaMemcpy(&h, S.dev, sizeof h, cudaMemcpyDeviceToHost));
  o.draft.assign(h.draft, h.draft + k);
  o.cand_tok.resize((size_t)k * DF_KSEL);
  o.cand_val.resize((size_t)k * DF_KSEL);
  o.scores.resize((size_t)k * DF_KSEL);
  o.idx.resize(k);
  o.hid.resize((size_t)(k + 1) * DF_H);
  CUDA_CHECK(cudaMemcpy(o.cand_tok.data(), D.cand_tok, o.cand_tok.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(o.cand_val.data(), D.cand_val, o.cand_val.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(o.scores.data(), D.scores, o.scores.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(o.idx.data(), D.widx, (size_t)k * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(o.hid.data(), D.hid, o.hid.size() * 2, cudaMemcpyDeviceToHost));
  return o;
}

void Engine::df_set_skip(int mask) {
  if (mask < 0 || mask > 63) throw std::runtime_error("df_set_skip: mask 0..63");  // QS: skip * 65536 must never reach graph-key bit 22
  df_ensure();
  df_->skip = mask;
}

void Engine::df_set_dump(bool on) {
  df_ensure();
  df_->dump = on;
  if (!on) df_->rounds.clear();
}
std::vector<Engine::DfRound> Engine::df_dump_take() {
  std::vector<DfRound> r;
  if (df_) r.swap(df_->rounds);
  return r;
}

// Sizes of the drafter (weights, scratch pool).
std::map<std::string, double> Engine::df_info() {
  std::map<std::string, double> r;
  if (!df_) return r;
  r["weights_bytes"] = 0;  // device bytes of the drafter weights (and scales)
  for (auto& b : df_->keep) r["weights_bytes"] += (double)b.bytes;
  r["pool_bytes"] = (double)df_->pool.bytes;
  return r;
}

}  // namespace q4m
