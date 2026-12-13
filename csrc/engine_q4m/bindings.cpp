// nanobind module _dgxi_q4m: Q1 config / load accounting and the Q2 reference Engine. numpy only; bf16 is exchanged as uint16 bit patterns.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>

#include "engine_q4m/engine.hpp"
#include "engine_q4m/dflash_sample.hpp"  // S3
#include "engine_q4m/tc_rows.hpp"  // TC1
// ---- LX begin
#include <map>
namespace q4m {
std::map<std::string, double> lx_select_check(int N, int T, uint32_t seed, int mode, int pf_min_nb);
std::map<std::string, double> lx_attn_check(int N, int T, uint32_t seed);
std::map<std::string, double> qs_onepass_check(int N, int T, uint32_t seed, int mode, int with_attn);  // QS
std::map<std::string, double> qb_onepass_check(const std::vector<int>& Ns, const std::vector<int>& Ts, uint32_t seed, int mode, int with_attn, int pos_mode);  // QB
}  // namespace q4m
// ---- LX end
#include "engine_q4m/pf_q4m_ops.hpp"
#include "engine_q4m/pld_live.hpp"  // PLD1
#include "engine_q4m/ple_q4m_stage.hpp"
#include "engine_q4m/session.hpp"
#include "engine_q4m/spec.hpp"
#include "engine_q4m/vis_q4m.hpp"  // phase V
#include "engine_q4m/weights.hpp"

namespace nb = nanobind;
namespace q4m { void set_dflash_default(bool); }  // dflash_q4m.cpp

namespace {
nb::dict config_dict(const std::string& model_dir) {
  auto m = SafetensorsModel::open(model_dir);
  q4m::ModelConfig c = q4m::ModelConfig::from_json(m->config());  // throws on any mismatch
  nb::dict d;
  d["n_layers"] = c.n_layers;
  d["H"] = c.H;
  d["HC4"] = c.HC4;
  d["lowrank"] = c.lowrank;
  d["vocab"] = c.vocab;
  d["gdn_vheads"] = c.gdn_vheads;
  d["gdn_qkv"] = c.gdn_qkv;
  d["q_heads"] = c.q_heads;
  d["n_experts"] = c.n_experts;
  d["topk"] = c.topk;
  d["moe_inter"] = c.moe_inter;
  d["n_attn"] = c.n_attn;
  d["n_gdn"] = c.n_gdn;
  d["max_pos"] = c.max_pos;
  return d;
}

nb::dict check_load(const std::string& model_dir, std::vector<int> layers, bool ple, bool lm_head, bool mtp, bool experts, bool verify) {
  q4m::EngineOpts o;
  o.layers = std::move(layers);
  o.load_ple = ple;
  o.load_lm_head = lm_head;
  o.load_mtp = mtp;
  o.load_experts = experts;
  o.verify = verify;
  cudaStream_t s;
  CUDA_CHECK(cudaStreamCreate(&s));
  q4m::EngineWeights w;
  q4m::LoadReport r;
  try {
    nb::gil_scoped_release rel;
    r = q4m::load_engine_weights(model_dir, o, w, s);
  } catch (...) {
    cudaStreamDestroy(s);  // review 4 (H8)
    throw;
  }
  cudaStreamDestroy(s);
  nb::dict d, g;
  for (auto& [k, v] : r.groups) {
    nb::dict e;
    e["tensors"] = v.tensors;
    e["bytes"] = v.bytes;
    g[k.c_str()] = e;
  }
  d["ok"] = r.ok();
  d["groups"] = g;
  d["tensors_loaded"] = r.tensors_loaded;
  d["bytes_loaded"] = r.bytes_loaded;
  d["device_bytes"] = r.device_bytes;
  d["checksum_checked"] = r.checksum_checked;
  d["missing"] = r.missing;
  d["unexpected"] = r.unexpected;
  d["bad_shape"] = r.bad_shape;
  d["checksum_mismatch"] = r.checksum_mismatch;
  d["seconds"] = r.seconds;
  return d;
}
}  // namespace

namespace {
using U16 = nb::ndarray<const uint16_t, nb::c_contig, nb::device::cpu>;
using I64 = nb::ndarray<const int64_t, nb::c_contig, nb::device::cpu>;

template <class T>
nb::object make_np(const void* src, std::vector<size_t> shape) {
  size_t n = 1;
  for (auto s : shape) n *= s;
  T* data = new T[n ? n : 1];
  if (n) std::memcpy(data, src, n * sizeof(T));
  nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<T*>(p); });
  return nb::cast(nb::ndarray<nb::numpy, T>(data, shape.size(), shape.data(), owner));
}
nb::object to_np(const q4m::HostTensor& h) {
  std::vector<size_t> sh(h.shape.begin(), h.shape.end());
  if (h.dtype == "bf16") return make_np<uint16_t>(h.data.data(), sh);
  if (h.dtype == "f32") return make_np<float>(h.data.data(), sh);
  if (h.dtype == "i32") return make_np<int32_t>(h.data.data(), sh);
  if (h.dtype == "i64") return make_np<int64_t>(h.data.data(), sh);
  if (h.dtype == "u8") return make_np<uint8_t>(h.data.data(), sh);
  throw std::runtime_error("bad dtype " + h.dtype);
}
std::vector<uint16_t> vec16(const U16& a) { return std::vector<uint16_t>(a.data(), a.data() + a.size()); }
std::vector<int64_t> vec64(const I64& a) { return std::vector<int64_t>(a.data(), a.data() + a.size()); }
nb::object np16(const std::vector<uint16_t>& v, std::vector<size_t> shape) { return make_np<uint16_t>(v.data(), shape); }

// ---- Q5 helpers (spec.cpp seams)
using I32 = nb::ndarray<const int32_t, nb::c_contig, nb::device::cpu>;
using F32 = nb::ndarray<const float, nb::c_contig, nb::device::cpu>;
q4m::Engine::SamplingParams mk_sp(float temperature, int top_k, float top_p, float min_p, float rep, float pres, float freq, uint64_t seed) {
  q4m::Engine::SamplingParams sp;
  sp.temperature = temperature;
  sp.top_k = top_k;
  sp.top_p = top_p;
  sp.min_p = min_p;
  sp.repetition_penalty = rep;
  sp.presence_penalty = pres;
  sp.frequency_penalty = freq;
  sp.seed = seed;
  return sp;
}
// ---- phase V helpers: images for the Engine-level entry points: [(offset, gh, gw, feat)], gh x gw = the TOKEN grid, feat = uint16 (bf16 bits) [gh * gw][2048]
std::shared_ptr<std::vector<q4m::SeqImage>> mk_seq_images(const nb::list& l) {
  auto v = std::make_shared<std::vector<q4m::SeqImage>>();
  for (auto it : l) {
    nb::tuple t = nb::cast<nb::tuple>(it);
    if (t.size() != 4) throw std::runtime_error("images: (offset, gh, gw, feat) expected");
    q4m::SeqImage si;
    si.offset = nb::cast<int>(t[0]);
    si.gh = nb::cast<int>(t[1]);
    si.gw = nb::cast<int>(t[2]);
    if (!t[3].is_none()) {
      auto a = nb::cast<nb::ndarray<const uint16_t, nb::c_contig, nb::device::cpu>>(t[3]);
      if (si.gh < 1 || si.gw < 1 || a.size() != (size_t)si.gh * si.gw * q4m::H) throw std::runtime_error("images: feat must be uint16 [gh * gw][2048]");
      auto b = std::make_shared<DeviceBuffer>(DeviceBuffer::alloc(a.size() * 2));
      CUDA_CHECK(cudaMemcpy(b->ptr, a.data(), a.size() * 2, cudaMemcpyHostToDevice));
      si.feat = b;
    }
    v->push_back(std::move(si));
  }
  return v;
}
// images of a served request: [(offset, grid_h, grid_w, key, pixels)], grid = the PATCH grid, pixels = float32 [grid_h * grid_w][1536]
std::vector<q4m::ImageIn> mk_images_in(const nb::object& o) {
  std::vector<q4m::ImageIn> v;
  if (o.is_none()) return v;
  for (auto it : nb::cast<nb::list>(o)) {
    nb::tuple t = nb::cast<nb::tuple>(it);
    if (t.size() != 5) throw std::runtime_error("images: (offset, grid_h, grid_w, key, pixels) expected");
    q4m::ImageIn im;
    im.offset = nb::cast<int>(t[0]);
    im.gh = nb::cast<int>(t[1]);
    im.gw = nb::cast<int>(t[2]);
    im.key = nb::cast<uint64_t>(t[3]);
    auto a = nb::cast<nb::ndarray<const float, nb::c_contig, nb::device::cpu>>(t[4]);
    if (im.gh < 2 || im.gw < 2 || a.size() != (size_t)im.gh * im.gw * q4m::VIS_PIX) throw std::runtime_error("images: pixels must be float32 [grid_h * grid_w][1536]");
    im.pixels = std::make_shared<std::vector<float>>(a.data(), a.data() + a.size());
    v.push_back(std::move(im));
  }
  return v;
}

q4m::Engine::SpecOpts mk_spec_opts(int k, float tau, bool graph, bool pdl, int max_new, const std::vector<int>& stop, int chunk, float temperature, int top_k,
                                   float top_p, float min_p, float rep, float pres, float freq, uint64_t seed, int draft_vocab) {
  q4m::Engine::SpecOpts o;
  o.draft_vocab = draft_vocab;
  o.k = k;
  o.tau = tau;
  o.graph = graph;
  o.pdl = pdl;
  o.max_new = max_new;
  o.stop.assign(stop.begin(), stop.end());
  o.chunk = chunk;
  o.sp = mk_sp(temperature, top_k, top_p, min_p, rep, pres, freq, seed);
  o.sample = temperature > 0.f || rep != 1.f || pres != 0.f || freq != 0.f;
  return o;
}

// ---- PLE n-gram offload (ple_q4m_stage.cpp): stats dict shared by Engine and ServeEngine
nb::dict ngram_stats_dict(q4m::Engine& e) {
  const q4m::PleStats s = e.ple_stats();
  nb::dict d;
  d["mode"] = s.mode;
  d["mode_name"] = s.mode == 2 ? "disk" : s.mode == 1 ? "shadow" : "resident";
  d["early"] = s.early;
  d["resident_table_bytes"] = s.resident_table_bytes;
  d["host_bytes"] = s.host_bytes;
  d["pinned_bytes"] = s.pinned_bytes;
  d["device_bytes"] = s.device_bytes;
  d["t1_stages"] = s.t1_stages;
  d["verify_stages"] = s.verify_stages;
  d["pf_stages"] = s.pf_stages;
  d["ref_stages"] = s.ref_stages;
  d["entries"] = s.entries;
  d["stage_ms"] = (double)s.stage_ns / 1e6;
  d["stage_ms_max"] = (double)s.stage_ns_max / 1e6;
  d["early_loops"] = s.early_loops;
  d["early_rows"] = s.early_rows;
  d["early_ms"] = (double)s.early_ns / 1e6;
  d["pf_prep_hits"] = s.pf_prep_hits;
  d["pf_prep_misses"] = s.pf_prep_misses;
  d["shadow_bytes_compared"] = s.shadow_bytes_compared;
  d["shadow_byte_mismatch"] = s.shadow_byte_mismatch;
  d["shadow_id_mismatch"] = s.shadow_id_mismatch;
  d["shadow_ids_compared"] = s.shadow_ids_compared;
  d["err_checks"] = s.err_checks;
  d["err_flagged"] = s.err_flagged;
  d["t1_us_p50"] = s.t1_us_p50;
  d["t1_us_p99"] = s.t1_us_p99;
  d["t1_n"] = s.t1_n;
  d["verify_us_p50"] = s.verify_us_p50;
  d["verify_us_p99"] = s.verify_us_p99;
  d["verify_n"] = s.verify_n;
  d["pf_us_p50"] = s.pf_us_p50;
  d["pf_us_p99"] = s.pf_us_p99;
  d["pf_n"] = s.pf_n;
  d["t1_ms"] = (double)s.t1_ns / 1e6;
  d["verify_ms"] = (double)s.verify_ns / 1e6;
  d["pf_ms"] = (double)s.pf_ns / 1e6;
  nb::dict r;
  r["fetches"] = s.rs.fetches;
  r["rows_requested"] = s.rs.rows_requested;
  r["rows_unique"] = s.rs.rows_unique;
  r["lru_hits"] = s.rs.lru_hits;
  r["joined"] = s.rs.joined;
  r["reads"] = s.rs.reads;
  r["bytes_read"] = s.rs.bytes_read;
  r["prefetch_calls"] = s.rs.prefetch_calls;
  r["prefetch_rows"] = s.rs.prefetch_rows;
  r["evictions"] = s.rs.evictions;
  r["err_io"] = s.rs.err_io;
  r["err_short"] = s.rs.err_short;
  r["err_crc"] = s.rs.err_crc;
  r["err_timeout"] = s.rs.err_timeout;
  r["read_ms"] = (double)s.rs.read_ns / 1e6;
  r["wait_ms"] = (double)s.rs.wait_ns / 1e6;
  r["fetch_ms"] = (double)s.rs.fetch_ns / 1e6;
  r["max_fetch_ms"] = (double)s.rs.max_fetch_ns / 1e6;
  r["lru_rows"] = s.rs.lru_rows;
  r["lru_capacity"] = s.rs.lru_capacity;
  d["store"] = r;
  return d;
}
bool ngram_opt(q4m::EngineConfig& c, const std::string& k, nb::handle v) {
  if (k == "ngram_mode") c.ngram_mode = nb::cast<int>(v);
  else if (k == "ngram_sidecar") c.ngram_sidecar = nb::cast<std::string>(v);
  else if (k == "ngram_threads") c.ngram_threads = nb::cast<int>(v);
  else if (k == "ngram_lru_mib") c.ngram_lru_mib = nb::cast<int>(v);
  else if (k == "ngram_early") c.ngram_early = nb::cast<bool>(v);
  else if (k == "ngram_direct") c.ngram_direct = nb::cast<bool>(v);
  else if (k == "ngram_timeout_ms") c.ngram_timeout_ms = nb::cast<int>(v);
  else return false;
  return true;
}
// ---- end PLE offload

struct PyEngine {
  std::unique_ptr<q4m::Engine> e;
  std::shared_ptr<std::vector<q4m::SeqImage>> pend;  // phase V: images of the next spec_begin / spec_generate / spec_begin_slot (set_images)
  PyEngine(const std::string& dir, std::vector<int> layers, bool ple, bool mtp, bool experts, bool lm_head, int max_seq, bool kv_fp8, int moe_mode,
           int arena_mib, const nb::dict& ngram = nb::dict()) {
    q4m::EngineConfig c;
    c.layers = std::move(layers);
    c.load_ple = ple;
    c.load_mtp = mtp;
    c.load_experts = experts;
    c.load_lm_head = lm_head;
    c.max_seq = max_seq;
    c.kv_fp8 = kv_fp8;
    c.moe_mode = moe_mode;
    c.arena_mib = (size_t)arena_mib;
    for (auto kv : ngram) {  // PLE offload options (ngram_mode, ngram_sidecar, ngram_threads, ngram_lru_mib, ngram_early, ngram_direct, ngram_timeout_ms)
      if (nb::cast<std::string>(kv.first) == "vision") {  // phase V: load the vision tower
        c.load_vision = nb::cast<int>(kv.second) != 0;
        continue;
      }
      if (!ngram_opt(c, nb::cast<std::string>(kv.first), kv.second)) throw std::runtime_error("unknown ngram option " + nb::cast<std::string>(kv.first));
    }
    nb::gil_scoped_release rel;
    e = std::make_unique<q4m::Engine>(dir, c);
    e->df_autoload();  // S2: DGXI_SPEC_DRAFTER=dflash loads the drafter now (throws if it cannot)
  }
};
}  // namespace

// ---- Q7 serving: ServeEngine (the module's engine for server/engine_q4m.py: load / start / depth / cache_* / mem_info / shutdown)
namespace {
struct ServeEngine {
  std::unique_ptr<q4m::Engine> e;
  std::unique_ptr<q4m::Runner> runner;  // declared after e: destroyed (thread joined) first
  bool closed = false;  // review 2 (C1): set under the GIL by shutdown(); run() refuses afterwards (no second Runner on the engine)
  double dec_share = 1.0;    // review 2 (M2)
  double dec_free = 0.3;
  int grow_reserve = 8192;   // review 2 (H2)
  bool no_move = false;      // review 2 (H2): test seam
  int draft_vocab = 65536;
  int dec_per_chunk = 2;  // Q9
  int compute_chunk = 1024;  // Q9b
  int pf_jump = 1;           // Q9b
  int pf_overlap = 0;        // Q9b
  double vis_budget = 20.0;  // phase V
  explicit ServeEngine(std::unique_ptr<q4m::Engine> x) : e(std::move(x)) {}
  q4m::Runner& run() {
    if (closed) throw q4m::EngineUnavailable("the engine is shut down");
    if (!runner) {
      runner = std::make_unique<q4m::Runner>(*e);
      runner->set_decode_share(dec_share);
      runner->set_decode_share_free(dec_free);
      runner->set_grow_reserve(grow_reserve);
      runner->set_no_move(no_move);
      runner->set_decode_per_chunk(dec_per_chunk);
      runner->set_compute_chunk(compute_chunk);
      runner->set_pf_jump(pf_jump);
      runner->set_pf_overlap(pf_overlap);
      runner->set_vis_budget_ms(vis_budget);
    }
    return *runner;
  }
};
constexpr int kServeMargin = 64;  // rows the engine keeps beyond the served context (spec_begin's 16-row margin, block alignment)
// Speed hunt: the draft-vocabulary order file (tools/q4m_cuda/q4m_draft_order.py): "DGXIDVO1", u32 vocab, u32 n, n x u32 ids
std::vector<int32_t> read_draft_order(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) throw std::runtime_error("draft_order: cannot open " + path);
  char magic[8];
  uint32_t hdr[2] = {0, 0};
  std::vector<int32_t> ids;
  bool ok = std::fread(magic, 1, 8, f) == 8 && std::memcmp(magic, "DGXIDVO1", 8) == 0 && std::fread(hdr, 4, 2, f) == 2 && hdr[0] == (uint32_t)q4m::VOCAB &&
            hdr[1] >= 1024 && hdr[1] <= (uint32_t)q4m::VOCAB;
  if (ok) {
    ids.resize(hdr[1]);
    ok = std::fread(ids.data(), 4, hdr[1], f) == hdr[1];
  }
  std::fclose(f);
  if (!ok) throw std::runtime_error("draft_order: " + path + " is not a draft-order file for this vocabulary");
  return ids;
}

ServeEngine* serve_load(const std::string& dir, const nb::dict& o) {
  q4m::EngineConfig c;
  int served = 8192, draft_vocab = 65536, vocab_valid = 248077, n_slots = 1, slot_ctx = 131072, dpc = 2, cchunk = 1024, pfj = 1, pfo = 0, grow = 8192;
  double share = 1.0, share_free = 0.3, vis_budget = 20.0;
  bool nomove = false;  // review fixes (L4): vocab_valid; Q9: slots, slot_ctx, decode_per_chunk
  std::string dv_order;  // speed hunt: draft-order file ("" = id order)
  bool lanes = true;     // speed hunt: attention lanes in the batched cycle
  for (auto kv : o) {
    const std::string k = nb::cast<std::string>(kv.first);
    if (k == "max_seq") served = nb::cast<int>(kv.second);
    else if (k == "kv_fmt") c.kv_fp8 = nb::cast<int>(kv.second) != 0;
    else if (k == "arena_mib") {
      const int am = nb::cast<int>(kv.second);
      if (am < 1 || am > (1 << 20)) throw std::runtime_error("arena_mib must be in 1..1048576");  // review 3 (q10 M3): a negative value wrapped to a huge size_t
      c.arena_mib = (size_t)am;
    }
    else if (k == "moe_mode") c.moe_mode = nb::cast<int>(kv.second);
    else if (k == "draft_vocab") draft_vocab = nb::cast<int>(kv.second);
    else if (k == "draft_order") dv_order = nb::cast<std::string>(kv.second);
    else if (k == "attn_lanes") lanes = nb::cast<int>(kv.second) != 0;
    else if (k == "slots") n_slots = nb::cast<int>(kv.second);
    else if (k == "slot_ctx") slot_ctx = nb::cast<int>(kv.second);
    else if (k == "decode_per_chunk") dpc = nb::cast<int>(kv.second);
    else if (k == "compute_chunk") cchunk = nb::cast<int>(kv.second);
    else if (k == "pf_jump") pfj = nb::cast<int>(kv.second);
    else if (k == "pf_overlap") pfo = nb::cast<int>(kv.second);
    else if (k == "decode_share") share = nb::cast<double>(kv.second);  // review 2 (M2)
    else if (k == "decode_share_free") share_free = nb::cast<double>(kv.second);
    else if (k == "grow_reserve") grow = nb::cast<int>(kv.second);      // review 2 (H2)
    else if (k == "no_move") nomove = nb::cast<int>(kv.second) != 0;    // review 2 (H2) test seam
    else if (k == "vocab_valid") vocab_valid = nb::cast<int>(kv.second);
    else if (k == "vision") c.load_vision = nb::cast<int>(kv.second) != 0;  // phase V: load the vision tower (image input)
    else if (k == "vis_budget_ms") vis_budget = nb::cast<double>(kv.second);
    else if (ngram_opt(c, k, kv.second)) {  // PLE offload
    } else throw std::runtime_error("unknown engine option '" + k + "' (max_seq, kv_fmt, arena_mib, moe_mode, draft_vocab, vocab_valid, slots, slot_ctx, decode_per_chunk, decode_share, decode_share_free, grow_reserve, compute_chunk, pf_jump, pf_overlap, ngram_*)");
  }
  if (c.kv_fp8) throw std::runtime_error("kv_fmt: FP8 K / V is not supported with the prefix cache and the slots (page stride, review 2 M4 / review 1 H1); use bf16 (kv_fmt 0)");
  if (!(share >= 0.0 && share <= 8.0)) throw std::runtime_error("decode_share must be in [0, 8]");
  if (grow < 64) throw std::runtime_error("grow_reserve must be >= 64");
  if (served < 128) throw std::runtime_error("max_seq must be >= 128");
  if (n_slots > 1 && (slot_ctx < 256 || served < 192)) throw std::runtime_error("with several slots slot_ctx and max_seq must be >= 256 / 192");  // review 2 (M3)
  if (n_slots < 1 || n_slots > q4m::Engine::kMaxSlots) throw std::runtime_error("slots must be 1 to 4");
  if (slot_ctx < 128) throw std::runtime_error("slot_ctx must be >= 128");
  c.max_seq = served + kServeMargin;
  std::unique_ptr<q4m::Engine> e;
  {
    nb::gil_scoped_release rel;
    e = std::make_unique<q4m::Engine>(dir, c);
    e->df_autoload();  // S2: DGXI_SPEC_DRAFTER=dflash loads the drafter now (throws if it cannot)
    if (!dv_order.empty()) e->set_draft_order(read_draft_order(dv_order));  // before slots_init / batch_warm (graphs)
    e->set_attn_lanes(lanes);
  }
  if (n_slots > 1) {
    nb::gil_scoped_release rel;
    e->slots_init(n_slots, std::min(slot_ctx, served) + kServeMargin);
    e->batch_warm(draft_vocab);  // the batched verify graphs of every slot mask (capture only)
  }
  e->set_vocab_valid(vocab_valid);  // review fixes (L4): the 243 reserved ids (untrained slots, no text) are never sampled
  auto* w = new ServeEngine(std::move(e));
  w->draft_vocab = draft_vocab;
  w->dec_per_chunk = dpc;
  w->compute_chunk = cchunk;
  w->pf_jump = pfj;
  w->pf_overlap = pfo;
  w->dec_share = share;
  w->dec_free = share_free;
  w->grow_reserve = grow;
  w->no_move = nomove;
  w->vis_budget = vis_budget;
  return w;
}
}  // namespace

NB_MODULE(_dgxi_q4m, m) {
  m.doc() = "qwen4_moe engine: Q1 config + weights loader accounting, Q2 slow reference Engine";
  // review fixes (M5): ServeEngine.start raises this (a RuntimeError subclass) when the engine cannot take work (shutting down, fatal); every other
  // RuntimeError from start is a validation error
  nb::exception<q4m::EngineUnavailable>(m, "EngineUnavailable", PyExc_RuntimeError);
  nb::class_<PyEngine>(m, "Engine")
      .def(nb::init<const std::string&, std::vector<int>, bool, bool, bool, bool, int, bool, int, int, const nb::dict&>(), nb::arg("model_dir"),
           nb::arg("layers") = std::vector<int>{}, nb::arg("ple") = true, nb::arg("mtp") = true, nb::arg("experts") = true,
           nb::arg("lm_head") = true, nb::arg("max_seq") = 8192, nb::arg("kv_fp8") = false, nb::arg("moe_mode") = 0, nb::arg("arena_mib") = 6144,
           nb::arg("ngram") = nb::dict())
      // ---- PLE n-gram offload gates (ple_q4m_stage.cpp)
      .def("ngram_stats", [](PyEngine& p) { return ngram_stats_dict(*p.e); })
      .def("ngram_clear_lru", [](PyEngine& p) { p.e->ple_clear_lru(); })
      .def("ngram_reset_stats", [](PyEngine& p) { p.e->ple_reset_stats(); })
      .def("ngram_inject", [](PyEngine& p, int kind, int skip) { p.e->ple_inject(kind, skip); }, nb::arg("kind"), nb::arg("skip") = 0)
      .def("ngram_check", [](PyEngine& p) {
        nb::gil_scoped_release rel;
        p.e->ple_check_now();
      })
      .def("mem_info", [](PyEngine& p) {
        const q4m::Engine::MemInfo mi = p.e->mem_info();
        nb::dict d;
        d["free"] = mi.free_b;
        d["mem_available"] = mi.mem_available;
        d["ple_mode"] = mi.ple_mode;
        d["ple_resident_bytes"] = mi.ple_resident_bytes;
        d["ple_host_bytes"] = mi.ple_host_bytes;
        d["ple_pinned_bytes"] = mi.ple_pinned_bytes;
        d["ple_device_bytes"] = mi.ple_device_bytes;
        return d;
      })
      // ---- end PLE offload gates
      .def("reset", [](PyEngine& p) { p.e->reset(); })
      .def("mtp_reset", [](PyEngine& p) { p.e->mtp_reset(); })
      .def("pos", [](PyEngine& p) { return p.e->pos(); })
      .def("set_tap", [](PyEngine& p, bool v) { p.e->set_tap(v); })
      .def("set_kv_fp8", [](PyEngine& p, bool v) { p.e->set_kv_fp8(v); })
      .def("set_moe_mode", [](PyEngine& p, int v) { p.e->set_moe_mode(v); })
      .def("ple_scale", [](PyEngine& p) { return p.e->ple_scale(); })
      .def("take_taps", [](PyEngine& p) {
        nb::dict d;
        for (auto& kv : p.e->take_taps()) d[kv.first.c_str()] = to_np(kv.second);
        return d;
      })
      .def("layer", [](PyEngine& p, int L, U16 X, I64 ids, int pos0) {
        std::vector<uint16_t> r;
        {
          nb::gil_scoped_release rel;
          r = p.e->layer(L, vec16(X), vec64(ids), pos0);
        }
        return np16(r, {X.size() / q4m::H4, (size_t)q4m::H4});
      }, nb::arg("L"), nb::arg("X"), nb::arg("ids"), nb::arg("pos0"))
      .def("moe", [](PyEngine& p, int L, U16 x) {
        const int T = (int)(x.size() / q4m::H);
        std::vector<uint16_t> r, s, g;
        {
          nb::gil_scoped_release rel;
          p.e->moe(L, vec16(x), T, r, s, g);
        }
        return nb::make_tuple(np16(r, {(size_t)T, (size_t)q4m::H}), np16(s, {(size_t)T, (size_t)q4m::H}), np16(g, {(size_t)T, 1}));
      })
      .def("linear", [](PyEngine& p, int L, const std::string& which, U16 x, int K) {
        const int T = (int)(x.size() / K);
        std::vector<uint16_t> r;
        {
          nb::gil_scoped_release rel;
          r = p.e->linear(L, which, vec16(x), T);
        }
        return np16(r, {(size_t)T, r.size() / (size_t)T});
      })
      .def("forward", [](PyEngine& p, I64 ids, int start) {
        std::vector<uint16_t> h, x4;
        {
          nb::gil_scoped_release rel;
          p.e->forward(vec64(ids), start, h, x4);
        }
        return nb::make_tuple(np16(h, {ids.size(), (size_t)q4m::H}), np16(x4, {ids.size(), (size_t)q4m::H4}));
      }, nb::arg("ids"), nb::arg("start") = -1)
      .def("logits", [](PyEngine& p, U16 h) {
        const int R = (int)(h.size() / q4m::H);
        std::vector<uint16_t> r;
        {
          nb::gil_scoped_release rel;
          r = p.e->logits(vec16(h), R);
        }
        return np16(r, {(size_t)R, (size_t)q4m::VOCAB});
      })
      .def("argmax_logits", [](PyEngine& p, U16 h) {
        const int R = (int)(h.size() / q4m::H);
        std::vector<int64_t> r;
        {
          nb::gil_scoped_release rel;
          r = p.e->argmax_logits(vec16(h), R);
        }
        return make_np<int64_t>(r.data(), {(size_t)R});
      })
      .def("mtp_forward", [](PyEngine& p, I64 ids, U16 X4, int pos0) {
        std::vector<uint16_t> s, x2;
        {
          nb::gil_scoped_release rel;
          p.e->mtp_forward(vec64(ids), vec16(X4), pos0, s, x2);
        }
        return nb::make_tuple(np16(s, {ids.size(), (size_t)q4m::H}), np16(x2, {ids.size(), (size_t)q4m::H4}));
      })
      .def("gdn_state", [](PyEngine& p, int L) {
        std::vector<uint16_t> c;
        std::vector<float> S;
        p.e->gdn_state(L, c, S);
        return nb::make_tuple(np16(c, {3, (size_t)q4m::GDN_C}), make_np<float>(S.data(), {32, 128, 128}));
      })
      .def("quant_probe", [](PyEngine& p, U16 x, int K, float gs) {
        const int R = (int)(x.size() / K);
        std::vector<uint8_t> c, s;
        p.e->quant_probe(vec16(x), R, K, gs, c, s);
        return nb::make_tuple(make_np<uint8_t>(c.data(), {(size_t)R, (size_t)K / 2}), make_np<uint8_t>(s.data(), {(size_t)R, (size_t)K / 16}));
      })
      .def("fast_begin", [](PyEngine& p, bool pdl) {
        nb::gil_scoped_release rel;
        p.e->fast_begin(pdl);
      }, nb::arg("pdl") = false)
      .def("set_pdl", [](PyEngine& p, bool v) { p.e->set_pdl(v); })
      .def("set_gdn_fast_rec", [](PyEngine& p, bool v) { p.e->set_gdn_fast_rec(v); })
      .def("fast_step", [](PyEngine& p, int64_t tok, bool graph, bool want_logits) {
        std::vector<uint16_t> lg;
        int64_t nx;
        {
          nb::gil_scoped_release rel;
          nx = p.e->fast_step(tok, graph, want_logits ? &lg : nullptr);
        }
        if (!want_logits) return nb::make_tuple(nx, nb::none());
        return nb::make_tuple(nx, np16(lg, {(size_t)q4m::VOCAB}));
      }, nb::arg("tok"), nb::arg("graph") = true, nb::arg("logits") = false)
      .def("fast_generate", [](PyEngine& p, int64_t tok, int n, bool graph) {
        std::vector<int64_t> r;
        {
          nb::gil_scoped_release rel;
          r = p.e->fast_generate(tok, n, graph);
        }
        return make_np<int64_t>(r.data(), {r.size()});
      }, nb::arg("tok"), nb::arg("n"), nb::arg("graph") = true)
      .def("fast_time", [](PyEngine& p, int steps, bool graph) {
        std::vector<double> r;
        {
          nb::gil_scoped_release rel;
          r = p.e->fast_time(steps, graph);
        }
        return make_np<double>(r.data(), {r.size()});
      }, nb::arg("steps"), nb::arg("graph") = true)
      .def("fast_synth", [](PyEngine& p, int n, uint32_t seed) {
        nb::gil_scoped_release rel;
        p.e->fast_synth(n, seed);
      }, nb::arg("n"), nb::arg("seed") = 1)
      .def("fast_layer", [](PyEngine& p, int L, U16 X, int64_t tok, nb::dict ov) {
        std::map<std::string, std::vector<uint16_t>> m;
        for (auto kv : ov) m[nb::cast<std::string>(kv.first)] = vec16(nb::cast<U16>(kv.second));
        std::vector<uint16_t> r;
        {
          nb::gil_scoped_release rel;
          r = p.e->fast_layer(L, vec16(X), tok, m);
        }
        return np16(r, {1, (size_t)q4m::H4});
      }, nb::arg("L"), nb::arg("X"), nb::arg("tok"), nb::arg("ov") = nb::dict())
      .def("snapshot", [](PyEngine& p) {
        nb::gil_scoped_release rel;
        p.e->snapshot();
      })
      .def("restore", [](PyEngine& p, int L) {
        nb::gil_scoped_release rel;
        p.e->restore(L);
      }, nb::arg("L") = -1)
      .def("fast_kbench", [](PyEngine& p, const std::string& which, int iters, int pos) {
        std::map<std::string, double> r;
        {
          nb::gil_scoped_release rel;
          r = p.e->fast_kbench(which, iters, pos);
        }
        nb::dict d;
        for (auto& kv : r) d[kv.first.c_str()] = kv.second;
        return d;
      }, nb::arg("which"), nb::arg("iters") = 30, nb::arg("pos") = 0)
      // ---- Q4 fast chunked prefill (pf_q4m_driver.cpp) ----
      .def("pf_configure", [](PyEngine& p, int gdn_prec, int moe_bm, int sel_min_nb, bool profile, int tail_rows, uint64_t slow_mask, bool attn_psplit) {
        q4m::Engine::PfOpts o;
        o.gdn_prec = gdn_prec;
        o.moe_bm = moe_bm;
        o.sel_min_nb = sel_min_nb;
        o.profile = profile;
        o.tail_rows = tail_rows;
        o.slow_mask = slow_mask;
        o.attn_psplit = attn_psplit;
        nb::gil_scoped_release rel;
        p.e->pf_configure(o);
      }, nb::arg("gdn_prec") = 1, nb::arg("moe_bm") = 0, nb::arg("sel_min_nb") = 513, nb::arg("profile") = false, nb::arg("tail_rows") = 0, nb::arg("slow_mask") = 0, nb::arg("attn_psplit") = false)
      .def("pf_tail", [](PyEngine& p) {
        nb::dict d;
        for (auto& kv : p.e->pf_tail()) d[nb::int_(kv.first)] = np16(kv.second, {kv.second.size() / (size_t)q4m::H4, (size_t)q4m::H4});
        return d;
      })
      .def("prefill", [](PyEngine& p, I64 ids, int start, int chunk, int tail) {
        std::vector<uint16_t> h, x4;
        {
          nb::gil_scoped_release rel;
          p.e->prefill(vec64(ids), start, chunk, tail, h, x4);
        }
        const size_t R = h.size() / q4m::H;
        return nb::make_tuple(np16(h, {R, (size_t)q4m::H}), np16(x4, {R, (size_t)q4m::H4}));
      }, nb::arg("ids"), nb::arg("start") = -1, nb::arg("chunk") = 8192, nb::arg("tail") = 1)
      .def("layer_fast", [](PyEngine& p, int L, U16 X, I64 ids, int pos0) {
        std::vector<uint16_t> r;
        {
          nb::gil_scoped_release rel;
          r = p.e->layer_fast(L, vec16(X), vec64(ids), pos0);
        }
        return np16(r, {X.size() / q4m::H4, (size_t)q4m::H4});
      }, nb::arg("L"), nb::arg("X"), nb::arg("ids"), nb::arg("pos0"))
      .def("moe_fast", [](PyEngine& p, int L, U16 x) {
        const int T = (int)(x.size() / q4m::H);
        std::vector<uint16_t> r, s, g;
        {
          nb::gil_scoped_release rel;
          p.e->moe_fast(L, vec16(x), T, r, s, g);
        }
        return nb::make_tuple(np16(r, {(size_t)T, (size_t)q4m::H}), np16(s, {(size_t)T, (size_t)q4m::H}), np16(g, {(size_t)T, 1}));
      })
      .def("pf_set_combine_staged", [](PyEngine&, bool on) { q4m::pg_set_combine_staged(on); }, nb::arg("on"))
      .def("pf_profile", [](PyEngine& p) {
        nb::gil_scoped_release rel;
        return p.e->pf_profile();
      })
      // ---- end Q4 ----
      // ---- Q5 MTP speculative decoding (spec.cpp) ----
      // ---- phase V: image input (vis_q4m.*) ----
      .def("vision_loaded", [](PyEngine& p) { return p.e->vision() != nullptr; })
      .def("vision_encode", [](PyEngine& p, F32 pixels, int gh, int gw, bool tap, double budget_ms) {
        q4m::VisionTower* vt = p.e->vision();
        if (!vt) throw std::runtime_error("vision_encode: the vision tower is not loaded (ngram={'vision': 1})");
        if (gh < 2 || gw < 2 || pixels.size() != (size_t)gh * gw * q4m::VIS_PIX) throw std::runtime_error("vision_encode: pixels must be float32 [gh * gw][1536]");
        std::shared_ptr<q4m::VisionTower::Job> job;
        std::vector<uint16_t> out;
        {
          nb::gil_scoped_release rel;
          job = vt->begin(pixels.data(), gh, gw, tap);
          while (!vt->step(*job, budget_ms)) {
          }
          out.resize((size_t)job->ntok * q4m::VIS_OUT);
          CUDA_CHECK(cudaMemcpy(out.data(), job->out.ptr, out.size() * 2, cudaMemcpyDeviceToHost));
        }
        nb::dict info;
        info["gpu_ms"] = job->gpu_ms;
        info["steps"] = job->steps;
        info["ntok"] = job->ntok;
        nb::dict taps;
        for (auto& kv : job->taps) taps[kv.first.c_str()] = np16(kv.second, {kv.second.size() / (size_t)(kv.first == "out" ? q4m::VIS_OUT : q4m::VIS_H), (size_t)(kv.first == "out" ? q4m::VIS_OUT : q4m::VIS_H)});
        return nb::make_tuple(np16(out, {(size_t)job->ntok, (size_t)q4m::VIS_OUT}), info, taps);
      }, nb::arg("pixels"), nb::arg("gh"), nb::arg("gw"), nb::arg("tap") = false, nb::arg("budget_ms") = 1e9)
      // images of the NEXT spec_begin / spec_generate / spec_begin_slot: [(offset, gh, gw, feat)] with the token grid and bf16 features
      .def("set_images", [](PyEngine& p, nb::list images) { p.pend = images.size() ? mk_seq_images(images) : nullptr; }, nb::arg("images"))
      // positions right now on the bound slot (for prefill() / forward() / fast_* without spec_begin); reset() clears them
      .def("vis_seq_set", [](PyEngine& p, nb::list images, int T) {
        auto v = mk_seq_images(images);
        p.e->vis_seq_set(*v, T);
      }, nb::arg("images"), nb::arg("T"))
      .def("vis_rope_off", [](PyEngine& p) { return p.e->vis_rope_off(); })
      .def("vis_positions", [](PyEngine& p) {
        std::vector<int32_t> v = p.e->vis_positions();
        return make_np<int32_t>(v.data(), {v.size() / 3, (size_t)3});
      })
      // ---- end phase V ----
      .def("spec_begin", [](PyEngine& p, I64 prompt, int k, float tau, bool graph, bool pdl, int max_new, std::vector<int> stop, int chunk, float temperature,
                            int top_k, float top_p, float min_p, float rep, float pres, float freq, uint64_t seed, int draft_vocab) {
        auto o = mk_spec_opts(k, tau, graph, pdl, max_new, stop, chunk, temperature, top_k, top_p, min_p, rep, pres, freq, seed, draft_vocab);
        if (p.pend) {  // phase V
          o.images = p.pend;
          p.pend.reset();
        }
        nb::gil_scoped_release rel;
        return (int64_t)p.e->spec_begin(vec64(prompt), o);
      }, nb::arg("prompt"), nb::arg("k") = 3, nb::arg("tau") = 0.f, nb::arg("graph") = true, nb::arg("pdl") = true, nb::arg("max_new") = 256,
         nb::arg("stop") = std::vector<int>{}, nb::arg("chunk") = 1024, nb::arg("temperature") = 0.f, nb::arg("top_k") = 0, nb::arg("top_p") = 1.f,
         nb::arg("min_p") = 0.f, nb::arg("repetition_penalty") = 1.f, nb::arg("presence_penalty") = 0.f, nb::arg("frequency_penalty") = 0.f,
         nb::arg("seed") = (uint64_t)0, nb::arg("draft_vocab") = 65536)
      .def("spec_cycle", [](PyEngine& p) {
        std::vector<int32_t> r;
        {
          nb::gil_scoped_release rel;
          r = p.e->spec_cycle();
        }
        return make_np<int32_t>(r.data(), {r.size()});
      })
      .def("spec_done", [](PyEngine& p) { return p.e->spec_done(); })
      .def("spec_end", [](PyEngine& p) {
        nb::gil_scoped_release rel;
        return (int64_t)p.e->spec_end();
      })
      .def("spec_generate", [](PyEngine& p, I64 prompt, int k, float tau, bool graph, bool pdl, int max_new, std::vector<int> stop, int chunk, float temperature,
                               int top_k, float top_p, float min_p, float rep, float pres, float freq, uint64_t seed, int draft_vocab) {
        auto o = mk_spec_opts(k, tau, graph, pdl, max_new, stop, chunk, temperature, top_k, top_p, min_p, rep, pres, freq, seed, draft_vocab);
        if (p.pend) {  // phase V
          o.images = p.pend;
          p.pend.reset();
        }
        std::vector<int32_t> r;
        {
          nb::gil_scoped_release rel;
          r = p.e->spec_generate(vec64(prompt), o);
        }
        return make_np<int32_t>(r.data(), {r.size()});
      }, nb::arg("prompt"), nb::arg("k") = 3, nb::arg("tau") = 0.f, nb::arg("graph") = true, nb::arg("pdl") = true, nb::arg("max_new") = 256,
         nb::arg("stop") = std::vector<int>{}, nb::arg("chunk") = 1024, nb::arg("temperature") = 0.f, nb::arg("top_k") = 0, nb::arg("top_p") = 1.f,
         nb::arg("min_p") = 0.f, nb::arg("repetition_penalty") = 1.f, nb::arg("presence_penalty") = 0.f, nb::arg("frequency_penalty") = 0.f,
         nb::arg("seed") = (uint64_t)0, nb::arg("draft_vocab") = 65536)
      .def("spec_stats", [](PyEngine& p) {
        nb::gil_scoped_release rel;
        return p.e->spec_stats();
      })
      // ---- S2 DFlash2 drafter (dflash_q4m.cpp)
      .def("df_load", [](PyEngine& p, const std::string& dir) {
        nb::gil_scoped_release rel;
        p.e->df_load(dir);
      }, nb::arg("dir"))
      .def("df_loaded", [](PyEngine& p) { return p.e->df_loaded(); })
      .def("df_info", [](PyEngine& p) { return p.e->df_info(); })
      .def("df_set_skip", [](PyEngine& p, int mask) { p.e->df_set_skip(mask); }, nb::arg("mask"))
      .def("df_set_dump", [](PyEngine& p, bool on) { p.e->df_set_dump(on); }, nb::arg("on"))
      .def_static("pld_set", [](bool on, int minlen, int maxm, bool skip, bool fp2, int mtp, int mtp_minlen) {  // PLD1 test seam (gates: PLD on / off in one process); takes effect at the next request
        q4m::PldCfg& c = q4m::pld_cfg_mut();
        c.on = on;
        c.minlen = std::max(3, minlen);
        c.maxm = std::max(1, std::min(7, maxm));
        c.skip = skip;
        c.fp2 = fp2;
        if (mtp >= 0) c.mtp = mtp != 0;  // PLD2: PLD cycles inside the MTP solo cycle (-1 = unchanged)
        if (mtp_minlen > 0) c.mtp_minlen = std::max(3, mtp_minlen);  // PLD2: threshold of the MTP PLD cycles (0 = unchanged)
      }, nb::arg("on"), nb::arg("minlen") = 12, nb::arg("maxm") = 7, nb::arg("skip") = true, nb::arg("fp2") = true, nb::arg("mtp") = -1, nb::arg("mtp_minlen") = 0)
      .def("spec_pld_force", [](PyEngine& p, int m) { p.e->spec_pld_force(m); }, nb::arg("m"))  // PLD2 warm-up / test seam (one shot)
      .def_static("pld_skipchain", [](int on) { if (on >= 0) q4m::pld_cfg_mut().skipchain = on != 0; return q4m::pld_cfg().skipchain; }, nb::arg("on") = -1)  // PC test seam (A/B in one process; takes effect at the next cycle)
      .def_static("pld_mtp_on", []() { return q4m::pld_cfg().mtp; })
      .def_static("pld_on", []() { return q4m::pld_cfg().on; })  // PLD1: the C++ switch (env DGXI_PLD), for the server warm-up decision
      .def_static("pld_skip", []() { return q4m::pld_cfg().skip; })
      .def("df_pld_force", [](PyEngine& p, int m, bool noq) { p.e->df_pld_force(m, noq); }, nb::arg("m"), nb::arg("noq") = false)  // PLD1 warm-up / test seam (one shot)
      .def("df_force_t", [](PyEngine& p, int T) { p.e->df_force_t(T); }, nb::arg("T"))  // A2 warm-up / test seam: pin the adaptive verify width (0 = policy)
      .def("df_adapt_kq", [](PyEngine& p, bool sampled) {  // A2: query width of a default-k request (0 = adaptive width off, drafter not loaded / not the default); A3: sampled = a temperature > 0 request
        if (!p.e->df_loaded() || q4m::df_default_drafter() != 1) return 0;
        q4m::Engine::SpecOpts o;
        o.k = -1;
        o.sample = sampled;
        o.sp.temperature = sampled ? 1.f : 0.f;
        return q4m::Engine::df_adapt_kq(o);
      }, nb::arg("sampled") = false)
      .def("df_dump_take", [](PyEngine& p) {
        std::vector<q4m::Engine::DfRound> rs = p.e->df_dump_take();
        nb::list out;
        for (auto& r : rs) {
          nb::dict d;
          d["pos0"] = r.pos0;
          d["T"] = r.T;
          d["c"] = r.c;
          d["anchor"] = r.anchor;
          d["k"] = r.k;
          d["kq"] = r.kq;
          d["taps"] = np16(r.taps, {r.taps.size() / 10240, (size_t)10240});
          d["emit"] = make_np<int32_t>(r.emit.data(), {r.emit.size()});
          d["pacc"] = make_np<float>(r.pacc.data(), {r.pacc.size()});
          d["qmax"] = make_np<float>(r.qmax.data(), {r.qmax.size()});
          d["qd"] = make_np<float>(r.qd.data(), {r.qd.size()});
          d["qsum"] = make_np<float>(r.qsum.data(), {r.qsum.size()});
          d["draft"] = make_np<int32_t>(r.draft.data(), {r.draft.size()});
          d["cand_tok"] = make_np<int32_t>(r.cand_tok.data(), {(size_t)r.k, (size_t)16});
          d["cand_val"] = make_np<float>(r.cand_val.data(), {(size_t)r.k, (size_t)16});
          d["scores"] = make_np<float>(r.scores.data(), {(size_t)r.k, (size_t)16});
          out.append(d);
        }
        return out;
      })
      .def("df_test_draft", [](PyEngine& p, U16 taps, int pos0, int anchor, int k, bool reset_ring, int nd) {
        if (taps.ndim() != 2 || taps.shape(1) != 10240) throw std::runtime_error("df_test_draft: taps must be [n][10240] bf16 bits");
        const int n = (int)taps.shape(0);
        q4m::Engine::DfSeamOut o;
        {
          nb::gil_scoped_release rel;
          o = p.e->df_test_draft(taps.data(), n, pos0, anchor, k, reset_ring, nd);
        }
        nb::dict d;
        d["draft"] = make_np<int32_t>(o.draft.data(), {o.draft.size()});
        d["idx"] = make_np<int32_t>(o.idx.data(), {o.idx.size()});
        d["cand_tok"] = make_np<int32_t>(o.cand_tok.data(), {(size_t)k, (size_t)16});
        d["cand_val"] = make_np<float>(o.cand_val.data(), {(size_t)k, (size_t)16});
        d["scores"] = make_np<float>(o.scores.data(), {(size_t)k, (size_t)16});
        d["hid"] = np16(o.hid, {(size_t)k + 1, (size_t)2048});
        return d;
      }, nb::arg("taps"), nb::arg("pos0"), nb::arg("anchor"), nb::arg("k") = 3, nb::arg("reset_ring") = true, nb::arg("nd") = 0)
      .def("spec_profile", [](PyEngine& p, int T, int iters, bool chain) {
        nb::gil_scoped_release rel;
        return p.e->spec_profile(T, iters, chain);
      }, nb::arg("T") = 4, nb::arg("iters") = 5, nb::arg("chain") = false)
      .def("spec_test_verify", [](PyEngine& p, std::vector<int> toks, int force_c, bool graph, bool pdl) {
        std::vector<int32_t> t(toks.begin(), toks.end()), am;
        std::vector<uint16_t> lg, x4;
        int c = 0;
        {
          nb::gil_scoped_release rel;
          p.e->spec_test_verify(t, force_c, graph, pdl, lg, am, c, x4);
        }
        const size_t T = t.size();
        return nb::make_tuple(np16(lg, {T, (size_t)q4m::VOCAB}), make_np<int32_t>(am.data(), {am.size()}), c, np16(x4, {T, (size_t)q4m::H4}));
      }, nb::arg("toks"), nb::arg("force_c") = 0, nb::arg("graph") = true, nb::arg("pdl") = false)
      .def("spec_test_mtp", [](PyEngine& p, std::vector<int> ids, U16 X4, int pos0) {
        std::vector<int32_t> t(ids.begin(), ids.end());
        std::vector<uint16_t> s, x2;
        {
          nb::gil_scoped_release rel;
          p.e->spec_test_mtp(t, vec16(X4), pos0, s, x2);
        }
        return nb::make_tuple(np16(s, {t.size(), (size_t)q4m::H}), np16(x2, {t.size(), (size_t)q4m::H4}));
      })
      // sampler seams
      .def("samp_setup", [](PyEngine& p, I64 prompt, float temperature, int top_k, float top_p, float min_p, float rep, float pres, float freq, uint64_t seed) {
        q4m::Engine::SamplingParams sp = mk_sp(temperature, top_k, top_p, min_p, rep, pres, freq, seed);
        nb::gil_scoped_release rel;
        p.e->samp_setup(sp, vec64(prompt));
      }, nb::arg("prompt"), nb::arg("temperature") = 1.f, nb::arg("top_k") = 0, nb::arg("top_p") = 1.f, nb::arg("min_p") = 0.f,
         nb::arg("repetition_penalty") = 1.f, nb::arg("presence_penalty") = 0.f, nb::arg("frequency_penalty") = 0.f, nb::arg("seed") = (uint64_t)0)
      .def("samp_token", [](PyEngine& p, U16 logits, int pos) {
        nb::gil_scoped_release rel;
        return (int64_t)p.e->samp_token(vec16(logits), pos);
      })
      .def("samp_counts", [](PyEngine& p) {
        std::vector<int32_t> c = p.e->samp_counts();
        return make_np<int32_t>(c.data(), {c.size()});
      })
      .def("set_vocab_valid", [](PyEngine& p, int v) { p.e->set_vocab_valid(v); })
      // ---- SH2: certified screening lm_head (on by default; DGXI_SCREEN_HEAD=0 disables it)
      .def("screen_ready", [](PyEngine& p) { return p.e->screen_ready(); })
      .def("screen_bench", [](PyEngine& p, U16 h, int reps) {
        std::map<std::string, double> r;
        {
          nb::gil_scoped_release rel;
          r = p.e->screen_bench(h.data(), (int)h.shape(0), reps);
        }
        return r;
      }, nb::arg("h"), nb::arg("reps") = 200)
      .def("screen_stats", [](PyEngine& p, bool reset) { return p.e->screen_stats(reset); }, nb::arg("reset") = false)
      .def("screen_probe", [](PyEngine& p, U16 h, bool sampled, I32 counts, I32 pbits, I32 vtok, float temperature, int top_k, float top_p, float min_p,
                              float rep, float pres, float freq) {
        const int R = (int)h.shape(0), V = q4m::VOCAB;
        if ((int)h.shape(1) != 2048 || (int)vtok.size() != R) throw std::runtime_error("screen_probe: h [R][2048], vtok [R]");
        if (sampled && ((int)counts.size() != V || (int)pbits.size() != V / 32 + 2)) throw std::runtime_error("screen_probe: counts [V], pbits [V / 32 + 2]");
        q4m::Engine::SamplingParams sp = mk_sp(temperature, top_k, top_p, min_p, rep, pres, freq, 0);
        std::vector<uint16_t> lf, ls;
        std::vector<int32_t> tf, ts, nc;
        int fb = 0;
        {
          nb::gil_scoped_release rel;
          p.e->screen_probe(h.data(), R, sampled, sp, counts.data(), reinterpret_cast<const uint32_t*>(pbits.data()), vtok.data(), lf, ls, tf, ts, fb, nc);
        }
        nb::dict d;
        d["logits_full"] = make_np<uint16_t>(lf.data(), {(size_t)R, (size_t)V});
        d["logits_scr"] = make_np<uint16_t>(ls.data(), {(size_t)R, (size_t)V});
        d["tok_full"] = make_np<int32_t>(tf.data(), {(size_t)R});
        d["tok_scr"] = make_np<int32_t>(ts.data(), {(size_t)R});
        d["fallback"] = fb;
        d["ncand"] = make_np<int32_t>(nc.data(), {(size_t)R});
        return d;
      }, nb::arg("h"), nb::arg("sampled") = false, nb::arg("counts"), nb::arg("pbits"), nb::arg("vtok"),nb::arg("temperature") = 1.f,
         nb::arg("top_k") = 0, nb::arg("top_p") = 1.f, nb::arg("min_p") = 0.f, nb::arg("repetition_penalty") = 1.f, nb::arg("presence_penalty") = 0.f,
         nb::arg("frequency_penalty") = 0.f)
      .def("set_attn_lanes", [](PyEngine& p, bool on) { p.e->set_attn_lanes(on); })
      .def("set_qsa_onepass", [](PyEngine& p, bool on) { p.e->set_qsa_onepass(on); })
      .def("set_qsa_onepass_b", [](PyEngine& p, bool on, bool between_cycles) { p.e->set_qsa_onepass_b(on, between_cycles); }, nb::arg("on"), nb::arg("between_cycles") = false)
      .def("set_draft_order", [](PyEngine& p, const std::string& path) {
        p.e->set_draft_order(path.empty() ? std::vector<int32_t>() : read_draft_order(path));
        return p.e->draft_order_size();
      }, nb::arg("path"))
      .def("vocab_valid", [](PyEngine& p) { return p.e->vocab_valid(); })
      .def("sampler_fast_stats", [](PyEngine&, bool reset) {
        unsigned long long o[8];
        q4m::sample_fast_stats(o, reset);
        std::vector<uint64_t> v(o, o + 8);
        return make_np<uint64_t>(v.data(), {(size_t)8});
      }, nb::arg("reset") = true)
      .def("sampler_test", [](PyEngine& p, U16 logits, I32 counts, I32 pbits, I32 vtok, int pos, float temperature, int top_k, float top_p, float min_p, float rep,
                              float pres, float freq, uint64_t seed, int flags) {
        const int R = (int)logits.shape(0), V = q4m::VOCAB;
        if ((int)logits.shape(1) != V || (int)counts.size() != V || (int)vtok.size() != R)
          throw std::runtime_error("sampler_test: logits [R][V], counts [V], vtok [R]");
        q4m::Engine::SamplingParams sp = mk_sp(temperature, top_k, top_p, min_p, rep, pres, freq, seed);
        std::vector<float> pp, pacc;
        std::vector<int32_t> res, full;
        {
          nb::gil_scoped_release rel;
          p.e->spec_sampler_test(sp, logits.data(), R, counts.data(), reinterpret_cast<const uint32_t*>(pbits.data()), vtok.data(), pos, pp, pacc, res, full,
                                 flags);
        }
        nb::dict d;
        d["p"] = make_np<float>(pp.data(), {(size_t)R, (size_t)V});
        d["pacc"] = make_np<float>(pacc.data(), {pacc.size()});
        d["res"] = make_np<int32_t>(res.data(), {res.size()});
        d["full"] = make_np<int32_t>(full.data(), {full.size()});
        return d;
      }, nb::arg("logits"), nb::arg("counts"), nb::arg("pbits"), nb::arg("vtok"), nb::arg("pos"), nb::arg("temperature") = 1.f, nb::arg("top_k") = 0,
         nb::arg("top_p") = 1.f, nb::arg("min_p") = 0.f, nb::arg("repetition_penalty") = 1.f, nb::arg("presence_penalty") = 0.f,
         nb::arg("frequency_penalty") = 0.f, nb::arg("seed") = (uint64_t)0, nb::arg("flags") = 0)
      .def("sampler_draws", [](PyEngine& p, U16 row, int x, int n, float temperature, int top_k, float top_p, float min_p, float rep, float pres, float freq,
                               uint64_t seed) {
        if ((int)row.size() != q4m::VOCAB) throw std::runtime_error("sampler_draws: row [V]");
        q4m::Engine::SamplingParams sp = mk_sp(temperature, top_k, top_p, min_p, rep, pres, freq, seed);
        std::vector<float> pa;
        std::vector<int32_t> rr, ff;
        {
          nb::gil_scoped_release rel;
          p.e->spec_sampler_draws(sp, row.data(), x, n, pa, rr, ff);
        }
        nb::dict d;
        d["pacc"] = make_np<float>(pa.data(), {(size_t)n});
        d["res"] = make_np<int32_t>(rr.data(), {(size_t)n});
        d["full"] = make_np<int32_t>(ff.data(), {(size_t)n});
        return d;
      }, nb::arg("row"), nb::arg("x"), nb::arg("n"), nb::arg("temperature") = 1.f, nb::arg("top_k") = 0, nb::arg("top_p") = 1.f, nb::arg("min_p") = 0.f,
         nb::arg("repetition_penalty") = 1.f, nb::arg("presence_penalty") = 0.f, nb::arg("frequency_penalty") = 0.f, nb::arg("seed") = (uint64_t)0)
      .def("spec_m1_test", [](PyEngine& p, U16 plog, U16 qlog, I32 map, int K, int n_trials, float temperature, int top_k, float top_p, float min_p, uint64_t seed) {
        if (plog.ndim() != 2 || qlog.ndim() != 2 || plog.shape(0) != qlog.shape(0)) throw std::runtime_error("spec_m1_test: p logits [L][V], q logits [L][nd]");
        const int L = (int)plog.shape(0), V = (int)plog.shape(1), nd = (int)qlog.shape(1);
        if (map.size() != 0 && (int)map.size() != nd) throw std::runtime_error("spec_m1_test: map [nd] or empty");
        q4m::Engine::SamplingParams sp = mk_sp(temperature, top_k, top_p, min_p, 1.f, 0.f, 0.f, seed);
        std::vector<uint64_t> h1, h2, hc;
        {
          nb::gil_scoped_release rel;
          p.e->spec_m1_seam(sp, plog.data(), qlog.data(), L, V, nd, map.size() ? map.data() : nullptr, K, n_trials, h1, h2, hc);
        }
        nb::dict r;
        r["h1"] = make_np<uint64_t>(h1.data(), {(size_t)V});
        r["h2"] = make_np<uint64_t>(h2.data(), {(size_t)V, (size_t)V});
        r["hc"] = make_np<uint64_t>(hc.data(), {(size_t)(K + 1)});
        return r;
      }, nb::arg("p_logits"), nb::arg("q_logits"), nb::arg("map"), nb::arg("K"), nb::arg("n_trials"), nb::arg("temperature") = 1.f, nb::arg("top_k") = 0,
         nb::arg("top_p") = 1.f, nb::arg("min_p") = 0.f, nb::arg("seed") = (uint64_t)1)
      .def("pld_mtp_test", [](PyEngine& p, F32 pr, F32 qr, I32 dM, I32 dP, I32 mP, I32 nM, int rule, int n_trials, uint64_t seed) {  // PLD2 seam (docs/qwen4_pld2_plan.md 2.5)
        const int V = (int)pr.shape(1), L = (int)pr.shape(0);
        const size_t nt = (size_t)V * L;
        if (V > 64 || L < 10 || (int)qr.shape(0) != L || (int)qr.shape(1) != V || dM.size() != nt * 8 || dP.size() != nt * 8 || mP.size() != nt || nM.size() != nt)
          throw std::runtime_error("pld_mtp_test: p, q [L >= 10][V <= 64]; dM, dP [V][L][8]; mP, nM [V][L]");
        std::vector<uint64_t> h1, h2, h23, hf, hs;
        {
          nb::gil_scoped_release rel;
          p.e->pld_mtp_seam(pr.data(), qr.data(), dM.data(), dP.data(), mP.data(), nM.data(), L, V, rule, n_trials, seed, h1, h2, h23, hf, hs);
        }
        nb::dict r;
        r["h1"] = make_np<uint64_t>(h1.data(), {(size_t)V});
        r["h2"] = make_np<uint64_t>(h2.data(), {(size_t)V, (size_t)V});
        r["h23"] = make_np<uint64_t>(h23.data(), {(size_t)V, (size_t)V});
        r["hfirst"] = make_np<uint64_t>(hf.data(), {(size_t)6, (size_t)V});
        r["hsrc"] = make_np<uint64_t>(hs.data(), {(size_t)6});
        return r;
      }, nb::arg("p"), nb::arg("q"), nb::arg("dM"), nb::arg("dP"), nb::arg("mP"), nb::arg("nM"), nb::arg("rule"), nb::arg("n_trials"), nb::arg("seed") = (uint64_t)1)
      .def("spec_accept_test", [](PyEngine& p, F32 pr, I32 d, int K, int n_trials, uint64_t seed) {
        const int V = (int)pr.shape(1), L = (int)pr.shape(0);
        if (K < 1 || K > 7 || L < K + 2 || (int)d.size() < K + 2) throw std::runtime_error("spec_accept_test: p [K+2][V], d [K+2]");
        std::vector<uint64_t> h1, h2, hc;
        {
          nb::gil_scoped_release rel;
          p.e->spec_accept_seam(pr.data(), d.data(), L, V, K, n_trials, seed, h1, h2, hc);
        }
        nb::dict r;
        r["h1"] = make_np<uint64_t>(h1.data(), {(size_t)V});
        r["h2"] = make_np<uint64_t>(h2.data(), {(size_t)V, (size_t)V});
        r["hc"] = make_np<uint64_t>(hc.data(), {(size_t)(K + 1)});
        return r;
      }, nb::arg("p"), nb::arg("d"), nb::arg("K"), nb::arg("n_trials"), nb::arg("seed") = (uint64_t)1)
      // ---- end Q5 ----
      // ---- Q8 fast drafter prefill (pf_q4m_mtp.cpp) ----
      .def("set_mtp_prefill_fast", [](PyEngine& p, bool on) { p.e->set_mtp_prefill_fast(on); }, nb::arg("on"))
      .def("mtp_prefill_fast", [](PyEngine& p) { return p.e->mtp_prefill_fast(); })
      .def("mtp_pf_info", [](PyEngine& p) {
        nb::gil_scoped_release rel;
        return p.e->mtp_pf_info();
      })
      .def("mtp_state_rows", [](PyEngine& p, int which, int n) {
        std::vector<uint16_t> v;
        {
          nb::gil_scoped_release rel;
          v = p.e->mtp_state_rows(which, n);
        }
        return np16(v, {(size_t)n, (size_t)(which == 2 ? 128 : 512)});
      }, nb::arg("which"), nb::arg("n"))
      .def("mtp_last_sample", [](PyEngine& p) {
        std::vector<uint16_t> v = p.e->mtp_last_sample();
        return np16(v, {v.size()});
      })
      // ---- end Q8 ----
      // ---- Q9 concurrency (slots.cpp, spec_batch.cpp): engine-level seams (the Runner drives the same calls)
      .def("slots_init", [](PyEngine& p, int n, int cap) {
        nb::gil_scoped_release rel;
        p.e->slots_init(n, cap);
      }, nb::arg("n"), nb::arg("cap_other"))
      .def("slot_bind", [](PyEngine& p, int i) { p.e->slot_bind(i); }, nb::arg("slot"))
      .def("n_slots", [](PyEngine& p) { return p.e->n_slots(); })
      .def("slot_cap", [](PyEngine& p, int i) { return p.e->slot_cap(i); }, nb::arg("slot"))
      .def("spec_begin_slot", [](PyEngine& p, int slot, I64 prompt, int k, float tau, bool graph, bool pdl, int max_new, std::vector<int> stop, int chunk,
                                 float temperature, int top_k, float top_p, float min_p, float rep, float pres, float freq, uint64_t seed, int draft_vocab) {
        auto o = mk_spec_opts(k, tau, graph, pdl, max_new, stop, chunk, temperature, top_k, top_p, min_p, rep, pres, freq, seed, draft_vocab);
        if (p.pend) {  // phase V
          o.images = p.pend;
          p.pend.reset();
        }
        nb::gil_scoped_release rel;
        p.e->slot_bind(slot);
        return (int64_t)p.e->spec_begin(vec64(prompt), o);
      }, nb::arg("slot"), nb::arg("prompt"), nb::arg("k") = -1, nb::arg("tau") = 0.f, nb::arg("graph") = true, nb::arg("pdl") = true, nb::arg("max_new") = 256,
         nb::arg("stop") = std::vector<int>{}, nb::arg("chunk") = 1024, nb::arg("temperature") = 0.f, nb::arg("top_k") = 0, nb::arg("top_p") = 1.f,
         nb::arg("min_p") = 0.f, nb::arg("repetition_penalty") = 1.f, nb::arg("presence_penalty") = 0.f, nb::arg("frequency_penalty") = 0.f,
         nb::arg("seed") = (uint64_t)0, nb::arg("draft_vocab") = 65536)
      .def("spec_cycle_slot", [](PyEngine& p, int slot) {
        std::vector<int32_t> r;
        {
          nb::gil_scoped_release rel;
          p.e->slot_bind(slot);
          r = p.e->spec_cycle();
        }
        return make_np<int32_t>(r.data(), {r.size()});
      }, nb::arg("slot"))
      .def("spec_cycle_batch", [](PyEngine& p, std::vector<int> slots) {
        std::vector<std::vector<int32_t>> out;
        {
          nb::gil_scoped_release rel;
          p.e->spec_cycle_batch(slots, out);
        }
        nb::list l;
        for (auto& v : out) l.append(make_np<int32_t>(v.data(), {v.size()}));
        return l;
      }, nb::arg("slots"))
      .def("spec_done_slot", [](PyEngine& p, int slot) {
        p.e->slot_bind(slot);
        return p.e->spec_done();
      }, nb::arg("slot"))
      .def("spec_end_slot", [](PyEngine& p, int slot) {
        nb::gil_scoped_release rel;
        p.e->slot_bind(slot);
        return (int64_t)p.e->spec_end();
      }, nb::arg("slot"))
      .def("spec_stats_slot", [](PyEngine& p, int slot) {
        nb::gil_scoped_release rel;
        p.e->slot_bind(slot);
        return p.e->spec_stats();
      }, nb::arg("slot"))
      .def("state_digest_slot", [](PyEngine& p, int slot, int rows) {
        nb::gil_scoped_release rel;
        p.e->slot_bind(slot);
        uint64_t d[4];
        p.e->state_digest(rows, d);
        return std::vector<uint64_t>{d[0], d[1], d[2], d[3]};
      }, nb::arg("slot"), nb::arg("rows"))
      .def("batch_stats", [](PyEngine& p) { return p.e->batch_stats(); })
      .def("batch_warm", [](PyEngine& p, int nd) {
        nb::gil_scoped_release rel;
        p.e->batch_warm(nd);
      }, nb::arg("nd") = 65536)
      .def("slot_bytes", [](PyEngine& p, int cap) { return p.e->slot_bytes(cap); }, nb::arg("cap"))
      // ---- end Q9 ----
      .def("load_ok", [](PyEngine& p) { return p.e->load_report().ok(); });
  // ---- Q7 serving (session.cpp) ----
  nb::class_<q4m::Session>(m, "Session")
      .def("poll", [](q4m::Session& s, int timeout_ms) {
        std::vector<int32_t> out;
        int st;
        {
          nb::gil_scoped_release rel;
          st = s.poll(out, timeout_ms);
        }
        return nb::make_tuple(out, st);
      }, nb::arg("timeout_ms") = 50)
      .def("cancel", [](q4m::Session& s) { s.cancel(); })
      .def("logprobs", [](q4m::Session& s, int start) {  // (lp [n], top_ids [n][N], top_lps [n][N]) of tokens [start, ...); N = logprobs
        std::vector<float> lp, vals;
        std::vector<int32_t> ids;
        const int n = s.logprobs(start, lp, ids, vals);
        const int N = std::max(0, s.logprobs_n());
        nb::list tl, il, vl;
        for (int i = 0; i < n; ++i) {
          tl.append(lp[i]);
          nb::list a, c;
          for (int k = 0; k < N; ++k) {
            a.append(ids[(size_t)i * N + k]);
            c.append(vals[(size_t)i * N + k]);
          }
          il.append(a);
          vl.append(c);
        }
        return nb::make_tuple(tl, il, vl);
      }, nb::arg("start") = 0)
      .def_prop_ro("finish_reason", [](q4m::Session& s) { return s.finish_reason(); })
      .def_prop_ro("error", [](q4m::Session& s) { return s.error(); })
      .def("stats", [](q4m::Session& s) {
        const q4m::SessStats st = s.stats();
        nb::dict d;
        d["prompt_tokens"] = st.prompt_tokens;
        d["completion_tokens"] = st.completion_tokens;
        d["cached_tokens"] = st.cached_tokens;
        d["cache_src"] = st.cache_src;
        d["cache_light"] = st.cache_src == 2 ? 1 : 0;  // Q8: every snapshot is light (the server log shows restored= / cow=)
        d["restore_ms"] = st.restore_ms;
        d["cache_save_ms"] = st.cache_save_ms;
        // ---- Q8 (multi-entry prefix cache)
        d["restore_bytes"] = st.restore_bytes;
        d["cow_bytes"] = st.cow_bytes;
        d["snaps"] = st.snaps;
        d["ckpts"] = st.ckpts;
        d["drafter"] = st.drafter;  // S4: 1 = DFlash2, 0 = MTP
        d["drafter_end"] = st.drafter_end;
        if (st.has_digest) {
          nb::list dg;
          for (int i = 0; i < 4; ++i) dg.append(st.digest[i]);
          d["digest"] = dg;
          d["df_ring_hash"] = st.df_ring_hash;  // S4
        }
        if (st.has_end_digest) {
          nb::list dg;
          for (int i = 0; i < 4; ++i) dg.append(st.end_digest[i]);
          d["end_digest"] = dg;
          d["end_rows"] = st.end_rows;
        }
        if (!st.pld.empty()) d["pld"] = st.pld;  // PLD shadow aggregates (DGXI_PLD_SHADOW=1)
        d["moves"] = st.moves;
        d["start_slot"] = st.start_slot;
        // ---- end Q8
        d["queue_ms"] = st.queue_ms;
        d["ttft_ms"] = st.ttft_ms;
        d["decode_ms"] = st.decode_ms;
        d["prefill_ms"] = st.prefill_ms;
        // ---- Q9 concurrency
        d["slot"] = st.slot;
        d["peak_active"] = st.peak_active;
        d["solo_cycles"] = st.solo_cycles;
        d["batch_cycles"] = st.batch_cycles;
        d["prefill_chunks"] = st.prefill_chunks;
        d["prefill_wait_ms"] = st.prefill_wait_ms;
        d["images"] = st.images;  // phase V
        d["images_encoded"] = st.images_encoded;
        d["image_tokens"] = st.image_tokens;
        d["vision_steps"] = st.vision_steps;
        d["vision_ms"] = st.vision_ms;
        // ---- end Q9
        d["cycles"] = st.cycles;
        d["emitted"] = st.emitted;
        nb::list hist, acc, tries;
        for (int i = 0; i < 9; ++i) hist.append(st.hist[i]);
        for (int i = 0; i < 8; ++i) {
          acc.append(st.acc[i]);
          tries.append(st.tries[i]);
        }
        d["hist"] = hist;
        d["acc"] = acc;
        d["tries"] = tries;
        return d;
      });
  nb::class_<ServeEngine>(m, "ServeEngine")
      .def("df_adapt_kq", [](ServeEngine& w, bool sampled) {  // A2 warm-up: query width of a default-k request (0 = adaptive off / DFlash not the default drafter); A3: sampled = a temperature > 0 request
        if (!w.e->df_loaded() || q4m::df_default_drafter() != 1) return 0;
        q4m::Engine::SpecOpts o;
        o.k = -1;
        o.sample = sampled;
        o.sp.temperature = sampled ? 1.f : 0.f;
        return q4m::Engine::df_adapt_kq(o);
      }, nb::arg("sampled") = false)
      .def("df_force_t", [](ServeEngine& w, int T) { w.e->df_force_t(T); }, nb::arg("T"))
      .def_static("pld_on", []() { return q4m::pld_cfg().on; })
      .def_static("pld_skip", []() { return q4m::pld_cfg().skip; })
      .def("df_pld_force", [](ServeEngine& w, int m, bool noq) { w.e->df_pld_force(m, noq); }, nb::arg("m"), nb::arg("noq") = false)  // PLD1
      .def_static("pld_mtp_on", []() { return q4m::pld_cfg().mtp; })  // PLD2
      .def("spec_pld_force", [](ServeEngine& w, int m) { w.e->spec_pld_force(m); }, nb::arg("m"))
      .def_static("load", &serve_load, nb::arg("model_dir"), nb::arg("opts") = nb::dict(), nb::rv_policy::take_ownership)
      .def("start", [](ServeEngine& w, I32 t, int max_new, std::vector<int32_t> stop, bool spec, int spec_k, std::optional<bool> graph, float temperature,
                       int top_k, float top_p, float min_p, float rep, float pres, float freq, uint64_t seed, bool use_cache, std::vector<int> snap_at,
                       int logprobs, bool digest, int slot, nb::object images) {
        if (!spec) throw std::runtime_error("start: spec=False (plain decoding) is not supported: the engine always decodes speculatively");  // review 3 (q10 M3): it was silently ignored
        q4m::GenRequest r;
        r.snap_at = std::move(snap_at);  // Q8: floored to the chunk grid by the Runner
        r.digest = digest;
        r.slot_hint = slot;  // Q9
        r.logprobs = logprobs;
        r.prompt.assign(t.data(), t.data() + t.size());
        r.max_new = max_new;
        r.stop = std::move(stop);
        r.sp = mk_sp(temperature, top_k, top_p, min_p, rep, pres, freq, seed);
        r.spec_k = spec_k;
        r.graph = graph ? *graph : true;
        r.use_cache = use_cache;
        r.draft_vocab = w.draft_vocab;
        r.images = mk_images_in(images);  // phase V
        return w.run().submit(std::move(r));
      }, nb::arg("tokens"), nb::arg("max_new"), nb::arg("stop") = std::vector<int32_t>{}, nb::arg("spec") = true, nb::arg("spec_k") = -1,
         nb::arg("graph") = nb::none(), nb::arg("temperature") = 0.f, nb::arg("top_k") = 0, nb::arg("top_p") = 1.f, nb::arg("min_p") = 0.f,
         nb::arg("repetition_penalty") = 1.f, nb::arg("presence_penalty") = 0.f, nb::arg("frequency_penalty") = 0.f, nb::arg("seed") = (uint64_t)0,
         nb::arg("use_cache") = true, nb::arg("snap_at") = std::vector<int>{}, nb::arg("logprobs") = -1, nb::arg("digest") = false, nb::arg("slot") = -1, nb::arg("images") = nb::none())
      .def("vision_loaded", [](ServeEngine& w) { return w.e->vision() != nullptr; })
      .def("depth", [](ServeEngine& w) { return w.runner ? w.runner->depth() : 0; })
      // ---- Q9 concurrency
      .def("active", [](ServeEngine& w) { return w.runner ? w.runner->active() : 0; })
      .def("n_slots", [](ServeEngine& w) { return w.e->n_slots(); })
      .def("slot_info", [](ServeEngine& w) {
        nb::list l;
        if (w.runner)
          for (const auto& s : w.runner->slot_info()) {
            nb::dict d;
            d["cap"] = s.cap;
            d["busy"] = s.busy;
            d["rows"] = s.rows;
            l.append(d);
          }
        return l;
      })
      .def("set_decode_share", [](ServeEngine& w, double f) { w.dec_share = f; w.run().set_decode_share(f); }, nb::arg("f"))
      .def("set_decode_share_free", [](ServeEngine& w, double s) { w.dec_free = s; w.run().set_decode_share_free(s); }, nb::arg("s"))
      .def("set_no_move", [](ServeEngine& w, bool on) { w.no_move = on; w.run().set_no_move(on); }, nb::arg("on"))
      .def("inject_fault", [](ServeEngine& w, const std::string& kind, int count, int arg) { w.run().inject_fault(kind, count, arg); },
           nb::arg("kind"), nb::arg("count") = 1, nb::arg("arg") = -1)  // review 3: test seam (claim / cow_alloc / snap_alloc / batch_slot)
      .def("set_decode_per_chunk", [](ServeEngine& w, int m) { w.dec_per_chunk = m; w.run().set_decode_per_chunk(m); }, nb::arg("m"))
      .def("set_sel_short", [](ServeEngine& w, bool on) { w.e->set_sel_short(on); }, nb::arg("on"))
      .def("set_compute_chunk", [](ServeEngine& w, int m) { w.compute_chunk = m; w.run().set_compute_chunk(m); }, nb::arg("m"))
      .def("batch_stats", [](ServeEngine& w) { return w.runner ? w.runner->batch_stats() : std::map<std::string, double>(); })  // review 2 (H6)
      .def("slot_bytes", [](ServeEngine& w, int cap) { return w.e->slot_bytes(cap); }, nb::arg("cap"))
      // ---- end Q9
      // ---- review fixes (M1): "" while healthy, else the message of the sticky CUDA error that latched the Runner; fault_inject needs DGXI_Q4M_FAULT_INJECT=1
      .def("fatal", [](ServeEngine& w) { return w.runner && w.runner->fatal() ? w.runner->fatal_message() : std::string(); })
      .def("fault_inject", [](ServeEngine& w) {
        auto s = w.run().control(2);
        nb::gil_scoped_release rel;
        std::vector<int32_t> out;
        while (s->poll(out, 1000) != q4m::SESS_DONE) {
        }
        return s->finish_reason() == "error" ? s->error() : std::string();
      })
      // ---- end review fixes
      .def("cache_stats", [](ServeEngine& w) {  // Q8: /dgxi/cache
        const q4m::CacheStats c = w.run().cache_stats();
        nb::dict d;
        d["entries"] = c.entries;
        d["ckpt_len"] = c.longest;  // rows of the longest entry (the Q7 key)
        d["longest"] = c.longest;
        d["protected"] = c.protected_n;
        d["bytes"] = c.bytes;
        d["entry_bytes"] = c.entry_bytes;
        d["entry_host_bytes"] = c.entry_host_bytes;  // S4: host part of entry_bytes (bytes - entry_host_bytes = device bytes)
        d["store_bytes"] = c.store_bytes;
        d["budget"] = c.budget;
        d["page_bytes"] = c.page_bytes;
        d["snap_bytes"] = c.snap_bytes;
        d["hits"] = c.hits;
        d["misses"] = c.misses;
        d["saves"] = c.saves;
        d["rows_saved"] = c.rows_saved;
        d["evictions"] = c.evictions;
        d["invalidated"] = c.invalidated;
        d["protect_drops"] = c.protect_drops;
        d["skipped"] = c.skipped;
        d["batch_isolated"] = c.batch_isolated;
        d["inj_fired"] = c.inj_fired;
        d["checkpoints"] = c.checkpoints;
        d["verify_ok"] = c.verify_ok;
        d["verify_fail"] = c.verify_fail;
        d["cow_pages"] = c.cow_pages;
        d["cow_bytes"] = c.cow_bytes;
        d["restore_pages"] = c.restore_pages;
        d["restore_bytes"] = c.restore_bytes;
        d["leaves_checks"] = c.leaves_checks;  // review fixes (M6)
        d["leaves_mismatch"] = c.leaves_mismatch;
        d["leaves_runs"] = c.leaves_runs;
        d["leaves_ms"] = c.leaves_ms;
        d["leaves_naive_ms"] = c.leaves_naive_ms;
        nb::list li;
        for (const auto& e : c.list) {
          nb::dict x;
          x["rows"] = e.rows;
          x["bytes"] = e.bytes;
          x["prio"] = e.prio;
          x["leaf"] = e.leaf;
          x["protected"] = e.prot;
          x["live"] = e.live;
          x["hits"] = e.hits;
          x["age_s"] = e.age_s;
          li.append(x);
        }
        d["list"] = li;
        return d;
      })
      .def("set_cache_protect", [](ServeEngine& w, int n) { w.run().set_cache_protect(std::max(0, n)); }, nb::arg("n"))
      .def("set_cache_ckpt", [](ServeEngine& w, int rows) { w.run().set_cache_ckpt(std::max(0, rows)); }, nb::arg("rows"))
      .def("set_cache_verify", [](ServeEngine& w, bool on) { w.run().set_cache_verify(on); }, nb::arg("on"))
      .def("tracked_cache_bytes", [](ServeEngine&) {  // device bytes allocated under the cache tags (allocation records, independent of the Runner's own counters)
        size_t b = 0;
        for (const auto& r : devmem_live())
          if (r.tag == "cache_snap" || r.tag == "cache_cow") b += r.bytes;
        return b;
      })
      .def("auto_cache_budget", [](ServeEngine&) { return (double)q4m::Runner::auto_budget() / 1073741824.0; })  // GiB; call with the cache empty
      .def("cache_clear", [](ServeEngine& w) {
        auto s = w.run().control(1);
        nb::gil_scoped_release rel;
        std::vector<int32_t> out;
        while (s->poll(out, 1000) != q4m::SESS_DONE) {
        }
      })
      .def("set_cache_budget", [](ServeEngine& w, double gib) {
        if (!(gib >= 0.0 && gib <= 1e6)) throw std::runtime_error("set_cache_budget: gib must be finite and >= 0");
        w.run().set_cache_budget((size_t)(gib * (double)(1ull << 30)));
      }, nb::arg("gib"))
      .def("check_memory", [](ServeEngine& w, double cache_gib) {
        if (w.runner && w.runner->depth() > 0) throw std::runtime_error("engine busy: a Session is running");
        nb::gil_scoped_release rel;
        w.e->mem_guard((size_t)(std::max(0.0, cache_gib) * 1073741824.0));
      }, nb::arg("cache_gib"))
      .def("mem_info", [](ServeEngine& w) {
        const q4m::Engine::MemInfo mi = w.e->mem_info();
        nb::dict d;
        d["free"] = mi.free_b;
        d["total"] = mi.total_b;
        d["mem_available"] = mi.mem_available;
        d["max_seq"] = w.e->max_seq();
        d["slots"] = w.e->n_slots();  // Q9
        d["kv_fp8"] = w.e->kv_fp8();
        d["ple_mode"] = mi.ple_mode;  // PLE offload: where the n-gram table lives
        d["ple_resident_bytes"] = mi.ple_resident_bytes;
        d["ple_host_bytes"] = mi.ple_host_bytes;
        d["ple_pinned_bytes"] = mi.ple_pinned_bytes;
        d["ple_device_bytes"] = mi.ple_device_bytes;
        return d;
      })
      .def("ngram_stats", [](ServeEngine& w) { return ngram_stats_dict(*w.e); })  // PLE offload
      .def("ngram_clear_lru", [](ServeEngine& w) { w.e->ple_clear_lru(); })
      .def("ngram_reset_stats", [](ServeEngine& w) { w.e->ple_reset_stats(); })
      .def("ngram_inject", [](ServeEngine& w, int kind, int skip) { w.e->ple_inject(kind, skip); }, nb::arg("kind"), nb::arg("skip") = 0)
      .def("shutdown", [](ServeEngine& w) {
        // review 2 (C1): under the GIL no other thread sees a half-destroyed Runner, and none can build a second one on the engine; only the join runs without it
        w.closed = true;
        std::unique_ptr<q4m::Runner> old = std::move(w.runner);
        nb::gil_scoped_release rel;
        old.reset();
      });
  {
    nb::dict r;
    r["draft_vocab"] = 65536;
    r["slots"] = 4;            // Q9: resident sequences (max active requests); slot 0 has the full max_seq, the others slot_ctx
    r["slot_ctx"] = 131072;
    r["decode_per_chunk"] = 2;
    r["compute_chunk"] = 4096;  // Q9b: rows computed per prefill step (snapshots stay on the 1024-row grid); 1024 = the Q9 behaviour
    m.attr("RECOMMENDED_OPTS") = r;
  }
  // ---- end Q7 ----
  // ---- LX (1M context) begin: synthetic-data gate seams (csrc/engine_q4m/lx_check.cu)
  m.def("lx_select_check", [](int N, int T, uint32_t seed, int mode, int pf_min_nb) {
    std::map<std::string, double> r;
    {
      nb::gil_scoped_release rel;
      r = q4m::lx_select_check(N, T, seed, mode, pf_min_nb);
    }
    nb::dict d;
    for (auto& kv : r) d[kv.first.c_str()] = kv.second;
    return d;
  }, nb::arg("N"), nb::arg("T") = 8, nb::arg("seed") = 1, nb::arg("mode") = 0, nb::arg("pf_min_nb") = 513);
  m.def("qs_onepass_check", [](int N, int T, uint32_t seed, int mode, int with_attn) {
    std::map<std::string, double> r;
    {
      nb::gil_scoped_release rel;
      r = q4m::qs_onepass_check(N, T, seed, mode, with_attn);
    }
    nb::dict d;
    for (auto& kv : r) d[kv.first.c_str()] = kv.second;
    return d;
  }, nb::arg("N"), nb::arg("T") = 8, nb::arg("seed") = 1, nb::arg("mode") = 0, nb::arg("with_attn") = 1);
  m.def("qb_onepass_check", [](std::vector<int> Ns, std::vector<int> Ts, uint32_t seed, int mode, int with_attn, int pos_mode) {  // QB
    std::map<std::string, double> r;
    {
      nb::gil_scoped_release rel;
      r = q4m::qb_onepass_check(Ns, Ts, seed, mode, with_attn, pos_mode);
    }
    nb::dict d;
    for (auto& kv : r) d[kv.first.c_str()] = kv.second;
    return d;
  }, nb::arg("Ns"), nb::arg("Ts"), nb::arg("seed") = 1, nb::arg("mode") = 0, nb::arg("with_attn") = 1, nb::arg("pos_mode") = 0);
  m.def("lx_attn_check", [](int N, int T, uint32_t seed) {
    std::map<std::string, double> r;
    {
      nb::gil_scoped_release rel;
      r = q4m::lx_attn_check(N, T, seed);
    }
    nb::dict d;
    for (auto& kv : r) d[kv.first.c_str()] = kv.second;
    return d;
  }, nb::arg("N"), nb::arg("T") = 64, nb::arg("seed") = 1);
  m.def("lx_tracked", []() {  // live recorded DeviceBuffer bytes by tag (device and pinned host)
    std::map<std::string, size_t> by;
    size_t dev = 0, host = 0;
    for (auto& r : devmem_live()) {
      by[r.tag + (r.host ? "/host" : "")] += r.bytes;
      (r.host ? host : dev) += r.bytes;
    }
    nb::dict d, t;
    for (auto& kv : by) t[kv.first.c_str()] = kv.second;
    d["device"] = dev;
    d["host"] = host;
    d["by_tag"] = t;
    return d;
  });
  // ---- LX end
  m.def("cuda_error_is_sticky", [](int e) { return q4m::cuda_error_is_sticky(e); }, nb::arg("cuda_error"));  // review fixes (M1): the Runner's latch classification
  // PLE offload memory audit: live DeviceBuffer / pinned staging allocations of this process, [(tag, bytes, host)], largest first.
  m.def("device_allocs", [](size_t min_bytes) {
    std::vector<DevMemRec> v = devmem_live();
    std::sort(v.begin(), v.end(), [](const DevMemRec& a, const DevMemRec& b) { return a.bytes > b.bytes; });
    nb::list out;
    for (auto& r : v)
      if (r.bytes >= min_bytes) out.append(nb::make_tuple(r.tag, r.bytes, r.host));
    return out;
  }, nb::arg("min_bytes") = 0);
  m.def("set_q_draft_default", [](bool on) { q4m::set_q_draft_default(on); }, nb::arg("on"));  // M1: process-wide default of SpecOpts.q_draft (env DGXI_SPEC_Q=0 at start)
  m.def("q_draft_default", []() { return q4m::q_draft_default(); });
  m.def("tc_rows_on", []() { return q4m::tc_rows_on(); });  // TC1: DGXI_TC_ROWS=1 (read once per process)
  // K2: sample_rows launches built on the multi-block chain / on the single-block fallback, as [chain, fallback] (a synthetic seam must show 0 fallbacks)
  m.def("sampler_counts", []() {
    unsigned long long c = 0, f = 0;
    q4m::sample_rows_counts(&c, &f);
    std::vector<uint64_t> v{(uint64_t)c, (uint64_t)f};
    return make_np<uint64_t>(v.data(), {(size_t)2});
  });
  m.def("set_dflash_default", [](bool on) { q4m::set_dflash_default(on); }, nb::arg("on"));  // S2: process-wide default of SpecOpts.drafter (1 = DFlash2; env DGXI_SPEC_DRAFTER=dflash at start)
  m.def("dflash_default", []() { return q4m::df_default_drafter() == 1; });
  // S3: the production DFlash sampled walk + sample_rows + accept kernels on synthetic rows (gate 1; no engine needed)
  m.def("df_sample_test", [](U16 plog, I32 cand_tok, F32 cand_val, U16 g, U16 pred, U16 succ, I32 anchors, int K, int n_trials, float temperature, int top_k,
                             float top_p, float min_p, uint64_t seed, int rule, float tau, float cpar) {
    if (plog.ndim() != 2 || cand_tok.ndim() != 2 || cand_val.ndim() != 2 || g.ndim() != 2 || pred.ndim() != 2 || succ.ndim() != 2 || anchors.size() != 2)
      throw std::runtime_error("df_sample_test: p logits [L][V], cand_tok / cand_val [L][16], g [L][256], pred / succ [V][256], anchors [2]");
    const int L = (int)plog.shape(0), V = (int)plog.shape(1);
    if (cand_tok.shape(0) < (size_t)L || cand_tok.shape(1) != 16 || cand_val.shape(0) < (size_t)L || g.shape(0) < (size_t)L || g.shape(1) != 256 ||
        pred.shape(0) != (size_t)V || succ.shape(0) != (size_t)V || pred.shape(1) != 256 || succ.shape(1) != 256 || !(temperature > 0.f))
      throw std::runtime_error("df_sample_test: bad shapes / temperature");
    q4m::SampDev sd{};
    sd.temperature = temperature;
    sd.top_p = top_p;
    sd.min_p = min_p;
    sd.rep = 1.f;
    sd.pres = 0.f;
    sd.freq = 0.f;
    sd.top_k = top_k;
    sd.v_valid = V;
    sd.flags = 0;
    sd.seed = seed;
    std::vector<uint64_t> h1(V, 0), h2((size_t)V * V, 0), hc(16, 0), h3(V, 0), hn(16, 0);
    {
      nb::gil_scoped_release rel;
      q4m::df_sample_test(plog.data(), L, V, cand_tok.data(), cand_val.data(), g.data(), pred.data(), succ.data(), anchors.data(), K, n_trials, sd, rule, tau, cpar,
                          reinterpret_cast<unsigned long long*>(h1.data()), reinterpret_cast<unsigned long long*>(h2.data()),
                          reinterpret_cast<unsigned long long*>(hc.data()), reinterpret_cast<unsigned long long*>(h3.data()),
                          reinterpret_cast<unsigned long long*>(hn.data()));
    }
    nb::dict r;
    r["h1"] = make_np<uint64_t>(h1.data(), {(size_t)V});
    r["h2"] = make_np<uint64_t>(h2.data(), {(size_t)V, (size_t)V});
    r["hc"] = make_np<uint64_t>(hc.data(), {(size_t)(K + 1)});
    r["h3"] = make_np<uint64_t>(h3.data(), {(size_t)V});
    r["hn"] = make_np<uint64_t>(hn.data(), {(size_t)(K + 1)});
    return r;
  }, nb::arg("p_logits"), nb::arg("cand_tok"), nb::arg("cand_val"), nb::arg("g"), nb::arg("pred"), nb::arg("succ"), nb::arg("anchors"), nb::arg("K"),
     nb::arg("n_trials"), nb::arg("temperature") = 1.f, nb::arg("top_k") = 0, nb::arg("top_p") = 1.f, nb::arg("min_p") = 0.f, nb::arg("seed") = (uint64_t)1,
     nb::arg("rule") = 0, nb::arg("tau") = 0.3f, nb::arg("cpar") = 0.2f);  // A3: width rule of the seam (DfRule), its tau and the constant of the negative controls
  m.def("config", &config_dict, nb::arg("model_dir"));
  m.def("check_load", &check_load, nb::arg("model_dir"), nb::arg("layers") = std::vector<int>{}, nb::arg("ple") = true,
        nb::arg("lm_head") = true, nb::arg("mtp") = true, nb::arg("experts") = true, nb::arg("verify") = true);
}
