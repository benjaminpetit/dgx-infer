#include "engine_q4m/session.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>

#include "engine_q4m/checksum.hpp"
#include "engine_q4m/ops.hpp"

namespace q4m {
namespace {
using clk = std::chrono::steady_clock;
double ms_between(clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

size_t mem_available_bytes() {  // /proc/meminfo MemAvailable, 0 if unreadable
  FILE* f = std::fopen("/proc/meminfo", "r");
  if (!f) return 0;
  char line[256];
  size_t kb = 0;
  while (std::fgets(line, sizeof(line), f))
    if (std::sscanf(line, "MemAvailable: %zu kB", &kb) == 1) break;
  std::fclose(f);
  return kb * 1024;
}

// Host sampler of the logprobs path (vLLM semantics as the device sampler: penalties (repetition on prompt + output: divide if > 0 else multiply;
// frequency / presence on output counts), temperature, min_p (relative to the top probability), top_k (ties at the threshold kept), top_p (smallest
// descending prefix with mass >= top_p), renormalise, draw with mt19937_64(seed)). Distribution-equivalent to the device sampler, not bitwise.
int32_t argmax_of(const std::vector<float>& v) {
  int32_t b = 0;
  for (size_t i = 1; i < v.size(); ++i)
    if (v[i] > v[b]) b = (int32_t)i;
  return b;
}
struct HostSampler {
  Engine::SamplingParams sp;
  int V;
  int vvalid;  // review 4 (H10): ids >= vvalid (untrained padding of the model vocabulary) are never drawn, as on the device sampler
  bool pen, sampled;
  std::mt19937_64 rng;
  std::vector<int> cnt;
  std::vector<uint8_t> seen;
  // review 3 (q10 H10): the same checks as the device sampler (Engine make_sampdev): a zero repetition penalty divided by zero, a NaN temperature drew from garbage
  static const Engine::SamplingParams& checked(const Engine::SamplingParams& sp) {
    if (!std::isfinite(sp.temperature) || sp.temperature < 0.f) throw std::runtime_error("sampling: temperature must be finite and >= 0");
    if (!(sp.top_p > 0.f && sp.top_p <= 1.f)) throw std::runtime_error("sampling: top_p must be in (0, 1]");
    if (!(sp.min_p >= 0.f && sp.min_p <= 1.f)) throw std::runtime_error("sampling: min_p must be in [0, 1]");
    if (sp.top_k < 0) throw std::runtime_error("sampling: top_k must be >= 0");
    if (!(sp.repetition_penalty > 0.f) || !std::isfinite(sp.repetition_penalty)) throw std::runtime_error("sampling: repetition_penalty must be > 0");
    if (!std::isfinite(sp.presence_penalty) || !std::isfinite(sp.frequency_penalty)) throw std::runtime_error("sampling: penalties must be finite");
    return sp;
  }
  HostSampler(const Engine::SamplingParams& p0, const std::vector<int32_t>& prompt, int v, int valid)
      : sp(checked(p0)), V(v), vvalid(std::min(valid, v)), pen(sp.repetition_penalty != 1.f || sp.presence_penalty != 0.f || sp.frequency_penalty != 0.f), sampled(sp.temperature > 0), rng(sp.seed) {
    if (pen) {
      cnt.assign(V, 0);
      seen.assign(V, 0);
      for (int32_t t : prompt)
        if (t >= 0 && t < V) seen[t] = 1;
    }
  }
  void count(int32_t t) {
    if (pen && t >= 0 && t < V) {
      ++cnt[t];
      seen[t] = 1;
    }
  }
  int32_t pick(const std::vector<float>& lg) {
    if (!pen && !sampled) return argmax_of(lg);
    std::vector<float> l(lg.begin(), lg.begin() + V);
    if (pen)
      for (int i = 0; i < V; ++i) {
        if (seen[i] && sp.repetition_penalty != 1.f) l[i] = l[i] > 0 ? l[i] / sp.repetition_penalty : l[i] * sp.repetition_penalty;
        if (cnt[i] > 0) l[i] -= sp.frequency_penalty * (float)cnt[i] + sp.presence_penalty;
      }
    if (!sampled) return argmax_of(l);
    const float mx = *std::max_element(l.begin(), l.begin() + vvalid);
    std::vector<double> p(V);
    for (int i = 0; i < V; ++i) p[i] = i < vvalid ? std::exp(((double)l[i] - mx) / sp.temperature) : 0.0;
    std::vector<int32_t> idx;
    idx.reserve(V);
    for (int i = 0; i < V; ++i) {
      if (sp.min_p > 0 && p[i] < sp.min_p) continue;
      if (p[i] > 0) idx.push_back(i);
    }
    auto desc = [&](int32_t a, int32_t b) { return p[a] > p[b] || (p[a] == p[b] && a < b); };
    if (sp.top_k > 0 && (int)idx.size() > sp.top_k) {
      std::nth_element(idx.begin(), idx.begin() + (sp.top_k - 1), idx.end(), desc);
      const double thr = p[idx[sp.top_k - 1]];
      std::vector<int32_t> keep;
      for (int32_t i : idx)
        if (p[i] >= thr) keep.push_back(i);
      idx.swap(keep);
    }
    if (idx.empty()) return argmax_of(l);
    std::sort(idx.begin(), idx.end(), desc);
    if (sp.top_p < 1.f) {
      double tot = 0;
      for (int32_t i : idx) tot += p[i];
      double c = 0;
      size_t n = 0;
      while (n < idx.size()) {
        c += p[idx[n++]];
        if (c >= sp.top_p * tot) break;
      }
      const double thr = p[idx[n - 1]];
      while (n < idx.size() && p[idx[n]] == thr) ++n;
      idx.resize(n);
    }
    double tot = 0;
    for (int32_t i : idx) tot += p[i];
    double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng) * tot;
    for (int32_t i : idx) {
      u -= p[i];
      if (u < 0) return i;
    }
    return idx.back();
  }
};
std::vector<float> bf16_to_f32(const std::vector<uint16_t>& h) {
  std::vector<float> f(h.size());
  for (size_t i = 0; i < h.size(); ++i) {
    const uint32_t u = (uint32_t)h[i] << 16;
    std::memcpy(&f[i], &u, 4);
  }
  return f;
}
}  // namespace

// ------------------------------------------------------------------------------------------------------------ Engine memory
Engine::MemInfo Engine::mem_info() {
  MemInfo m;
  CUDA_CHECK(cudaMemGetInfo(&m.free_b, &m.total_b));
  m.mem_available = mem_available_bytes();
  ple_fill_mem_info(m);  // PLE offload: where the n-gram table lives (ple_q4m_stage.cpp)
  return m;
}

void Engine::mem_guard(size_t extra_bytes) {
  const MemInfo m = mem_info();
  // GB10 unified memory: cudaMemGetInfo does not count clean page cache (reclaimable) as free; judge on MemAvailable
  const size_t avail = m.mem_available ? m.mem_available : m.free_b;
  const size_t need = ((size_t)4 << 30) + extra_bytes;
  if (avail < need) {
    char msg[384];
    std::snprintf(msg, sizeof(msg),
                  "max_seq %d does not fit: %.2f GiB available after load and warm-up (MemAvailable %.2f, cudaMemGetInfo %.2f), need %.2f GiB "
                  "(4 GiB reserve + %.2f GiB cache budget); lower max_seq or the cache budget",
                  cfg_.max_seq, avail / 1073741824.0, m.mem_available / 1073741824.0, m.free_b / 1073741824.0, need / 1073741824.0,
                  extra_bytes / 1073741824.0);
    throw std::runtime_error(msg);
  }
}

// ------------------------------------------------------------------------------------------------------------ Session
int Session::poll(std::vector<int32_t>& out, int timeout_ms) {
  std::unique_lock<std::mutex> lk(mu_);
  cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] { return !pending_.empty() || state_ == SESS_DONE; });
  out.clear();
  out.swap(pending_);
  return state_;
}
std::string Session::finish_reason() const {
  std::lock_guard<std::mutex> lk(mu_);
  return finish_;
}
std::string Session::error() const {
  std::lock_guard<std::mutex> lk(mu_);
  return error_;
}
SessStats Session::stats() const {
  std::lock_guard<std::mutex> lk(mu_);
  SessStats s = stats_;
  const auto end = state_ == SESS_DONE ? t_last_ : clk::now();
  if (have_first_) {
    s.ttft_ms = ms_between(t_start_, t_first_);
    s.decode_ms = ms_between(t_first_, state_ == SESS_DONE ? t_last_ : end);
  }
  return s;
}
int Session::logprobs(int from, std::vector<float>& lp, std::vector<int32_t>& ids, std::vector<float>& vals) const {
  std::lock_guard<std::mutex> lk(mu_);
  const int N = std::max(0, req_.logprobs);
  const int n = (int)lp_tok_.size();
  from = std::max(0, std::min(from, n));
  lp.assign(lp_tok_.begin() + from, lp_tok_.end());
  ids.assign(lp_ids_.begin() + (size_t)from * N, lp_ids_.end());
  vals.assign(lp_val_.begin() + (size_t)from * N, lp_val_.end());
  return n - from;
}
void Session::push_lp(float lp, const int32_t* ids, const float* vals) {
  std::lock_guard<std::mutex> lk(mu_);
  const int N = std::max(0, req_.logprobs);
  lp_tok_.push_back(lp);
  lp_ids_.insert(lp_ids_.end(), ids, ids + N);
  lp_val_.insert(lp_val_.end(), vals, vals + N);
}
void Session::push(const int32_t* p, int n) {
  if (n <= 0) return;
  std::lock_guard<std::mutex> lk(mu_);
  const auto now = clk::now();
  if (!have_first_) {
    have_first_ = true;
    t_first_ = now;
  }
  t_last_ = now;
  pending_.insert(pending_.end(), p, p + n);
  stats_.completion_tokens += n;
  cv_.notify_all();
}
void Session::finish(const char* why, const std::string& err) {
  std::lock_guard<std::mutex> lk(mu_);
  finish_ = why;
  error_ = err;
}
void Session::done() {
  std::lock_guard<std::mutex> lk(mu_);
  state_ = SESS_DONE;
  if (!have_first_) t_last_ = clk::now();
  cv_.notify_all();
}

// ---- review fixes (M1): sticky CUDA error classification
bool cuda_error_is_sticky(int err) {
  switch ((cudaError_t)err) {
    case cudaErrorIllegalAddress:
    case cudaErrorLaunchFailure:
    case cudaErrorLaunchTimeout:
    case cudaErrorAssert:
    case cudaErrorHardwareStackError:
    case cudaErrorIllegalInstruction:
    case cudaErrorMisalignedAddress:
    case cudaErrorInvalidPc:
    case cudaErrorECCUncorrectable:
    case cudaErrorUnknown:
    case cudaErrorDevicesUnavailable:
    case cudaErrorContextIsDestroyed:
    case cudaErrorInvalidDevice:
      return true;
    default:
      return false;  // cudaErrorMemoryAllocation, invalid argument, not ready, capture state errors: the context is still usable
  }
}

std::string Runner::fatal_message() const {
  std::lock_guard<std::mutex> lk(mu_);
  return fatal_msg_;
}

void Runner::fail_queued(const std::string& why) {
  std::deque<std::shared_ptr<Session>> q;
  {
    std::lock_guard<std::mutex> lk(mu_);
    q.swap(q_);
  }
  for (auto& x : q) {
    x->finish("error", why);
    x->done();
  }
}

// Called by the worker after a request threw. A sticky CUDA error (probed with a device sync; an OOM of an optional allocation is not one) latches
// the Runner: queued sessions fail, submit refuses, the device is not touched again. The server polls ServeEngine.fatal().
void Runner::note_fault(const char* what) {
  if (fatal_.load()) return;
  cudaError_t e = cudaDeviceSynchronize();
  if (e == cudaSuccess) e = cudaPeekAtLastError();
  if (e == cudaSuccess) return;
  const bool sticky = cuda_error_is_sticky((int)e);
  if (!sticky) {
    cudaGetLastError();  // clear a non-sticky pending error (e.g. an optional cudaMalloc that failed)
    std::fprintf(stderr, "[dgxi] CUDA error after a failed request is not sticky (%s): the engine stays up\n", cudaGetErrorString(e));
    return;
  }
  const std::string msg = std::string("sticky CUDA error: ") + cudaGetErrorString(e) + " (request error: " + what + ")";
  {
    std::lock_guard<std::mutex> lk(mu_);
    fatal_msg_ = msg;
    fatal_.store(true);
  }
  std::fprintf(stderr, "[dgxi FATAL] %s\n[dgxi FATAL] the CUDA context is unusable: the engine refuses all work from now on; the server turns /health unhealthy and exits so that the container restarts\n", msg.c_str());
  std::fflush(stderr);
  fail_queued("the engine failed (" + msg + ")");
}
// ---- end review fixes

// ------------------------------------------------------------------------------------------------------------ Runner
Runner::Runner(Engine& e) : e_(e) { th_ = std::thread([this] { loop(); }); }

Runner::~Runner() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    quit_ = true;
    for (auto& s : running_s_) s->cancel();  // Q9: every request that holds a slot
    for (auto& s : q_) s->cancel();
  }
  cv_.notify_all();
  if (th_.joinable()) th_.join();
}

std::shared_ptr<Session> Runner::submit(GenRequest r) {
  if (r.ctl < 0 || r.ctl > 2) throw std::runtime_error("unknown control job " + std::to_string(r.ctl));  // review 3 (q10 M3)
  if (r.ctl == 2 && !std::getenv("DGXI_Q4M_FAULT_INJECT")) throw std::runtime_error("control job 2 (fault injection) needs DGXI_Q4M_FAULT_INJECT=1");  // review fixes (M1)
  if (r.ctl == 0) {
    const int P = (int)r.prompt.size();
    if (P < 2) throw std::runtime_error("the prompt needs at least 2 tokens");
    if (r.stop.size() > 16) throw std::runtime_error("at most 16 stop token ids");
    if (r.max_new < 1) throw std::runtime_error("max_new must be >= 1");
    for (int32_t t : r.prompt)
      if (t < 0 || t >= VOCAB) throw std::runtime_error("token id out of range [0, " + std::to_string(VOCAB) + ")");
    for (int32_t t : r.stop)
      if (t < 0 || t >= VOCAB) throw std::runtime_error("stop token id out of range");
    if (r.logprobs > 20) throw std::runtime_error("logprobs: at most 20 alternatives");
    if (r.spec_k > 7) throw std::runtime_error("spec_k must be <= 7");
    // the engine keeps 16 rows of margin (spec_begin): the engine's max_seq is the served context + 64
    if (P + 16 + 1 > e_.max_seq()) throw std::runtime_error("the prompt leaves no room in the sequence");
    r.max_new = std::min(r.max_new, e_.max_seq() - P - 16);
    // ---- phase V: images. The rows must hold <|image_pad|>; they (and the <|vision_start|> before them) get the cache-key ids
    if (!r.images.empty()) {
      if (!e_.vision()) throw std::runtime_error("images: the vision tower is not loaded (engine option vision)");
      if (r.logprobs >= 0) throw std::runtime_error("images: logprobs are not supported with images");
      int prev_end = 0;
      for (const ImageIn& im : r.images) {
        if (im.gh < 2 || im.gw < 2 || im.gh % 2 || im.gw % 2) throw std::runtime_error("images: the patch grid must be even and at least 2 x 2");
        const long n = (long)im.gh * im.gw / 4;
        if (im.offset < prev_end || im.offset < 0) throw std::runtime_error("images: offsets overlap or are out of order");
        if (im.offset + n > (long)P - 4) throw std::runtime_error("images: an image needs at least 4 prompt tokens after it");
        if (!im.pixels || im.pixels->size() != (size_t)im.gh * im.gw * 1536) throw std::runtime_error("images: pixel array of the wrong size");
        for (long j = 0; j < n; ++j)
          if (r.prompt[im.offset + j] != kVisImageToken) throw std::runtime_error("images: the prompt rows of an image must be <|image_pad|>");
        prev_end = im.offset + (int)n;
      }
      for (const ImageIn& im : r.images) {
        const int n = im.gh * im.gw / 4;
        for (int j = 0; j < n; ++j) r.prompt[im.offset + j] = vis_key_id(im.key, im.gh, im.gw, j, 0);
        if (im.offset > 0 && r.prompt[im.offset - 1] == kVisStartToken) r.prompt[im.offset - 1] = vis_key_id(im.key, im.gh, im.gw, 0, 1);
      }
    }
  }
  auto s = std::make_shared<Session>(std::move(r));
  s->t_submit_ = clk::now();
  s->stats_.prompt_tokens = (int)s->req_.prompt.size();
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (quit_) throw EngineUnavailable("the engine is shutting down");  // review fixes (M5): not a validation error
    if (fatal_.load()) throw EngineUnavailable("the engine failed (" + fatal_msg_ + ")");  // review fixes (M1)
    q_.push_back(s);
  }
  cv_.notify_all();
  return s;
}

std::shared_ptr<Session> Runner::control(int op) {
  GenRequest r;
  r.ctl = op;
  return submit(std::move(r));
}

int Runner::depth() const {
  std::lock_guard<std::mutex> lk(mu_);
  return (int)q_.size() + running_;
}

CacheStats Runner::cache_stats() const {
  std::lock_guard<std::mutex> lk(mu_);
  CacheStats c = cstats_;
  c.budget = budget_.load();
  return c;
}

size_t Runner::auto_budget(size_t slack, size_t cap) {
  const size_t avail = mem_available_bytes();
  const size_t keep = ((size_t)4 << 30) + slack;
  return avail > keep ? std::min(avail - keep, cap) : 0;
}

// ------------------------------------------------------------------------------------------------------------ cache (worker thread)
namespace {
constexpr int kPR = Engine::kPageRows;
constexpr int kClaim = 256;  // rows claimed ahead of a generation per pre_write
const char* const kDropNames[] = {"evict", "invalid", "protect-drop", "replace", "verify", "request-failed"};
// review fixes (M6): sequential prefix hash of token ids (any deterministic function: a hash match is always verified with std::equal)
inline uint64_t ph_step(uint64_t h, int32_t t) {
  h = (h ^ ((uint64_t)(uint32_t)t + 0x9E3779B97F4A7C15ULL)) * 0xff51afd7ed558ccdULL;
  return h ^ (h >> 32);
}
// a is a proper prefix of b
bool is_prefix(const std::vector<int32_t>& a, const std::vector<int32_t>& b) { return a.size() < b.size() && std::equal(a.begin(), a.end(), b.begin()); }
}  // namespace

void Runner::publish() {
  cw_.entries = (int)cache_.size();
  cw_.entry_bytes = ent_bytes_;
  cw_.store_bytes = store_bytes_;
  cw_.bytes = ent_bytes_ + store_bytes_;
  cw_.page_bytes = page_bytes_ ? page_bytes_ : e_.page_bytes();
  cw_.snap_bytes = e_.snap_light_bytes();
  const std::vector<CacheEntry*> prot = protected_set();
  cw_.protected_n = (int)prot.size();
  cw_.longest = 0;
  cw_.entry_host_bytes = 0;
  cw_.list.clear();
  const auto now = clk::now();
  for (auto& c : cache_) {
    CacheEntryInfo i;
    i.rows = c->n;
    i.bytes = c->snap.bytes;
    i.prio = c->prio;
    i.leaf = c->leaf;
    i.prot = std::find(prot.begin(), prot.end(), c.get()) != prot.end();
    i.live = true;
    for (int p = 0; p < c->np() && i.live; ++p) i.live = pvh(*c)[p] == c->ver[p];
    i.hits = c->hits;
    i.age_s = std::chrono::duration<double>(now - c->t_use).count();
    cw_.longest = std::max(cw_.longest, c->n);
    cw_.entry_host_bytes += c->host_bytes();
    cw_.list.push_back(i);
  }
  std::lock_guard<std::mutex> lk(mu_);
  cstats_ = cw_;
}

void Runner::clear_now() {
  cache_.clear();
  store_.clear();
  ent_bytes_ = store_bytes_ = 0;
  ++cache_gen_;
  pin_ = nullptr;
  leaves_dirty_ = true;
  publish();
}

void Runner::ensure_pages() {
  if (!pvers_.empty()) return;
  pvers_.resize((size_t)e_.n_slots());  // Q9: the page versions of every slot (its own capacity)
  for (int i = 0; i < e_.n_slots(); ++i) {
    pvers_[i].resize((size_t)(e_.slot_cap(i) + kPR - 1) / kPR);
    for (auto& v : pvers_[i]) v = ++ver_ctr_;  // unknown contents
  }
  page_bytes_ = e_.page_bytes();
}

void Runner::touch(CacheEntry& c) {
  c.last_use = ++tick_;
  c.t_use = clk::now();
  c.prio = gds_L_ + (double)c.n;
}

void Runner::drop(CacheEntry* c, DropWhy why) {
  for (size_t i = 0; i < cache_.size(); ++i) {
    if (cache_[i].get() != c) continue;
    if (is_pinned(c)) {  // review 2 (H1 / C2): never an error: the entry stays, the caller skips it (pins now live only inside restore)
      std::fprintf(stderr, "[dgxi cache] %s len=%d: the entry is pinned, kept\n", kDropNames[why], c->n);
      return;
    }
    ent_bytes_ -= c->snap.bytes + c->host_bytes();
    ++cache_gen_;
    std::fprintf(stderr, "[dgxi cache] %s len=%d bytes=%zu (entries %zu, total %zu, budget %zu)\n", kDropNames[why], c->n, c->snap.bytes, cache_.size() - 1,
                 ent_bytes_ + store_bytes_, budget_.load());
    if (why == kEvict || why == kProtectDrop) gds_L_ = std::max(gds_L_, c->prio);
    if (why == kEvict) ++cw_.evictions;
    if (why == kInvalid || why == kFailed) ++cw_.invalidated;
    if (why == kProtectDrop) ++cw_.protect_drops;
    if (why == kVerify) ++cw_.verify_fail;
    cache_.erase(cache_.begin() + (long)i);
    leaves_dirty_ = true;
    return;
  }
}

// A request that fails leaves no entry it made: its snapshots were taken on possibly unverified state. Earlier entries and the pinned one stay.
void Runner::drop_request_entries() {
  std::vector<CacheEntry*> mine;
  for (auto& c : cache_)
    if (c->owner == cur_req_ && !is_pinned(c.get())) mine.push_back(c.get());
  for (CacheEntry* c : mine) drop(c, kFailed);
  if (!mine.empty()) gc_store();
}

// review fixes (M6): hash of toks[0, len): the stored hash at the stride below len, extended by at most kPH - 1 ids
uint64_t Runner::prefix_hash(const CacheEntry& c, size_t len) {
  size_t m = len / kPH;
  uint64_t h = c.ph[m];
  for (size_t i = m * kPH; i < len; ++i) h = ph_step(h, c.toks[i]);
  return h;
}

// leaf = no other entry has this entry's ids as a proper prefix. The decision per pair is unchanged (is_prefix); the O(prompt) comparison runs only
// when the sizes allow it and the hash of b's first a.size ids equals a's hash (O(kPH) per pair, O(1) for snapshots on the chunk grid).
void Runner::leaves_update() {
  if (!leaves_dirty_) return;
  const auto t0 = clk::now();
  for (auto& c : cache_) c->leaf = true;
  for (auto& a : cache_) {
    const size_t la = a->toks.size();
    for (auto& b : cache_) {
      if (a == b || b->toks.size() <= la) continue;
      if (prefix_hash(*b, la) != a->th) continue;
      if (is_prefix(a->toks, b->toks)) {
        a->leaf = false;
        break;
      }
    }
  }
  leaves_dirty_ = false;
  ++cw_.leaves_runs;
  cw_.leaves_ms += ms_between(t0, clk::now());
  // review fixes (M6) equivalence gate: DGXI_Q4M_LEAVES_CHECK=1 recomputes the leaves with the original all-pairs std::equal and counts mismatches
  static const bool check = std::getenv("DGXI_Q4M_LEAVES_CHECK") != nullptr;
  if (check) {
    const auto t1 = clk::now();
    bool bad = false;
    for (auto& a : cache_) {
      bool leaf = true;
      for (auto& b : cache_)
        if (a != b && is_prefix(a->toks, b->toks)) leaf = false;
      bad = bad || leaf != a->leaf;
    }
    ++cw_.leaves_checks;
    cw_.leaves_naive_ms += ms_between(t1, clk::now());
    if (bad) {
      ++cw_.leaves_mismatch;
      std::fprintf(stderr, "[dgxi cache] LEAVES MISMATCH (%zu entries)\n", cache_.size());
    }
  }
}

// The protect_n_ most valuable conversations: their newest entry (the light leaves) by GreedyDual-Size priority.
std::vector<Runner::CacheEntry*> Runner::protected_set() {
  leaves_update();
  std::vector<CacheEntry*> v;
  for (auto& c : cache_)
    if (c->leaf) v.push_back(c.get());
  std::sort(v.begin(), v.end(), [](const CacheEntry* a, const CacheEntry* b) { return a->prio > b->prio || (a->prio == b->prio && a->last_use > b->last_use); });
  const int n = protect_n_.load();
  if ((int)v.size() > n) v.resize(std::max(0, n));
  return v;
}

const Runner::SavedRun* Runner::store_find(int p, uint64_t v, int* slot) const {
  for (auto& r : store_)
    if (p >= r->p0 && p < r->p0 + r->n && r->ver[p - r->p0] == v) {
      if (slot) *slot = p - r->p0;
      return r.get();
    }
  return nullptr;
}

// valid iff each of its pages is live or saved
bool Runner::entry_valid(const CacheEntry& c) const {
  for (int p = 0; p < c.np(); ++p)
    if (pvh(c)[p] != c.ver[p] && !store_find(p, c.ver[p])) return false;
  return true;
}

// review 2 (H1): an entry whose home lost pages stays usable when another slot still holds every page version of it (a cross-slot restore leaves exactly that
// behind): that slot becomes its home. Pages homed elsewhere are not touched by this request's writes, so the check is on the page versions alone.
bool Runner::rehome(CacheEntry& c) {
  for (int i = 0; i < e_.n_slots(); ++i) {
    if (i == c.slot || c.np() > (int)pvers_[i].size()) continue;
    bool all = true;
    for (int p = 0; p < c.np() && all; ++p) all = pvers_[i][p] == c.ver[p];
    if (all) {
      std::fprintf(stderr, "[dgxi cache] entry len=%d re-homed: slot %d -> %d\n", c.n, c.slot, i);
      c.slot = i;
      return true;
    }
  }
  return false;
}

// review 2 (H1): entries that are neither live at their home nor saved can never be restored; with no pins outside restore() they are dropped at once
void Runner::sweep_invalid() {
  for (size_t i = 0; i < cache_.size();) {
    CacheEntry* c = cache_[i].get();
    if (!is_pinned(c) && !entry_valid(*c) && !rehome(*c)) {
      drop(c, kInvalid);  // erases index i
      if (i < cache_.size() && cache_[i].get() == c) ++i;
      continue;
    }
    ++i;
  }
}

// Frees the saved runs that no entry needs any more (every page live again, or unreferenced).
void Runner::gc_store() {
  for (size_t i = 0; i < store_.size();) {
    const SavedRun& r = *store_[i];
    bool need = false;
    for (int k = 0; k < r.n && !need; ++k) {
      const int p = r.p0 + k;
      for (auto& c : cache_)  // Q9: an entry needs the saved copy when its own home slot no longer holds the page
        if (p < c->np() && c->ver[p] == r.ver[k] && pvh(*c)[p] != r.ver[k]) {
          need = true;
          break;
        }
    }
    if (need) {
      ++i;
    } else {
      store_bytes_ -= r.buf.bytes;
      store_.erase(store_.begin() + (long)i);
    }
  }
}

// The next entry to give up for room: the lowest GreedyDual-Size priority, unprotected entries before protected ones, never the pinned entry (the one the
// running request restored) nor `keep`.
Runner::CacheEntry* Runner::pick_victim(const CacheEntry* keep) {
  const std::vector<CacheEntry*> prot = protected_set();
  CacheEntry* v = nullptr;
  for (int pass = 0; pass < 2 && !v; ++pass)
    for (auto& c : cache_) {
      if (is_pinned(c.get()) || c.get() == keep) continue;
      if (pass == 0 && std::find(prot.begin(), prot.end(), c.get()) != prot.end()) continue;
      if (!v || c->prio < v->prio || (c->prio == v->prio && c->last_use < v->last_use)) v = c.get();
    }
  return v;
}

bool Runner::room_ok(size_t need) const {
  if (ent_bytes_ + store_bytes_ + need > budget_.load()) return false;
  // the device keeps 4 GiB free after the allocation: judged on MemAvailable like Engine::mem_guard (clean page cache is reclaimable but not "free" to
  // cudaMemGetInfo on GB10), cudaMemGetInfo only if /proc is unreadable
  size_t fr = mem_available_bytes(), tot = 0;
  if (!fr && cudaMemGetInfo(&fr, &tot) != cudaSuccess) return false;
  return fr >= need + ((size_t)4 << 30);
}

// Eviction until `need` more bytes fit the budget and the device reserve; false = skip.
bool Runner::make_room(size_t need) {
  if (need > budget_.load()) return false;
  while (!room_ok(need)) {
    CacheEntry* v = pick_victim(nullptr);
    if (!v) return false;
    drop(v, kEvict);
    gc_store();
  }
  return true;
}

// `pages` (ascending) are about to be overwritten. Saves the live ones that protected entries use (`pin` is the entry being restored: it needs nothing
// saved); drops every other entry that would lose a live page without a saved copy. When the copies do not fit, entries are given up one at a time
// (pick_victim) and the set is recomputed (a dropped conversation's pages need no copy).
void Runner::cow_pages(const std::vector<int>& pages, const CacheEntry* pin, SessStats* st) {
  if (pages.empty() || cache_.empty()) return;
  for (;;) {
    std::vector<CacheEntry*> prot = protected_set();
    std::vector<int> need;
    for (int p : pages) {
      if (store_find(p, pv()[p])) continue;
      for (CacheEntry* c : prot)
        if (c != pin && c->slot == cslot_ && p < c->np() && pv()[p] == c->ver[p]) {
          need.push_back(p);
          break;
        }
    }
    if (need.empty()) break;
    const size_t bytes = need.size() * page_bytes_;
    if (bytes <= budget_.load() && room_ok(bytes)) {
      DevMemTag tag("cache_cow");
      try {  // review 2 (L8): a failed optional allocation ends the copies (the entries that lose pages are dropped below), not the request
      for (size_t i = 0; i < need.size();) {
        size_t j = i + 1;
        while (j < need.size() && need[j] == need[j - 1] + 1) ++j;
        if (take_inj(inj_cow_)) throw std::runtime_error("injected copy-on-write allocation failure");
        auto r = std::make_unique<SavedRun>();
        r->p0 = need[i];
        r->n = (int)(j - i);
        r->ver.assign(pv().begin() + r->p0, pv().begin() + r->p0 + r->n);
        r->buf = DeviceBuffer::alloc((size_t)r->n * page_bytes_);
        e_.pages_xfer(true, r->p0, r->n, r->buf.ptr, r->n, 0);
        store_bytes_ += r->buf.bytes;
        store_.push_back(std::move(r));
        i = j;
      }
      } catch (const std::exception& ex) {
        cudaGetLastError();
        std::fprintf(stderr, "[dgxi cache] copy-on-write allocation failed (%s): entries that lose pages are dropped\n", ex.what());
        ++cw_.skipped;
        break;
      }
      cw_.cow_pages += (long)need.size();
      cw_.cow_bytes += bytes;
      if (st) st->cow_bytes += bytes;
      break;
    }
    CacheEntry* v = pick_victim(pin);
    if (!v) break;
    const bool was_prot = std::find(prot.begin(), prot.end(), v) != prot.end();
    drop(v, was_prot ? kProtectDrop : kEvict);
    gc_store();
  }
  for (size_t i = 0; i < cache_.size();) {
    CacheEntry* c = cache_[i].get();
    bool lost = false;
    if (c != pin && c->slot == cslot_)
      for (int p : pages)
        if (p < c->np() && pv()[p] == c->ver[p] && !store_find(p, c->ver[p])) {
          lost = true;
          break;
        }
    // review 2 (H1): another slot that holds the entry's pages (a cross-slot restore, a moved sequence) takes over as its home; else it is dropped, pinned or not
    // (a pin only lives inside restore(), which passes its own entry as `pin`)
    if (lost && c != pin && rehome(*c)) lost = false;
    if (lost && c != pin) {
      drop(c, kInvalid);  // erases index i (unless it is pinned: then it stays and is skipped)
      if (i < cache_.size() && cache_[i].get() == c) ++i;
    } else {
      ++i;
    }
  }
}

// The engine is about to write the rows [a, c): the pages not yet claimed by this request (claim_hi_) get a fresh version after the copy-on-write.
void Runner::pre_write(int a, int c, SessStats* st) {
  ensure_pages();
  const int np = (int)pv().size();
  const int pa = std::max(std::max(0, a) / kPR, (claim_hi_ + kPR - 1) / kPR);
  const int pc = std::min(np, (std::max(a, c) + kPR - 1) / kPR);
  claim_hi_ = std::max(claim_hi_, c);
  if (pa >= pc) return;
  std::vector<int> pages;
  for (int p = pa; p < pc; ++p) pages.push_back(p);
  cow_pages(pages, nullptr, st);
  const uint64_t v = ++ver_ctr_;
  for (int p = pa; p < pc; ++p) pv()[p] = v;
  gc_store();
}

// Generated rows are claimed ahead in kClaim-row steps (the extra copy a side request makes beyond its own length).
void Runner::claim(int upto, SessStats* st) {
  const int cap = e_.slot_cap(cslot_);  // Q9: the slot's own capacity
  upto = std::min(upto, cap);
  if (upto <= claim_hi_) return;
  if (inj_claim_.load() > 0 && (inj_claim_slot_.load() < 0 || inj_claim_slot_.load() == cslot_) && take_inj(inj_claim_))
    throw std::runtime_error("injected claim failure");
  pre_write(claim_hi_, std::min(cap, upto + kClaim), st);
}

// Brings the entry's pages and its recurrent state into the engine's bound slot (cslot_). Q9: the pages whose live contents there differ from the entry's
// come from the entry's home slot when that still holds them (a D2D copy), else from the saved copies. False = the entry cannot be restored (dropped by the caller).
bool Runner::restore(CacheEntry& c, SessStats& st) {
  ensure_pages();
  const auto t0 = clk::now();
  std::vector<int> pages;  // pages whose live contents in this slot differ from the entry's
  for (int p = 0; p < c.np(); ++p)
    if (pv()[p] != c.ver[p]) pages.push_back(p);
  auto at_home = [&](int p) { return c.slot != cslot_ && pvh(c)[p] == c.ver[p]; };
  for (int p : pages)
    if (!at_home(p) && !store_find(p, c.ver[p])) {
      std::fprintf(stderr, "[dgxi cache] entry len=%d lost page %d: not restorable\n", c.n, p);
      return false;
    }
  cow_pages(pages, &c, &st);  // the restore overwrites these pages: protect the conversations that use them now
  {  // review 2 (L3): the pages have a fresh (unnamed) version while they are being rewritten: a failure half way leaves no entry that believes them live
    const uint64_t fresh = ++ver_ctr_;
    for (int p : pages) pv()[p] = fresh;
  }
  size_t bytes = 0;
  for (size_t i = 0; i < pages.size();) {
    if (at_home(pages[i])) {  // consecutive pages of the home slot
      size_t j = i + 1;
      while (j < pages.size() && pages[j] == pages[j - 1] + 1 && at_home(pages[j])) ++j;
      e_.pages_copy(c.slot, cslot_, pages[i], (int)(j - i));
      bytes += (j - i) * page_bytes_;
      i = j;
      continue;
    }
    int slot = 0;
    const SavedRun* r = store_find(pages[i], c.ver[pages[i]], &slot);
    size_t j = i + 1;
    int sl2 = 0;
    while (j < pages.size() && pages[j] == pages[j - 1] + 1 && !at_home(pages[j]) && store_find(pages[j], c.ver[pages[j]], &sl2) == r &&
           sl2 == slot + (int)(j - i))
      ++j;
    e_.pages_xfer(false, pages[i], (int)(j - i), r->buf.ptr, r->n, slot);
    bytes += (j - i) * page_bytes_;
    i = j;
  }
  e_.snap_load_light(c.snap);
  e_.pf_ck_reset();
  gc_store();
  st.restore_ms = ms_between(t0, clk::now());
  st.restore_bytes = bytes;
  cw_.restore_pages += (long)(bytes / std::max<size_t>(1, page_bytes_));
  cw_.restore_bytes += bytes;
  if (bytes > 0)
    std::fprintf(stderr, "[dgxi cache] restore len=%d into slot %d: %zu pages (%zu bytes) copied back, %.2f ms\n", c.n, cslot_,
                 bytes / std::max<size_t>(1, page_bytes_), bytes, st.restore_ms);
  if (verify_.load()) {
    const uint64_t h = e_.rows_hash(c.n);
    if (h != c.hash) {
      std::fprintf(stderr, "[dgxi cache] VERIFY FAIL len=%d hash %016llx != saved %016llx\n", c.n, (unsigned long long)h, (unsigned long long)c.hash);
      return false;
    }
    ++cw_.verify_ok;
  }
  for (int p : pages) pv()[p] = c.ver[p];  // review 2 (L3): the entry's versions only after the copies (and the verification) succeeded
  return true;
}

// Takes a snapshot at row n (the engine's state is that of a prefill chunk boundary at n). prompt[0..n] is the entry's key (n rows + the next id).
bool Runner::cache_add(const std::vector<int32_t>& prompt, int n, SessStats& st) {
  ensure_pages();
  if (n % kPR != 0 || n < kChunk || (size_t)n + 1 > prompt.size()) return false;
  for (auto& c : cache_)
    if (c->n == n && std::equal(c->toks.begin(), c->toks.end(), prompt.begin())) {
      bool live = true;
      for (int p = 0; p < c->np() && live; ++p) live = pvh(*c)[p] == c->ver[p];
      if (live || is_pinned(c.get())) {
        touch(*c);
        // S4 (review F2): a ring-less entry (taken by an MTP request) gets the ring of this DFlash request, so the chain of follow-ups does not stay on MTP
        const size_t nb = e_.df_snap_bytes();
        if (!c->snap.has_df && nb) {
          CacheEntry* cp = c.get();
          if (make_room(nb)) {
            bool still = false;
            for (auto& q : cache_) still = still || q.get() == cp;
            if (still && !is_pinned(cp)) {
              try {
                DevMemTag tag("cache_snap");
                const size_t before = cp->snap.bytes;
                e_.df_snap_save(cp->snap);
                ent_bytes_ += cp->snap.bytes - before;
              } catch (const std::exception& ex) {
                cudaGetLastError();
                std::fprintf(stderr, "[dgxi cache] ring allocation failed (%s): entry stays without a ring\n", ex.what());
              }
            }
          }
        }
        return true;
      }
      drop(c.get(), kReplace);  // valid through saved pages: re-save it from the live rows, which frees the copies
      gc_store();
      break;
    }
  const size_t need = e_.snap_light_bytes() + e_.df_snap_bytes();  // S4: + the DFlash drafter ring (10.5 MB) when the request drafts with DFlash
  if (!make_room(need)) {
    ++cw_.skipped;
    return false;
  }
  const auto t0 = clk::now();
  auto c = std::make_unique<CacheEntry>();
  c->n = n;
  c->toks.assign(prompt.begin(), prompt.begin() + n + 1);
  {  // review fixes (M6): prefix hashes for leaves_update
    c->ph.assign(c->toks.size() / kPH + 1, 0);
    uint64_t h = 0;
    for (size_t i = 0; i < c->toks.size(); ++i) {
      if (i % kPH == 0) c->ph[i / kPH] = h;
      h = ph_step(h, c->toks[i]);
    }
    if (c->toks.size() % kPH == 0) c->ph[c->toks.size() / kPH] = h;
    c->th = h;
  }
  try {
    if (take_inj(inj_snap_)) throw std::runtime_error("injected snapshot allocation failure");
    e_.snap_save_light(c->snap);
  } catch (const std::exception& ex) {  // review 2 (L8): an optional allocation; the request goes on without the snapshot
    cudaGetLastError();
    std::fprintf(stderr, "[dgxi cache] snapshot allocation failed (%s): skipped\n", ex.what());
    ++cw_.skipped;
    return false;
  }
  c->born = ++born_ctr_;
  c->ver.assign(pv().begin(), pv().begin() + c->np());
  c->slot = cslot_;
  c->owner = cur_req_;
  if (verify_.load()) c->hash = e_.rows_hash(n);
  touch(*c);
  ent_bytes_ += c->snap.bytes + c->host_bytes();
  ++cache_gen_;
  cache_.push_back(std::move(c));
  leaves_dirty_ = true;
  ++cw_.saves;
  st.cache_save_ms += ms_between(t0, clk::now());
  ++st.snaps;
  return true;
}

// ---- logprobs: host-logits path. Cold Q4 prefill + T = 1 fast decode steps (bf16 logits to the host), no speculation, no snapshot (its row writes are
// versioned like every other request's, so the cache stays consistent).
void Runner::run_logprobs(Session& s, SessStats& cs) {
  const GenRequest& r = s.req_;
  const int P = (int)r.prompt.size();
  const int V = VOCAB;
  const int N = std::min(std::max(r.logprobs, 0), V);
  const int n_eff = r.max_new;
  HostSampler hs(r.sp, r.prompt, V, e_.vocab_valid());
  const auto is_stop = [&](int32_t t) { return std::find(r.stop.begin(), r.stop.end(), t) != r.stop.end(); };
  std::vector<int64_t> prompt(r.prompt.begin(), r.prompt.end());
  const auto tb = clk::now();
  e_.reset();
  e_.mtp_reset();
  const int CH = kChunk;
  std::vector<uint16_t> hid, x4, hid_last;
  for (int c0 = 0; c0 < P; c0 += CH) {
    if (s.cancel_.load()) {
      s.finish("cancelled");
      return;
    }
    const int n = std::min(CH, P - c0);
    pre_write(c0, c0 + n, &cs);
    std::vector<int64_t> sub(prompt.begin() + c0, prompt.begin() + c0 + n);
    e_.prefill(sub, -1, CH, n, hid, x4);
    if (c0 + n == P) hid_last.assign(hid.end() - H, hid.end());
    yield_decode();  // review 2 (M3): the other slots decode between the chunks
  }
  std::vector<float> lg = bf16_to_f32(e_.logits(hid_last, 1));
  e_.fast_begin(true);
  {
    std::lock_guard<std::mutex> lk(s.mu_);
    s.stats_.prefill_ms = ms_between(tb, clk::now());
  }
  std::vector<int32_t> ord(V), top(N);
  std::vector<float> topv(N);
  int count = 0;
  const char* why = nullptr;
  while (!why) {
    const int32_t t = hs.pick(lg);
    hs.count(t);
    float mx = lg[0];
    for (int i = 1; i < V; ++i) mx = std::max(mx, lg[i]);
    double se = 0;
    for (int i = 0; i < V; ++i) se += std::exp((double)lg[i] - mx);
    const double lse = mx + std::log(se);
    if (N > 0) {
      std::iota(ord.begin(), ord.end(), 0);
      std::partial_sort(ord.begin(), ord.begin() + N, ord.end(), [&](int32_t a, int32_t b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
      for (int k = 0; k < N; ++k) {
        top[k] = ord[k];
        topv[k] = (float)((double)lg[ord[k]] - lse);
      }
    }
    s.push_lp((float)((double)lg[t] - lse), top.data(), topv.data());
    s.push(&t, 1);
    ++count;
    if (is_stop(t)) why = "stop";
    else if (count >= n_eff || e_.pos() + 2 >= e_.slot_cap(cslot_)) why = "length";
    else if (s.cancel_.load()) why = "cancelled";
    else {
      std::vector<uint16_t> lb;
      claim(e_.pos() + 24, &cs);
      e_.fast_step(t, true, &lb);
      lg = bf16_to_f32(lb);
      yield_decode();  // review 2 (M3)
    }
  }
  s.finish(why);
}

}  // namespace q4m
