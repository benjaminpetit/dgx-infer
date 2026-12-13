// PLE n-gram table offload, engine side (docs/qwen4_results.md "PLE n-gram table offload"). PleStage = RowStore + staging buffers; the Engine methods
// below stage the rows of the next kernel launch for every reader (T = 1 step, speculative verify rows, prefill chunks, reference path). With
// ngram_mode 0 none of this is reachable: ple_ is null and every call site tests it with one branch.
#include "engine_q4m/ple_q4m_stage.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>

#include "engine_q4m/engine.hpp"
#include "engine_q4m/fast_ctx.hpp"
#include "engine_q4m/ngram_q4m/ple_sidecar.hpp"
#include "engine_q4m/spec.hpp"

namespace q4m {
using dgxi::ngram_q4m::RowStore;
using dgxi::ngram_q4m::RowStoreOptions;

namespace {
using clk = std::chrono::steady_clock;
uint64_t ns_since(clk::time_point t) { return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now() - t).count(); }

uint8_t* pinned_alloc(size_t n) {
  void* p = nullptr;
  CUDA_CHECK(cudaHostAlloc(&p, n, cudaHostAllocPortable | cudaHostAllocMapped));
  devmem_note(p, n, true, true);
  return static_cast<uint8_t*>(p);
}
void pinned_free(void* p, size_t n) {
  if (!p) return;
  devmem_note(p, n, false, true);
  cudaFreeHost(p);
}
}  // namespace

// ---------------------------------------------------------------- PleStage
PleStage::PleStage(RowStoreOptions ro, bool shadow) : shadow_(shadow) {
  store_ = std::make_unique<RowStore>(std::move(ro));  // throws RowStoreError (Open) with the reason
  DevMemTag tag("q4m.ple_stage");
  flags_ = DeviceBuffer::alloc(64);
  CUDA_CHECK(cudaMemset(flags_.ptr, 0, 64));
  h_flags_ = pinned_alloc(64);
  std::memset(h_flags_, 0, 64);
  h_ready_ = reinterpret_cast<uint32_t*>(pinned_alloc(64));
  std::memset(h_ready_, 0, 64);
  {
    void* dp = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&dp, h_ready_, 0));
    d_ready_ = static_cast<const uint32_t*>(dp);
  }
  if (shadow) {
    sh_ids = DeviceBuffer::alloc((size_t)kRowsPerSeq * 16 * 8);
    CUDA_CHECK(cudaMemset(sh_ids.ptr, 0, sh_ids.bytes));
  }
  refresh_bytes();
}

PleStage::~PleStage() {
  cudaDeviceSynchronize();
  if (!stop_worker()) {
    // q10 H5.1: a worker stuck in a read of a dead disk: destroying a joinable std::thread is std::terminate. Detach it and leave its state to the
    // process exit (the caller, Engine::ple_close_store, leaks the stage before it gets here; this is the safety net for any other holder).
    std::fprintf(stderr, "[ple] the staging worker did not stop within 5 s (stalled disk?): detached, leaving it to the process exit\n");
    abandon_worker();
    if (store_) (void)store_.release();
    return;
  }
  // F9: a reader thread stuck in a pread on a dead disk must not hold the shutdown (docker stop): wait a bounded time, then leak the store (its
  // threads still use it); the process is ending anyway.
  if (store_ && !store_->shutdown(5000)) {
    std::fprintf(stderr, "[ple] the sidecar reader threads did not stop within 5 s (stalled disk?): leaving them to the process exit\n");
    (void)store_.release();
  }
  for (Buf* b : {&t1, &vr, &ref, &pf[0], &pf[1]}) free_buf(*b);
  pinned_free(h_flags_, 64);
  pinned_free(h_ready_, 64);
}

// ---- the ahead worker: one thread that gathers the rows of the NEXT prefill chunk while the GPU computes the current one
struct PleStage::Job {
  std::mutex m;
  std::condition_variable cv;
  bool done = false;
  std::exception_ptr err;
};
struct PleStage::Task {
  Buf* b;
  std::vector<int64_t> ids;
  std::shared_ptr<Job> job;
};
struct PleStage::Worker {
  std::mutex m;
  std::condition_variable cv, exit_cv;
  std::deque<Task> q;
  bool quit = false, exited = false;
  std::thread th;
};

std::shared_ptr<PleStage::Job> PleStage::submit_gather(Buf& b, std::vector<int64_t> ids) {
  if (!wk_) {
    auto nw = std::make_unique<Worker>();  // review 4 (H14): wk_ is set only once the thread runs (a failed std::thread left a worker nobody serves, and every wait_job hung)
    Worker* w = nw.get();
    w->th = std::thread([this, w] {
      for (;;) {
        Task t;
        {
          std::unique_lock<std::mutex> lk(w->m);
          w->cv.wait(lk, [&] { return w->quit || !w->q.empty(); });
          if (w->quit) {
            w->exited = true;
            w->exit_cv.notify_all();
            return;
          }
          t = std::move(w->q.front());
          w->q.pop_front();
        }
        std::exception_ptr ep;
        try {
          gather(*t.b, t.ids.data(), (int64_t)t.ids.size());
        } catch (...) {
          ep = std::current_exception();
        }
        std::lock_guard<std::mutex> jl(t.job->m);
        t.job->err = ep;
        t.job->done = true;
        t.job->cv.notify_all();
      }
    });
    wk_ = std::move(nw);
  }
  auto job = std::make_shared<Job>();
  {
    std::lock_guard<std::mutex> lk(wk_->m);
    wk_->q.push_back(Task{&b, std::move(ids), job});
  }
  wk_->cv.notify_one();
  return job;
}

void PleStage::wait_job(const std::shared_ptr<Job>& j, bool rethrow) {
  std::unique_lock<std::mutex> lk(j->m);
  j->cv.wait(lk, [&] { return j->done; });
  if (rethrow && j->err) std::rethrow_exception(j->err);
}

void PleStage::abandon_worker() {
  if (!wk_) return;
  if (wk_->th.joinable()) wk_->th.detach();
  (void)wk_.release();  // the thread still uses it
}

bool PleStage::stop_worker(int ms) {
  if (!wk_) return true;
  {
    std::lock_guard<std::mutex> lk(wk_->m);
    wk_->quit = true;
    for (Task& t : wk_->q) {  // review 4 (H14): a dropped task completes with an error instead of leaving its wait_job caller hanging
      std::lock_guard<std::mutex> jl(t.job->m);
      t.job->err = std::make_exception_ptr(std::runtime_error("PleStage: the staging worker was stopped"));
      t.job->done = true;
      t.job->cv.notify_all();
    }
    wk_->q.clear();
  }
  wk_->cv.notify_all();
  std::unique_lock<std::mutex> lk(wk_->m);
  if (!wk_->exit_cv.wait_for(lk, std::chrono::milliseconds(ms), [&] { return wk_->exited; })) return false;
  lk.unlock();
  wk_->th.join();
  wk_.reset();
  return true;
}

void PleStage::alloc(Buf& b, int64_t entries) {
  free_buf(b);
  DevMemTag tag("q4m.ple_stage");
  // review 2 (C6): built in a temporary; `b` (empty after free_buf) takes it only when every allocation succeeded, so a failed (non-sticky) allocation leaves
  // cap == 0 and the next prefill allocates again instead of running on null pointers
  Buf t;
  t.cap = entries;
  try {
    t.hrec = pinned_alloc((size_t)entries * kPleRec);
    t.htag = reinterpret_cast<int64_t*>(pinned_alloc((size_t)entries * 8));
    {
      void *pr = nullptr, *pt = nullptr;
      CUDA_CHECK(cudaHostGetDevicePointer(&pr, t.hrec, 0));
      CUDA_CHECK(cudaHostGetDevicePointer(&pt, t.htag, 0));
      t.mrec = static_cast<uint8_t*>(pr);
      t.mtag = static_cast<int64_t*>(pt);
    }
    t.drec = DeviceBuffer::alloc((size_t)entries * kPleRec);
    t.dtag = DeviceBuffer::alloc((size_t)entries * 8);
    CUDA_CHECK(cudaMemset(t.drec.ptr, 0, t.drec.bytes));
    CUDA_CHECK(cudaMemset(t.dtag.ptr, 0xFF, t.dtag.bytes));  // tag -1: a stale entry can never match an id
    CUDA_CHECK(cudaEventCreateWithFlags(&t.ev, cudaEventDisableTiming));
  } catch (...) {
    free_buf(t);
    throw;
  }
  t.ev_pending = false;
  t.n = 0;
  b = std::move(t);
  refresh_bytes();
}

void PleStage::free_buf(Buf& b) {
  if (b.ev) {
    cudaEventSynchronize(b.ev);
    cudaEventDestroy(b.ev);
  }
  pinned_free(b.hrec, (size_t)b.cap * kPleRec);
  pinned_free(b.htag, (size_t)b.cap * 8);
  b.drec = DeviceBuffer();
  b.dtag = DeviceBuffer();
  b = Buf{};
  refresh_bytes();
}

void PleStage::gather(Buf& b, const int64_t* ids, int64_t n, int64_t e0) {
  if (e0 + n > b.cap) throw std::runtime_error("PleStage::gather: staging buffer too small");
  if (b.ev_pending) {  // the previous upload out of these pinned arrays must have executed
    CUDA_CHECK(cudaEventSynchronize(b.ev));
    b.ev_pending = false;
  }
  // the prefill read-ahead gathers (pf buffers) are background reads: they queue behind every foreground (decode step) fetch (q10 H4)
  store_->fetch(ids, (size_t)n, b.hrec + (size_t)e0 * kPleRec, kPleRec, &b == &pf[0] || &b == &pf[1]);
  std::memcpy(b.htag + e0, ids, (size_t)n * 8);
  b.n = e0 + n;
}

void PleStage::clear_err(cudaStream_t s) { CUDA_CHECK(cudaMemsetAsync(flags_.ptr, 0, 4, s)); }

void PleStage::inject_tag(Buf& b, int64_t e0, int64_t n) {
  if (n > 0 && inject_.load(std::memory_order_relaxed) != 0 && inject_.load(std::memory_order_relaxed) == kind_of(b) &&
      inject_skip_.fetch_sub(1) <= 0) {
    inject_.store(0);
    b.htag[e0] ^= 1;  // fault injection (one shot): the device sees a staged tag that is not the id it hashed
    std::fprintf(stderr, "[ple] FAULT INJECTION: one staged tag flipped (buffer kind %d)\n", kind_of(b));
  }
}

void PleStage::upload(Buf& b, int64_t n, int64_t e0, cudaStream_t s) {
  inject_tag(b, e0, n);
  CUDA_CHECK(cudaMemcpyAsync(static_cast<uint8_t*>(b.drec.ptr) + (size_t)e0 * kPleRec, b.hrec + (size_t)e0 * kPleRec, (size_t)n * kPleRec,
                             cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(static_cast<int64_t*>(b.dtag.ptr) + e0, b.htag + e0, (size_t)n * 8, cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaEventRecord(b.ev, s));
  b.ev_pending = true;
}

void PleStage::enqueue_readback(cudaStream_t s) { CUDA_CHECK(cudaMemcpyAsync(h_flags_, flags_.ptr, 40, cudaMemcpyDeviceToHost, s)); }

int PleStage::consume(cudaStream_t s) {
  c_err_checks.fetch_add(1, std::memory_order_relaxed);
  int32_t err;
  unsigned long long cnt[4];
  std::memcpy(&err, h_flags_, 4);
  std::memcpy(cnt, h_flags_ + 8, 32);
  for (int i = 0; i < 4; ++i) sh_[i].store((uint64_t)cnt[i], std::memory_order_relaxed);
  if (err) {
    c_err_flagged.fetch_add(1, std::memory_order_relaxed);
    CUDA_CHECK(cudaMemsetAsync(flags_.ptr, 0, 4, s));  // only the flag word: the counters keep their totals
  }
  return err;
}

int PleStage::check_blocking(int which) {
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(h_flags_, flags_.ptr, 40, cudaMemcpyDeviceToHost));
  int32_t pe = 0;
  CUDA_CHECK(cudaMemcpy(&pe, err_dev_pf(), 4, cudaMemcpyDeviceToHost));
  int32_t de;
  std::memcpy(&de, h_flags_, 4);
  unsigned long long cnt[4];
  std::memcpy(cnt, h_flags_ + 8, 32);
  for (int i = 0; i < 4; ++i) sh_[i].store((uint64_t)cnt[i], std::memory_order_relaxed);
  c_err_checks.fetch_add(1, std::memory_order_relaxed);
  int bits = 0;
  if ((which & 1) && de) {
    bits |= de;
    CUDA_CHECK(cudaMemset(flags_.ptr, 0, 4));
  }
  if ((which & 2) && pe) {
    bits |= pe;
    CUDA_CHECK(cudaMemset(err_dev_pf(), 0, 4));
  }
  if (bits) c_err_flagged.fetch_add(1, std::memory_order_relaxed);
  return bits;
}

void PleStage::clear_decode_err(cudaStream_t s) {
  CUDA_CHECK(cudaMemsetAsync(flags_.ptr, 0, 4, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
}

std::string PleStage::flag_text(int bits) {
  std::string s;
  if (bits & 1) s += "a staged row id differs from the id the kernel hashed (host and device disagree on the tokens); ";
  if (bits & 2) s += "shadow: staged row bytes differ from the resident table; ";
  if (bits & 4) s += "shadow: the staged row id differs from the device-hashed id; ";
  if (bits & 8) s += "the staging of this cycle's rows did not arrive in time (stalled host or disk); ";
  if (bits & 16) s += "the staging of this cycle's rows failed (sidecar error); ";
  return s;
}

// q10 H6: the totals are published (atomics) by the thread that allocates / frees a buffer (alloc / free_buf, the worker thread or the load), so the
// inspection endpoints (/dgxi/ngram, mem_info) never read a Buf that another thread is reallocating.
void PleStage::refresh_bytes() {
  size_t p = 128, d = 64 + sh_ids.bytes;
  for (const Buf* b : {&t1, &vr, &ref, &pf[0], &pf[1]}) {
    p += b->pinned_bytes();
    d += b->drec.bytes + b->dtag.bytes;
  }
  pinned_total_.store(p, std::memory_order_relaxed);
  device_total_.store(d, std::memory_order_relaxed);
}
size_t PleStage::pinned_bytes() const { return pinned_total_.load(std::memory_order_relaxed); }
size_t PleStage::device_bytes() const { return device_total_.load(std::memory_order_relaxed); }

namespace {
int hist_bucket(uint64_t ns) { return std::min(PleStage::kHist - 1, (int)(4.0 * std::log2((double)ns / 1000.0 + 1.0))); }
double hist_edge_us(int b) { return std::exp2((double)(b + 1) / 4.0) - 1.0; }  // upper edge of bucket b
}  // namespace

void PleStage::note_stage_kind(int kind, uint64_t ns) {
  hist_[kind][hist_bucket(ns)].fetch_add(1, std::memory_order_relaxed);
  kind_ns_[kind].fetch_add(ns, std::memory_order_relaxed);
}

void PleStage::reset_counters() {
  for (auto* c : {&c_t1, &c_verify, &c_pf, &c_ref, &c_entries, &c_stage_ns, &c_stage_ns_max, &c_early_loops, &c_early_rows, &c_early_ns, &c_pf_hit,
                  &c_pf_miss, &c_err_checks, &c_err_flagged})
    c->store(0);
  for (auto& h : hist_)
    for (auto& x : h) x.store(0);
  for (auto& x : kind_ns_) x.store(0);
  store_->reset_stats();
}

PleStats PleStage::snapshot() const {
  PleStats s;
  auto pct = [&](int kind, double p, uint64_t& n) {
    uint64_t tot = 0;
    for (int i = 0; i < kHist; ++i) tot += hist_[kind][i].load(std::memory_order_relaxed);
    n = tot;
    if (!tot) return 0.0;
    const uint64_t want = std::max<uint64_t>(1, (uint64_t)std::ceil(p * (double)tot));
    uint64_t c = 0;
    for (int i = 0; i < kHist; ++i) {
      c += hist_[kind][i].load(std::memory_order_relaxed);
      if (c >= want) return hist_edge_us(i);
    }
    return hist_edge_us(kHist - 1);
  };
  s.t1_us_p50 = pct(0, 0.5, s.t1_n);
  s.t1_us_p99 = pct(0, 0.99, s.t1_n);
  s.verify_us_p50 = pct(1, 0.5, s.verify_n);
  s.verify_us_p99 = pct(1, 0.99, s.verify_n);
  s.pf_us_p50 = pct(2, 0.5, s.pf_n);
  s.pf_us_p99 = pct(2, 0.99, s.pf_n);
  s.t1_ns = kind_ns_[0].load(std::memory_order_relaxed);
  s.verify_ns = kind_ns_[1].load(std::memory_order_relaxed);
  s.pf_ns = kind_ns_[2].load(std::memory_order_relaxed);
  s.rs = store_->stats();
  auto L = [](const std::atomic<uint64_t>& a) { return a.load(std::memory_order_relaxed); };
  s.t1_stages = L(c_t1);
  s.verify_stages = L(c_verify);
  s.pf_stages = L(c_pf);
  s.ref_stages = L(c_ref);
  s.entries = L(c_entries);
  s.stage_ns = L(c_stage_ns);
  s.stage_ns_max = L(c_stage_ns_max);
  s.early_loops = L(c_early_loops);
  s.early_rows = L(c_early_rows);
  s.early_ns = L(c_early_ns);
  s.pf_prep_hits = L(c_pf_hit);
  s.pf_prep_misses = L(c_pf_miss);
  s.shadow_bytes_compared = L(sh_[0]);
  s.shadow_byte_mismatch = L(sh_[1]);
  s.shadow_id_mismatch = L(sh_[2]);
  s.shadow_ids_compared = L(sh_[3]);
  s.err_checks = L(c_err_checks);
  s.err_flagged = L(c_err_flagged);
  s.host_bytes = store_->host_bytes();
  s.pinned_bytes = pinned_bytes();
  s.device_bytes = device_bytes();
  return s;
}

// ---------------------------------------------------------------- Engine glue
// Host state of the offload that the Engine header does not need to know: the prefill chunks staged ahead and the early-staging slots.
struct Engine::PleHost {
  struct Prep {
    int buf = 0, T = 0;
    std::vector<int64_t> ids;
    std::shared_ptr<PleStage::Job> job;
  };
  std::deque<Prep> q;  // prepared-ahead prefill chunks, oldest first (at most 2, in different buffers)
  int last_used = 1;   // pf buffer the latest chunk was uploaded from
  SpecDev* early = nullptr;  // pinned [8] snapshots of the speculative state (stage 2)
  cudaEvent_t ev[8] = {};
  int early_issued = 0;
  uint32_t early_on = 0;
};

void Engine::ple_validate_opts() const {
  const int m = cfg_.ngram_mode;
  if (m < 0 || m > 2) throw std::runtime_error("ngram_mode must be 0 (resident), 1 (shadow) or 2 (disk)");
  if (m == 0) return;
  if (!cfg_.load_ple) throw std::runtime_error("ngram_mode " + std::to_string(m) + " needs the PLE weights (load_ple)");
  if (cfg_.ngram_sidecar.empty()) throw std::runtime_error("ngram_mode " + std::to_string(m) + " needs ngram_sidecar (build it with ngram_sidecar_q4m build)");
  if (cfg_.ngram_threads < 1 || cfg_.ngram_threads > 256) throw std::runtime_error("ngram_threads must be in 1..256");
  if (cfg_.ngram_lru_mib < 1 || cfg_.ngram_lru_mib > 65536) throw std::runtime_error("ngram_lru_mib must be in 1..65536");
  if (cfg_.ngram_timeout_ms < 100 || cfg_.ngram_timeout_ms > 30000) throw std::runtime_error("ngram_timeout_ms must be in 100..30000 (the GPU spin-wait of the late staging gives up after about 40 s)");
}

// F10: before any weight is read (minutes), the sidecar must exist, open with O_DIRECT, be complete and verified, and have been built from THIS
// checkpoint with these hash parameters. ple_open_store repeats the checks against the loaded weights.
void Engine::ple_preflight(const std::string& model_dir) {
  if (cfg_.ngram_mode == 0) return;
  ple_validate_opts();
  std::unique_ptr<dgxi::ngram_q4m::PleSource> src;
  try {
    src = dgxi::ngram_q4m::PleSource::open(model_dir, c_.ple_layer);
  } catch (const std::exception& e) {
    throw std::runtime_error(std::string("PLE offload: cannot read the checkpoint's PLE tensors: ") + e.what());
  }
  if (src->shard_count != c_.ple_shards || src->rows_per_shard != c_.ple_shard_rows || src->rows != (int64_t)c_.ple_shards * c_.ple_shard_rows)
    throw std::runtime_error("PLE offload: the checkpoint's PLE table is not 128 shards of 1,250,028 rows");
  RowStoreOptions ro;
  ro.path = cfg_.ngram_sidecar;
  ro.direct = cfg_.ngram_direct;
  ro.expect_identity_hex = src->identity_hex();
  dgxi::ngram_q4m::SidecarHeader h;
  try {
    h = dgxi::ngram_q4m::probe_sidecar(ro);
  } catch (const std::exception& e) {
    throw std::runtime_error(std::string("PLE offload (ngram_mode ") + std::to_string(cfg_.ngram_mode) + ") preflight: " + e.what());
  }
  if ((int64_t)h.rows != src->rows || std::memcmp(&h.scale, &src->scale, 4) != 0 || std::memcmp(h.mult, src->mult, sizeof(h.mult)) != 0 ||
      std::memcmp(h.sizes, src->sizes, sizeof(h.sizes)) != 0 || std::memcmp(h.offsets, src->offsets, sizeof(h.offsets)) != 0)
    throw std::runtime_error("PLE offload preflight: the sidecar's row count, weight_scale or hash parameters differ from the checkpoint");
  std::fprintf(stderr, "[ple] preflight ok: sidecar %s (%llu rows, verified, identity %s...)\n", cfg_.ngram_sidecar.c_str(), (unsigned long long)h.rows,
               dgxi::ngram_q4m::hex(h.identity, 6).c_str());
}

void Engine::ple_open_store(const std::string& model_dir) {
  if (cfg_.ngram_mode == 0 || ple_) return;
  PleW& p = w_.ple;
  if (!p.loaded || p.R == 0) return;
  std::unique_ptr<dgxi::ngram_q4m::PleSource> src;
  try {
    src = dgxi::ngram_q4m::PleSource::open(model_dir, c_.ple_layer);
  } catch (const std::exception& e) {
    throw std::runtime_error(std::string("PLE offload: cannot read the checkpoint's PLE tensors: ") + e.what());
  }
  if (src->rows != p.R || std::memcmp(&src->scale, &p.scale, 4) != 0 || p.mult.size() != 3 || p.sizes.size() != 16 || p.offsets.size() != 16 ||
      std::memcmp(src->mult, p.mult.data(), 24) != 0 || std::memcmp(src->sizes, p.sizes.data(), 128) != 0 ||
      std::memcmp(src->offsets, p.offsets.data(), 128) != 0)
    throw std::runtime_error("PLE offload: the checkpoint's PLE parameters disagree with the loaded weights");
  RowStoreOptions ro;
  ro.path = cfg_.ngram_sidecar;
  ro.threads = cfg_.ngram_threads;
  ro.lru_bytes = (size_t)cfg_.ngram_lru_mib << 20;
  ro.direct = cfg_.ngram_direct;
  ro.timeout_ms = cfg_.ngram_timeout_ms;
  ro.expect_identity_hex = src->identity_hex();
  try {
    ple_ = std::make_shared<PleStage>(std::move(ro), cfg_.ngram_mode == 1);
  } catch (const std::exception& e) {
    throw std::runtime_error(std::string("PLE offload (ngram_mode ") + std::to_string(cfg_.ngram_mode) + "): " + e.what());
  }
  const auto& h = ple_->store().header();
  if ((int64_t)h.rows != p.R || std::memcmp(&h.scale, &p.scale, 4) != 0)
    throw std::runtime_error("PLE offload: the sidecar's row count / weight_scale differ from the checkpoint");
  CUDA_CHECK(cudaDeviceSynchronize());
  plh_ = std::make_shared<PleHost>();
  ple_->alloc(ple_->t1, 16);
  ple_->alloc(ple_->vr, (int64_t)PleStage::kRowsPerSeq * 16);
  ple_->alloc(ple_->ref, 2048 * 16);
  if (cfg_.ngram_early && w_.mtp.loaded) {
    DevMemTag tag("q4m.ple_stage");
    plh_->early = reinterpret_cast<SpecDev*>(pinned_alloc(sizeof(SpecDev) * 8));
    std::memset(plh_->early, 0, sizeof(SpecDev) * 8);
    for (auto& e : plh_->ev) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  }
  std::fprintf(stderr,
               "[ple] ngram_mode %d (%s): sidecar %s, %lld rows, %d read threads, LRU %d MiB (%.0f MiB host), early staging %s, %.1f GiB of device "
               "memory not allocated\n",
               cfg_.ngram_mode, cfg_.ngram_mode == 2 ? "disk" : "shadow", cfg_.ngram_sidecar.c_str(), (long long)p.R, cfg_.ngram_threads, cfg_.ngram_lru_mib,
               ple_->store().host_bytes() / 1048576.0, plh_->early ? "on" : "off", cfg_.ngram_mode == 2 ? (double)p.R * 128 / 1073741824.0 : 0.0);
}

void Engine::ple_release_late() {
  if (!ple_ || !w_.ple.staged) return;
  ple_->ready_set(2);
  cudaStreamSynchronize(fast_->s);
  try {
    ple_->clear_decode_err(fast_->s);
  } catch (...) {
  }
}

void Engine::ple_close_store() {
  if (!ple_) return;
  cudaDeviceSynchronize();
  // q10 H5.1: no unbounded wait here (ple_pf_reset waited for gathers that a stalled disk can hold for 2 x ngram_timeout_ms): stop the worker first
  // (it drops its queue), then the staged chunks are just forgotten. A worker stuck in a pread is unblocked as far as possible by failing the
  // store's queued reads (shutdown(0)).
  bool wk_ok = ple_->stop_worker(2000);
  if (!wk_ok) {
    ple_->store().shutdown(0);
    wk_ok = ple_->stop_worker(3000);
  }
  if (plh_) plh_->q.clear();
  if (plh_ && plh_->early) {
    for (auto& e : plh_->ev) cudaEventDestroy(e);
    pinned_free(plh_->early, sizeof(SpecDev) * 8);
    plh_->early = nullptr;
  }
  if (!wk_ok) {  // a gather stuck on a dead disk: the worker uses the stage, so the stage must outlive the process
    std::fprintf(stderr, "[ple] the staging worker did not stop within 5 s (stalled disk?): leaving it to the process exit\n");
    (void)new std::shared_ptr<PleStage>(ple_);
  }
  ple_.reset();  // ~PleStage: bounded store shutdown (5 s), then leaks the store
}

PleStats Engine::ple_stats() {
  PleStats s;
  if (ple_) s = ple_->snapshot();
  s.mode = cfg_.ngram_mode;
  s.early = plh_ && plh_->early;
  s.resident_table_bytes = w_.ple.rows.bytes;
  return s;
}

void Engine::ple_fill_mem_info(MemInfo& m) {
  m.ple_mode = cfg_.ngram_mode;
  m.ple_resident_bytes = w_.ple.rows.bytes;
  if (ple_) {
    m.ple_host_bytes = ple_->store().host_bytes();
    m.ple_pinned_bytes = ple_->pinned_bytes();
    m.ple_device_bytes = ple_->device_bytes();
  }
}

void Engine::ple_inject(int kind, int skip) {
  if (!ple_) throw std::runtime_error("ngram_inject: the engine does not stage rows (ngram_mode 0)");
  ple_->inject(kind, skip);
}

void Engine::ple_clear_err() {  // F5: a flag left by an earlier failed request must not fail the next one
  if (!ple_) return;
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemset(ple_->err_dev_pf(), 0, 4));  // review 2 (C4): only the prefill's word; a decode reader's flag is its own
  CUDA_CHECK(cudaMemset(ple_->err_dev(), 0, 4));
}

void Engine::ple_reset_stats() {
  if (ple_) ple_->reset_counters();
}

void Engine::ple_clear_lru() {
  if (ple_) ple_->store().clear_lru();
}

void Engine::ple_check_pf() {  // review 2 (C4): the prefill's own word (a decode round between two slices of an overlapped step owns the other one)
  if (!ple_) return;
  const int bits = ple_->check_blocking(2);
  if (bits) throw std::runtime_error("PLE offload check failed: " + PleStage::flag_text(bits) + "the request is failed, nothing was answered with these rows");
}

void Engine::ple_check_now() {
  if (!ple_) return;
  const int bits = ple_->check_blocking(3);
  if (bits) throw std::runtime_error("PLE offload check failed: " + PleStage::flag_text(bits) + "the request is failed, nothing was answered with these rows");
}

void Engine::ple_consume_check() {  // after a sync that followed ple_->enqueue_readback(s)
  const int bits = ple_->consume(fast_ ? fast_->s : 0);
  if (bits) throw std::runtime_error("PLE offload check failed: " + PleStage::flag_text(bits) + "the request is failed, nothing was answered with these rows");
}

// ---- T = 1 --------------------------------------------------------------------------------------------------------------
// The host knows the token and the PLE context of every T = 1 step (fast_step takes the token from the caller, fast_generate runs one step at a
// time when staging), so its 16 rows are staged before the launch.
void Engine::ple_stage_t1(int64_t tok, const int64_t ctx_in[2]) {
  const auto t0 = clk::now();
  PleW& p = w_.ple;
  int64_t ctx[2] = {ctx_in[0], ctx_in[1]};
  const int32_t t = (int32_t)tok;
  int64_t ids[16];
  dgxi::ngram_q4m::hash_ids(&t, 1, ctx, c_.eos, p.mult.data(), p.sizes.data(), p.offsets.data(), ids);
  ple_->gather(ple_->t1, ids, 16);
  ple_->upload(ple_->t1, 16, 0, fast_->s);
  ple_->c_t1.fetch_add(1, std::memory_order_relaxed);
  const uint64_t dt = ns_since(t0);
  ple_->note_stage(dt, 16);
  ple_->note_stage_kind(0, dt);
}

// after the step was launched: shadow compare (staged bytes vs the resident table, staged ids vs the ids the kernel hashed), then the flag readback
// rides along with the caller's sync
void Engine::ple_t1_post_launch() {
  FastCtx& f = *fast_;
  if (ple_->shadow())
    ple_shadow_cmp(w_.ple.rows.as<uint8_t>(), static_cast<const uint8_t*>(ple_->t1.drec.ptr), static_cast<const int64_t*>(ple_->t1.dtag.ptr), f.ple_ids, 16,
                   ple_->cnt_dev(), ple_->err_dev(), f.s, w_.ple.R);
  ple_->enqueue_readback(f.s);
}

// ---- verify rows ----------------------------------------------------------------------------------------------------------
// Stages the rows of vtok[0..T) with the context ctx = {token before the pending token's predecessor, its predecessor} as the device has it
// (SpecDev.ple_ctx at the cycle start).
void Engine::ple_stage_verify(const int32_t* vtok, int T, const int64_t ctx_in[2]) {
  const auto t0 = clk::now();
  PleW& p = w_.ple;
  if (T < 1 || T > PleStage::kRowsPerSeq) throw std::runtime_error("ple_stage_verify: T must be 1..16");
  int64_t ctx[2] = {ctx_in[0], ctx_in[1]};
  int64_t ids[PleStage::kRowsPerSeq * 16];
  dgxi::ngram_q4m::hash_ids(vtok, T, ctx, c_.eos, p.mult.data(), p.sizes.data(), p.offsets.data(), ids);
  ple_->gather(ple_->vr, ids, (int64_t)T * 16);
  if (p.staged) {  // disk: the kernels read the pinned arrays directly and wait for the flag (late staging, see ple_vr_arm)
    ple_->inject_tag(ple_->vr, 0, (int64_t)T * 16);
    std::atomic_thread_fence(std::memory_order_release);
    ple_->ready_set(1);
  } else {
    ple_->upload(ple_->vr, (int64_t)T * 16, 0, fast_->s);
  }
  ple_->c_verify.fetch_add(1, std::memory_order_relaxed);
  const uint64_t dt = ns_since(t0);
  ple_->note_stage(dt, (uint64_t)T * 16);
  ple_->note_stage_kind(1, dt);
}

void Engine::ple_verify_post_launch(int T) {
  if (ple_->shadow())
    ple_shadow_cmp(w_.ple.rows.as<uint8_t>(), static_cast<const uint8_t*>(ple_->vr.drec.ptr), static_cast<const int64_t*>(ple_->vr.dtag.ptr),
                   static_cast<const int64_t*>(ple_->sh_ids.ptr), T * 16, ple_->cnt_dev(), ple_->err_dev(), fast_->s, w_.ple.R);
}

// Late staging (disk mode, speculative cycles): the host arms the flag, LAUNCHES the verify graph, and only then reads the rows (ple_spec_stage):
// the embedding and layer 0 (about 1.3 ms of GPU work) run while the host waits for the sidecar, and the PLE kernel of layer 1 waits on the flag
// only if the rows are still not there. A failed staging releases the kernel (flag 2) and the request fails through the staged-row check.
void Engine::ple_vr_arm() {
  if (ple_ && w_.ple.staged) ple_->ready_set(0);
}

// ---- speculative cycles -------------------------------------------------------------------------------------------------------
// The host copy of the device state after the last synchronised cycle (S.last) holds the pending token, its context and the drafts, i.e. exactly
// the tokens the next verify graph will consume (spec_prep builds the row controls from them).
void Engine::ple_spec_stage(const SpecDev& last, int T) {
  int32_t vtok[TMAX];
  vtok[0] = last.tok;
  for (int k = 1; k < T; ++k) vtok[k] = last.draft[k - 1];
  const int64_t ctx[2] = {last.ple_ctx[0], last.ple_ctx[1]};
  try {
    ple_stage_verify(vtok, T, ctx);
  } catch (...) {
    if (w_.ple.staged) {  // the verify graph is already launched and may wait on the flag: release it, let it finish, then fail the request
      ple_->ready_set(2);
      cudaStreamSynchronize(fast_->s);
      try {
        ple_->clear_decode_err(fast_->s);  // review 2 (C4): the released graph set bits 1 / 16; the next cycle of any slot must not read them
      } catch (...) {
      }
    }
    throw;
  }
}

// Stage 2 (early staging): after the verify graph and after every chain step a copy of the device SpecDev lands in a pinned slot with an event. The
// host polls the events while the graphs still run; every slot reveals the next cycle's pending token and the drafts produced so far, and the reads
// of their rows start (into the LRU), so the staging at the top of the next cycle finds them cached or in flight. It only prefetches: the staging
// recomputes every id from the synchronised state, a stalled loop ends with the stream.
void Engine::ple_early_issue(const SpecDev* dev, int slot, cudaStream_t s) {
  if (!plh_ || !plh_->early || slot < 0 || slot >= 8) return;
  CUDA_CHECK(cudaMemcpyAsync(&plh_->early[slot], dev, sizeof(SpecDev), cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaEventRecord(plh_->ev[slot], s));
  plh_->early_issued = slot + 1;
}

void Engine::ple_early_poll(int Kt) {
  if (!plh_ || !plh_->early) return;
  const auto t0 = clk::now();
  PleHost& H = *plh_;
  PleW& p = w_.ple;
  const int slots = H.early_issued;
  const int want = std::min(Kt + 1, PleStage::kRowsPerSeq);  // rows 0 .. Kt of the next cycle
  int next_slot = 0, next_row = 0;
  uint64_t rows = 0;
  int64_t ids[16];
  while (next_slot < slots && next_row < want) {
    if (cudaEventQuery(H.ev[next_slot]) == cudaSuccess) {
      const SpecDev& e = H.early[next_slot];
      int64_t seq[3 + 8];
      seq[0] = e.ple_ctx[0];
      seq[1] = e.ple_ctx[1];
      seq[2] = e.tok;
      const int nd = std::max(0, std::min(std::min(e.n_prod, 8), 8));
      for (int k = 0; k < nd; ++k) seq[3 + k] = e.draft[k];
      const int avail = std::min(1 + nd, want);
      for (; next_row < avail; ++next_row) {  // row r: token seq[2 + r], context {seq[r], seq[r + 1]}
        const int r = next_row;
        const int32_t tok = (int32_t)seq[2 + r];
        int64_t ctx[2] = {seq[r], seq[r + 1]};
        dgxi::ngram_q4m::hash_ids(&tok, 1, ctx, c_.eos, p.mult.data(), p.sizes.data(), p.offsets.data(), ids);
        ple_->store().prefetch(ids, 16);
        ++rows;
      }
      ++next_slot;
      continue;
    }
    if (cudaStreamQuery(fast_->s) != cudaErrorNotReady) break;  // finished (or failed: the sync that follows reports it)
    std::this_thread::yield();
  }
  H.early_issued = 0;
  ple_->c_early_loops.fetch_add(1, std::memory_order_relaxed);
  ple_->c_early_rows.fetch_add(rows, std::memory_order_relaxed);
  ple_->c_early_ns.fetch_add(ns_since(t0), std::memory_order_relaxed);
}

// ---- prefill ------------------------------------------------------------------------------------------------------------------
// ids [T][16] of the chunk of `toks` whose two predecessors are ctx (the host hash; Engine::pf_ple computes the ids it uses itself, the two agree
// when the prefill is contiguous, which the hit counter shows)
static void chunk_ids(const std::vector<int64_t>& toks, size_t from, int n, const int64_t ctx_in[2], int64_t eos, const PleW& p, std::vector<int64_t>& out) {
  std::vector<int32_t> t32((size_t)n);
  for (int i = 0; i < n; ++i) t32[i] = (int32_t)toks[from + i];
  int64_t ctx[2] = {ctx_in[0], ctx_in[1]};
  out.resize((size_t)n * 16);
  dgxi::ngram_q4m::hash_ids(t32.data(), n, ctx, eos, p.mult.data(), p.sizes.data(), p.offsets.data(), out.data());
}

void Engine::ple_pf_ensure(int rows) {
  const int64_t cap = (int64_t)rows * 16;
  if (ple_->pf[0].cap >= cap && ple_->pf[1].cap >= cap) return;
  ple_pf_reset();
  CUDA_CHECK(cudaDeviceSynchronize());
  const int64_t c = std::max<int64_t>(cap, 1024 * 16);
  ple_->alloc(ple_->pf[0], c);
  ple_->alloc(ple_->pf[1], c);
}

void Engine::ple_pf_reset() {
  if (!plh_) return;
  while (!plh_->q.empty()) {
    if (plh_->q.front().job) ple_->wait_job(plh_->q.front().job, false);
    plh_->q.pop_front();
  }
}

// Starts the sidecar reads of a chunk (the first chunk of a prefill: its rows are awaited at the PLE layer, after the embedding and layer 0
// have overlapped them)
void Engine::ple_pf_prefetch(const std::vector<int64_t>& toks, size_t from, int n, const int64_t ctx[2]) {
  if (!ple_ || n <= 0) return;
  std::vector<int64_t> ids;
  chunk_ids(toks, from, n, ctx, c_.eos, w_.ple, ids);
  ple_->store().prefetch(ids.data(), ids.size());
}

// Chunk `from..from+n` of toks (context ctx = the two tokens before it) is gathered by the staging worker while the GPU computes the chunk before it:
// reads start now, the rows land in a pinned buffer, and pf_ple finds them ready (a "hit"). At most two chunks wait.
void Engine::ple_pf_ahead(const std::vector<int64_t>& toks, size_t from, int n, const int64_t ctx[2]) {
  if (!ple_ || n <= 0 || !plh_) return;
  PleHost& H = *plh_;
  if (H.q.size() >= 2) return;
  ple_pf_ensure(n);
  std::vector<int64_t> ids;
  chunk_ids(toks, from, n, ctx, c_.eos, w_.ple, ids);
  ple_->store().prefetch(ids.data(), ids.size());
  PleHost::Prep pr;
  pr.buf = H.q.empty() ? 1 - H.last_used : 1 - H.q.back().buf;  // never the buffer of a chunk still waiting
  pr.T = n;
  pr.ids = ids;
  pr.job = ple_->submit_gather(ple_->pf[pr.buf], std::move(ids));
  H.q.push_back(std::move(pr));
}

// Reader of the prefill chunk (Engine::pf_ple): stages gid [T][16] into a pf buffer (ready if staged ahead), uploads it on the default stream (the
// prefill's) and runs the lookup. In shadow mode the table is resident and the staged copy is only compared.
void Engine::ple_pf_lookup(const std::vector<int64_t>& gid, const int64_t* gid_dev, int T, bf16* out) {
  const auto t0 = clk::now();
  PleW& p = w_.ple;
  PleHost& H = *plh_;
  ple_pf_ensure(T);
  int b;
  if (!H.q.empty() && H.q.front().T == T && H.q.front().ids == gid) {
    PleHost::Prep pr = std::move(H.q.front());
    H.q.pop_front();
    ple_->wait_job(pr.job, true);  // rethrows a sidecar error of the worker
    b = pr.buf;
    ple_->c_pf_hit.fetch_add(1, std::memory_order_relaxed);
  } else {  // not staged ahead (the first chunk of a prefill, or the ids differ): read it now, into a buffer no queued chunk uses
    if (H.q.size() >= 2) ple_pf_reset();
    b = H.q.empty() ? 1 - H.last_used : 1 - H.q.front().buf;
    ple_->gather(ple_->pf[b], gid.data(), (int64_t)T * 16);
    ple_->c_pf_miss.fetch_add(1, std::memory_order_relaxed);
  }
  H.last_used = b;
  ple_->upload(ple_->pf[b], (int64_t)T * 16, 0, 0);
  ple_->c_pf.fetch_add(1, std::memory_order_relaxed);
  if (ple_->shadow()) {
    ple_shadow_cmp(p.rows.as<uint8_t>(), static_cast<const uint8_t*>(ple_->pf[b].drec.ptr), static_cast<const int64_t*>(ple_->pf[b].dtag.ptr), gid_dev,
                   T * 16, ple_->cnt_dev(), ple_->err_dev_pf(), 0, p.R);
    ple_lookup(p.rows.as<uint8_t>(), gid_dev, T * 16, p.scale, out);
  } else {
    ple_lookup_staged(ple_->dev(ple_->pf[b]), gid_dev, T * 16, p.scale, out, 0);
  }
  const uint64_t dt = ns_since(t0);
  ple_->note_stage(dt, (uint64_t)T * 16);
  ple_->note_stage_kind(2, dt);
}

// prefill(): called before chunk [c0, c0 + n) of `ids` runs. ple_ctx_ is the PLE context before ids[c0] (pf_ple of the previous chunk advanced it).
void Engine::ple_pf_chunk_begin(const std::vector<int64_t>& ids, size_t c0, int n, int CH) {
  if (!ple_ || !plh_) return;
  if (plh_->q.empty()) ple_pf_prefetch(ids, c0, n, ple_ctx_);  // not staged ahead: its reads start now and are awaited at the PLE layer
  const size_t nx = c0 + (size_t)n;
  if (nx < ids.size()) {
    const int m = (int)std::min<size_t>((size_t)CH, ids.size() - nx);
    const int64_t cx[2] = {n >= 2 ? ids[nx - 2] : ple_ctx_[1], ids[nx - 1]};  // the two tokens before the next chunk
    ple_pf_ahead(ids, nx, m, cx);
  }
}

// ---- reference path ---------------------------------------------------------------------------------------------------------
// Engine::ple: host ids, any T. The rows are staged in sub-chunks through the reference staging buffer; each sub-chunk's lookup runs before the next
// one's upload (stream order), the pinned arrays are guarded by the buffer's event.
void Engine::ple_ref_lookup(const std::vector<int64_t>& gid, const int64_t* gid_dev, int T, bf16* out) {
  PleW& p = w_.ple;
  const int64_t Cr = ple_->ref_rows();
  for (int64_t off = 0; off < T; off += Cr) {
    const int64_t n = std::min<int64_t>(Cr, T - off);
    const auto t0 = clk::now();
    ple_->gather(ple_->ref, gid.data() + off * 16, n * 16);
    ple_->upload(ple_->ref, n * 16, 0, 0);
    ple_->c_ref.fetch_add(1, std::memory_order_relaxed);
    if (ple_->shadow()) {
      ple_shadow_cmp(p.rows.as<uint8_t>(), static_cast<const uint8_t*>(ple_->ref.drec.ptr), static_cast<const int64_t*>(ple_->ref.dtag.ptr),
                     gid_dev + off * 16, (int)(n * 16), ple_->cnt_dev(), ple_->err_dev_pf(), 0, p.R);
      ple_lookup(p.rows.as<uint8_t>(), gid_dev + off * 16, (int)(n * 16), p.scale, out + (size_t)off * 16 * 128);
    } else {
      ple_lookup_staged(ple_->dev(ple_->ref), gid_dev + off * 16, (int)(n * 16), p.scale, out + (size_t)off * 16 * 128, 0);
    }
    ple_->note_stage(ns_since(t0), (uint64_t)n * 16);
  }
}

}  // namespace q4m
