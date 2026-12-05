#pragma once
// PLE n-gram offload for the qwen4_moe engine, the CUDA side (docs/qwen4_results.md "PLE n-gram table offload"): the RowStore plus the staging buffers the kernels read. A staging buffer
// ("Buf") is a pinned host array of 128 B rows + row-id tags and its device mirror at a FIXED address (the CUDA graphs capture that address); the host
// fills the pinned arrays from the RowStore, then one stream-ordered H2D copy per array updates the mirror before the graph / kernels that read it. One
// event per buffer tells the host when the previous copy out of the pinned arrays is done (stream order already protects the device side).
//
// Modes (EngineConfig.ngram_mode): 0 resident (default; none of this is reachable), 1 shadow (table resident, every reader also stages and
// compares bytes and ids with it), 2 disk (the table is not in memory; kernels read the staged rows).
// Entry layout of a staging buffer: entry t * 16 + h = head h of row t.
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "engine_q4m/fast.hpp"
#include "engine_q4m/ngram_q4m/row_store.hpp"
#include "loader/common.hpp"

namespace q4m {

constexpr int kPleRec = 128;  // bytes of a staged row (FP8 E4M3 x 128)

// Device view of a staging buffer: rec [N][128], tag [N] (the row id each entry was staged for), err (bit 0 staged tag != hashed id, bit 1 shadow:
// staged bytes != resident table, bit 2 shadow: staged tag != device-hashed id).
struct PleStageDev {
  const uint8_t* rec = nullptr;
  const int64_t* tag = nullptr;
  int32_t* err = nullptr;
  // Late staging (speculative verify rows, disk mode): rec / tag are the host-mapped pinned arrays and the kernel waits on this flag (host-mapped
  // too) until the host has filled them: 0 = not yet, 1 = ready, 2 = the host failed (the kernel sets error bit 16 and goes on). null = no wait.
  const uint32_t* ready = nullptr;
};
// err bits 8 / 16: the late-staging wait timed out / the host aborted it
// staged variants of ops_ple.cu ple_lookup (host ids, any n entries: out [n][128]) and fast_misc.cu ple_lookup_dev (one token's 16 heads, device hash;
// sd points at the 16 entries of the row); identical arithmetic
void ple_lookup_staged(const PleStageDev&, const int64_t* gid, int n, float scale, bf16* out, cudaStream_t);
void ple_lookup_dev_staged(const PleArgs&, const PleStageDev&, cudaStream_t);
// shadow mode: staged bytes vs the resident table (table may be null: ids only), tag vs the device ids (ids_dev may be null)
void ple_shadow_cmp(const uint8_t* table, const uint8_t* rec, const int64_t* tag, const int64_t* ids_dev, int n, unsigned long long* cnt, int32_t* err,
                    cudaStream_t, int64_t rows = -1);  // rows >= 0: an id outside [0, rows) counts as a byte mismatch instead of reading the table out of range (review 3, q10 M2)

struct PleStats {
  int mode = 0;  // 0 resident, 1 shadow, 2 disk
  bool early = false;
  dgxi::ngram_q4m::RowStoreStats rs;
  uint64_t t1_stages = 0, verify_stages = 0, pf_stages = 0, ref_stages = 0;  // staging calls by reader
  uint64_t entries = 0;                                                        // staged entries (rows x 16 heads)
  uint64_t stage_ns = 0, stage_ns_max = 0;     // host time in gather + upload (includes waiting for reads)
  uint64_t early_loops = 0, early_rows = 0, early_ns = 0;  // cycles with early prefetch, rows prefetched, host time
  uint64_t pf_prep_hits = 0, pf_prep_misses = 0;           // prefill chunk staged ahead / inline
  uint64_t shadow_bytes_compared = 0, shadow_byte_mismatch = 0, shadow_id_mismatch = 0, shadow_ids_compared = 0;
  uint64_t err_checks = 0, err_flagged = 0;
  // host time of one staging call (gather + upload, includes waiting for the reads), microseconds, log-bucketed (19 % resolution)
  double t1_us_p50 = 0, t1_us_p99 = 0, verify_us_p50 = 0, verify_us_p99 = 0, pf_us_p50 = 0, pf_us_p99 = 0;
  uint64_t t1_n = 0, verify_n = 0, pf_n = 0;
  uint64_t t1_ns = 0, verify_ns = 0, pf_ns = 0;  // summed host time of the staging calls by kind (mean = ns / n)
  size_t host_bytes = 0, pinned_bytes = 0, device_bytes = 0, resident_table_bytes = 0;
};

class PleStage {
 public:
  struct Buf {
    int64_t cap = 0;  // entries
    uint8_t* hrec = nullptr;
    int64_t* htag = nullptr;
    int64_t n = 0;  // entries gathered by the last gather()
    uint8_t* mrec = nullptr;  // device-visible addresses of the pinned arrays (cudaHostGetDevicePointer): the late-staging kernels read them directly
    int64_t* mtag = nullptr;
    DeviceBuffer drec, dtag;
    cudaEvent_t ev = nullptr;
    bool ev_pending = false;
    size_t pinned_bytes() const { return (size_t)cap * (kPleRec + 8); }
  };

  explicit PleStage(dgxi::ngram_q4m::RowStoreOptions ro, bool shadow);
  ~PleStage();
  PleStage(const PleStage&) = delete;
  PleStage& operator=(const PleStage&) = delete;

  dgxi::ngram_q4m::RowStore& store() { return *store_; }
  bool shadow() const { return shadow_; }
  static constexpr int kRowsPerSeq = 16;

  void alloc(Buf& b, int64_t entries);  // the device must be idle for a re-allocation (graphs hold the old address)
  void free_buf(Buf& b);
  // Host: waits for the previous upload out of this buffer, then fills entries [e0, e0 + n) with the rows of ids[0..n) (de-duplicated, from the LRU
  // or the sidecar; throws RowStoreError) and sets the tags. Thread-safe against OTHER buffers.
  void gather(Buf& b, const int64_t* ids, int64_t n, int64_t e0 = 0);
  // Enqueues the H2D copies of entries [e0, e0 + n) on stream s and records the buffer's event.
  void upload(Buf& b, int64_t n, int64_t e0, cudaStream_t s);
  // review 2 (C4): two error words. The prefill / reference lookups (stream 0) set the word at +48, the decode readers (T = 1, verify rows, shadow compares of
  // the decode path: stream f.s) the word at +0; neither side reads or clears the other's.
  PleStageDev dev(const Buf& b, int64_t e0 = 0) const {
    const bool pfb = &b == &pf[0] || &b == &pf[1] || &b == &ref;
    return PleStageDev{static_cast<const uint8_t*>(b.drec.ptr) + (size_t)e0 * kPleRec, static_cast<const int64_t*>(b.dtag.ptr) + e0, pfb ? err_dev_pf() : err_dev()};
  }
  // Late staging: the kernel reads the pinned arrays of `b` directly and waits for ready_set(1) (host, after gather); ready_set(0) arms a cycle,
  // ready_set(2) releases a waiting kernel after a failure.
  PleStageDev dev_late(const Buf& b, int64_t e0 = 0) const { return PleStageDev{b.mrec + (size_t)e0 * kPleRec, b.mtag + e0, err_dev(), d_ready_}; }
  void ready_set(uint32_t v) { __atomic_store_n(h_ready_, v, __ATOMIC_RELEASE); }
  void inject_tag(Buf& b, int64_t e0, int64_t n);  // fault-injection seam shared by upload() and the late path
  int32_t* err_dev() const { return static_cast<int32_t*>(flags_.ptr); }
  int32_t* err_dev_pf() const { return reinterpret_cast<int32_t*>(static_cast<char*>(flags_.ptr) + 48); }
  unsigned long long* cnt_dev() const { return reinterpret_cast<unsigned long long*>(static_cast<char*>(flags_.ptr) + 8); }
  // Error flag / shadow counters: enqueue the readback (before a sync the caller does anyway), then consume() after it. consume() returns the flag
  // bits, clears the device flag (stream-ordered on s) and refreshes the shadow counters in stats().
  void enqueue_readback(cudaStream_t s);
  int consume(cudaStream_t s);
  // Synchronous: waits for the whole device and returns the flag bits (clears them). which: 1 = the decode word, 2 = the prefill word, 3 = both.
  int check_blocking(int which = 3);
  void clear_decode_err(cudaStream_t s);  // review 2 (C4): after a late-staging failure the released graph may have set bits 1 / 16: they must not fail the next cycle
  static std::string flag_text(int bits);

  Buf t1, vr, ref;  // T = 1 decode step (16 entries), verify rows (8 x 16), reference path (2048 rows)
  Buf pf[2];        // prefill chunk (double buffered; grown with the chunk size)
  int64_t ref_rows() const { return ref.cap / 16; }

  // Test seam (fault injection, gates only): the NEXT upload out of the chosen buffer kind flips one bit of the first staged tag, so the kernels see a
  // staged row whose tag differs from the id they hashed. One shot. kind: 1 T=1 step, 2 verify rows, 3 prefill chunk, 4 reference path; 0 disarms.
  void inject(int kind, int skip = 0) {
    inject_skip_.store(skip);
    inject_.store(kind);
  }
  // Same for the sidecar bytes: nothing to arm here (the gate corrupts a row IN the file, restores it, and re-verifies).
  // Clears the device-side check flag (stream-ordered, no sync): a flag raised by a request that already failed must not fail the next.
  void clear_err(cudaStream_t s);

  PleStats snapshot() const;  // engine-side counters are added by Engine::ple_stats
  std::atomic<uint64_t> c_t1{0}, c_verify{0}, c_pf{0}, c_ref{0}, c_entries{0}, c_stage_ns{0}, c_stage_ns_max{0}, c_early_loops{0}, c_early_rows{0},
      c_early_ns{0}, c_pf_hit{0}, c_pf_miss{0}, c_err_checks{0}, c_err_flagged{0};
  void note_stage(uint64_t ns, uint64_t entries) {
    c_stage_ns.fetch_add(ns, std::memory_order_relaxed);
    c_entries.fetch_add(entries, std::memory_order_relaxed);
    uint64_t m = c_stage_ns_max.load(std::memory_order_relaxed);
    while (ns > m && !c_stage_ns_max.compare_exchange_weak(m, ns, std::memory_order_relaxed)) {
    }
  }
  size_t pinned_bytes() const;  // atomics (q10 H6), refreshed by alloc / free_buf
  size_t device_bytes() const;
  void refresh_bytes();
  // per-kind staging-time histograms (kind 0 T=1, 1 verify, 2 prefill / reference)
  static constexpr int kHist = 96;
  void note_stage_kind(int kind, uint64_t ns);
  void reset_counters();  // zero the counters, the histograms and the store's counters (a measurement window starts here)

  uint8_t* h_flags() { return h_flags_; }
  DeviceBuffer sh_ids;  // shadow mode: [8][16] ids the verify kernels hash on the device (compared with the staged tags)

  // The ahead worker: one thread that gathers the rows of the NEXT prefill chunk while the GPU computes the current one (the host thread that
  // launches the chunk is busy or blocked on the GPU). submit_gather returns a handle; wait_job waits for it (rethrows the worker's exception
  // when asked). stop_worker waits at most ms for the thread (false: it is stuck in a read of a dead disk; the caller must then leak the stage).
  struct Job;
  std::shared_ptr<Job> submit_gather(Buf& b, std::vector<int64_t> ids);
  void wait_job(const std::shared_ptr<Job>& j, bool rethrow);
  bool stop_worker(int ms = 5000);
  void abandon_worker();  // review 3 (q10 H5): detach a worker that did not stop and leak its state (the destructor must not destroy a joinable thread)

 private:
  std::atomic<uint64_t> hist_[3][kHist]{};
  std::atomic<uint64_t> kind_ns_[3]{};
  std::atomic<size_t> pinned_total_{128}, device_total_{64};
  std::unique_ptr<dgxi::ngram_q4m::RowStore> store_;
  bool shadow_;
  DeviceBuffer flags_;            // int32 err @0, int64 cnt[4] @8
  uint8_t* h_flags_ = nullptr;    // pinned readback of flags_ (40 B)
  std::atomic<uint64_t> sh_[4]{};  // shadow counters (host copies)
  std::atomic<int> inject_{0}, inject_skip_{0};
  struct Task;
  struct Worker;
  std::unique_ptr<Worker> wk_;
  uint32_t* h_ready_ = nullptr;        // pinned, device-mapped
  const uint32_t* d_ready_ = nullptr;  // its device address
  int kind_of(const Buf& b) const { return &b == &t1 ? 1 : &b == &vr ? 2 : (&b == &pf[0] || &b == &pf[1]) ? 3 : &b == &ref ? 4 : 0; }
};

// Stage 2 (early staging): pinned snapshots of the speculative cycle's device state (SpecDev), one after the verify graph and one after each chain step,
// so the host can start the sidecar reads of the NEXT cycle's rows while the drafter chain still runs. Plain copies, no kernel changes.
struct PleEarlySlot;

}  // namespace q4m
