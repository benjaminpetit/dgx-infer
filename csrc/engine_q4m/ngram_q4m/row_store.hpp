#pragma once
// RowStore: random reads of PLE table rows from the Qwen4 sidecar.
// O_DIRECT pread thread pool (queue depth = threads), de-duplicated requests, a bounded host LRU, a CRC check on every row
// read from disk, and clear errors. No CUDA: the engine passes a destination (pinned staging memory) per call.
//
//   fetch(ids, n, dst, stride, background)  blocking; background = true (prefill read-ahead gathers) queues behind every foreground fetch (q10 H4); dst + i * stride receives the 128 B row of ids[i] (FP8 E4M3 bytes); every page read from disk
//                                is checked (page CRC and row CRC); throws RowStoreError on any failure and never returns wrong rows
//   prefetch(ids, n)             starts the reads of the rows that are not cached (into the LRU), returns at once; errors are
//                                not reported (a later fetch of such a row repeats the read and reports them)
// Thread-safe: any thread may call both at any time.
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "engine_q4m/ngram_q4m/ngram_format.hpp"

namespace dgxi::ngram_q4m {

struct RowStoreError : std::runtime_error {
  enum Kind { Open, Io, ShortRead, Crc, Range, Timeout, Closed } kind;
  int64_t row;
  RowStoreError(Kind k, int64_t r, const std::string& m) : std::runtime_error(m), kind(k), row(r) {}
};

struct RowStoreOptions {
  std::string path;
  int threads = 48;                  // 1..256; 32-64 recommended
  size_t lru_bytes = 128u << 20;     // total host memory of the LRU (192 B per row are accounted)
  bool direct = true;                // O_DIRECT (F_NOCACHE on macOS); false only for tests on tmpfs
  int timeout_ms = 30000;            // a fetch waits at most this long for the reads (RowStoreError::Timeout)
  std::string expect_identity_hex;   // non-empty: refuse a sidecar built from another checkpoint
  int spin_us = 300;                 // a fetch polls this long for its reads before it sleeps on the condition variable
  bool require_verified = true;      // refuse a sidecar whose header does not record a full verification (kFlagVerified)
  // test hooks
  std::function<ssize_t(int fd, void* buf, size_t n, int64_t off)> pread_fn;
};

// Opens the sidecar the way the RowStore will (O_DIRECT included), reads and checks its header (magic, CRC, size, complete, verified,
// identity) and returns it; throws RowStoreError(Open) with a clear message. The engine calls it BEFORE loading any weights.
SidecarHeader probe_sidecar(const RowStoreOptions& o);

struct RowStoreStats {
  uint64_t fetches = 0, rows_requested = 0, rows_unique = 0, lru_hits = 0, joined = 0, reads = 0, bytes_read = 0;
  uint64_t prefetch_calls = 0, prefetch_rows = 0, evictions = 0;
  uint64_t err_io = 0, err_short = 0, err_crc = 0, err_timeout = 0;
  uint64_t read_ns = 0, wait_ns = 0, fetch_ns = 0;  // summed over reads (all threads) / fetch waits / whole fetch calls
  uint64_t max_fetch_ns = 0;
  uint64_t lru_rows = 0, lru_capacity = 0;
};

class RowStore {
 public:
  explicit RowStore(RowStoreOptions o);  // throws RowStoreError(Open) / SidecarError
  ~RowStore();
  RowStore(const RowStore&) = delete;
  RowStore& operator=(const RowStore&) = delete;

  const SidecarHeader& header() const { return hdr_; }
  uint64_t rows() const { return hdr_.rows; }
  void fetch(const int64_t* ids, size_t n, uint8_t* dst, size_t stride = kRowBytes, bool background = false);
  void prefetch(const int64_t* ids, size_t n);
  // Stops the workers and waits at most `ms` (< 0: forever) for them to leave a pread. True when every thread was joined. When it is
  // false the object must be leaked (a stuck thread still uses it): the destructor would block like the old join did.
  bool shutdown(int ms);
  RowStoreStats stats() const;
  void reset_stats();
  void clear_lru();
  size_t host_bytes() const;  // LRU + per-thread buffers (what the memory check accounts)
  size_t lru_capacity_rows() const { return cap_; }

 private:
  struct Request;
  struct Pending {
    uint8_t rec[kRowBytes];
    bool done = false, ok = false;
    std::shared_ptr<RowStoreError> err;
    std::vector<std::shared_ptr<Request>> waiters;  // guarded by mu_
  };
  struct Request {
    std::mutex m;
    std::condition_variable cv;
    size_t remaining = 0;
    std::shared_ptr<RowStoreError> err;
  };
  struct Item {
    int64_t id;
    std::shared_ptr<Pending> p;
  };
  struct Slot {
    int64_t id = -1;
    uint32_t prev = 0, next = 0;
    uint8_t rec[kRowBytes];
  };
  struct AStats {
    std::atomic<uint64_t> fetches{0}, rows_requested{0}, rows_unique{0}, lru_hits{0}, joined{0}, reads{0}, bytes_read{0},
        prefetch_calls{0}, prefetch_rows{0}, evictions{0}, err_io{0}, err_short{0}, err_crc{0}, err_timeout{0}, read_ns{0},
        wait_ns{0}, fetch_ns{0}, max_fetch_ns{0};
  };

  void worker();
  bool read_item(int64_t id, uint8_t* page, uint8_t* out, std::shared_ptr<RowStoreError>& err);
  void submit(std::vector<Item>& items, bool background);
  // Marks the items failed (error e), removes them from the in-flight table and wakes their waiters: nothing that was registered in
  // inflight_ may stay behind without a reader (q10 H5.3 / H5.4).
  void fail_items(std::vector<Item>& items, const std::shared_ptr<RowStoreError>& e);
  void lru_unlink(uint32_t s);
  void lru_front(uint32_t s);
  bool lru_get(int64_t id, uint8_t* out);  // mu_ held; touches
  void lru_put(int64_t id, const uint8_t* rec);  // mu_ held

  RowStoreOptions o_;
  SidecarHeader hdr_;
  int fd_ = -1;
  mutable std::mutex mu_;  // LRU, in-flight table, Pending / Request bookkeeping
  std::unordered_map<int64_t, uint32_t> map_;
  std::unordered_map<int64_t, std::shared_ptr<Pending>> inflight_;
  std::vector<Slot> slots_;  // slot 0 is the circular list's sentinel: slots_[0].next = most recent, .prev = least recent
  std::vector<uint32_t> free_;
  size_t cap_ = 0;
  std::mutex qm_;
  std::condition_variable qcv_;
  std::deque<std::vector<Item>> q_;    // background jobs (prefetch / read-ahead)
  std::deque<std::vector<Item>> qhi_;  // foreground jobs (a decode step's fetch): taken first (q10 H4)
  std::mutex sd_m_;                     // serialises shutdown(); joined_ and fd_ are touched only under it
  bool quit_ = false;
  size_t exited_ = 0;  // workers that returned (qm_)
  std::condition_variable exit_cv_;
  bool joined_ = false;
  std::vector<std::thread> th_;
  AStats st_;
};

}  // namespace dgxi::ngram_q4m
