#include <system_error>
#include "engine_q4m/ngram_q4m/row_store.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>

namespace dgxi::ngram_q4m {
namespace {
using clk = std::chrono::steady_clock;
uint64_t ns_since(clk::time_point t) { return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now() - t).count(); }
constexpr size_t kLruRowAccount = 192;  // payload 128 + slot links 16 + hash-map node about 48
std::string row_str(int64_t r) { return "row " + std::to_string(r); }

struct AlignedBuf {
  uint8_t* p = nullptr;
  AlignedBuf() {
    if (posix_memalign(reinterpret_cast<void**>(&p), 4096, kPage) != 0) throw std::bad_alloc();
  }
  ~AlignedBuf() { std::free(p); }
};
}  // namespace

namespace {
std::string direct_hint(int e, bool direct) {
  if (e == EINVAL && direct)
    return " (O_DIRECT failed: the filesystem of the sidecar does not support it; use a local ext4 / xfs disk bind-mounted into the container, "
           "not tmpfs / overlayfs / a network or FUSE mount)";
  return "";
}

// Opens `path`, reads and validates the header. On success returns the open fd (the caller closes it), else throws with fd closed.
int open_checked(const RowStoreOptions& o, SidecarHeader& hdr) {
  int flags = O_RDONLY | O_CLOEXEC;
#ifdef O_DIRECT
  if (o.direct) flags |= O_DIRECT;
#endif
  const int fd = ::open(o.path.c_str(), flags);
  if (fd < 0) {
    const int e = errno;
    std::string m = "cannot open the PLE sidecar " + o.path + ": " + std::strerror(e);
    if (e == ENOENT) m += " (build it with ngram_sidecar_q4m build; inside a container the directory must be bind-mounted)";
    m += direct_hint(e, o.direct);
    throw RowStoreError(RowStoreError::Open, -1, m);
  }
#if !defined(O_DIRECT) && defined(F_NOCACHE)
  if (o.direct) ::fcntl(fd, F_NOCACHE, 1);
#endif
  try {
    AlignedBuf hb;
    size_t got = 0;
    while (got < kHeaderBytes) {
      const ssize_t r = ::pread(fd, hb.p + got, kHeaderBytes - got, (off_t)got);
      if (r < 0 && errno == EINTR) continue;
      if (r < 0) {
        const int e = errno;
        throw RowStoreError(RowStoreError::Open, -1, std::string("cannot read the sidecar header of ") + o.path + ": " + std::strerror(e) + direct_hint(e, o.direct));
      }
      if (r == 0) throw RowStoreError(RowStoreError::Open, -1, "the PLE sidecar " + o.path + " is shorter than its header");
      got += (size_t)r;
    }
    try {
      hdr = header_decode(hb.p);
    } catch (const SidecarError& e) {
      throw RowStoreError(RowStoreError::Open, -1, std::string(e.what()) + " (" + o.path + ")");
    }
    if (!(hdr.flags & kFlagComplete)) throw RowStoreError(RowStoreError::Open, -1, "the PLE sidecar " + o.path + " is marked incomplete (an interrupted build?)");
    if (o.require_verified && !(hdr.flags & kFlagVerified))
      throw RowStoreError(RowStoreError::Open, -1,
                          "the PLE sidecar " + o.path + " has no recorded full verification; run: ngram_sidecar_q4m stamp --sidecar " + o.path +
                              " --model <checkpoint dir>   (or rebuild it)");
    struct stat st;
    if (::fstat(fd, &st) != 0) throw RowStoreError(RowStoreError::Open, -1, std::string("fstat: ") + std::strerror(errno));
    if ((uint64_t)st.st_size != hdr.file_size)
      throw RowStoreError(RowStoreError::Open, -1,
                          "the PLE sidecar has " + std::to_string(st.st_size) + " bytes, its header says " +
                              std::to_string(hdr.file_size) + " (truncated, replaced or still being written)");
    if (!o.expect_identity_hex.empty() && hex(hdr.identity, 32) != o.expect_identity_hex)
      throw RowStoreError(RowStoreError::Open, -1,
                          "the PLE sidecar was built from a different checkpoint (identity " + hex(hdr.identity, 8) +
                              "... vs " + o.expect_identity_hex.substr(0, 16) + "...); rebuild it with ngram_sidecar_q4m build, or stamp it if it is the same");
    // one real O_DIRECT data read: a filesystem that opens but then refuses direct reads must fail here, not in the first request
    AlignedBuf pg;
    ssize_t r;
    do {
      r = ::pread(fd, pg.p, kPage, (off_t)hdr.data_offset);
    } while (r < 0 && errno == EINTR);  // q10 M5
    if (r < 0) {
      const int e = errno;
      throw RowStoreError(RowStoreError::Open, -1, std::string("cannot read the first data page of ") + o.path + ": " + std::strerror(e) + direct_hint(e, o.direct));
    }
    if ((size_t)r < kPage) throw RowStoreError(RowStoreError::Open, -1, "the PLE sidecar " + o.path + " is shorter than its header says");
  } catch (...) {
    ::close(fd);
    throw;
  }
  return fd;
}
}  // namespace

SidecarHeader probe_sidecar(const RowStoreOptions& o) {
  SidecarHeader h;
  ::close(open_checked(o, h));
  return h;
}

RowStore::RowStore(RowStoreOptions o) : o_(std::move(o)) {
  if (o_.threads < 1 || o_.threads > 256) throw RowStoreError(RowStoreError::Open, -1, "ngram threads must be in 1..256");
  fd_ = open_checked(o_, hdr_);
  cap_ = std::max<size_t>(1024, o_.lru_bytes / kLruRowAccount);
  slots_.assign(cap_ + 1, Slot{});  // touches the memory: it counts in MemAvailable from the start
  slots_[0].prev = slots_[0].next = 0;
  free_.reserve(cap_);
  for (uint32_t i = (uint32_t)cap_; i >= 1; --i) free_.push_back(i);
  map_.reserve(cap_);
  // q10 H5.2: a failed thread creation (EAGAIN against pids.max) or allocation must not leave joinable std::threads to be destroyed
  // (std::terminate) or the descriptor open
  try {
    th_.reserve((size_t)o_.threads);
    for (int i = 0; i < o_.threads; ++i) th_.emplace_back([this] { worker(); });
  } catch (const std::exception& e) {
    const size_t started = th_.size();
    {
      std::lock_guard<std::mutex> lk(qm_);
      quit_ = true;
    }
    qcv_.notify_all();
    for (auto& t : th_) t.join();
    th_.clear();
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
    throw RowStoreError(RowStoreError::Open, -1,
                        std::string("cannot start the sidecar reader threads (started ") + std::to_string(started) + " of " +
                            std::to_string(o_.threads) + "): " + e.what() + " (a container pids limit? lower --ngram-threads)");
  }
}

bool RowStore::shutdown(int ms) {
  std::lock_guard<std::mutex> sd(sd_m_);  // q10 H5.4: joined_ / fd_ were mutated outside any lock
  std::vector<std::vector<Item>> dropped;
  {
    std::lock_guard<std::mutex> lk(qm_);
    quit_ = true;
    for (auto& j : q_) dropped.push_back(std::move(j));
    for (auto& j : qhi_) dropped.push_back(std::move(j));
    q_.clear();
    qhi_.clear();
  }
  qcv_.notify_all();
  // queued jobs no worker will ever take: their waiters get RowStoreError::Closed now instead of a 30 s timeout
  if (!dropped.empty()) {
    auto e = std::make_shared<RowStoreError>(RowStoreError::Closed, -1, "the row store was closed while the read was queued");
    for (auto& j : dropped) fail_items(j, e);
  }
  if (joined_) return true;
  {
    std::unique_lock<std::mutex> lk(qm_);
    const auto done = [&] { return exited_ == th_.size(); };
    if (ms < 0) exit_cv_.wait(lk, done);
    else if (!exit_cv_.wait_for(lk, std::chrono::milliseconds(ms), done)) return false;
  }
  for (auto& t : th_) t.join();
  joined_ = true;
  if (fd_ >= 0) ::close(fd_);
  fd_ = -1;
  return true;
}

void RowStore::fail_items(std::vector<Item>& items, const std::shared_ptr<RowStoreError>& e) {
  std::lock_guard<std::mutex> lk(mu_);
  for (auto& it : items) {
    Pending& p = *it.p;
    if (p.done) continue;
    p.err = e;
    p.done = true;
    auto f = inflight_.find(it.id);
    if (f != inflight_.end() && f->second == it.p) inflight_.erase(f);
    for (auto& w : p.waiters) {
      std::lock_guard<std::mutex> wl(w->m);
      if (!w->err) w->err = e;
      w->cv.notify_all();
    }
    p.waiters.clear();
  }
}

RowStore::~RowStore() { shutdown(-1); }

size_t RowStore::host_bytes() const {
  return (cap_ + 1) * sizeof(Slot) + cap_ * 48 + (size_t)o_.threads * (kPage + 256);
}

// ---------------------------------------------------------------- LRU (mu_ held)
void RowStore::lru_unlink(uint32_t s) {
  slots_[slots_[s].prev].next = slots_[s].next;
  slots_[slots_[s].next].prev = slots_[s].prev;
}
void RowStore::lru_front(uint32_t s) {
  const uint32_t h = slots_[0].next;
  slots_[s].prev = 0;
  slots_[s].next = h;
  slots_[h].prev = s;
  slots_[0].next = s;
}
bool RowStore::lru_get(int64_t id, uint8_t* out) {
  auto it = map_.find(id);
  if (it == map_.end()) return false;
  const uint32_t s = it->second;
  lru_unlink(s);
  lru_front(s);
  if (out) std::memcpy(out, slots_[s].rec, kRowBytes);
  return true;
}
void RowStore::lru_put(int64_t id, const uint8_t* rec) {
  auto it = map_.find(id);
  if (it != map_.end()) {
    lru_unlink(it->second);
    lru_front(it->second);
    return;
  }
  uint32_t s;
  if (!free_.empty()) {
    s = free_.back();
    free_.pop_back();
  } else {
    s = slots_[0].prev;  // least recently used
    map_.erase(slots_[s].id);
    lru_unlink(s);
    st_.evictions.fetch_add(1, std::memory_order_relaxed);
  }
  slots_[s].id = id;
  std::memcpy(slots_[s].rec, rec, kRowBytes);
  try {
    map_.emplace(id, s);
  } catch (...) {  // review 4 (H15): bad_alloc must not leak the slot
    free_.push_back(s);
    throw;
  }
  lru_front(s);
}

void RowStore::clear_lru() {
  std::lock_guard<std::mutex> lk(mu_);
  map_.clear();
  free_.clear();
  for (uint32_t i = (uint32_t)cap_; i >= 1; --i) free_.push_back(i);
  slots_[0].prev = slots_[0].next = 0;
}

// ---------------------------------------------------------------- reads
bool RowStore::read_item(int64_t id, uint8_t* page, uint8_t* out, std::shared_ptr<RowStoreError>& err) {
  const auto t0 = clk::now();
  const uint64_t off = row_page_offset(hdr_, (uint64_t)id);
  size_t got = 0;
  while (got < kPage) {
    const ssize_t r = o_.pread_fn ? o_.pread_fn(fd_, page + got, kPage - got, (int64_t)(off + got))
                                  : ::pread(fd_, page + got, kPage - got, (off_t)(off + got));
    if (r < 0) {
      const int e_no = errno;  // review 4 (H15): saved before anything allocates; std::strerror is not thread-safe (up to 256 readers)
      if (e_no == EINTR) continue;
      st_.err_io.fetch_add(1, std::memory_order_relaxed);
      err = std::make_shared<RowStoreError>(RowStoreError::Io, id,
                                            "PLE sidecar I/O error reading " + row_str(id) + " at offset " + std::to_string(off) + ": " +
                                                std::generic_category().message(e_no) + direct_hint(e_no, o_.direct));
      return false;
    }
    if (r == 0) break;
    got += (size_t)r;
    if (o_.direct && !o_.pread_fn && (got & 511) != 0) break;  // q10 M5: a non-block-aligned partial O_DIRECT read (EOF) cannot be continued: EINVAL
  }
  if (got < kPage) {
    st_.err_short.fetch_add(1, std::memory_order_relaxed);
    err = std::make_shared<RowStoreError>(RowStoreError::ShortRead, id,
                                          "PLE sidecar short read for " + row_str(id) + " at offset " + std::to_string(off) +
                                              ": got " + std::to_string(got) + " of " + std::to_string(kPage) +
                                              " bytes (file truncated?)");
    return false;
  }
  uint32_t g = 0, w = 0;
  if (!page_verify(row_page((uint64_t)id), page, &g, &w) || !row_verify((uint64_t)id, page, &g, &w)) {
    st_.err_crc.fetch_add(1, std::memory_order_relaxed);
    err = std::make_shared<RowStoreError>(RowStoreError::Crc, id,
                                          "PLE sidecar CRC mismatch for " + row_str(id) + " (stored " + std::to_string(w) +
                                              ", computed " + std::to_string(g) +
                                              "): corrupt sidecar, run ngram_sidecar_q4m verify and rebuild");
    return false;
  }
  std::memcpy(out, page + row_slot_offset((uint64_t)id), kRowBytes);
  st_.reads.fetch_add(1, std::memory_order_relaxed);
  st_.bytes_read.fetch_add(kPage, std::memory_order_relaxed);
  st_.read_ns.fetch_add(ns_since(t0), std::memory_order_relaxed);
  return true;
}

void RowStore::worker() {
  std::unique_ptr<AlignedBuf> buf;
  try {
    buf = std::make_unique<AlignedBuf>();
  } catch (...) {  // q10 M5: bad_alloc must not terminate the process; this worker simply does not serve (the others do; none: fetches time out)
    std::lock_guard<std::mutex> lk(qm_);
    ++exited_;
    exit_cv_.notify_all();
    return;
  }
  for (;;) {
    std::vector<Item> job;
    {
      std::unique_lock<std::mutex> lk(qm_);
      qcv_.wait(lk, [&] { return quit_ || !qhi_.empty() || !q_.empty(); });
      if (quit_) {  // pending jobs were failed by shutdown()
        ++exited_;
        exit_cv_.notify_all();
        return;
      }
      std::deque<std::vector<Item>>& q = !qhi_.empty() ? qhi_ : q_;  // foreground first (q10 H4)
      job = std::move(q.front());
      q.pop_front();
    }
    try {
      std::vector<uint8_t> recs(job.size() * kRowBytes);
      std::vector<std::shared_ptr<RowStoreError>> errs(job.size());
      std::vector<char> ok(job.size(), 0);
      for (size_t i = 0; i < job.size(); ++i) ok[i] = read_item(job[i].id, buf->p, recs.data() + i * kRowBytes, errs[i]);
      std::lock_guard<std::mutex> lk(mu_);
      for (size_t i = 0; i < job.size(); ++i) {
        Pending& p = *job[i].p;
        if (ok[i]) {
          std::memcpy(p.rec, recs.data() + i * kRowBytes, kRowBytes);
          p.ok = true;
          lru_put(job[i].id, p.rec);
        } else {
          p.err = errs[i];
        }
        p.done = true;
        auto it = inflight_.find(job[i].id);
        if (it != inflight_.end() && it->second == job[i].p) inflight_.erase(it);
        for (auto& w : p.waiters) {
          std::lock_guard<std::mutex> wl(w->m);
          if (!ok[i] && !w->err) w->err = errs[i];
          if (w->remaining > 0) --w->remaining;
          if (w->remaining == 0 || w->err) w->cv.notify_all();
        }
        p.waiters.clear();
      }
    } catch (const std::exception& ex) {  // q10 M5: e.g. bad_alloc: the job's readers get an error instead of a std::terminate
      auto e = std::make_shared<RowStoreError>(RowStoreError::Io, job.empty() ? -1 : job[0].id, std::string("PLE sidecar reader failed: ") + ex.what());
      fail_items(job, e);
    }
  }
}

void RowStore::submit(std::vector<Item>& items, bool background) {
  if (items.empty()) return;
  // jobs of up to 32 rows, but small requests are spread over the pool (queue depth = rows)
  const size_t per = std::max<size_t>(1, std::min<size_t>(32, (items.size() + (size_t)o_.threads - 1) / (size_t)o_.threads));
  size_t jobs = 0;
  bool closed = false;
  try {
    std::lock_guard<std::mutex> lk(qm_);
    if (quit_) {
      closed = true;  // q10 H5.4: shutdown() already drained the queues: nobody would read these
    } else {
      auto& q = background ? q_ : qhi_;
      for (size_t i = 0; i < items.size(); i += per) {
        std::vector<Item> j(items.begin() + (long)i, items.begin() + (long)std::min(items.size(), i + per));
        q.push_back(std::move(j));
        ++jobs;
      }
    }
  } catch (const std::exception& ex) {  // bad_alloc half way: fail what was not queued (the queued jobs run normally)
    const size_t queued = jobs * per;
    std::vector<Item> rest(items.begin() + (long)std::min(items.size(), queued), items.end());
    fail_items(rest, std::make_shared<RowStoreError>(RowStoreError::Io, -1, std::string("cannot queue the sidecar reads: ") + ex.what()));
    closed = false;
  }
  if (closed) {
    fail_items(items, std::make_shared<RowStoreError>(RowStoreError::Closed, -1, "the row store is closed"));
    return;
  }
  if (jobs >= (size_t)o_.threads) qcv_.notify_all();
  else
    for (size_t i = 0; i < jobs; ++i) qcv_.notify_one();  // no thundering herd for a decode step's handful of rows
}

// ---------------------------------------------------------------- API
void RowStore::fetch(const int64_t* ids, size_t n, uint8_t* dst, size_t stride, bool background) {
  if (n == 0) return;
  const auto t0 = clk::now();
  for (size_t i = 0; i < n; ++i)
    if (ids[i] < 0 || (uint64_t)ids[i] >= hdr_.rows)
      throw RowStoreError(RowStoreError::Range, ids[i], "PLE row id " + std::to_string(ids[i]) + " is outside the table (" + std::to_string(hdr_.rows) + " rows)");
  {
    std::lock_guard<std::mutex> lk(qm_);
    if (quit_) throw RowStoreError(RowStoreError::Closed, -1, "the row store is closed");
  }
  // de-duplicate
  std::vector<uint32_t> order(n);
  std::iota(order.begin(), order.end(), 0u);
  std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return ids[a] < ids[b]; });
  std::vector<uint32_t> idx(n);
  std::vector<int64_t> uid;
  uid.reserve(n);
  for (size_t k = 0; k < n; ++k) {
    const uint32_t i = order[k];
    if (uid.empty() || uid.back() != ids[i]) uid.push_back(ids[i]);
    idx[i] = (uint32_t)uid.size() - 1;
  }
  const size_t U = uid.size();
  std::vector<uint8_t> urec(U * kRowBytes);
  std::vector<std::shared_ptr<Pending>> pend(U);
  auto req = std::make_shared<Request>();
  std::vector<Item> toread;
  uint64_t hits = 0, joined = 0;
  // planned in slices: a prefill chunk is 100 K+ rows, and the reader threads need mu_ to publish their completions
  constexpr size_t kSlice = 2048;
  try {
  for (size_t k0 = 0; k0 < U; k0 += kSlice) {
    const size_t k1 = std::min(U, k0 + kSlice);
    std::lock_guard<std::mutex> lk(mu_);
    size_t waiting = 0;
    for (size_t k = k0; k < k1; ++k) {
      if (lru_get(uid[k], urec.data() + k * kRowBytes)) {
        ++hits;
        continue;
      }
      auto it = inflight_.find(uid[k]);
      if (it != inflight_.end()) {
        pend[k] = it->second;
        ++joined;
      } else {
        auto p = std::make_shared<Pending>();
        toread.push_back(Item{uid[k], p});  // first: an entry in inflight_ must always be in toread (rollback)
        inflight_.emplace(uid[k], p);
        pend[k] = p;
      }
      pend[k]->waiters.push_back(req);
      ++waiting;
    }
    std::lock_guard<std::mutex> rl(req->m);  // completions decrement under mu_ + req->m; this slice's waiters are counted now
    req->remaining += waiting;
  }
  } catch (const std::exception& ex) {  // q10 H5.3: Pending entries already in inflight_ would never be submitted: fail them, do not leave them to hang later fetches
    fail_items(toread, std::make_shared<RowStoreError>(RowStoreError::Io, -1, std::string("cannot plan the sidecar reads: ") + ex.what()));
    throw;
  }
  submit(toread, background);
  const auto tw = clk::now();
  {
    // A decode step's last rows are on the critical path: spin briefly (a futex sleep / wake costs 50-200 us on an idle core) before sleeping.
    const auto spin_end = clk::now() + std::chrono::microseconds(o_.spin_us);
    while (clk::now() < spin_end) {
      {
        std::lock_guard<std::mutex> sl(req->m);
        if (req->remaining == 0 || req->err) break;
      }
      std::this_thread::yield();
    }
  }
  {
    std::unique_lock<std::mutex> lk(req->m);
    const bool ok = req->cv.wait_for(lk, std::chrono::milliseconds(o_.timeout_ms), [&] { return req->remaining == 0 || req->err; });
    if (req->err) {
      std::shared_ptr<RowStoreError> e = req->err;
      lk.unlock();
      st_.wait_ns.fetch_add(ns_since(tw), std::memory_order_relaxed);
      throw RowStoreError(*e);
    }
    if (!ok) {
      lk.unlock();
      st_.err_timeout.fetch_add(1, std::memory_order_relaxed);
      throw RowStoreError(RowStoreError::Timeout, -1,
                          "PLE sidecar reads did not finish within " + std::to_string(o_.timeout_ms) + " ms (stalled disk?)");
    }
  }
  st_.wait_ns.fetch_add(ns_since(tw), std::memory_order_relaxed);
  for (size_t k = 0; k < U; ++k)
    if (pend[k]) {
      if (!pend[k]->ok) throw RowStoreError(RowStoreError::Io, uid[k], "PLE row " + std::to_string(uid[k]) + " was not read");  // defensive
      std::memcpy(urec.data() + k * kRowBytes, pend[k]->rec, kRowBytes);
    }
  for (size_t i = 0; i < n; ++i) std::memcpy(dst + i * stride, urec.data() + (size_t)idx[i] * kRowBytes, kRowBytes);
  const uint64_t dt = ns_since(t0);
  st_.fetches.fetch_add(1, std::memory_order_relaxed);
  st_.rows_requested.fetch_add(n, std::memory_order_relaxed);
  st_.rows_unique.fetch_add(U, std::memory_order_relaxed);
  st_.lru_hits.fetch_add(hits, std::memory_order_relaxed);
  st_.joined.fetch_add(joined, std::memory_order_relaxed);
  st_.fetch_ns.fetch_add(dt, std::memory_order_relaxed);
  uint64_t m = st_.max_fetch_ns.load(std::memory_order_relaxed);
  while (dt > m && !st_.max_fetch_ns.compare_exchange_weak(m, dt, std::memory_order_relaxed)) {
  }
}

void RowStore::prefetch(const int64_t* ids, size_t n) {
  st_.prefetch_calls.fetch_add(1, std::memory_order_relaxed);
  st_.prefetch_rows.fetch_add(n, std::memory_order_relaxed);
  {
    std::lock_guard<std::mutex> lk(qm_);
    if (quit_) return;
  }
  std::vector<Item> toread;
  try {
  for (size_t i0 = 0; i0 < n; i0 += 2048) {
    const size_t i1 = std::min(n, i0 + 2048);
    std::lock_guard<std::mutex> lk(mu_);
    for (size_t i = i0; i < i1; ++i) {
      const int64_t id = ids[i];
      if (id < 0 || (uint64_t)id >= hdr_.rows) continue;  // a later fetch reports it
      if (lru_get(id, nullptr)) continue;
      if (inflight_.count(id)) continue;
      auto p = std::make_shared<Pending>();
      toread.push_back(Item{id, p});
      inflight_.emplace(id, p);
    }
  }
  } catch (const std::exception& ex) {
    fail_items(toread, std::make_shared<RowStoreError>(RowStoreError::Io, -1, std::string("cannot plan the sidecar reads: ") + ex.what()));
    return;  // prefetch never reports errors
  }
  submit(toread, true);
}

RowStoreStats RowStore::stats() const {
  RowStoreStats s;
  auto L = [](const std::atomic<uint64_t>& a) { return a.load(std::memory_order_relaxed); };
  s.fetches = L(st_.fetches);
  s.rows_requested = L(st_.rows_requested);
  s.rows_unique = L(st_.rows_unique);
  s.lru_hits = L(st_.lru_hits);
  s.joined = L(st_.joined);
  s.reads = L(st_.reads);
  s.bytes_read = L(st_.bytes_read);
  s.prefetch_calls = L(st_.prefetch_calls);
  s.prefetch_rows = L(st_.prefetch_rows);
  s.evictions = L(st_.evictions);
  s.err_io = L(st_.err_io);
  s.err_short = L(st_.err_short);
  s.err_crc = L(st_.err_crc);
  s.err_timeout = L(st_.err_timeout);
  s.read_ns = L(st_.read_ns);
  s.wait_ns = L(st_.wait_ns);
  s.fetch_ns = L(st_.fetch_ns);
  s.max_fetch_ns = L(st_.max_fetch_ns);
  {
    std::lock_guard<std::mutex> lk(const_cast<std::mutex&>(mu_));
    s.lru_rows = map_.size();
  }
  s.lru_capacity = cap_;
  return s;
}

void RowStore::reset_stats() {
  st_.fetches = 0;
  st_.rows_requested = 0;
  st_.rows_unique = 0;
  st_.lru_hits = 0;
  st_.joined = 0;
  st_.reads = 0;
  st_.bytes_read = 0;
  st_.prefetch_calls = 0;
  st_.prefetch_rows = 0;
  st_.evictions = 0;
  st_.err_io = 0;
  st_.err_short = 0;
  st_.err_crc = 0;
  st_.err_timeout = 0;
  st_.read_ns = 0;
  st_.wait_ns = 0;
  st_.fetch_ns = 0;
  st_.max_fetch_ns = 0;
}

}  // namespace dgxi::ngram_q4m
