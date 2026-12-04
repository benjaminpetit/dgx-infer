#pragma once
// Q7 serving (docs/qwen4_results.md "Q7 serving"): a generation Session and the Runner worker thread for the q4m engine. One worker thread runs every generation on the Engine, one at a time, FIFO; a Session is the
// token queue the worker fills and Python polls (GIL released). Generation = Q4 fast chunked prefill + Q5 speculative decoding (Engine::spec_begin /
// spec_cycle, auto-K, default draft vocabulary), exact greedy / sampled acceptance.
//
// Prefix reuse (Q8, docs/qwen4_results.md "Q8"): a multi-entry cache of light snapshots, specialised for qwen4_moe. An entry = the recurrent state (GDN conv + state, PLE history; Engine::snap_save_light, 64 MB) at a prefill chunk boundary (a
// multiple of kChunk) plus the token ids it covers; its KV rows (10 attention layers + the MTP drafter) stay in the live caches and are referenced by
// 64-row page versions. Before a request writes rows, the pages that the most valuable conversations (the protected set) still use are copied into a
// content-addressed store (copy-on-write); a restore copies the differing pages back. Snapshots are taken at the system / tools boundary (snap_at), at
// the end of every prompt and every `ckpt_every` rows during long prefills. GreedyDual-Size eviction, a byte budget. Restore == cold prefill on the same
// chunk grid: the state after a restore is the state a cold run has at that row (the KV rows, the recurrent state, the drafter rows).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "engine_q4m/engine.hpp"
#include "engine_q4m/pld_shadow.hpp"

namespace q4m {

// ---- review fixes (M1, M5): a submit that is refused because the engine cannot take work (shutting down, or latched fatal after a sticky CUDA
// error), as opposed to a request the engine rejects as invalid (std::runtime_error). bindings.cpp registers it as a RuntimeError subclass
// `EngineUnavailable`; the server maps it to 503 / 529 (retryable) and the plain RuntimeError to 400.
struct EngineUnavailable : std::runtime_error {
  using std::runtime_error::runtime_error;
};
// true for the CUDA errors that leave the context unusable (illegal address, launch failure, ECC, assert, ...): a latch, not a retry.
bool cuda_error_is_sticky(int cuda_error);
// ---- end review fixes

using clk_tp = std::chrono::steady_clock::time_point;

// Phase V: one image of a request. offset = prompt row of its first <|image_pad|>; gh x gw = the PATCH grid (even; tokens = gh * gw / 4);
// pixels = f32 [gh * gw][1536], the processor's pixel_values rows; key = 64 bits of a content hash (pixel values + grid), the image's identity in the prefix cache.
struct ImageIn {
  int offset = 0, gh = 0, gw = 0;
  uint64_t key = 0;
  std::shared_ptr<std::vector<float>> pixels;
};

struct GenRequest {
  std::vector<int32_t> prompt;  // phase V: inside the Runner the rows of an image (and the <|vision_start|> before it) hold synthetic negative ids derived
                                // from the image key and the row (vis_key_id), so that the id-keyed prefix cache tells images apart; vis_true_id maps them back
  std::vector<ImageIn> images;  // phase V (sorted by offset); empty = text only
  int max_new = 1;
  std::vector<int32_t> stop;  // <= 16 ids; a hit token is included in the output
  Engine::SamplingParams sp;
  int spec_k = -1;          // 1..7, <= 0 auto
  bool graph = true;
  bool use_cache = true;    // reuse / take prefix snapshots
  int ctl = 0;              // control job (no generation): 1 = drop every cache entry; 2 = fault injection (test seam, needs DGXI_Q4M_FAULT_INJECT=1)
  int draft_vocab = 65536;
  int logprobs = -1;        // >= 0 (<= 20): host-logits path (cold prefill + T = 1 decode, no speculation, no snapshot): each token carries its
                            // log-prob (log-softmax of the bf16 logits) and the top `logprobs` alternatives. Greedy = argmax (lowest id wins ties);
                            // sampled = host sampler (mt19937_64, distribution-equivalent to the device sampler, not bitwise)
  std::vector<int> snap_at; // prompt rows at which the server wants a snapshot (end of the system / tools block, start of the last turn); floored to kChunk
  int slot_hint = -1;       // Q9: take this slot if it is free and has room (warm-up of every slot; tests)
  bool digest = false;      // test seam: SessStats.digest = Engine::state_digest(prompt size) right after the prefill (restore vs cold, bitwise)
};
enum : int { SESS_QUEUED = 0, SESS_RUNNING = 1, SESS_DONE = 2 };
// ---- phase V: cache-key ids of image rows. kind 0 = an <|image_pad|> row (j = its index in the image), kind 1 = the <|vision_start|> before the image.
// 30 bits of a hash of (key, grid, j) per row: an entry that covers any image row also covers the <|vision_start|> row, so two different images are
// told apart by at least 60 bits.
constexpr int32_t kVisImageToken = 248056, kVisStartToken = 248053;
inline int32_t vis_key_id(uint64_t key, int gh, int gw, int j, int kind) {
  uint64_t z = key ^ (((uint64_t)(uint32_t)gh << 32) | (uint32_t)gw) * 0x9E3779B97F4A7C15ull;
  z += 0x9E3779B97F4A7C15ull * (uint64_t)(j + 2) + (uint64_t)kind;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  z ^= z >> 31;
  return (int32_t)(0x80000000u | ((uint32_t)kind << 30) | (uint32_t)(z & 0x3fffffffu));
}
inline int32_t vis_true_id(int32_t id) { return id >= 0 ? id : (((uint32_t)id >> 30) & 1u) ? kVisStartToken : kVisImageToken; }

struct SessStats {
  int prompt_tokens = 0, completion_tokens = 0, cached_tokens = 0;
  int cache_src = 0;          // 0 cold, 2 snapshot (1, a live sequence, is not used)
  double restore_ms = 0, cache_save_ms = 0;
  size_t restore_bytes = 0, cow_bytes = 0;  // KV pages copied back by the restore / copied out for other conversations during this request
  int snaps = 0, ckpts = 0;   // snapshots taken by this request (ckpts: the periodic ones)
  int drafter = 0, drafter_end = 0;  // S4: 1 = DFlash2 drafted from the start / until the end of the request (a batched cycle gives it up), 0 = MTP
  bool has_digest = false;
  uint64_t digest[4] = {0, 0, 0, 0};  // main KV rows, drafter KV rows, GDN state, PLE history
  uint64_t df_ring_hash = 0;          // S4 (env DGXI_DF_RING_HASH, digest requests): hash of the DFlash drafter ring rows of the last 2048 prompt positions at the end of the prefill
  double queue_ms = 0, ttft_ms = 0, decode_ms = 0, prefill_ms = 0;  // ttft: dequeue -> first token pushed
  int cycles = 0, emitted = 0;  // speculative cycles and the tokens they emitted (the prefill token is not counted)
  std::string pld;              // PLD shadow aggregates (DGXI_PLD_SHADOW=1; empty otherwise), pld_shadow.hpp
  double acc[8] = {0}, tries[8] = {0};
  int hist[9] = {0};
  // ---- Q9 concurrency: where and how the request ran
  int slot = -1, peak_active = 0, solo_cycles = 0, batch_cycles = 0, prefill_chunks = 0;
  // ---- phase V: images of the prompt, images the vision tower ran for (the others lie inside the restored prefix), encode time and steps
  int images = 0, images_encoded = 0, vision_steps = 0, image_tokens = 0;
  double vision_ms = 0;
  double prefill_wait_ms = 0;  // admission -> first prefill chunk
  // review 2 (M6, H2): test seam digest after the LAST decode cycle (rows [0, prompt + emitted - 2): main KV and drafter KV rows, which do not depend on how the
  // cycles were grouped), and the slot moves of the request
  bool has_end_digest = false;
  uint64_t end_digest[4] = {0, 0, 0, 0};
  int end_rows = 0, moves = 0, start_slot = -1;
  // ---- end Q9
};

class Session {
 public:
  explicit Session(GenRequest r) : req_(std::move(r)) {}
  int poll(std::vector<int32_t>& out, int timeout_ms);  // moves new tokens out; returns the state
  void cancel() {
    cancel_.store(true);
    cv_.notify_all();
  }
  std::string finish_reason() const;  // "", "stop", "length", "cancelled", "error"
  std::string error() const;
  SessStats stats() const;
  // log-prob entries [from, size) (entry i belongs to token i; stored before the token is pushed). lp: chosen token; ids / vals: [n][N] top-N, descending
  int logprobs_n() const { return req_.logprobs; }
  int logprobs(int from, std::vector<float>& lp, std::vector<int32_t>& ids, std::vector<float>& vals) const;

 private:
  friend class Runner;
  void push(const int32_t* p, int n);
  void finish(const char* why, const std::string& err = "");
  void done();
  void push_lp(float lp, const int32_t* ids, const float* vals);
  GenRequest req_;
  uint64_t cand_gen_ = ~0ull;  // review 3 (review-2 L6): the cache generation the admission candidate below was computed for
  const void* cand_ = nullptr;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::vector<int32_t> pending_;
  std::vector<float> lp_tok_, lp_val_;
  std::vector<int32_t> lp_ids_;
  int state_ = SESS_QUEUED;
  std::string finish_, error_;
  std::atomic<bool> cancel_{false};
  SessStats stats_;
  std::chrono::steady_clock::time_point t_submit_, t_start_, t_first_, t_last_;
  bool have_first_ = false;
};

struct CacheEntryInfo {
  int rows = 0;
  size_t bytes = 0;
  double prio = 0;
  bool leaf = false, prot = false, live = false;  // live: every page is in the live caches (else the saved copies make the entry valid)
  long hits = 0;
  double age_s = 0;
};
struct CacheStats {
  int entries = 0, protected_n = 0, longest = 0;  // longest: rows of the longest entry
  size_t entry_bytes = 0, store_bytes = 0, bytes = 0, budget = 0;  // bytes = entry_bytes + store_bytes: what the budget limits
  size_t page_bytes = 0, snap_bytes = 0;
  long hits = 0, misses = 0, saves = 0, rows_saved = 0;  // rows_saved: prefill rows skipped by hits
  long evictions = 0, invalidated = 0, protect_drops = 0, skipped = 0, checkpoints = 0, verify_ok = 0, verify_fail = 0;
  long cow_pages = 0, restore_pages = 0;
  long batch_isolated = 0, inj_fired = 0;  // review 3 (M5): requests ended alone by a slot-attributed batch plan error; injected faults that fired
  long leaves_checks = 0, leaves_mismatch = 0, leaves_runs = 0;
  double leaves_ms = 0, leaves_naive_ms = 0;  // time in leaves_update (the new path) and in the all-pairs reference (checks only)
  // review fixes (M6): DGXI_Q4M_LEAVES_CHECK=1 compares leaves_update with the all-pairs reference
  size_t cow_bytes = 0, restore_bytes = 0;
  size_t entry_host_bytes = 0;  // host memory of the entries (counted in entry_bytes / bytes since review 3 L6); bytes - entry_host_bytes = device bytes
  std::vector<CacheEntryInfo> list;
};

class Runner {
 public:
  static constexpr int kChunk = 1024;  // prefill chunk (the snapshot grid)
  static constexpr size_t kPH = 1024;  // review fixes (M6): stride of the per-entry prefix hashes
  explicit Runner(Engine& e);
  ~Runner();                                      // cancels the running session and the queued ones, joins
  std::shared_ptr<Session> submit(GenRequest r);  // validates (throws std::runtime_error), enqueues
  int depth() const;                              // queued + running
  std::shared_ptr<Session> control(int op);       // 1 = drop every cache entry (a job on the worker queue)
  // ---- review fixes (M1): fatal latch. After a sticky CUDA error the worker fails every queued session, refuses new submits with EngineUnavailable and
  // never touches the device again; the server turns /health unhealthy and exits so that the container restarts.
  bool fatal() const { return fatal_.load(); }
  std::string fatal_message() const;
  // ---- end review fixes
  CacheStats cache_stats() const;
  void set_cache_budget(size_t bytes) { budget_.store(bytes); }
  void set_cache_protect(int n) { protect_n_.store(n); }      // how many of the most valuable conversations (light leaves) copy-on-write protects
  void set_cache_ckpt(int rows) { ckpt_every_.store(rows); }  // a snapshot at least this many rows after the previous one during a prefill; 0 = off
  void set_cache_verify(bool on) { verify_.store(on); }       // debug: hash the KV rows at every save, compare after every restore (about 20 ms at 128K)
  // The budget from the memory left: MemAvailable minus the 4 GiB reserve and `slack` (transient allocations), at most `cap`. Call with the cache empty.
  static size_t auto_budget(size_t slack = (size_t)2 << 30, size_t cap = (size_t)32 << 30);
  // ---- Q9 concurrency (session_conc.cpp): up to Engine::n_slots() requests are active at once (round scheduler: chunked prefill between decode rounds, batched
  // K = 1 verify when two or more sequences decode). decode_per_chunk: decode rounds run between two prefill chunks while sequences are decoding.
  void set_decode_per_chunk(int m) { dec_per_chunk_.store(std::max(0, m)); }
  // phase V: GPU time of one vision-encode step before the decoding sequences get a round (ms)
  void set_vis_budget_ms(double ms) { vis_budget_ms_.store(ms < 1 ? 1 : ms); }
  // review 2 (M2): time-based decode share: after a prefill step of t seconds the decoding sequences run rounds for at least share * t (at least
  // decode_per_chunk rounds, at most kMaxRounds). 0 = the fixed decode_per_chunk rounds only (the Q9 behaviour).
  void set_decode_share(double f) { dec_share_.store(f < 0 ? 0 : (f > 8 ? 8 : f)); }
  void set_decode_share_free(double s) { dec_free_s_.store(s < 0 ? 0 : s); }  // seconds of a prefill step that earn no extra decode time (default 0.3)
  // review 2 (H2): rows a request may need beyond its prompt before it must move or end: admission reserves prompt + min(max_new, this) + 16 rows
  void set_no_move(bool on) { no_move_.store(on); }
  // review 3 (test seam, gates only): the next `count` times the named step fails with a runtime_error. kind: "claim" (Runner::claim; arg = slot, -1 any),
  // "cow_alloc" (the page-copy allocation of cow_pages, an optional allocation), "snap_alloc" (the snapshot allocation of cache_add), "batch_slot" (the batched plan names
  // slot `arg`). Not reachable from the server.
  void inject_fault(const std::string& kind, int count, int arg);
  void set_grow_reserve(int rows) { grow_reserve_.store(std::max(64, rows)); }
  // Q9b: a not yet started prefill that fits one compute step may go before a started longer one
  std::map<std::string, double> batch_stats() const;  // review 2 (H6): the worker's copy, published under mu_ (no read of live engine counters)
  void set_pf_jump(int on) { pf_jump_.store(on); }
  // Q9b overlap (measured: no gain, off by default): a prefill step launches its layers in slices of `layers` and runs a decode round between two slices (0 = off)
  void set_pf_overlap(int layers) { overlap_.store(layers > 0); slice_.store(std::max(1, layers)); }
  // Q9b: rows computed per prefill step (multiple of kChunk, the snapshot grid is unchanged): 1024 = Q9 behaviour
  void set_compute_chunk(int rows) { cchunk_.store(std::max((int)kChunk, rows / (int)kChunk * (int)kChunk)); }
  int active() const;  // requests holding a slot
  struct SlotInfo {
    int cap = 0;
    bool busy = false;
    int rows = 0;  // prompt + generated rows of the request in it
  };
  std::vector<SlotInfo> slot_info() const;

 private:
  struct CacheEntry {
    std::vector<int32_t> toks;  // n + 1 ids: the n rows the entry covers and the next prompt id (the drafter's row n - 1 is paired with it)
    int n = 0;
    Engine::LightSnap snap;
    std::vector<uint64_t> ver;  // page versions of pages [0, n / 64)
    std::vector<uint64_t> ph;   // review fixes (M6): prefix hash of toks[0, m * kPH) for m = 0 .. toks.size() / kPH (leaves_update, no O(prompt) compares)
    uint64_t th = 0;            // hash of all of toks
    size_t host_bytes() const { return toks.size() * sizeof(int32_t) + (ver.size() + ph.size()) * sizeof(uint64_t); }  // review 3 (L6): host memory of the entry, counted in the budget
    uint64_t hash = 0, born = 0, last_use = 0;
    int slot = 0;           // Q9: the slot whose KV rows the entry's live pages are in (its home)
    uint64_t owner = 0;     // Q9: the request that took it
    double prio = 0;
    bool leaf = true;
    long hits = 0;
    clk_tp t_use;
    int np() const { return n / Engine::kPageRows; }
  };
  struct SavedRun {  // pages [p0, p0 + n) at the versions `ver`, laid out [tensor][n pages][page bytes]
    int p0 = 0, n = 0;
    std::vector<uint64_t> ver;
    DeviceBuffer buf;
  };
  enum DropWhy { kEvict, kInvalid, kProtectDrop, kReplace, kVerify, kFailed };
  void loop();
  void run_logprobs(Session& s, SessStats& cs);
  // ---- Q9 scheduler (session_conc.cpp)
  struct Act {  // an admitted request
    std::shared_ptr<Session> s;
    uint64_t id = 0;
    int slot = -1;
    enum Ph { START, PREFILL, DECODE, END } ph = START;
    int T = 0, max_new = 0, resume = 0, last_snap = 0, claim_hi = 0, ckpt_every = 0, rows_done = 0;
    int drafter = 0;  // S4: 1 = the request started with the DFlash2 drafter
    bool cache_on = false;
    int max_req = 0;  // (review 2 C2: Act::pin is gone)  // review 2 (H2): the max_new the request asked for (max_new above may be clamped to the slot)
    int moves = 0;
    int jumps = 0;  // review 3 (q10 M8): short prompts that went before this started prefill since its last step (capped: aging)
    std::vector<int> points;
    SessStats cs;  // cache fields and scheduler counters of the request, merged into the session's stats when it ends
    int emitted = 0;
    int32_t last = 0;
    clk_tp t_admit, t_start;
    std::unique_ptr<PldShadow> pld;  // PLD shadow tracker (DGXI_PLD_SHADOW=1 only; log only)
    int pld_drafter = -1, pld_rows = -1;
    float pld_ms = -1.f;  // PLD2: engine time of the last solo cycle, and whether it was a live PLD cycle
    int pld_live = 0;
    double pld_ms_prev = 0, pld_cyc_prev = 0, pld_cycs_prev = 0;
    double pld_rows_prev = 0;
  };
  void admit();                                    // queued -> active (free slot with room), control jobs, logprobs jobs
  bool admit_one(std::shared_ptr<Session> s);      // false: no slot for it now
  void start_act(Act& a);                          // cache lookup, restore, pf_start
  bool prefill_chunk(Act& a);  // true when decode rounds ran inside the step (overlap)
  void decode_round();
  void cycle_group(std::vector<Act*> live);  // review 3: one solo or batched speculative cycle for sequences with the same draft vocabulary
  void after_cycle(Act& a, std::vector<int32_t>& out);
  void finish_act(Act& a, const char* why, const std::string& err = "");
  void enter(Act& a);
  void leave(Act& a);
  bool is_pinned(const CacheEntry* c) const;
  bool rehome(CacheEntry& c);        // review 2 (H1): another slot that holds every page version of the entry becomes its home
  void sweep_invalid();              // review 2 (H1): drops the entries that are neither live at home nor saved (none is pinned between restores)
  bool try_move(Act& a);             // review 2 (H2): a sequence that reached the end of its slot continues in a bigger free slot (pages copied)
  void unqueue(const std::shared_ptr<Session>& s);
  void yield_decode();               // review 2 (M3): decode rounds of the other slots between the chunks / steps of a logprobs request
  int pick_slot(const GenRequest& r, const CacheEntry* cand, bool reserve_big) const;
  std::vector<std::unique_ptr<Act>> acts_;         // worker thread only
  std::vector<std::shared_ptr<Session>> running_s_;  // under mu_: the sessions that hold a slot (cancelled by the destructor)
  std::atomic<int> dec_per_chunk_{2};
  std::atomic<double> vis_budget_ms_{20.0};  // phase V
  void encode_images(Act& a, int resume, Engine::SpecOpts& o);  // phase V (session_conc.cpp)
  std::atomic<double> dec_share_{1.0};
  std::atomic<double> dec_free_s_{0.3};
  std::atomic<int> grow_reserve_{8192};
  Act* lp_act_ = nullptr;
  std::atomic<int> inj_claim_{0}, inj_claim_slot_{-1}, inj_cow_{0}, inj_snap_{0};  // review 3 test seams
  bool take_inj(std::atomic<int>& c) {
    int v = c.load();
    while (v > 0 && !c.compare_exchange_weak(v, v - 1)) {
    }
    if (v > 0) ++cw_.inj_fired;
    return v > 0;
  }
  std::atomic<bool> no_move_{false};  // test seam: a clamped sequence ends with "length" at its slot's end instead of moving
  std::atomic<int> cchunk_{1024};
  std::atomic<bool> overlap_{false};
  std::atomic<int> slice_{4};
  std::atomic<int> pf_jump_{1};  // Q9b: a prefill that fits one compute step may go before a started longer one
  int last_pf_slot_ = -1;
  std::vector<SlotInfo> slot_state_;  // under mu_
  std::map<std::string, double> bstats_pub_;  // under mu_
  void publish_bstats();
  uint64_t req_ctr_ = 0, cur_req_ = 0;
  bool reserve_big_ = false;
  int cslot_ = 0;  // the slot of the request whose cache operation is running
  // ---- end Q9
  // cache (worker thread only)
  void ensure_pages();
  void touch(CacheEntry& c);
  void drop(CacheEntry* c, DropWhy why);
  void drop_request_entries();
  void leaves_update();
  static uint64_t prefix_hash(const CacheEntry& c, size_t len);  // review fixes (M6): hash of toks[0, len), len <= toks.size(), O(kPH)
  void note_fault(const char* what);                              // review fixes (M1): called by loop() after a failed request
  void fail_queued(const std::string& why);
  std::vector<CacheEntry*> protected_set();
  const SavedRun* store_find(int p, uint64_t v, int* slot = nullptr) const;
  bool entry_valid(const CacheEntry& c) const;
  void gc_store();
  CacheEntry* pick_victim(const CacheEntry* keep);
  bool room_ok(size_t need) const;
  bool make_room(size_t need);
  void cow_pages(const std::vector<int>& pages, const CacheEntry* pin, SessStats* st);
  void pre_write(int a, int c, SessStats* st);
  void claim(int upto, SessStats* st);
  bool restore(CacheEntry& c, SessStats& st);
  bool cache_add(const std::vector<int32_t>& prompt, int n, SessStats& st);
  void clear_now();
  void publish();
  Engine& e_;
  std::thread th_;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::shared_ptr<Session>> q_;
  bool quit_ = false;
  int running_ = 0;  // Q9: requests holding a slot
  std::atomic<size_t> budget_{(size_t)2 << 30};
  std::atomic<int> protect_n_{4};
  std::atomic<int> ckpt_every_{32768};
  std::atomic<bool> verify_{false};
  // cache state: worker thread only; the counters are published under mu_
  std::vector<std::unique_ptr<CacheEntry>> cache_;
  std::vector<std::unique_ptr<SavedRun>> store_;
  std::vector<std::vector<uint64_t>> pvers_;  // Q9: page versions per slot
  std::vector<uint64_t>& pv() { return pvers_[cslot_]; }
  const std::vector<uint64_t>& pvh(const CacheEntry& c) const { return pvers_[c.slot]; }  // the page versions of the entry's home slot
  uint64_t ver_ctr_ = 0, born_ctr_ = 0, tick_ = 0;
  double gds_L_ = 0;
  bool leaves_dirty_ = true;
  std::atomic<bool> fatal_{false};  // review fixes (M1)
  std::string fatal_msg_;           // under mu_
  size_t ent_bytes_ = 0, store_bytes_ = 0, page_bytes_ = 0;
  uint64_t cache_gen_ = 0;  // review 3 (L6): bumped by every change of the set of entries (add, drop, clear)
  CacheEntry* pin_ = nullptr;  // the current request's pin (Act::pin swapped in by enter())
  int claim_hi_ = 0;
  CacheStats cw_, cstats_;
};

}  // namespace q4m
