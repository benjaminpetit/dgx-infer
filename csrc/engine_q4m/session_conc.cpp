// Q9 concurrency: the round scheduler of the Runner (docs/qwen4_concurrency_plan.md stage 1 + 2).
//
// Up to Engine::n_slots() requests are active at once, each in its own slot (own KV caches, recurrent state, speculative state). One worker thread, one stream,
// as before; what changed is the unit of work:
//   * admission: a queued request takes a free slot with room for prompt + min(max_new, grow reserve) (review 2 H2; best fit; the home slot of the prefix-cache entry it will restore from is
//     preferred, so a conversation's next turn restores in place); the queue is scanned in order but a request that does not fit does not block later ones
//     (slot 0, the largest, is reserved for a request that only fits there);
//   * a round = at most one prefill chunk (1024 rows, the shortest remaining prefill first) followed by `decode_per_chunk` decode rounds while sequences are
//     decoding; with no prefill pending it is one decode round. A new arrival therefore never waits behind a whole long prefill, and decoding sequences stall at
//     most one chunk (0.25 s);
//   * a decode round advances EVERY decoding sequence by one speculative cycle: one decoding sequence = the solo cycle with auto-K (as before), two or more =
//     one batched K = 1 verify of up to 8 rows (Engine::spec_cycle_batch).
// The prefix cache (session.cpp) is per slot: page versions per slot, an entry remembers its home slot; a restore into another slot copies the live pages of the
// home slot (D2D) or the saved copies. Everything cache-related runs on the worker thread with the request's context entered (enter / leave).
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "engine_q4m/vis_q4m.hpp"  // phase V
#include "engine_q4m/checksum.hpp"
#include "engine_q4m/session.hpp"
#include "engine_q4m/pld_live.hpp"  // PLD2 review fix 3

namespace q4m {
namespace {
constexpr int kPR = Engine::kPageRows;
constexpr int kMaxRounds = 128;  // review 2 (M2): decode rounds after one prefill step (a cap: the time budget is share * step time)
using clk = std::chrono::steady_clock;
double ms_between(clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }
}  // namespace

// ------------------------------------------------------------------------------------------------------------ context of a request
void Runner::enter(Act& a) {
  e_.slot_bind(a.slot);
  cslot_ = a.slot;
  claim_hi_ = a.claim_hi;
  pin_ = nullptr;  // review 2 (C2): a pin lives only inside restore() (a request no longer holds one for its whole life)
  cur_req_ = a.id;
}
void Runner::leave(Act& a) {
  a.claim_hi = claim_hi_;
}
bool Runner::is_pinned(const CacheEntry* c) const {
  return c != nullptr && c == pin_;
}

void Runner::inject_fault(const std::string& kind, int count, int arg) {
  if (kind == "claim") {
    inj_claim_slot_.store(arg);
    inj_claim_.store(count);
  } else if (kind == "cow_alloc") {
    inj_cow_.store(count);
  } else if (kind == "snap_alloc") {
    inj_snap_.store(count);
  } else if (kind == "batch_slot") {
    e_.inject_batch_fail(count > 0 ? arg : -1);
  } else {
    throw std::runtime_error("inject_fault: unknown kind " + kind);
  }
}

int Runner::active() const {
  std::lock_guard<std::mutex> lk(mu_);
  return running_;
}
std::map<std::string, double> Runner::batch_stats() const {
  std::lock_guard<std::mutex> lk(mu_);
  return bstats_pub_;
}
void Runner::publish_bstats() {
  auto m = e_.batch_stats();  // worker thread: the only writer of the counters
  std::lock_guard<std::mutex> lk(mu_);
  bstats_pub_ = std::move(m);
}
std::vector<Runner::SlotInfo> Runner::slot_info() const {
  std::lock_guard<std::mutex> lk(mu_);
  return slot_state_;
}

// ------------------------------------------------------------------------------------------------------------ admission
// The free slot a request should take, -1 = none now. `cand`: the cache entry it will restore from (its home slot is preferred).
int Runner::pick_slot(const GenRequest& r, const CacheEntry* cand, bool reserve_big) const {
  const int n = e_.n_slots();
  std::vector<char> busy(n, 0);
  for (const auto& a : acts_)
    if (a->ph != Act::END) busy[a->slot] = 1;
  const int want = (int)r.prompt.size() + std::min(r.max_new, grow_reserve_.load()) + 16;  // review 2 (H2): the whole max_new is not reserved up front
  auto fits = [&](int i) { return e_.slot_cap(i) >= want; };
  auto free_ok = [&](int i) { return !busy[i] && fits(i) && !(reserve_big && i == 0 && n > 1 && e_.slot_cap(0) > e_.slot_cap(1) && fits(1)); };
  if (r.slot_hint >= 0 && r.slot_hint < n && !busy[r.slot_hint] && fits(r.slot_hint)) return r.slot_hint;
  if (cand && cand->slot < n && free_ok(cand->slot)) return cand->slot;
  // best fit: the smallest capacity; among equals the slot with the fewest cache entries homed in it (the least to lose), then the lowest index
  std::vector<int> homed(n, 0);
  for (const auto& c : cache_)
    if (c->slot < n) ++homed[c->slot];
  int best = -1;
  for (int i = 0; i < n; ++i) {
    if (!free_ok(i)) continue;
    if (best < 0 || e_.slot_cap(i) < e_.slot_cap(best) || (e_.slot_cap(i) == e_.slot_cap(best) && homed[i] < homed[best])) best = i;
  }
  return best;
}

// Starts a request: a free slot, the Session RUNNING, an Act. False = no slot for it now (it stays queued).
bool Runner::admit_one(std::shared_ptr<Session> sp) {
  Session& s = *sp;
  const auto t_start = clk::now();
  auto begin = [&] {
    std::lock_guard<std::mutex> lk(s.mu_);
    s.state_ = SESS_RUNNING;
    s.t_start_ = t_start;
    s.stats_.queue_ms = ms_between(s.t_submit_, t_start);
  };
  GenRequest& r = s.req_;
  {  // review 2 (C5): a session that a latch already failed is never started again
    std::lock_guard<std::mutex> lk(s.mu_);
    if (s.state_ == SESS_DONE) return true;
  }
  if (fatal_.load()) return false;
  if (r.ctl == 1) {  // drop every cache entry
    unqueue(sp);
    begin();
    clear_now();
    s.finish("stop");
    s.done();
    return true;
  }
  if (r.ctl == 2) {  // review fixes (M1): sticky-error injection (test seam); throws, admit() latches
    unqueue(sp);  // review 2 (C5): out of q_ before the device is touched, so that fail_queued() does not finish it twice
    begin();
    fault_inject_illegal_address();
    s.finish("stop");
    s.done();
    return true;
  }
  if (s.cancel_.load()) {
    begin();
    s.finish("cancelled");
    s.done();
    return true;
  }
  // the entry this request will most likely restore from (longest prefix with a valid entry): its home slot is where the next turn of a conversation lives
  const CacheEntry* cand = nullptr;
  if (r.use_cache && r.logprobs < 0) {
    if (s.cand_gen_ == cache_gen_) {  // review 3 (review-2 L6): the answer for this request is still valid until the set of entries changes
      cand = static_cast<const CacheEntry*>(s.cand_);
    } else {
      for (const auto& c : cache_)
        if ((size_t)c->n < r.prompt.size() && (!cand || c->n > cand->n) && std::equal(c->toks.begin(), c->toks.end(), r.prompt.begin())) cand = c.get();
      s.cand_gen_ = cache_gen_;
      s.cand_ = cand;
    }
  }
  const int slot = pick_slot(r, cand, reserve_big_);
  if (slot < 0) {
    if (acts_.empty()) {  // nothing is running and it still does not fit: it never will
      begin();
      s.finish("error", "no slot has room for this request");
      s.done();
      return true;
    }
    // slot 0 (the largest) is kept for a request that only fits there: later requests that would take it stay queued behind it
    if ((int)r.prompt.size() + std::min(r.max_new, grow_reserve_.load()) + 16 > e_.slot_cap(e_.n_slots() > 1 ? 1 : 0)) reserve_big_ = true;
    return false;
  }
  begin();
  if (r.logprobs >= 0) {  // the host-logits path runs to completion on the worker (slow path); review 2 (M3): the other slots decode between its chunks
    unqueue(sp);  // review 2 (C5)
    Act a;
    a.s = sp;
    a.id = ++req_ctr_;
    a.slot = slot;
    a.ph = Act::END;  // not an active request of the round scheduler
    e_.pf_drop_staged();  // review 2 (H10): the read-ahead of an interrupted prefill must not run beside this request's own prefill
    last_pf_slot_ = -1;
    enter(a);
    SessStats cs;
    claim_hi_ = 0;
    pin_ = nullptr;
    lp_act_ = &a;
    {  // review 4 (H9): a logprobs request holds its slot like any other: the destructor cancels it, depth() / active() / slot_info() see it
      std::lock_guard<std::mutex> lk(mu_);
      running_s_.push_back(sp);
      int n = 1;
      for (auto& x : acts_) n += x->ph != Act::END;
      running_ = n;
      slot_state_[slot].busy = true;
      slot_state_[slot].rows = (int)r.prompt.size();
    }
    try {
      run_logprobs(s, cs);
    } catch (const std::exception& ex) {
      s.finish("error", ex.what());
      note_fault(ex.what());
    } catch (...) {
      s.finish("error", "unknown error");
      note_fault("unknown error");
    }
    lp_act_ = nullptr;
    pin_ = nullptr;
    {
      std::lock_guard<std::mutex> lk(mu_);
      running_s_.erase(std::remove(running_s_.begin(), running_s_.end(), sp), running_s_.end());
      int n = 0;
      for (auto& x : acts_) n += x->ph != Act::END;
      running_ = n;
      slot_state_[slot].busy = false;
      slot_state_[slot].rows = 0;
    }
    {
      std::lock_guard<std::mutex> lk(s.mu_);
      s.stats_.restore_ms = cs.restore_ms;
      s.stats_.restore_bytes = cs.restore_bytes;
      s.stats_.cow_bytes = cs.cow_bytes;
      s.stats_.cache_save_ms = cs.cache_save_ms;
      s.stats_.slot = slot;
    }
    gc_store();
    publish();
    s.done();
    return true;
  }
  auto a = std::make_unique<Act>();
  a->s = sp;
  a->id = ++req_ctr_;
  a->slot = slot;
  a->T = (int)r.prompt.size();
  a->max_req = r.max_new;
  a->max_new = std::min(r.max_new, e_.slot_cap(slot) - a->T - 16);
  if (a->max_new < r.max_new)  // review 2 (H2): admitted on the prompt + the grow reserve; the sequence moves to a bigger slot or ends with "length" at the slot's end
    std::fprintf(stderr, "[dgxi] request %llu: slot %d holds %d rows, max_new %d clamped to %d (grows by moving to a bigger slot when one is free)\n",
                 (unsigned long long)a->id, slot, e_.slot_cap(slot), r.max_new, a->max_new);
  a->t_admit = t_start;
  a->cs.slot = slot;
  acts_.push_back(std::move(a));
  {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto it = q_.begin(); it != q_.end(); ++it)  // queued -> running in one step (depth() never counts it twice)
      if (*it == sp) {
        q_.erase(it);
        break;
      }
    running_s_.push_back(sp);
    int n = lp_act_ ? 1 : 0;
    for (auto& x : acts_) n += x->ph != Act::END;
    running_ = n;
    slot_state_[slot].busy = true;
    slot_state_[slot].rows = acts_.back()->T;
  }
  {
    int n = 0;
    for (auto& x : acts_) n += x->ph != Act::END;
    for (auto& x : acts_) x->cs.peak_active = std::max(x->cs.peak_active, n);
  }
  return true;
}

void Runner::admit() {
  if (slot_state_.empty()) {
    std::lock_guard<std::mutex> lk(mu_);
    slot_state_.resize(e_.n_slots());
    for (int i = 0; i < e_.n_slots(); ++i) slot_state_[i].cap = e_.slot_cap(i);
  }
  ensure_pages();
  reserve_big_ = false;
  std::vector<std::shared_ptr<Session>> snapshot;
  {
    std::lock_guard<std::mutex> lk(mu_);
    snapshot.assign(q_.begin(), q_.end());
  }
  for (auto& s : snapshot) {
    if (fatal_.load()) break;  // review 2 (C5): note_fault() has failed everything queued; nothing is started on the poisoned context
    int n_act = 0;
    for (auto& x : acts_) n_act += x->ph != Act::END;
    if (n_act >= e_.n_slots() && !(s->req_.ctl || s->cancel_.load())) continue;
    bool taken;
    try {
      taken = admit_one(s);
    } catch (const std::exception& ex) {  // a failure of the admission itself: only this request fails
      {
        std::lock_guard<std::mutex> lk(s->mu_);
        if (s->state_ == SESS_QUEUED) {
          s->state_ = SESS_RUNNING;
          s->t_start_ = clk::now();
        }
      }
      s->finish("error", ex.what());
      note_fault(ex.what());  // review fixes (M1): before done()
      s->done();
      taken = true;
    }
    if (taken) {
      std::lock_guard<std::mutex> lk(mu_);
      for (auto it = q_.begin(); it != q_.end(); ++it)
        if (*it == s) {
          q_.erase(it);
          break;
        }
      // logprobs / control jobs and cancelled requests are done by now and never entered running_s_; running_ counts only the acts_
    }
  }
}

// ------------------------------------------------------------------------------------------------------------ one request
// Cache lookup + restore (the slot is bound, the context entered), then pf_start.
void Runner::start_act(Act& a) {
  Session& s = *a.s;
  const GenRequest& r = s.req_;
  const int T = a.T;
  a.cache_on = r.use_cache && budget_.load() >= e_.snap_light_bytes();
  int resume = 0;
  const CacheEntry* rent = nullptr;  // S4: the restored entry (its drafter ring seeds a DFlash request); re-checked just before pf_start (F1: encode_images runs decode rounds that may evict it)
  if (a.cache_on) {
    std::vector<const CacheEntry*> skip;  // review 2 (H1 / C2): candidates that cannot be used now and could not be dropped: the next shorter one is tried
    for (;;) {
      CacheEntry* cand = nullptr;
      for (auto& c : cache_)
        if (c->n > resume && (size_t)c->n < r.prompt.size() && std::find(skip.begin(), skip.end(), c.get()) == skip.end() &&
            std::equal(c->toks.begin(), c->toks.end(), r.prompt.begin()) && (!cand || c->n > cand->n))
          cand = c.get();
      if (!cand) break;
      if (!entry_valid(*cand) && !rehome(*cand)) {
        if (is_pinned(cand)) {  // cannot be dropped while pinned (never happens now: pins live only inside restore); never an error
          skip.push_back(cand);
          continue;
        }
        std::fprintf(stderr, "[dgxi cache] entry len=%d is not valid (rows lost): dropped\n", cand->n);
        drop(cand, kInvalid);
        gc_store();
        continue;
      }
      pin_ = cand;  // review 2 (C2): pinned only while the restore runs
      const bool ok_restore = restore(*cand, a.cs);
      pin_ = nullptr;
      if (ok_restore) {
        resume = cand->n;
        rent = cand;
        claim_hi_ = resume;
        ++cand->hits;
        touch(*cand);
        ++cw_.hits;
        cw_.rows_saved += resume;
      } else {  // a failed restore leaves the engine state undefined: cold
        CacheEntry* bad = cand;
        drop(bad, kVerify);
        gc_store();
        resume = 0;
        a.cs.restore_ms = 0;
        a.cs.restore_bytes = 0;
      }
      break;
    }
    if (resume == 0) ++cw_.misses;
  }
  a.resume = resume;
  a.last_snap = resume;
  a.rows_done = resume;
  // ---- snapshot points: the server's (system / tools end, start of the last turn), the end of the prompt, and a checkpoint every ckpt_every rows
  if (a.cache_on) {
    for (int b : r.snap_at) {
      const int p = b / kChunk * kChunk;
      if (p >= kChunk && p < T && p > resume) a.points.push_back(p);
    }
    const int cand = (T - 1) / kChunk * kChunk;  // a chunk boundary with at least one row after it
    if (cand >= kChunk && cand > resume) a.points.push_back(cand);
    std::sort(a.points.begin(), a.points.end());
    a.points.erase(std::unique(a.points.begin(), a.points.end()), a.points.end());
  }
  a.ckpt_every = ckpt_every_.load();
  Engine::SpecOpts o;
  o.k = r.spec_k > 0 ? r.spec_k : -1;
  o.graph = r.graph;
  o.pdl = true;
  o.max_new = a.max_new;
  o.stop = r.stop;
  o.chunk = kChunk;
  o.compute_chunk = cchunk_.load();
  if (a.cache_on)  // Q9b: a prefill step never crosses a row where this request takes a snapshot (its points, the next checkpoint)
    o.next_stop = [ap = &a](int c0) {
      int s = std::numeric_limits<int>::max();
      auto it = std::upper_bound(ap->points.begin(), ap->points.end(), c0);
      if (it != ap->points.end()) s = *it;
      if (ap->ckpt_every > 0) {
        const int span = (ap->ckpt_every + kChunk - 1) / kChunk * kChunk;
        // review 3 (q10 M1): when this is called for a FUTURE boundary (the read-ahead of the next chunk), on_boundary(c0) has not run yet and last_snap is stale: a
        // snapshot taken there (a point, or a due checkpoint) moves last_snap to c0, and the real step starts at c0 + span, not c0 + kChunk. Judge it the way
        // on_boundary will, so the rows staged ahead are the rows the step needs.
        const bool pt = std::binary_search(ap->points.begin(), ap->points.end(), c0);
        const bool due = !pt && c0 - ap->last_snap >= ap->ckpt_every;
        const int last = (pt || due) && c0 > ap->resume ? c0 : ap->last_snap;
        s = std::min(s, std::max(c0 + kChunk, last + span));
      }
      return s;
    };
  o.draft_vocab = r.draft_vocab;
  o.sp = r.sp;
  o.sample = r.sp.temperature > 0.f || r.sp.repetition_penalty != 1.f || r.sp.presence_penalty != 0.f || r.sp.frequency_penalty != 0.f;
  o.resume = resume;
  o.cancel = &s.cancel_;
  Act* ap = &a;
  o.pre_write = [this, ap](int x, int y) { pre_write(x, y, &ap->cs); };
  if (a.cache_on)
    o.on_boundary = [this, ap](int c0) {
      Act& q = *ap;
      const GenRequest& rq = q.s->req_;
      const bool point = std::binary_search(q.points.begin(), q.points.end(), c0);
      const bool ckpt = !point && q.ckpt_every > 0 && c0 - q.last_snap >= q.ckpt_every;
      if (!point && !ckpt) return;
      if (cache_add(rq.prompt, c0, q.cs)) {
        q.last_snap = c0;
        if (ckpt) {
          ++cw_.checkpoints;
          ++q.cs.ckpts;
        }
        publish();  // /dgxi/cache shows the snapshots of a long prefill while it runs
      } else if (ckpt) {
        q.last_snap = c0;  // review 2 (L4): a failed checkpoint is retried one span later, not at every 1024-row step
      }
    };
  std::vector<int64_t> prompt(r.prompt.size());
  for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = vis_true_id(r.prompt[i]);  // phase V: the engine reads the token ids (identity for text)
  if (!r.images.empty()) encode_images(a, resume, o);
  // S4 (review F1): the ring pointer is taken now, after encode_images' decode rounds (cache entries may have been dropped meanwhile); nothing adds entries between here and pf_start
  o.df_ring = nullptr;
  if (rent)
    for (auto& c : cache_)
      if (c.get() == rent && c->snap.has_df) o.df_ring = &c->snap.df;
  e_.pf_start(prompt, o);
  a.drafter = e_.df_active() ? 1 : 0;  // S4: which drafter this request runs with (a restored request without a ring in its entry, a sampled one, a second owner: MTP)
}

// Phase V: runs the vision tower for the images that have a row at or after the restore point (the others only contribute their positions), in steps of
// vis_budget_ms of GPU time with a decode round of the other slots in between. The slot of `a` is bound on entry and on return.
void Runner::encode_images(Act& a, int resume, Engine::SpecOpts& o) {
  Session& s = *a.s;
  const GenRequest& r = s.req_;
  VisionTower* vt = e_.vision();
  if (!vt) throw std::runtime_error("images: the vision tower is not loaded");
  auto imgs = std::make_shared<std::vector<SeqImage>>();
  a.cs.images = (int)r.images.size();
  for (const ImageIn& im : r.images) {
    SeqImage si;
    si.offset = im.offset;
    si.gh = im.gh / 2;
    si.gw = im.gw / 2;
    a.cs.image_tokens += si.gh * si.gw;
    if (im.offset + si.gh * si.gw > resume) {
      auto job = vt->begin(im.pixels->data(), im.gh, im.gw);
      for (;;) {
        if (s.cancel_.load()) throw Engine::SpecCancelled();
        const bool fin = vt->step(*job, vis_budget_ms_.load());
        if (fin) break;
        bool dec = false;
        for (auto& x : acts_) dec = dec || x->ph == Act::DECODE;
        if (dec) {  // the other users decode between two steps of the encode
          leave(a);
          decode_round();
          if (fatal_.load()) throw std::runtime_error("the engine failed (" + fatal_message() + ")");
          enter(a);
        }
      }
      a.cs.vision_ms += job->gpu_ms;
      a.cs.vision_steps += job->steps;
      ++a.cs.images_encoded;
      si.feat = std::make_shared<DeviceBuffer>(std::move(job->out));
    }
    imgs->push_back(std::move(si));
  }
  o.images = imgs;
}

void Runner::finish_act(Act& a, const char* why, const std::string& err0) {
  std::string err = err0;
  if (a.ph == Act::END) return;
  Session& s = *a.s;
  const bool was_decode = a.ph == Act::DECODE, was_pf = a.ph == Act::PREFILL;
  const bool failed = std::string(why) == "error";
  if (failed) note_fault(err.c_str());  // review fixes (M1): a sticky CUDA error latches the Runner before anything touches the device again
  const bool dead = fatal_.load();
  std::string live_sum;  // PLD1 counters of the request (DGXI_PLD=1)
  try {
    if (dead) throw std::runtime_error("engine failed");
    enter(a);
    if (was_pf) e_.pf_abort_public();  // PLE offload: the chunks staged ahead are dropped
    if (was_decode) {
      try {
        e_.spec_end();  // writes the committed state back (position, GDN parity); throws if the speculation is not active
      } catch (const std::exception& ex) {
        note_fault(ex.what());  // review 2 (C5)
      }
    }
    if (was_decode && !failed && s.req_.digest && a.T + a.emitted - 2 > 0) {  // review 2 (M6): the state the request leaves behind, not only the state after its prefill
      SessStats d;
      e_.state_digest(a.T + a.emitted - 2, d.digest);
      std::lock_guard<std::mutex> lk(s.mu_);
      s.stats_.has_end_digest = true;
      std::memcpy(s.stats_.end_digest, d.digest, sizeof d.digest);
      s.stats_.end_rows = a.T + a.emitted - 2;
    }
    if (failed) drop_request_entries();
    if (was_decode) {
      const auto st = e_.spec_stats();
      std::lock_guard<std::mutex> lk(s.mu_);
      auto g = [&](const std::string& k) {
        auto it = st.find(k);
        return it == st.end() ? 0.0 : it->second;
      };
      if (st.count("pld_cyc")) {  // PLD1: PLD cycles, drafts accepted, cycles that accepted every draft / none, stand-alone query runs
        char b[320];
        std::snprintf(b, sizeof b, "live cyc=%.0f acc=%.0f full=%.0f zero=%.0f flush=%.0f trans=%.0f mtpcyc=%.0f kh=%.0f/%.0f/%.0f/%.0f/%.0f/%.0f/%.0f", g("pld_cyc"), g("pld_acc"), g("pld_full"),
                      g("pld_zero"), g("pld_flush"), g("pld_trans"), g("mtp_cyc"), g("kh1"), g("kh2"), g("kh3"), g("kh4"), g("kh5"), g("kh6"), g("kh7"));
        live_sum = b;
      } else if (g("mtp_cyc") > 0 && q4m::pld_cfg().mtp) {  // PLD2 (review fix 3: only when PLD2 is on, default output unchanged): MTP cycles of a request without a lookup state (PLD off): the K histogram only (auto-K comparison, PLD on against off)
        char b[160];
        std::snprintf(b, sizeof b, "live cyc=0 mtpcyc=%.0f kh=%.0f/%.0f/%.0f/%.0f/%.0f/%.0f/%.0f", g("mtp_cyc"), g("kh1"), g("kh2"), g("kh3"), g("kh4"), g("kh5"), g("kh6"), g("kh7"));
        live_sum = b;
      }
      e_.pld_release();  // PLD1: the lookup state (about 100 B per context token) lives only as long as its request
      s.stats_.drafter = a.drafter;  // S4
      s.stats_.drafter_end = (int)g("df");
      s.stats_.cycles = (int)g("cycles");
      s.stats_.emitted = (int)g("tokens");
      for (int i = 0; i < 9; ++i) s.stats_.hist[i] = (int)g("hist" + std::to_string(i));
      for (int k = 0; k < 7; ++k) {
        s.stats_.acc[k] = g("acc" + std::to_string(k + 1));
        s.stats_.tries[k] = g("try" + std::to_string(k + 1));
      }
    }
    leave(a);
  } catch (const std::exception& ex) {
    if (!failed && !dead) {
      why = "error";
      err = ex.what();
      note_fault(ex.what());  // review 2 (C5)
    }
  }
  pin_ = nullptr;
  std::string pld_sum;
  if (a.pld) {  // PLD shadow (log only)
    pld_sum = a.pld->finish(0);
    std::fprintf(stderr, "[pld] req=%llu %s\n", (unsigned long long)a.id, pld_sum.c_str());
    a.pld.reset();
  }
  {
    std::lock_guard<std::mutex> lk(s.mu_);
    s.stats_.pld = live_sum.empty() ? pld_sum : pld_sum.empty() ? live_sum : pld_sum + " " + live_sum;
    s.stats_.restore_ms = a.cs.restore_ms;
    s.stats_.restore_bytes = a.cs.restore_bytes;
    s.stats_.cow_bytes = a.cs.cow_bytes;
    s.stats_.cache_save_ms = a.cs.cache_save_ms;
    s.stats_.snaps = a.cs.snaps;
    s.stats_.ckpts = a.cs.ckpts;
    s.stats_.slot = a.slot;
    s.stats_.moves = a.moves;
    s.stats_.start_slot = a.cs.slot;
    s.stats_.peak_active = a.cs.peak_active;
    s.stats_.solo_cycles = a.cs.solo_cycles;
    s.stats_.batch_cycles = a.cs.batch_cycles;
    s.stats_.prefill_chunks = a.cs.prefill_chunks;
    s.stats_.prefill_wait_ms = a.cs.prefill_wait_ms;
    s.stats_.images = a.cs.images;  // phase V
    s.stats_.images_encoded = a.cs.images_encoded;
    s.stats_.vision_steps = a.cs.vision_steps;
    s.stats_.image_tokens = a.cs.image_tokens;
    s.stats_.vision_ms = a.cs.vision_ms;
  }
  gc_store();
  sweep_invalid();  // review 2 (H1): entries that lost their pages and were never dropped
  publish();
  s.finish(why, err);
  s.done();
  a.ph = Act::END;
  std::lock_guard<std::mutex> lk(mu_);
  running_s_.erase(std::remove(running_s_.begin(), running_s_.end(), a.s), running_s_.end());
  int n = lp_act_ ? 1 : 0;
  for (auto& x : acts_)
    if (x->ph != Act::END) ++n;
  running_ = n;
  slot_state_[a.slot].busy = false;
  slot_state_[a.slot].rows = 0;
}

bool Runner::prefill_chunk(Act& a) {
  Session& s = *a.s;
  bool overlapped = false;
  const GenRequest& r = s.req_;
  try {
    enter(a);
    if (a.ph == Act::START) {
      a.t_start = clk::now();
      a.cs.prefill_wait_ms = ms_between(a.t_admit, a.t_start);
      start_act(a);
      a.ph = Act::PREFILL;
    }
    bool done = false;
    try {
      int n_dec = 0;
      for (auto& x : acts_) n_dec += x->ph == Act::DECODE;
      if (overlap_.load() && n_dec > 0) {
        // Q9b: the layer loop of the step is launched in slices (asynchronously, stream 0); between two slices the decoding sequences run one round on their
        // own (high priority) stream, beside the prefill kernels that are still queued
        if (e_.pf_step_begin()) {
          done = true;
        } else {
          const int k = std::max(1, slice_.load());
          while (!e_.pf_step_layers(k)) {
            leave(a);
            decode_round();
            overlapped = true;
            if (fatal_.load()) throw std::runtime_error("the engine failed (" + fatal_message() + ")");
            enter(a);
          }
          done = e_.pf_step_end();
        }
      } else {
        done = e_.pf_step();
      }
    } catch (const Engine::SpecCancelled&) {  // the snapshots taken so far stay valid
      leave(a);
      finish_act(a, "cancelled");
      return overlapped;
    }
    ++a.cs.prefill_chunks;
    a.rows_done = std::min(a.T, e_.pf_pos());
    if (!done) {
      leave(a);
      return overlapped;
    }
    const int32_t tok0 = e_.pf_finish();
    if (r.digest) {
      SessStats d;
      e_.state_digest(a.T, d.digest);
      std::lock_guard<std::mutex> lk(s.mu_);
      s.stats_.has_digest = true;
      std::memcpy(s.stats_.digest, d.digest, sizeof d.digest);
      s.stats_.df_ring_hash = e_.df_ring_hash();  // S4
    }
    {
      std::lock_guard<std::mutex> lk(s.mu_);
      s.stats_.cached_tokens = a.resume;
      s.stats_.cache_src = a.resume > 0 ? 2 : 0;
      s.stats_.prefill_ms = ms_between(a.t_start, clk::now());
    }
    a.emitted = 1;
    a.last = tok0;
    if (pld_shadow_enabled()) {  // PLD shadow (log only): the index is built from the request's prompt tokens, a restored request included
      std::vector<int32_t> ph(r.prompt.size());
      for (size_t i = 0; i < ph.size(); ++i) ph[i] = vis_true_id(r.prompt[i]);
      a.pld = std::make_unique<PldShadow>(ph, r.sp.temperature > 0.f, a.id, pld_markers());
      a.pld->begin(tok0);
    }
    s.push(&tok0, 1);
    a.ph = Act::DECODE;
    leave(a);
    const bool stop = std::find(r.stop.begin(), r.stop.end(), tok0) != r.stop.end();
    if (stop) finish_act(a, "stop");
    else if (a.emitted >= a.max_new || e_.slot_done(a.slot)) finish_act(a, "length");
  } catch (const Engine::SpecCancelled&) {  // review 4 (H11): a cancel during the image encode (start_act) is a cancel, not an error
    leave(a);
    if (a.ph != Act::END) finish_act(a, "cancelled");
  } catch (const std::exception& ex) {
    leave(a);
    if (a.ph != Act::END) finish_act(a, "error", ex.what());
  }
  return overlapped;
}

// Bookkeeping after a speculative cycle of one request: truncate to max_new, push, then the end conditions in the order of the single-request loop
// (stop token first, then length; a cancel is seen at the start of the next round).
void Runner::after_cycle(Act& a, std::vector<int32_t>& out) {
  Session& s = *a.s;
  const GenRequest& r = s.req_;
  if (out.empty()) {
    finish_act(a, "length");
    return;
  }
  if (a.emitted + (int)out.size() > a.max_new) out.resize(std::max(0, a.max_new - a.emitted));
  if (a.pld) a.pld->on_cycle(out.data(), (int)out.size(), a.pld_drafter, a.pld_rows, a.pld_ms, a.pld_live);  // PLD shadow (log only)
  if (!out.empty()) {
    a.emitted += (int)out.size();
    a.last = out.back();
    s.push(out.data(), (int)out.size());
  }
  const bool stop = std::find(r.stop.begin(), r.stop.end(), a.last) != r.stop.end();
  if (stop) finish_act(a, "stop");
  else if (a.emitted >= a.max_new || e_.slot_done(a.slot)) finish_act(a, "length");
  else {
    std::lock_guard<std::mutex> lk(mu_);
    slot_state_[a.slot].rows = a.T + a.emitted;
  }
}

void Runner::decode_round() {
  std::vector<Act*> live;
  for (auto& a : acts_) {
    if (a->ph != Act::DECODE) continue;
    if (a->s->cancel_.load()) {
      finish_act(*a, "cancelled");
      continue;
    }
    if (a->max_new < a->max_req && a->T + a->emitted + std::min(4096, e_.slot_cap(a->slot) / 4) >= e_.slot_cap(a->slot) && !no_move_.load())
      try_move(*a);  // review 2 (H2): close to the end of a small slot
    if (a->ph == Act::END) continue;
    live.push_back(a.get());
  }
  if (live.empty()) return;
  // review 2 (M5): the claim (an optional copy-on-write allocation) of one request runs in its own try: its failure ends that request, not the round
  {
    std::vector<Act*> ok;
    for (Act* a : live) {
      try {
        enter(*a);
        claim(a->T + a->emitted + 24, &a->cs);  // the rows the next cycle may write (verify rows, drafter rows)
        leave(*a);
        ok.push_back(a);
      } catch (const std::exception& ex) {
        leave(*a);
        finish_act(*a, "error", ex.what());
      }
    }
    live.swap(ok);
  }
  // review 3 (M5): a plan error that names its slot (Engine::BatchSlotError, thrown before anything is launched) ends only that request; the cycle runs again for the
  // others. A failure after the launch (a PLE check flag, a CUDA error) cannot be attributed: the cycle advanced the device state of every slot of the batch and it
  // cannot be rolled back, so every sequence of the batch ends (as before).
  // review 3 (q10 H10): sequences with different draft vocabularies cannot share a batched verify: one group (and one cycle) per vocabulary
  std::map<int, std::vector<Act*>> groups;
  for (Act* a : live) groups[e_.slot_nd(a->slot)].push_back(a);
  for (auto& kv : groups) {
    if (fatal_.load()) return;
    cycle_group(kv.second);
  }
}

void Runner::cycle_group(std::vector<Act*> live) {
  for (;;) {
    if (live.empty() || fatal_.load()) return;
    try {
      if (live.size() == 1) {  // the solo cycle with auto-K, as before
        Act& a = *live[0];
        enter(a);
        std::vector<int32_t> out = e_.spec_cycle();
        if (a.pld) {  // PLD shadow (log only): which drafter ran this cycle and its verify rows (host counters of the engine, no device access)
          a.pld_drafter = e_.df_active() ? 1 : 0;
          const auto st = e_.spec_stats();
          auto it = st.find("rows");
          const double rows = it == st.end() ? 0.0 : it->second;
          a.pld_rows = (int)(rows - a.pld_rows_prev);
          a.pld_rows_prev = rows;
          auto im = st.find("ms_cycles");  // PLD2: cycle time and live-PLD flag of this solo cycle
          const double ms = im == st.end() ? 0.0 : im->second;
          auto icy = st.find("cycles");
          const double cy = icy == st.end() ? 0.0 : icy->second;
          a.pld_ms = (cy - a.pld_cycs_prev == 1.0) ? (float)(ms - a.pld_ms_prev) : -1.f;  // a batched cycle in between: unknown
          a.pld_cycs_prev = cy;
          a.pld_ms_prev = ms;
          auto ic = st.find("pld_cyc");
          const double pc = ic == st.end() ? 0.0 : ic->second;
          a.pld_live = pc > a.pld_cyc_prev ? 1 : 0;
          a.pld_cyc_prev = pc;
        }
        leave(a);
        ++a.cs.solo_cycles;
        after_cycle(a, out);
        return;
      }
      std::vector<int> slots;
      for (Act* a : live) slots.push_back(a->slot);
      std::vector<std::vector<int32_t>> outs;
      e_.spec_cycle_batch(slots, outs);
      for (size_t i = 0; i < live.size(); ++i) {
        live[i]->pld_drafter = 2;
        live[i]->pld_rows = -1;
        live[i]->pld_ms = -1.f;
        live[i]->pld_live = 0;
        ++live[i]->cs.batch_cycles;
        after_cycle(*live[i], outs[i]);
      }
      return;
    } catch (const Engine::BatchSlotError& be) {
      bool found = false;
      for (size_t i = 0; i < live.size(); ++i)
        if (live[i]->slot == be.slot) {
          ++cw_.batch_isolated;
          finish_act(*live[i], "error", be.what());
          live.erase(live.begin() + (long)i);
          found = true;
          break;
        }
      if (!found) {  // not attributable to a request of this round: the old behaviour
        for (Act* a : live)
          if (a->ph != Act::END) finish_act(*a, "error", be.what());
        return;
      }
    } catch (const std::exception& ex) {
      for (Act* a : live)
        if (a->ph != Act::END) finish_act(*a, "error", ex.what());
      return;
    }
  }
}

// review 2 (M3): decode rounds of the other slots, called by run_logprobs between its prefill chunks and decode steps (the engine is rebound afterwards)
// review 2 (H2): a sequence that is clamped to its slot and has come close to the slot's end continues in a bigger FREE slot: its pages and state are copied
// (Engine::slot_move), the page versions travel with the pages (equal version = equal content, so cache entries homed in the old slot can be re-homed), the
// request goes on with its own stream and sampler. No free bigger slot (or a failure before the first copy): it keeps running and ends with "length" at the slot's end.
bool Runner::try_move(Act& a) {
  const int old = a.slot, n = e_.n_slots();
  const int cap_old = e_.slot_cap(old);
  std::vector<char> busy(n, 0);
  for (const auto& x : acts_)
    if (x->ph != Act::END) busy[x->slot] = 1;
  if (lp_act_) busy[lp_act_->slot] = 1;
  const int need = a.T + a.emitted + std::min(a.max_req - a.emitted, grow_reserve_.load()) + 16 + 64;
  int dst = -1;
  for (int i = 0; i < n; ++i)
    if (!busy[i] && e_.slot_cap(i) > cap_old && e_.slot_cap(i) >= need && (dst < 0 || e_.slot_cap(i) < e_.slot_cap(dst))) dst = i;
  if (dst < 0) return false;
  try {
    const int np = std::min({(a.T + a.emitted + 64 + kPR - 1) / kPR, (int)pvers_[dst].size(), (int)pvers_[old].size()});  // review 4 (H1): both slots' version tables
    e_.slot_bind(dst);
    cslot_ = dst;
    claim_hi_ = 0;
    pin_ = nullptr;
    cur_req_ = a.id;
    std::vector<int> pages(np);
    for (int p = 0; p < np; ++p) pages[p] = p;
    cow_pages(pages, nullptr, &a.cs);  // the entries homed in the destination that use these pages: saved, re-homed or dropped
    for (int p = 0; p < np; ++p) pvers_[dst][p] = ++ver_ctr_;  // review 4 (H1): the destination's pages are about to be overwritten: unknown contents until the move has succeeded
    const int new_max = std::min(a.max_req, e_.slot_cap(dst) - a.T - 16);
    e_.slot_move(old, dst, new_max);
    for (int p = 0; p < np; ++p) pvers_[dst][p] = pvers_[old][p];  // the page versions travel with the pages
    std::fprintf(stderr, "[dgxi] request %llu moved from slot %d (%d rows) to slot %d (%d rows) at %d rows, max_new %d -> %d\n", (unsigned long long)a.id, old,
                 cap_old, dst, e_.slot_cap(dst), a.T + a.emitted, a.max_new, new_max);
    a.slot = dst;
    a.max_new = new_max;
    a.claim_hi = std::min(a.claim_hi, np * kPR);
    ++a.moves;
    std::lock_guard<std::mutex> lk(mu_);
    slot_state_[old].busy = false;
    slot_state_[old].rows = 0;
    slot_state_[dst].busy = true;
    slot_state_[dst].rows = a.T + a.emitted;
    return true;
  } catch (const std::exception& ex) {
    note_fault(ex.what());
    finish_act(a, "error", std::string("moving the sequence to a bigger slot failed: ") + ex.what());
    return false;
  }
}

void Runner::yield_decode() {
  Act* a = lp_act_;
  if (!a) return;
  leave(*a);
  decode_round();
  if (fatal_.load()) throw std::runtime_error("the engine failed (" + fatal_message() + ")");
  enter(*a);
}

void Runner::unqueue(const std::shared_ptr<Session>& sp) {
  std::lock_guard<std::mutex> lk(mu_);
  for (auto it = q_.begin(); it != q_.end(); ++it)
    if (*it == sp) {
      q_.erase(it);
      break;
    }
}

void Runner::loop() {
  for (;;) {
    {
      std::unique_lock<std::mutex> lk(mu_);
      if (acts_.empty()) {
        lk.unlock();
        publish_bstats();
        lk.lock();
        cv_.wait(lk, [&] { return quit_ || !q_.empty(); });
        if (q_.empty()) {
          if (quit_) return;
          continue;
        }
      }
    }
    try {
      admit();
    } catch (const std::exception& ex) {
      std::fprintf(stderr, "[dgxi] admission failed: %s\n", ex.what());
    }
    if (fatal_.load()) {  // review fixes (M1): the device is not touched again; every active request fails
      for (auto& a : acts_) finish_act(*a, "error", "the engine failed (" + fatal_message() + ")");
      acts_.clear();
    }
    if (acts_.empty()) {
      std::lock_guard<std::mutex> lk(mu_);
      if (q_.empty() && quit_) return;
      if (!q_.empty() && fatal_.load()) continue;
      continue;
    }
    // ---- one round: a prefill chunk of the shortest remaining prefill, then decode rounds
    Act* pf = nullptr;
    for (auto& a : acts_) {
      if (a->ph != Act::START && a->ph != Act::PREFILL) continue;
      if (a->s->cancel_.load()) {
        finish_act(*a, "cancelled");
        continue;
      }
      // a prefill that has started is finished first (the PLE staging of the prefill chunks exists once); then the shortest remaining one
      const bool started = a->ph == Act::PREFILL;
      const bool pf_started = pf && pf->ph == Act::PREFILL;
      if (!pf || (started && !pf_started) || (started == pf_started && a->T - a->rows_done < pf->T - pf->rows_done)) pf = a.get();
    }
    // Q9b: a started prefill that needs more than one compute step lets a not yet started short one (one step, the smallest first) go before it: the short
    // prompt starts decoding after 0.1 s instead of after the whole long prefill, and the long one waits one short step
    if (pf && pf_jump_.load() && pf->ph == Act::PREFILL && pf->T - pf->rows_done > cchunk_.load()) {
      Act* sh = nullptr;
      for (auto& a : acts_)
        if (a->ph == Act::START && !a->s->cancel_.load() && a->T <= cchunk_.load() && (!sh || a->T < sh->T)) sh = a.get();
      constexpr int kMaxJumps = 8;  // review 3 (q10 M8): a stream of short prompts must not starve a started long prefill: after 8 jumps it runs one step
      if (sh && pf->jumps < kMaxJumps) {
        ++pf->jumps;
        pf = sh;
      } else {
        pf->jumps = 0;
      }
    }
    int n_dec = 0;
    for (auto& a : acts_)
      if (a->ph == Act::DECODE) ++n_dec;
    bool ov = false;
    const auto t_pf0 = clk::now();
    if (pf) {
      if (last_pf_slot_ != pf->slot) e_.pf_drop_staged();  // the read-ahead belongs to the prefill that ran before
      last_pf_slot_ = pf->slot;
      ov = prefill_chunk(*pf);
      if (fatal_.load()) continue;  // review 2 (L9): the device is not touched again
    }
    // review 2 (M2): the decoding sequences get a share of the time of the step that just ran (not a fixed number of rounds: a 4096-row step at 512K context
    // takes over a second, a cycle 40 ms): rounds run until `share * (step time - 0.3 s)` has passed, at least decode_per_chunk of them (the Q9b behaviour for short steps)
    const double pf_s = std::chrono::duration<double>(clk::now() - t_pf0).count();
    const double share_s = pf && !ov && n_dec > 0 ? dec_share_.load() * std::max(0.0, pf_s - dec_free_s_.load()) : 0.0;  // the first dec_free_s_ of a step earn nothing extra (short steps: the unchanged Q9b behaviour)
    const int min_rounds = ov ? 0 : (pf && n_dec > 0) ? std::max(1, dec_per_chunk_.load()) : (pf ? 0 : 1);  // Q9b: decode ran inside the step when it overlapped
    const auto t_dec0 = clk::now();
    for (int i = 0; i < kMaxRounds; ++i) {
      if (i >= min_rounds && std::chrono::duration<double>(clk::now() - t_dec0).count() >= share_s) break;
      if (i > 0) {  // new arrivals are admitted between decode rounds (they start prefilling after this round)
        bool any = false;
        for (auto& a : acts_) any = any || a->ph == Act::DECODE;
        if (!any) break;
        try {
          admit();
        } catch (const std::exception& ex) {
          std::fprintf(stderr, "[dgxi] admission failed: %s\n", ex.what());
        }
      }
      decode_round();
      if (fatal_.load()) break;  // review 2 (L9)
    }
    acts_.erase(std::remove_if(acts_.begin(), acts_.end(), [](const std::unique_ptr<Act>& a) { return a->ph == Act::END; }), acts_.end());
    publish_bstats();
  }
}

}  // namespace q4m
