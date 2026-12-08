// PLD shadow measurement (docs/qwen4_pld_study.md step 0, results docs/qwen4_pld_shadow.md). HOST ONLY, LOG ONLY: nothing here touches the device, the
// engine state, the drafts or the sampler. Enabled by DGXI_PLD_SHADOW=1 (default off: the Runner never constructs a PldShadow, no code path changes).
//
// Per request the tracker holds the token history (prompt + emitted) and, per n in 3..6, a hash map from the n-gram to the end index of its most recent
// earlier occurrence (whole context, O(1) per token). Before every speculative cycle it computes what prompt-lookup drafting would propose (the rule of the
// study: longest n first, most recent occurrence, continuation of up to 7 tokens that are already known, total match length L = n + backward extension, cap 64)
// and, as the emitted tokens arrive (this cycle's and later ones), how many of the proposed tokens equal the tokens that were really emitted: the greedy PLD
// accepted count (greedy decoding emits the argmax chain, so an exact prefix match IS the PLD acceptance); for a sampled request it is the prefix match with
// the emitted sample (a real sampled acceptance with a one-hot q is accepted with probability p(d) per token and is not measured here).
// The records and tokens go to a per-request binary dump (DGXI_PLD_DUMP=dir, optional) and the aggregates to the request log line and stderr.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace q4m {

struct PldMarkers {  // token ids of <think>, </think>, <tool_call>, </tool_call>; -1 = unknown (class 0 everywhere)
  int32_t think_open = -1, think_close = -1, tool_open = -1, tool_close = -1;
};

inline bool pld_shadow_enabled() {
  static const bool on = [] {
    const char* e = std::getenv("DGXI_PLD_SHADOW");
    return e && e[0] == '1';
  }();
  return on;
}

inline PldMarkers pld_markers() {
  PldMarkers m;
  const char* e = std::getenv("DGXI_PLD_MARKERS");  // "think_open,think_close,tool_open,tool_close"
  if (e) std::sscanf(e, "%d,%d,%d,%d", &m.think_open, &m.think_close, &m.tool_open, &m.tool_close);
  return m;
}

class PldShadow {
 public:
  // one record per speculative cycle: what PLD would have proposed INSTEAD of the real drafter at the start of this cycle
  struct Rec {
    int32_t pos;      // history length (prompt + emitted) at the start of the cycle
    int32_t n_emit;   // tokens the real cycle emitted (after the max_new truncation)
    int32_t drafter;  // 1 = DFlash2 solo cycle, 0 = MTP solo cycle, 2 = batched cycle (MTP K = 1)
    int32_t rows;     // verify rows of the real cycle (solo cycles; -1 for a batched cycle)
    int32_t n;        // matched n-gram length of the lookup (3..6), 0 = no hit
    int32_t L;        // total match length (n + backward extension, cap 64)
    int32_t m;        // proposed tokens (<= 7)
    int32_t a;        // PLD accepted drafts = longest common prefix of the proposal with the tokens emitted afterwards
    int32_t cls;      // 0 prose, 1 thinking, 2 inside a tool call, at the start of the cycle
    int32_t dist;     // distance (positions) from the end of the history to the end of the matched occurrence
    float ms;         // PLD2: engine cycle time (ms) of a solo cycle, -1 = batched / unknown
    int32_t live;     // PLD2: 1 = this cycle ran a LIVE PLD cycle (DGXI_PLD_MTP / DGXI_PLD), 0 = the real drafter's cycle
  };
  static constexpr int kGates[4] = {0, 8, 12, 16};  // minimum total match length of the variants (0 = any hit, n >= 3)
  struct Agg {
    long hits = 0, zero = 0, sum_a = 0, sum_m = 0;
  };

  PldShadow(const std::vector<int32_t>& prompt, bool sampled, uint64_t id, const PldMarkers& mk) : hist_(prompt), plen_((int)prompt.size()), sampled_(sampled), id_(id), mk_(mk) {
    // class at the start of generation: the template ends the prompt inside <think> (thinking on) or after </think> (thinking off)
    cls_ = 0;
    for (int i = (int)prompt.size() - 1, k = 0; i >= 0 && k < 16; --i, ++k) {
      if (prompt[i] == mk_.think_open && mk_.think_open >= 0) {
        cls_ = 1;
        break;
      }
      if (prompt[i] == mk_.think_close && mk_.think_close >= 0) break;
    }
    for (int n = 0; n < 4; ++n) idx_[n].reserve(1024);
  }

  // The first token (the prefill's) enters the history; the first proposal is made for the first cycle.
  void begin(int32_t tok0) {
    append(tok0);
    ++n_out_;
    propose();
  }

  // After a speculative cycle: `out` = the tokens it emitted (after truncation), drafter / rows describe it. The record of THIS cycle was made before it ran.
  void on_cycle(const int32_t* out, int n, int drafter, int rows, float ms = -1.f, int live = 0) {
    if (recs_.empty()) return;
    Rec& r = recs_.back();
    r.n_emit = n;
    r.drafter = drafter;
    r.rows = rows;
    r.ms = ms;
    r.live = live;
    ++cyc_;
    if (drafter == 1) ++df_cyc_;
    df_tok_ += n;
    if (rows > 0) rows_ += rows;
    for (int i = 0; i < n; ++i) {
      append(out[i]);
      ++n_out_;
    }
    propose();
  }

  // End of the request: proposals that never got their continuation are resolved with what was emitted; the aggregates and the dump are produced.
  std::string finish(int finish_code) {
    (void)finish_code;
    if (!recs_.empty() && recs_.back().n_emit < 0) recs_.pop_back();  // the proposal made after the last cycle: no cycle ran for it
    for (auto& p : pend_) fold(p);
    pend_.clear();
    Agg ag[4];
    Agg cl[3];
    long ccyc[3] = {0, 0, 0};
    for (const Rec& r : recs_) {
      ccyc[r.cls]++;
      if (r.n == 0) continue;
      for (int g = 0; g < 4; ++g)
        if (r.L >= kGates[g] && r.m >= 1) {
          ag[g].hits++;
          ag[g].zero += r.a == 0;
          ag[g].sum_a += r.a;
          ag[g].sum_m += r.m;
        }
      if (r.L >= 12) {
        cl[r.cls].hits++;
        cl[r.cls].zero += r.a == 0;
        cl[r.cls].sum_a += r.a;
        cl[r.cls].sum_m += r.m;
      }
    }
    char b[1024];
    int o = std::snprintf(b, sizeof b, "s=%d cyc=%ld df_cyc=%ld tok=%ld rows=%ld", sampled_ ? 1 : 0, cyc_, df_cyc_, df_tok_, rows_);
    const char* nm[4] = {"any", "L8", "L12", "L16"};
    for (int g = 0; g < 4; ++g)
      o += std::snprintf(b + o, sizeof b - o, " %s=%ld/%ld/%ld/%ld", nm[g], ag[g].hits, ag[g].zero, ag[g].sum_a, ag[g].sum_m);  // hits / a=0 / sum a / sum m
    for (int c = 0; c < 3; ++c)
      o += std::snprintf(b + o, sizeof b - o, " c%d=%ld:%ld/%ld/%ld", c, ccyc[c], cl[c].hits, cl[c].zero, cl[c].sum_a);  // class: cycles : L12 hits / a=0 / sum a
    dump();
    return std::string(b);
  }

  const std::vector<Rec>& recs() const { return recs_; }

 private:
  static uint64_t mix(uint64_t h, uint32_t t) {
    h ^= (uint64_t)t + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 32;
    return h;
  }
  uint64_t gram(int end, int n) const {  // hash of hist_[end - n + 1 .. end]
    uint64_t h = (uint64_t)n * 0x1000193ull;
    for (int i = end - n + 1; i <= end; ++i) h = mix(h, (uint32_t)hist_[i]);
    return h;
  }
  void append(int32_t t) {
    const int i = (int)hist_.size();
    hist_.push_back(t);
    for (auto& p : pend_) {  // resolve the proposals that cover this position
      if (p.done) continue;
      const int j = i - p.start;
      if (j < 0) continue;
      if (j < p.m && p.tok[j] == t) {
        if (++p.a == p.m) p.done = true;
      } else {
        p.done = true;
      }
      if (p.done) fold(p);
    }
    while (!pend_.empty() && pend_.front().done) pend_.erase(pend_.begin());
    if (i >= plen_) {  // class state machine over the generated tokens
      if (t == mk_.think_open && mk_.think_open >= 0) cls_ = 1;
      else if (t == mk_.think_close && mk_.think_close >= 0) cls_ = 0;
      else if (t == mk_.tool_open && mk_.tool_open >= 0) cls_ = 2;
      else if (t == mk_.tool_close && mk_.tool_close >= 0) cls_ = 0;
    }
  }
  struct Pend {
    int rec = 0, start = 0, m = 0, a = 0;
    int32_t tok[7] = {0};
    bool done = false;
  };
  void fold(Pend& p) {
    if (p.rec >= 0 && p.rec < (int)recs_.size()) recs_[p.rec].a = p.a;
    p.rec = -1;
  }
  void propose() {
    const int Lx = (int)hist_.size() - 1;  // last index
    // index every n-gram that ends at or before Lx - 1 (an occurrence must be EARLIER than the current suffix)
    for (int i = ins_; i < Lx; ++i)
      for (int n = 3; n <= 6; ++n)
        if (i - n + 1 >= 0) idx_[n - 3][gram(i, n)] = i;
    if (Lx > ins_) ins_ = Lx;
    Rec r{};
    r.ms = -1.f;
    r.pos = (int32_t)hist_.size();
    r.n_emit = -1;
    r.cls = cls_;
    for (int n = 6; n >= 3; --n) {
      if (Lx - n + 1 < 0) continue;
      auto it = idx_[n - 3].find(gram(Lx, n));
      if (it == idx_[n - 3].end()) continue;
      const int e = it->second;
      bool ok = e < Lx;
      for (int j = 0; ok && j < n; ++j) ok = hist_[e - j] == hist_[Lx - j];  // hash collision guard
      if (!ok) continue;
      int L = n;
      while (L < 64 && e - L >= 0 && hist_[e - L] == hist_[Lx - L]) ++L;
      const int m = std::min(7, Lx - e);
      r.n = n;
      r.L = L;
      r.m = m;
      r.dist = Lx - e;
      Pend p;
      p.rec = (int)recs_.size();
      p.start = Lx + 1;
      p.m = m;
      for (int j = 0; j < m; ++j) p.tok[j] = hist_[e + 1 + j];
      pend_.push_back(p);
      break;
    }
    recs_.push_back(r);
  }
  void dump() const {
    const char* dir = std::getenv("DGXI_PLD_DUMP");
    if (!dir || !dir[0]) return;
    char path[512];
    std::snprintf(path, sizeof path, "%s/req%llu.pld", dir, (unsigned long long)id_);
    FILE* f = std::fopen(path, "wb");
    if (!f) return;
    int32_t h[8] = {0x32444c50 /* "PLD2": records of 12 int32 (ms as float, live) */, plen_, n_out_, (int32_t)recs_.size(), sampled_ ? 1 : 0, 0, (int32_t)id_, 0};
    std::fwrite(h, 4, 8, f);
    std::fwrite(hist_.data(), 4, hist_.size(), f);
    std::fwrite(recs_.data(), sizeof(Rec), recs_.size(), f);
    std::fclose(f);
  }

  std::vector<int32_t> hist_;
  int plen_;
  bool sampled_;
  uint64_t id_;
  PldMarkers mk_;
  int cls_ = 0;
  int ins_ = 0;  // n-grams ending at indices < ins_ are indexed
  int32_t n_out_ = 0;
  long cyc_ = 0, df_cyc_ = 0, df_tok_ = 0, rows_ = 0;
  std::unordered_map<uint64_t, int32_t> idx_[4];
  std::vector<Rec> recs_;
  std::vector<Pend> pend_;
};

}  // namespace q4m
