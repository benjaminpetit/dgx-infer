// PLD1 (docs/qwen4_pld_study.md step 1, results docs/qwen4_results.md "PLD1"): GREEDY prompt-lookup drafting, host side. HOST ONLY, no CUDA.
//
// Per DFlash request (greedy, !sampling) the engine holds a PldLive: the token history (prompt + emitted) and, for n = 3..6, a hash table n-gram -> end index of
// its most recent EARLIER occurrence (whole context, O(1) per token; rebuilt from the prompt tokens of the request, so a prefix-cache restore gives the same
// index). Before each DFlash cycle plan() runs the study's lookup (longest n first, most recent occurrence, total match length L = n + backward extension, cap
// 64, up to maxm tokens that are already known): when L >= minlen the m tokens that followed the occurrence are the drafts of this cycle (verify T = 1 + m rows).
// The lookup is the one validated by the step-0 shadow (pld_shadow.hpp: 0 mismatches over 72k cycles); only the table is different (open addressing).
// The proposal is a function of the committed token history only. Greedy exactness does not depend on it at all: the target verifies every row.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace q4m {

struct PldCfg {
  bool on = false;     // DGXI_PLD=1 (default OFF in stage PLD1)
  int minlen = 12;     // DGXI_PLD_MINLEN: minimum total match length L
  int maxm = 7;        // DGXI_PLD_MAXM: maximum drafts per PLD cycle (1..7)
  bool skip = true;    // DGXI_PLD_SKIP (default 1): a PLD cycle's graph omits the DFlash query pass; the query runs as its own graph only if the next cycle is not PLD
  bool fp2 = true;     // DGXI_PLD_FP2 (default 1): after 2 consecutive PLD cycles that accepted no draft, require L >= 24 until one accepts
  int mtp_minlen = 8;   // PLD2: DGXI_PLD_MTP_MINLEN: minimum total match length L of a PLD cycle inside the MTP solo cycle (P2.0 shadow walk: L8 m7 +4.0 % edit set, L12 +3.1 %)
  int mtp_lowm = 7;     // PLD2 (EXPERIMENTAL, default 7 = no-op; the shadow showed it does not pay): DGXI_PLD_MTP_LOWM: width cap (drafts) of a proposal with L < 12 (history function, exact-safe)
  bool skipchain = false;  // PC: DGXI_PLD_MTP_SKIPCHAIN=1 (default OFF): a PLD cycle of the MTP solo cycle omits its chain steps when the next cycle is predicted to be PLD again (history only); a stand-alone chain launch + sync follows if it is not
  bool mtp = false;    // PLD2: DGXI_PLD_MTP=1 (default OFF in stage PLD2): PLD cycles inside the MTP solo cycle (sampled requests, greedy-with-penalties, hand-offs; M1-off sequences only)
};
inline PldCfg& pld_cfg_mut() {  // env at first use; the test seam pld_set (bindings) changes it between runs of a single-threaded gate
  static PldCfg c = [] {
    PldCfg k;
    if (const char* e = std::getenv("DGXI_PLD")) k.on = e[0] == '1';
    if (const char* e = std::getenv("DGXI_PLD_MINLEN")) k.minlen = std::max(3, std::atoi(e));
    if (const char* e = std::getenv("DGXI_PLD_MAXM")) k.maxm = std::max(1, std::min(7, std::atoi(e)));
    if (const char* e = std::getenv("DGXI_PLD_SKIP")) k.skip = e[0] != '0';
    if (const char* e = std::getenv("DGXI_PLD_FP2")) k.fp2 = e[0] != '0';
    if (const char* e = std::getenv("DGXI_PLD_MTP")) k.mtp = e[0] == '1';  // PLD2
    if (const char* e = std::getenv("DGXI_PLD_MTP_SKIPCHAIN")) k.skipchain = e[0] == '1';
    if (const char* e = std::getenv("DGXI_PLD_MTP_MINLEN")) k.mtp_minlen = std::max(3, std::atoi(e));
    if (const char* e = std::getenv("DGXI_PLD_MTP_LOWM")) k.mtp_lowm = std::max(1, std::min(7, std::atoi(e)));
    return k;
  }();
  return c;
}
inline const PldCfg& pld_cfg() { return pld_cfg_mut(); }

// PLD2: per-sequence host state of the MTP solo cycle with PLD cycles. Auto-K must not learn from PLD cycles: the reached / accepted row counts of a PLD cycle are added to
// the offsets and subtracted again in the auto-K estimate (they are counts of reached rows, i.e. C2 state, never a uniform or a time). kh = K histogram of the MTP cycles.
struct PldMtpSt {
  int off_acc[8] = {0}, off_try[8] = {0};
  long kh[9] = {0};
  long mtp_cyc = 0;
  // PC (chain skip): history-only predictor of "the next cycle is PLD again" (counts per context: 0 = the cycle before was not PLD, 1 = it was) and the skip bookkeeping.
  // sk_ncyc / sk_slot: the cycle (S.n_cycles after it) that left its chain steps unlaunched; valid only for the very next cycle of the same sequence in the same slot.
  long pp[2] = {0, 0}, pt[2] = {0, 0};
  long ev_ncyc = -1;  int ev_ctx = 0, ev_slot = -1;  // the last cycle was PLD: n_cycles after it, its context, slot
  long sk_ncyc = -1;  int sk_slot = -1;
  long sk_n = 0, sk_flush = 0;  // counters: chains skipped, stand-alone chain launches
  bool prev_pld = false;
  double bp_s = 0, bp_t = 0;  // BR (batched row allocator): PLD drafts accepted / trials (a rejection counts as a trial) of this request's batched PLD rows
};

class PldLive {
 public:
  PldLive(const std::vector<int64_t>& prompt, int32_t tok0) {
    const size_t n = prompt.size() + 1;
    hist_.reserve(n + 4096);
    Q_.reserve(n + 4096);
    Q_.push_back(0);
    size_t cap = 1024;
    while (cap < 8 * (n + 4096)) cap <<= 1;
    key_.assign(cap, 0);
    val_.assign(cap, 0);
    for (int64_t t : prompt) push((int32_t)t);
    push(tok0);
  }

  // Proposal for the next cycle: m drafts into d[0..m) (0 = no proposal: the DFlash drafts are used). L = the total match length of the hit.
  int plan(const PldCfg& c, int32_t* d, int* Lout = nullptr) const {
    const int Lx = (int)hist_.size() - 1;  // index of the pending token (the last one)
    const int need = c.fp2 && streak_ >= 2 ? std::max(c.minlen, 24) : c.minlen;
    for (int n = 6; n >= 3; --n) {
      if (Lx - n + 1 < 0) continue;
      const int e = find(gram(Lx, n), n);
      if (e < 0 || e >= Lx) continue;
      bool ok = true;
      for (int j = 0; ok && j < n; ++j) ok = hist_[e - j] == hist_[Lx - j];  // collision guard
      if (!ok) continue;
      int L = n;
      while (L < 64 && e - L >= 0 && hist_[e - L] == hist_[Lx - L]) ++L;
      if (Lout) *Lout = L;
      if (L < need) return 0;  // the longest n decides (as in the shadow): no fall-back to a shorter, more recent gram
      const int m = std::min(c.maxm, Lx - e);
      for (int j = 0; j < m; ++j) d[j] = hist_[e + 1 + j];
      return m;
    }
    return 0;
  }

  // After a cycle: `out` = the emitted tokens, m_used = the drafts of a PLD cycle (0 for a DFlash cycle).
  void commit(const int32_t* out, int n, int m_used) {
    if (m_used > 0) {
      const int acc = std::max(0, n - 1);  // drafts accepted (n = accepted + 1 unless the request ended inside the cycle)
      ++cyc_;
      acc_ += acc;
      full_ += acc >= m_used;
      zero_ += acc == 0;
      streak_ = acc == 0 ? streak_ + 1 : 0;
    } else if (last_pld_) {
      ++trans_;  // PLD2: PLD -> non-PLD transition
    }
    last_pld_ = m_used > 0;
    for (int i = 0; i < n; ++i) push(out[i]);
  }
  void note_flush() { ++flush_; }
  long cyc() const { return cyc_; }
  long acc() const { return acc_; }
  long full() const { return full_; }
  long zero() const { return zero_; }
  long flush() const { return flush_; }
  long trans() const { return trans_; }
  int size() const { return (int)hist_.size(); }

 private:
  static constexpr uint64_t kB = 0x9E3779B97F4A7C15ull | 1ull;
  static uint64_t mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
  }
  static uint64_t bpow(int n) {
    uint64_t r = 1;
    for (int i = 0; i < n; ++i) r *= kB;
    return r;
  }
  // hash of the n tokens ending at index i (Q_[j] = polynomial hash of the first j tokens)
  uint64_t gram(int i, int n) const {
    static const uint64_t pw[7] = {1, bpow(1), bpow(2), bpow(3), bpow(4), bpow(5), bpow(6)};
    const uint64_t g = Q_[i + 1] - Q_[i + 1 - n] * pw[n];
    const uint64_t k = mix64(g ^ ((uint64_t)n << 56));
    return k ? k : 1;
  }
  int find(uint64_t k, int) const {
    const size_t mask = key_.size() - 1;
    for (size_t h = (size_t)k & mask;; h = (h + 1) & mask) {
      if (key_[h] == k) return val_[h];
      if (key_[h] == 0) return -1;
    }
  }
  void put(uint64_t k, int32_t v) {
    if ((cnt_ + 1) * 2 > key_.size()) grow();
    const size_t mask = key_.size() - 1;
    for (size_t h = (size_t)k & mask;; h = (h + 1) & mask) {
      if (key_[h] == k) {
        val_[h] = v;
        return;
      }
      if (key_[h] == 0) {
        key_[h] = k;
        val_[h] = v;
        ++cnt_;
        return;
      }
    }
  }
  void grow() {
    std::vector<uint64_t> ok;
    std::vector<int32_t> ov;
    ok.swap(key_);
    ov.swap(val_);
    key_.assign(ok.size() * 2, 0);
    val_.assign(ok.size() * 2, 0);
    cnt_ = 0;
    for (size_t i = 0; i < ok.size(); ++i)
      if (ok[i]) put(ok[i], ov[i]);
  }
  void push(int32_t t) {
    const int i = (int)hist_.size();
    hist_.push_back(t);
    Q_.push_back(Q_.back() * kB + (uint64_t)(uint32_t)t + 1);
    // the grams that end at the previous token are complete now: an occurrence must be EARLIER than the suffix being looked up
    const int e = i - 1;
    for (int n = 3; n <= 6; ++n)
      if (e - n + 1 >= 0) put(gram(e, n), e);
  }

  std::vector<int32_t> hist_;
  std::vector<uint64_t> Q_, key_;
  std::vector<int32_t> val_;
  size_t cnt_ = 0;
  int streak_ = 0;
  long cyc_ = 0, acc_ = 0, full_ = 0, zero_ = 0, flush_ = 0, trans_ = 0;
  bool last_pld_ = false;
};

}  // namespace q4m
