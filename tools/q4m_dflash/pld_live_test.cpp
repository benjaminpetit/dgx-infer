// CPU unit test of csrc/engine_q4m/pld_live.hpp against a brute-force reference of the study's lookup (longest n in 6..3 first, most recent EARLIER occurrence,
// total match length with backward extension cap 64, m = min(maxm, Lx - e) known tokens; L < need -> no proposal, no fall-back to a shorter gram).
//   g++ -O2 -std=c++17 -I csrc tools/q4m_dflash/pld_live_test.cpp -o /tmp/pld_live_test && /tmp/pld_live_test
#include <cstdio>
#include <random>
#include <vector>

#include "engine_q4m/pld_live.hpp"

using namespace q4m;

static int ref_plan(const std::vector<int32_t>& h, int need, int maxm, int32_t* d, int* Lout) {
  const int Lx = (int)h.size() - 1;
  for (int n = 6; n >= 3; --n) {
    if (Lx - n + 1 < 0) continue;
    int e = -1;
    for (int c = Lx - 1; c >= n - 1; --c) {  // most recent earlier end
      bool ok = true;
      for (int j = 0; ok && j < n; ++j) ok = h[c - j] == h[Lx - j];
      if (ok) {
        e = c;
        break;
      }
    }
    if (e < 0) continue;
    int L = n;
    while (L < 64 && e - L >= 0 && h[e - L] == h[Lx - L]) ++L;
    if (Lout) *Lout = L;
    if (L < need) return 0;
    const int m = std::min(maxm, Lx - e);
    for (int j = 0; j < m; ++j) d[j] = h[e + 1 + j];
    return m;
  }
  return 0;
}

int main() {
  std::mt19937 rng(7);
  long checks = 0, hits = 0, bad = 0;
  for (int trial = 0; trial < 60; ++trial) {
    const int vocab = trial % 3 == 0 ? 4 : trial % 3 == 1 ? 12 : 200;  // small vocabularies repeat a lot
    const int plen = 20 + (int)(rng() % 600);
    std::vector<int64_t> prompt(plen);
    for (auto& t : prompt) t = (int64_t)(rng() % vocab);
    std::vector<int32_t> hist(prompt.begin(), prompt.end());
    int32_t t0 = (int32_t)(rng() % vocab);
    hist.push_back(t0);
    PldCfg c;
    c.minlen = trial % 4 == 0 ? 3 : trial % 4 == 1 ? 8 : 12;
    c.maxm = 1 + (int)(rng() % 7);
    c.fp2 = false;
    PldLive p(prompt, t0);
    int last_used = 0;
    for (int step = 0; step < 400; ++step) {
      int32_t d[8] = {0}, r[8] = {0};
      int L = 0, Lr = 0;
      const int m = p.plan(c, d, &L);
      const int mr = ref_plan(hist, c.minlen, c.maxm, r, &Lr);
      ++checks;
      bool same = m == mr;
      for (int j = 0; same && j < m; ++j) same = d[j] == r[j];
      hits += m > 0;
      if (!same) {
        if (bad++ < 5) std::printf("MISMATCH trial %d step %d: m %d vs ref %d\n", trial, step, m, mr);
      }
      // emit 1..4 tokens: each copies the proposal with probability 1/2, else random
      const int n = 1 + (int)(rng() % 4);
      int32_t out[4];
      for (int i = 0; i < n; ++i) out[i] = (m > i && (rng() & 1)) ? d[i] : (int32_t)(rng() % vocab);
      // PLD2: a "batched cycle" (PLD off, tokens still committed): every 5th step the proposal is not used (m_used = 0); PLD -> non-PLD transitions are counted
      const bool batched = step % 5 == 4;
      const long tr0 = p.trans();
      const bool was_pld = last_used > 0;
      p.commit(out, n, batched ? 0 : m);
      if (batched && was_pld && p.trans() != tr0 + 1) ++bad;
      if (!batched && p.trans() != tr0 && !(m == 0 && was_pld)) ++bad;
      last_used = batched ? 0 : m;
      for (int i = 0; i < n; ++i) hist.push_back(out[i]);
    }
  }
  std::printf("pld_live_test: %ld checks, %ld with a proposal, %ld mismatches\n", checks, hits, bad);
  return bad ? 1 : 0;
}
