#pragma once
// Shared tail of the greedy and the sampling acceptance (device): e[0..n_acc] are the candidate emitted tokens (the accepted drafts, then the token
// after them). Applies the stop / max_new truncation, records the cycle in SpecDev (c, emit[], statistics) and, when `counts` is given, the generated-
// token counts of the sampler's penalties.
#include "engine_q4m/spec.hpp"

namespace q4m {
__device__ __forceinline__ void accept_finish(SpecDev* s, const int32_t* e, int n_acc, int T, int32_t* counts) {
  int c = n_acc + 1, done = 0;
  if (s->force_c > 0) c = min(s->force_c, T);
  for (int i = 0; i < c; ++i) {
    bool stop = s->gen + i + 1 >= s->max_new;
    for (int j = 0; j < s->n_stop && !stop; ++j) stop = s->stop[j] == e[i];
    if (stop) {
      c = i + 1;
      done = 1;
      break;
    }
  }
  s->c = c;
  s->n_acc = n_acc;
  s->done = done;
  s->n_emit = c;
  for (int i = 0; i < c; ++i) s->emit[i] = e[i];
  s->gen += c;
  s->hist[n_acc] += 1;
  for (int k = 1; k < T; ++k) {
    if (k <= n_acc + 1) s->try_pos[k - 1] += 1;
    if (k <= n_acc) s->acc_pos[k - 1] += 1;
  }
  if (counts)
    for (int i = 0; i < c; ++i) counts[e[i]] += 1;
  s->cycle += 1;
}
}  // namespace q4m
