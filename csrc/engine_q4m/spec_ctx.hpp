#pragma once
// Shared definitions of the speculative-decoding context (moved out of spec.cpp unchanged, Q9 concurrency: spec_batch.cpp and slots.cpp use them too).
// Include after engine.hpp, fast.hpp, fast_ctx.hpp and spec.hpp.
#include <cuda_runtime.h>

#include <chrono>
#include <map>
#include <memory>
#include <stdexcept>
#include <vector>

#include "engine_q4m/engine.hpp"
#include "engine_q4m/fast.hpp"
#include "engine_q4m/fast_ctx.hpp"
#include "engine_q4m/pld_live.hpp"
#include "engine_q4m/spec.hpp"

namespace q4m {

constexpr int NGDN = 30;
constexpr int AMS = 4096;  // argmax partials per row

struct RowBufs {
  bf16 *Xm, *X0;
  float *part, *rr;
  bf16 *bi, *inj_a, *inj_m;
  bf16 *z, *ba, *core, *attn_out;                 // GDN scratch (main model; `ba` of the verify is per layer in SpecCtx)
  bf16 *qg, *kk, *vv, *iq, *qn, *gate, *iqq, *ao;
  bf16* oq;  // MXFP8 qdq of the o_proj / out_proj input rows [T][4096]
  int32_t* sel;
  float* attn_part;
  int32_t* selL = nullptr;   // speed hunt (attention lanes): [ATTN_LANES][2052], one selection per lane
  float* partL = nullptr;    // [ATTN_LANES][ATTN_PART_ROW]
  float* opws = nullptr;     // QS: one-pass select score workspace (qsa_onepass_ws_floats)
  bf16* rlog;
  int32_t* ids;
  float* wts;
  int32_t* u_exp;
  uint32_t* u_mask;
  int8_t* u_slot;
  int32_t* n_u;
  float* hq;
  bf16* hd;
  bf16 *ple_rows, *ple_key, *ple_val, *gv, *gvn;  // PLE rows (main)
  bf16 *e1, *h1, *ee, *hh;                        // drafter pre-stage
};

inline RSeg rseg(const Linear& l, uint8_t epi, bf16* y, int ystride) {
  RSeg g{};
  g.w = static_cast<const uint8_t*>(l.w.ptr);
  g.sc = static_cast<const uint8_t*>(l.scale.ptr);
  g.rows = l.N;
  g.fmt = l.fmt == WFmt::MXFP8 ? GFMT_MXFP8 : GFMT_BF16;
  g.aq = (l.fmt == WFmt::MXFP8 && !l.a16) ? 1 : 0;
  g.a16 = (l.fmt == WFmt::MXFP8 && l.a16) ? 1 : 0;
  g.epi = epi;
  g.y = y;
  g.ystride = ystride;
  return g;
}
inline void rfinish(RGemvParams& p) {
  p.row0[0] = 0;
  for (int i = 0; i < p.nseg; ++i) p.row0[i + 1] = p.row0[i] + p.seg[i].rows;
}

// Resumable prefill state of the bound slot (Engine::pf_start / pf_step / pf_finish)
struct SpecRun {
  std::vector<int64_t> prompt;
  int T = 0, CH = 1024, c0 = 0;
  bool started = false, fast_mtp = true;
  std::vector<uint16_t> hid_last, x4_last;
  int df_done = 0;  // S4: DFlash draft ring holds the context rows of positions [df_done - 2048, df_done) (restored ring: the resume row; cold: 0)
  std::chrono::steady_clock::time_point t0;
  // Q9b: the prefill step in flight (pf_step_begin .. pf_step_end)
  bool in_step = false;
  int sn = 0, sL = 0;
  std::vector<int64_t> sub;
  std::vector<uint16_t> shid, sx4;
  std::chrono::steady_clock::time_point tmain;
  // PF1 (DGXI_PF_DEFER_AHEAD): the PLE read-ahead of the next chunk, issued after the first layers of this step are launched instead of before them
  bool ahead_pend = false;
  size_t ahead_from = 0;
  int ahead_n = 0;
  int64_t ahead_cx[2] = {0, 0};
};

struct Engine::SpecCtx {
  // review 3 (q10 H12): graphs and pinned host blocks are released with the context (the device has been synchronised by ~Engine)
  ~SpecCtx() {
    for (auto& kv : graphs) cudaGraphExecDestroy(kv.second);
    if (host) cudaFreeHost(host);
    if (hostB) cudaFreeHost(hostB);
    if (pcfg) cudaFreeHost(pcfg);
  }
  DeviceBuffer pool;
  size_t off = 0;
  template <class T>
  T* take(size_t n) {
    const size_t a = (n * sizeof(T) + 255) & ~size_t(255);
    if (off + a > pool.bytes) throw std::runtime_error("q4m spec pool exhausted");
    T* p = reinterpret_cast<T*>(static_cast<char*>(pool.ptr) + off);
    off += a;
    return p;
  }
  SpecDev* dev = nullptr;
  SpecDev* host = nullptr;  // pinned
  int32_t* pcfg = nullptr;  // pinned {tau bits, force_c}
  FastCtl *ctl = nullptr, *mctl = nullptr, *mctl1 = nullptr;
  int32_t *vtok = nullptr, *am_tok = nullptr;
  bf16 *XA = nullptr, *XB = nullptr, *XF = nullptr;
  float *am_val = nullptr;
  int* am_idx = nullptr;
  bf16* logits = nullptr;  // [TMAX][V] verify logits
  bf16 *mx2 = nullptr, *mrows = nullptr, *hrow = nullptr, *mlogits = nullptr;
  bf16 *g_qkv = nullptr, *g_conv = nullptr, *g_ba = nullptr;
  RowBufs rb{}, mb{};
  std::map<int, DeviceBuffer> S2;
  std::vector<int> gi;  // layer -> GDN index
  DeviceBuffer mck;     // MTP compressed keys
  std::map<int, cudaGraphExec_t> graphs;
  bool gpdl = false, gfp8 = false;
  int nd = VOCAB, gnd = VOCAB;  // draft vocabulary (rows of the lm_head the drafter scores)
  Engine::SpecOpts o;
  bool active = false, done = false;
  bool fatal = false;  // review 3 (q10 M2): a staged-row check failed in a cycle of this sequence: device and host state disagree until the next pf_start
  int T_next = 2, K_next = 3;
  SpecDev last{};  // host copy after the previous sync
  // statistics
  double ms_cycles = 0, ms_begin = 0;
  int64_t n_cycles = 0, n_tokens = 0;
  int64_t n_rows = 0;
  double alpha_num[8] = {0}, alpha_den[8] = {0};
  bool warmed = false;
  // sampling (Phase 6d port)
  SampDev* samp = nullptr;
  int32_t* counts = nullptr;
  uint32_t* pbits = nullptr;
  float* scr = nullptr;
  float* sout = nullptr;  // pacc f32 [8] @0, res i32 [8] @8, full i32 [8] @16
  float* qtokB = nullptr;  // M1: [kMaxSlots][8][VOCAB] the drafter's distribution q of each pending draft (token space, 0 outside the draft vocabulary)
  float* qtok = nullptr;   // the bound slot's block
  bool sampling = false;  // the cycles of the current generation sample
  bool df = false;        // S2: this generation drafts with DFlash2 (set by pf_start; greedy solo requests only)
  int df_k = 3;           // S2: drafts per DFlash cycle
  std::unique_ptr<PldLive> pld;  // PLD1: prompt-lookup state of a greedy DFlash request (DGXI_PLD=1)
  bool pld_noq = false;          // PLD1: the last cycle was a PLD cycle whose graph omitted the DFlash query pass (the block in S.dev->draft is stale)
  PldMtpSt pst;                  // PLD2: auto-K offsets for PLD cycles + K histogram of the MTP cycles
  bool samp_ready = false;
  SpecRun run;
  // ---- Q9 concurrency: per-slot device blocks (the bound slot i uses base + i); slot_swap points dev / mx2 / samp / counts / pbits at them
  SpecDev* devB = nullptr;     // [kMaxSlots]
  bf16* mx2B = nullptr;        // [kMaxSlots][H4]
  SampDev* sampB = nullptr;    // [kMaxSlots]
  int32_t* countsB = nullptr;  // [kMaxSlots][VOCAB]
  uint32_t* pbitsB = nullptr;  // [kMaxSlots][VOCAB / 32 + 2]
  SpecDev* hostB = nullptr;    // pinned [kMaxSlots]
  bf16* hrowB = nullptr;       // [kMaxSlots][H] drafter sample hidden of the first draft
  bf16* mlogitsB = nullptr;    // [kMaxSlots][VOCAB] drafter logits of the first draft
};

// M1: the sequence bound to `S` draws its drafts from q (a sampled request with temperature > 0 that did not opt out); greedy and temperature-0-with-penalties
// requests keep the deterministic argmax drafts.
template <class C>
inline bool spec_m1_on(const C& S) { return S.sampling && S.o.q_draft && S.o.sp.temperature > 0.f; }  // (S3 review: the batch handoff sets q_draft itself, spec_batch.cpp)

// Per-slot state that lives in the FastCtl / PfImpl / SpecCtx members while the slot is bound (slot_swap exchanges it with the parked copy here).
struct Engine::SlotX {
  ~SlotX() {  // review 3 (q10 H12)
    if (gexec) cudaGraphExecDestroy(gexec);
    if (gexec_s) cudaGraphExecDestroy(gexec_s);
    for (auto& kv : graphs) cudaGraphExecDestroy(kv.second);
  }
  // FastCtx
  std::map<int, DeviceBuffer> ck;
  int ck_pos = -1;
  cudaGraphExec_t gexec = nullptr;
  bool g_pdl_key = false, g_fp8_key = false;
  cudaGraphExec_t gexec_s = nullptr;  // SH2
  bool gs_pdl_key = false, gs_fp8_key = false;
  // PfImpl (the prefill's compressed keys)
  std::map<int, DeviceBuffer> pf_ck;
  std::map<int, int> pf_ck_have;
  // SpecCtx
  std::map<int, DeviceBuffer> S2;
  DeviceBuffer mck;
  std::map<int, cudaGraphExec_t> graphs;
  bool gpdl = false, gfp8 = false;
  int nd = VOCAB, gnd = VOCAB;
  Engine::SpecOpts o;
  bool active = false, done = false, fatal = false;
  int T_next = 2, K_next = 3;
  SpecDev last{};
  double ms_cycles = 0, ms_begin = 0;
  int64_t n_cycles = 0, n_tokens = 0, n_rows = 0;
  double alpha_num[8] = {0}, alpha_den[8] = {0};
  bool sampling = false, samp_ready = false;
  bool df = false;  // S2
  int df_k = 3;
  std::unique_ptr<PldLive> pld;  // PLD1
  bool pld_noq = false;
  PldMtpSt pst;  // PLD2
  SpecRun run;  // resumable prefill (pf_start / pf_step / pf_finish)
};

}  // namespace q4m
