#pragma once
// q4m speculative decoding (docs/qwen4_plan.md Q5): argument structs and launchers of the multi-row (T = 1..8) kernels used by the verify pass
// and the MTP drafter. Written for the qwen4_moe dims.
//
// Bitwise contract: row t of every kernel that touches the main model performs, per row, exactly the arithmetic of the corresponding Q3 T=1
// kernel in fast_*.cu (same chunking, same fused-multiply-add order, same reductions), so a verify row equals a T=1 step bit for bit.
// Row-major scratch layout: row t of a [8][N] buffer starts at t * N (strides are fixed by the kernels, see each struct).
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "engine_q4m/fast.hpp"

namespace q4m {

constexpr int TMAX = 16;  // TC2: row buffers for up to 16 rows of a batched cycle (needs DGXI_TC_ROWS=1: the CUDA-core row kernels take at most 8)

// ------------------------------------------------------------------------------------------------------------------ spec_gemv.cu
// Multi-row segment-table GEMV: T activation rows share every weight row read. Same arithmetic per row as fast_gemv.cu (gemv_kernel).
// Formats: MXFP8 (K = 2048 / 4096, W8A8 with the activation quantised per row) and BF16 (K = 2048 / 4096).
struct RSeg {
  const uint8_t* w;
  const uint8_t* sc;
  int rows;
  uint8_t fmt, aq, epi, a16;  // a16 (DQ): MXFP8 weights with bf16 activations (aq = 0)
  bf16* y;      // y[t * ystride + n]
  int ystride;
};
struct RGemvParams {
  RSeg seg[4];
  int nseg = 0;
  int row0[5] = {0, 0, 0, 0, 0};
  int K = 2048;
  int T = 1;
  const bf16* x = nullptr;  // x[t * xstride + k]
  int xstride = 2048;
  uint8_t pro = PRO_RAW;    // PRO_GDNNORM: x = core [T][4096] (xstride 4096), z [T][4096]
  const bf16* z = nullptr;
  const bf16* gnorm_w = nullptr;
  float eps = 1e-6f;
  // optional (MXFP8 segments only, K 2048 / 4096): x is already the MXFP8 qdq activation [T][xstride] made by rquant_rows / rgnorm_rows; the prologue copies it
  const bf16* xq = nullptr;
  // EPI_COMBINE: Xout[t * 8192 + s * 2048 + n] = bf16(Xres[..] + out * 2 sigmoid(inj[t * 8 + s] / 4)); the out value goes to seg.y as well
  const bf16* Xres = nullptr;
  const bf16* inj = nullptr;
  bf16* Xout = nullptr;
  // EPI_ARGMAX: per-(row, block) partials am_val[t * am_stride + block]
  float* am_val = nullptr;
  int* am_idx = nullptr;
  int am_stride = 4096;
  int occ_cap = 0;  // review 4 (C3): > 0 caps the blocks-per-SM figure that sizes the grid (the 8-row chunks of a T > 8 argmax launch must all use the same grid)
  const int32_t* active = nullptr;  // optional: *active == 0 -> the launch does nothing (chain-skip of the drafter)
  bool pdl = false;
};
int rgemv(const RGemvParams&, cudaStream_t);  // returns the number of blocks
// MXFP8 qdq of T activation rows once (instead of once per CTA in the GEMV prologue): dst[t * K + k] = bf16(qdq(src[t * xstride + k])); K a multiple of 32
void rquant_rows(const bf16* src, int xstride, bf16* dst, int T, int K, cudaStream_t);
// GDN out_proj prologue as its own launch: gated RMSNorm (32 heads x 128) + qdq of core x [T][xstride] with gate z: dst [T][4096]
void rgnorm_rows(const bf16* x, const bf16* z, int xstride, const bf16* gnorm_w, float eps, bf16* dst, int T, cudaStream_t);
void rgemv_warm();

// ------------------------------------------------------------------------------------------------------------------ spec_hc.cu
struct RHcArgs {
  int T = 1;
  const bf16* X;        // [T][8192]
  const float* norm_w;  // f32[8192]
  float eps = 1e-6f;
  const bf16* down;     // [256][8192]
  const bf16* inject;   // [4][8192] (null: final mixer)
  const bf16* up;       // [8192][256]
  float* part;          // f32[T][4][260]
  float* rr;            // f32[T][4]
  bf16* bi;             // [T][2048]
  bf16* inj;            // [T][8]
  bf16* bi2 = nullptr;  // K1 fix 5: optional second copy of bi (the DFlash tap rows), written by the same lane with the same value
};
void rhc_down(const RHcArgs&, cudaStream_t);
void rhc_up_mix(const RHcArgs&, cudaStream_t);

// ------------------------------------------------------------------------------------------------------------------ spec_gdn.cu
struct RGdnArgs {
  int T = 1;
  const bf16* conv_out;  // [T][8192]
  const bf16* ba;        // [T][64]: b [0..32), a [32..64)
  const float* A_log;
  const float* dt_bias;
  float* Sa;             // the two state buffers of the layer; the device parity picks input and output
  float* Sb;
  const int32_t* par;    // parity (SpecDev.par): 0 -> read Sa write Sb, 1 -> read Sb write Sa
  const int32_t* nrow;   // optional: rows to run (replay after a partial accept); null -> T
  bf16* core;            // [T][4096]
};
void rgdn_rec(const RGdnArgs&, cudaStream_t);
struct RConvArgs {
  int T = 1;
  const bf16* qkv;     // [T][8192] pre-conv rows
  const bf16* hist;    // [3][8192] (oldest first)
  const bf16* conv_w;  // [8192][4]
  bf16* conv_out;      // [T][8192]
};
void rgdn_conv(const RConvArgs&, cudaStream_t);
// Q9b: the same kernels over the sequences of a batched cycle in ONE launch (grid.y / grid.z = sequence): per-sequence arguments in a parameter array, the
// per-sequence arithmetic is untouched (a sequence's blocks run the single-sequence code on its own pointers).
constexpr int kBatchSeq = 4;
struct RGdnBatch {
  int n = 0;
  RGdnArgs a[kBatchSeq];
};
struct RConvBatch {
  int n = 0;
  RConvArgs a[kBatchSeq];
};
void rgdn_rec_b(const RGdnBatch&, cudaStream_t);
void rgdn_conv_b(const RConvBatch&, cudaStream_t);

// ------------------------------------------------------------------------------------------------------------------ spec_moe.cu
// Union MoE of T rows. Main model: NVFP4 routed experts (W4A4) + BF16 shared expert. Drafter: BF16 routed experts + BF16 shared expert.
struct RMoeArgs {
  int T = 1;
  bool bf16_experts = false;  // drafter layer
  bool fp4_experts = false;   // DQ: with bf16_experts, the drafter's experts are NVFP4 weight-only (w13 / s13 / w2 / s2, qs[e * 4 + 1] / [e * 4 + 3] = the global scales)
  const bf16* bi;             // [T][2048]
  const bf16* rlog;           // [T][264]: 256 router logits, then the shared gate logit at [256]
  int32_t* ids;               // [T][8] ascending expert ids
  float* wts;                 // [T][8]
  int32_t* u_exp;             // [128]
  uint32_t* u_mask;           // [128]
  int8_t* u_slot;             // [128][8] for T <= 8 rows, [128][16] above (TC2: the TC kernels take up to 16 rows)
  int32_t* n_u;               // [4]: n_u[0] = union size, n_u[1] = arrival counter of the top-k blocks (zero between launches)
  const uint8_t *w13, *s13, *w2, *s2;  // NVFP4 experts
  const float* qs;                     // f32[256][4]
  const bf16 *g_up, *g_down;           // BF16 experts: fused [256][1024][2048], [256][2048][512]
  const bf16 *shg_w, *shu_w, *shd_w;
  float* hq;                  // bf16[T][9][512] (h = bf16(silu(g) * u); the buffer is f32-sized)
  bf16* hd;                   // unused (the down kernel requantises h into shared memory)
  const bf16* Xm;             // [T][8192]
  const bf16* inj;            // [T][8]
  bf16* Xout;                 // [T][8192]
};
void rmoe_topk(const RMoeArgs&, cudaStream_t);  // top-8 of every row + the union (the last block to finish builds it)
void rmoe_gate_up(const RMoeArgs&, cudaStream_t);
void rmoe_down_combine(const RMoeArgs&, cudaStream_t);
void rmoe_warm();
// DQ: BF16 [E][per_expert] -> NVFP4 weight-only codes / block scales; gs_out[e * 4 + gs_slot] = the expert's global scale (device pointer)
void rmoe_quant_fp4(const bf16* w, int E, long per_expert, uint8_t* q, uint8_t* sc, float* gs_out, int gs_slot, cudaStream_t s);

// ------------------------------------------------------------------------------------------------------------------ spec_misc.cu
// Device-resident state of the speculative cycle (one instance). Written by the cycle kernels; a copy lands in pinned host memory after every
// cycle. Host-written at spec start: max_new .. stop[], conf_tau (every cycle).
struct SpecDev {
  int32_t tok;     // pending token (the next token to consume, position pos)
  int32_t pos;     // its position
  int32_t par;     // GDN state parity (0: the state lives in gdn_[L].S, 1: in the second buffer)
  int32_t c;       // rows committed by the last cycle
  int64_t ple_ctx[2];
  int32_t max_new, gen, n_stop, max_seq;
  int32_t stop[16];
  float conf_tau;  // chain-skip / verify gating threshold (<= 0: always produce)
  int32_t cycle;
  int32_t T;       // rows of the last verify
  int32_t n_acc;   // drafts accepted (before stop / max_new / max_seq truncation)
  int32_t done;
  int32_t skip;    // position already at max_seq: nothing committed
  int32_t n_emit;
  int32_t n_prod;  // valid drafts for the next cycle
  int32_t mpos;    // MTP position of the next chain step
  int32_t emit[8];
  int32_t draft[8];
  float conf[8];
  int32_t hist[9];
  int32_t acc_pos[8], try_pos[8];
  int32_t act;     // chain step active flag (written by mtp_chain_ctl, read by the drafter's lm_head / pick)
  int32_t force_c; // test seam: > 0 forces the committed row count (min(force_c, T))
  int32_t pad;     // phase V: the sequence's rope offset (rope position of a decode row = row + pad; 0 for a text-only sequence)
};
// Per-row control blocks of a verify / catch-up pass built from the device state: ctl[t] = {tok_t, pos0 + t, 0, 0, ple_ctx_t};
// vtok[t] = tok_t. Row 0 = the pending token, rows 1.. = the drafts. mctl[t] (drafter rows) is filled by mtp_prep_kernel.
void spec_prep(SpecDev* s, FastCtl* ctl, int32_t* vtok, int T, cudaStream_t);
void embed_rows(const bf16* E, const FastCtl* ctl, bf16* X, int T, cudaStream_t);  // X[t][s*2048+i] = E[tok_t][i]
// Greedy acceptance. argmax tokens a[0..T) (device): n_acc = longest prefix with vtok[k + 1] == a[k]; truncation by stop / max_new / max_seq.
void spec_accept(SpecDev* s, const int32_t* vtok, const int32_t* a, int T, cudaStream_t);
void argmax_rows(const float* am_val, const int* am_idx, int n_part, int am_stride, int T, int32_t* out_tok, cudaStream_t);
// Commit: GDN conv states, PLE history, position / token / PLE context, parity flip
struct RCommitArgs {
  int T;
  SpecDev* s;
  const int32_t* a;       // argmax tokens [T]
  const int32_t* vtok;    // tokens consumed by the rows [T]
  bf16* conv_hist[30];    // [3][8192] per GDN layer
  const bf16* conv_rows[30];  // [8][8192] pre-conv rows of the layer
  bf16* ple_hist;         // [9][8192]
  const bf16* ple_normed; // [8][8192]
  int n_gdn;
};
void spec_commit(const RCommitArgs&, cudaStream_t);
// PLE: gate + norms per (stream, row) and the dilation-3 conv per row; hist is only read here (the commit shifts it)
struct RPleArgs {
  int T;
  bf16* X;               // [T][8192] updated in place
  const bf16* key;       // [T][8192]
  const bf16* value;     // [T][2048]
  const float *norm_key, *norm_query, *norm_conv;
  const bf16* conv_w;
  const bf16* hist;      // [9][8192]
  bf16* gv;              // [T][8192]
  bf16* gvn;             // [T][8192] (normed; also the commit's rows)
  float eps;
};
void rple_gate(const RPleArgs&, cudaStream_t);
void rple_conv(const RPleArgs&, cudaStream_t);

// ---- drafter kernels
struct MtpPreArgs {
  int T;
  const bf16* E;           // embed table
  const FastCtl* ctl;      // tokens (ctl[t].tok)
  const bf16* X4;          // [T][8192] hidden rows (pre-final-mixer states of the main model / the drafter's own previous state)
  const float* norm_e;     // f32[2048]
  const float* norm_h;     // f32[8192]
  float eps;
  bf16* e1;                // [T][2048] normalised embedding
  bf16* h1;                // [T][8192] normalised hidden
};
void mtp_pre_norm(const MtpPreArgs&, cudaStream_t);
void mtp_merge_rows(const bf16* h, const bf16* e, int T, bf16* X, cudaStream_t);  // X[t][s*2048+i] = bf16(h[t][s*2048+i] + e[t][i])
// Row selection: out[0..n) = rows[row_idx] where row_idx = max(c, 1) - 1 (c from the device state); also the state row of the drafter
void select_row(const SpecDev* s, const bf16* rows, int stride, bf16* out, cudaStream_t);
// Draft pick: argmax + softmax confidence of one logits row (V = 248320); writes draft[k], conf[k] (k = n_prod or 0 when `first`)
void draft_pick(SpecDev* s, const bf16* logits, int mode, int nv, const int32_t* map, cudaStream_t);  // map: position -> token id of an ordered draft vocabulary (nullptr: identity)
void gather_rows(const bf16* W, const int32_t* ids, int n, bf16* out, cudaStream_t);  // out[i][0..H) = W[ids[i]][0..H)
  // mode 0: first draft of the cycle (resets n_prod = 1); 1: chain step
// Drafter controls
void mtp_catch_ctl(SpecDev* s, FastCtl* mctl, const int32_t* a, int T, cudaStream_t);  // mctl[t] = {a_t, pos0 + t}
void mtp_chain_ctl(SpecDev* s, FastCtl* mctl1, cudaStream_t);  // one row {draft[n_prod-1], mpos}; sets s->act (prefix confidence gate), advances mpos
void mtp_chain_arm(SpecDev* s, cudaStream_t);                  // s->act = 1 (start of the chain)

// ------------------------------------------------------------------------------------------------------------------ spec_sample.cu
// Exact speculative rejection sampling: device-resident sampling parameters (graphs never depend on
// their values). temperature == 0 reaches them only with penalties (SAMP_F_GREEDY_PEN: argmax of the penalised logits).
struct SampDev {
  float temperature, top_p, min_p, rep, pres, freq;
  int32_t top_k, v_valid;  // v_valid: ids >= v_valid are padding of the model vocabulary (masked)
  int32_t flags, pad;
  uint64_t seed;  // offset 40
};
static_assert(sizeof(SampDev) == 48, "SampDev layout");
// SAMP_F_STATS / sample_fast_stats count the 2048-window fast paths of the old single-block kernel only; the K2 multi-block chain (default) has no window and leaves them 0.
enum { SAMP_F_FULL_RADIX = 1, SAMP_F_GREEDY_PEN = 2, SAMP_F_STATS = 4 };
// K2: give back the multi-block workspace lane of a scratch buffer about to be freed (seams that allocate scr per call); counts of sample_rows launches that
// used the multi-block chain / fell back to the single-block kernel (test hook: a seam must not fall back).
void sample_rows_release(const float* scr);
void sample_rows_counts(unsigned long long* chain, unsigned long long* fallback);
void sample_fast_stats(unsigned long long out[8], bool reset);
// Rows of processed distributions (penalties -> temperature -> min_p -> top_k -> top_p, vLLM order). Row t uses logits[t] and the counts of the generated
// tokens plus vtok[1..t]; rows t < T - 1 have the draft x = vtok[t + 1] (pacc[t] = p_t(x), res[t] = a sample of p_t without x), row T - 1 has no draft
// (full[T - 1] = a sample of p_t). Uniforms: Philox4x32-10(seed, index of the generated token = pos + t + 1, purpose). pos = pos_fixed if >= 0 else
// SpecDev.pos (dev_ctr). scr: f32 [T][V] scratch. pdump (test seam): f32 [T][V] processed probabilities.
struct SampArgs {
  const bf16* logits = nullptr;
  int V = 0;
  const SampDev* sp = nullptr;
  const int32_t* counts = nullptr;
  const uint32_t* pbits = nullptr;
  const int32_t* vtok = nullptr;
  int T = 1;
  const void* dev_ctr = nullptr;  // const SpecDev*
  int pos_fixed = -1;
  float* scr = nullptr;
  float* pacc = nullptr;
  int32_t* res = nullptr;
  int32_t* full = nullptr;
  float* pdump = nullptr;
  // M1 (sampled drafts): q != nullptr means the drafts of rows t < T - 1 were drawn from the drafter's distribution q_t = q[t * qstride .. + V) (token space,
  // zero outside the draft vocabulary) by draft_sample: pacc[t] = min(1, p_t(x) / q_t(x)) and res[t] = a sample of norm(max(p_t - q_t, 0)) (Leviathan).
  const float* q = nullptr;
  int qstride = 0;
};
void sample_rows(const SampArgs&, cudaStream_t);
// Sampling acceptance: accept draft k (k = 1..T-1) while u_k < pacc[k-1], then res[n_acc] (or full[T-1]); the emitted tokens go to tok_out[0..T), counts updated.
void spec_accept_samp(SpecDev* s, const int32_t* vtok, int32_t* tok_out, int T, const SampDev* sp, int32_t* counts, const float* pacc, const int32_t* res,
                      const int32_t* full, cudaStream_t);
// Test seam: n_trials generations of G = 2 tokens from synthetic rows p [G + K][V] f32 through the production decision rule (cycles of K drafts).
void spec_accept_test(const float* p, const int32_t* d, int V, int K, int n_trials, uint64_t seed, unsigned long long* h1, unsigned long long* h2,
                      unsigned long long* hc, cudaStream_t);
// PLD2 seam (docs/qwen4_pld2_plan.md 2.5): 3-token generations with a per-cycle choice between a deterministic "MTP" proposal and a "PLD" proposal, production decision kernels. See spec_sample.cu.
void pld_mtp_test(const float* p, const float* q, const int32_t* dM, const int32_t* dP, const int32_t* mP, const int32_t* nM, int V, int L, int rule, int n_trials, uint64_t seed,
                  unsigned long long* h1, unsigned long long* h2, unsigned long long* h23, unsigned long long* hfirst, unsigned long long* hsrc, cudaStream_t);
// M1: draw a draft from q = the drafter's softmax at the request's sampling parameters (penalties on the counts and the earlier drafts, temperature, min_p,
// top_k, top_p over the draft vocabulary; the same processing as the target's) instead of taking its argmax. Writes draft[k] / conf[k] (= max q) / n_prod like
// draft_pick (mode 0 = first draft of the cycle, 1 = chain step, skipped when s->act == 0) and q (token space, row k of `q`, zero outside the draft vocabulary).
// The uniform is Philox(seed, position of the draft token, PH_DRAFT) from the request's own stream (the verifier uses other purposes). scr: f32 [nv] scratch.
// pos_fixed >= 0 replaces s->pos (test seam).
struct DraftSampArgs {
  SpecDev* s = nullptr;
  const bf16* logits = nullptr;  // drafter logits over the draft vocabulary positions [nv]
  int mode = 0;
  int nv = 0;
  const int32_t* map = nullptr;  // position -> token id (nullptr: identity)
  const SampDev* sp = nullptr;
  const int32_t* counts = nullptr;
  const uint32_t* pbits = nullptr;
  float* scr = nullptr;
  float* q = nullptr;
  int qstride = 0;
  int pos_fixed = -1;
  float qscale = 1.f;  // q's temperature = request temperature * qscale (always 1 in production; any q is a valid proposal)
};
void draft_sample(const DraftSampArgs&, cudaStream_t);
bool q_draft_default();  // DGXI_SPEC_Q (default on): sampled drafts for requests with temperature > 0
void set_q_draft_default(bool);
// Test seam: n_trials generations of G = 2 tokens through the production M1 kernels (draft_sample, sample_rows, spec_accept_samp) on synthetic rows: p logits
// [L][V] (L >= K + 2), q logits [L][nd]; draft r of the cycle starting at s is drawn from q row s + r. Histograms as spec_accept_test.
void m1_test(const bf16* plog, const bf16* qlog, int L, int V, int nd, const int32_t* map, int K, int n_trials, const SampDev& sp, unsigned long long* h1,
             unsigned long long* h2, unsigned long long* hc);
// Non-speculative sampled step end: tok = full[0] -> counts
void samp_count(const int32_t* full, int32_t* counts, cudaStream_t);

}  // namespace q4m
