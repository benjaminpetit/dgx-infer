#pragma once
// q4m fast T=1 decode (docs/qwen4_plan.md Q3): argument structs and launchers of the specialised kernels. Written for qwen4_moe
// dimensions (H 2048, 4 streams, HC rank 256, 32 GDN v-heads, 16 q heads, 256 experts / top-8 / inter 512). Every launcher is allocation free and host-sync free, so a whole decode step can be
// captured into a CUDA graph; all position / token dependent state is read from the device control block (FastCtl).
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "engine_q4m/ops.hpp"

namespace q4m {

// Device control block: advanced by step_end at the end of every step; the host rewrites `tok` for teacher forcing.
struct FastCtl {
  int32_t tok;   // token consumed by the next step
  int32_t pos;   // its position
  int32_t step;  // number of completed steps (index into out_tok)
  int32_t pad;
  int64_t ple_ctx[2];  // the two tokens before `tok` (EOS padded)
};

// ---------------------------------------------------------------------------------------------- fast_gemv.cu
enum : uint8_t { EPI_STORE = 0, EPI_GDNCONV = 1, EPI_COMBINE = 2, EPI_ARGMAX = 3 };
enum : uint8_t { GFMT_BF16 = 0, GFMT_MXFP8 = 1 };
enum : uint8_t { PRO_RAW = 0, PRO_GDNNORM = 1 };
struct GemvSeg {
  const uint8_t* w;   // weight rows (checkpoint layout): BF16 bf16[N][K]; MXFP8 e4m3 [N][K]
  const uint8_t* sc;  // MXFP8 ue8m0 scales [N][K/32]
  int rows;
  uint8_t fmt, aq, epi, pad;  // aq: the activation is the MXFP8 qdq value (else raw bf16)
  bf16* y;                    // segment-local output y[n]
};
struct GemvParams {
  GemvSeg seg[4];
  int nseg = 0;
  int row0[5] = {0, 0, 0, 0, 0};  // cumulative segment row offsets
  int K = 2048;                   // 2048 (BF16 / MXFP8) or 4096 (MXFP8)
  const bf16* x = nullptr;        // [K] activation (PRO_GDNNORM: the GDN core output [4096])
  uint8_t pro = PRO_RAW;
  const bf16* z = nullptr;        // PRO_GDNNORM: gate input z [4096]
  const bf16* gnorm_w = nullptr;  // PRO_GDNNORM: norm weight bf16[128]
  float eps = 1e-6f;
  bf16* dbg_y = nullptr;          // PRO_GDNNORM: optional [4096], the gated-norm output (block 0 writes it)
  // EPI_GDNCONV: bf16[3][8192] time-major state (oldest first) rewritten in place, bf16[8192][4] taps, conv output [8192]
  const bf16* conv_w = nullptr;
  bf16* conv_state = nullptr;
  bf16* conv_out = nullptr;
  // EPI_COMBINE: Xout[s*2048+n] = bf16(Xres + out * 2*sigmoid(inj[s]/4))
  const bf16* Xres = nullptr;
  const bf16* inj = nullptr;
  bf16* Xout = nullptr;
  // EPI_ARGMAX: per-block (value, row) partials (value desc, row asc)
  float* am_val = nullptr;
  int* am_idx = nullptr;
  bool pdl = false;
};
int gemv(const GemvParams&, cudaStream_t);  // returns the number of blocks (= ARGMAX partials)

// ---------------------------------------------------------------------------------------------- fast_hc.cu
struct HcFastArgs {
  const bf16* X;        // [4][2048] residual stream
  const float* norm_w;  // f32[8192]
  float eps = 1e-6f;
  const bf16* down;     // [256][8192]
  const bf16* inject;   // [4][8192] (null: final mixer)
  const bf16* up;       // [8192][256]
  float* part;          // f32[4][260] split-K partials
  float* rr;            // f32[4]
  bf16* bi;             // [2048] block input
  bf16* inj;            // [4] injection logits (null for the final mixer)
  bf16* dbg_xn = nullptr;       // optional [8192]
  bf16* dbg_lowrank = nullptr;  // optional [256]
};
void hc_down(const HcFastArgs&, cudaStream_t);
void hc_up_mix(const HcFastArgs&, cudaStream_t);

// ---------------------------------------------------------------------------------------------- fast_gdn.cu
struct GdnStepArgs {
  const bf16* conv_out;  // [8192] q | k | v after conv + silu
  const bf16* b;         // [32] beta logits
  const bf16* a;         // [32] decay logits
  const float* A_log;    // [32]
  const float* dt_bias;  // [32]
  float* S;              // f32[32][128 k][128 v] (the reference layout), updated in place
  bf16* core;            // [4096] bf16 recurrence output
};
void gdn_step(const GdnStepArgs&, cudaStream_t);
// T sequential steps of gdn_step (conv_out [T][8192], b / a [T][32], core [T][4096]): the new recurrence kernel behind the reference
// layer path (used to re-measure the GDN rows; the kernel itself is T = 1).
void gdn_rec_seq(const bf16* conv, const bf16* a, const bf16* b, const float* A_log, const float* dt_bias, float* S, int T, bf16* core,
                 cudaStream_t);

// ---------------------------------------------------------------------------------------------- fast_attn.cu
struct AttnPrepArgs {
  const FastCtl* ctl;
  const bf16* qg;   // [16][512]  (q | gate per head)
  const bf16* k;    // [2][256]
  const bf16* v;    // [2][256]
  const bf16* iq;   // [640] = 4 indexer q heads x 128 | raw key 128
  const bf16 *q_norm, *k_norm, *iq_norm, *ik_norm;
  bf16* qn;         // [16][256]
  bf16* gate;       // [16][256]
  bf16* iqq;        // [4][128]
  void *kc, *vc;    // [max_seq][2][256] bf16 or e4m3
  bf16* raw;        // [max_seq][128]
  bf16* ck;         // [max_seq/4][128]
  bool fp8;
  float ks, vs;
  bf16* dbg_k = nullptr;  // optional [2][256]: rope'd k
};
void attn_prep(const AttnPrepArgs&, cudaStream_t);

struct SelArgs {
  const FastCtl* ctl;
  const bf16* iqq;    // [512]
  const bf16* ck;     // [nb][128]
  int32_t* sel;       // [2052]
  int max_seq;
  float* ws = nullptr;  // LX: score workspace (pf_dec_ws_bytes(max_seq)); required when max_seq / 4 + 1 > 16384 blocks (65,536 tokens)
};
void qsa_select(const SelArgs&, cudaStream_t);
// Q9b: with an engine max_seq beyond 65,536 rows every select launches the two long-select kernels as well (they return at once for a row with fewer than
// 16,385 blocks, the on-chip kernel owns it). A graph for rows that are known to be short is captured without them (same results, 2 launches fewer per attention
// row-layer). The flag is read when a launch is made (captured); callers key their graphs by it. Default: long path on.
void qsa_select_set_long(bool on);
struct SelLongGuard {
  explicit SelLongGuard(bool on) { qsa_select_set_long(on); }
  ~SelLongGuard() { qsa_select_set_long(true); }
};
constexpr int QSA_ONCHIP_MAX_NB = 16384;  // the on-chip decode select scores at most this many blocks (16 per thread of 1024)

constexpr int ATTN_SPLITS = 48;
constexpr int ATTN_PART_ROW = 2 * ATTN_SPLITS * 8 * 258;  // floats of partials
struct AttnArgs {
  const bf16* q;      // [16][256]
  const bf16* gate;   // [16][256]
  const void *kc, *vc;
  const int32_t* sel;
  float* part;
  bool fp8;
  float scale;        // 0.0625 (x k_scale for fp8)
  float vs;           // 1 (v_scale for fp8)
  bf16* ao;           // [4096]
};
void attn_decode(const AttnArgs&, cudaStream_t);
// Speed hunt (attention lanes): prep / select / attention of up to ATTN_LANES mutually independent rows in one launch per phase (blockIdx.z = lane); every lane is
// bitwise the single-row launch with the same arguments. Each lane needs its own sel / part scratch. qsa_select_lanes has no long-select path (rows < 65,536).
// Independence: attn_prep rows of ONE sequence are not independent (a row's compressed key reads the raw keys of the rows before it), so prep lanes take one row per
// sequence. Select / split / combine of a row read only cache rows and compressed blocks at or below the row's own position, so they may run after the prep of
// later rows of the same sequence, and all rows of a verify (same sequence or not) can share one select / attention launch.
constexpr int ATTN_LANES = 16;  // TC2: rows of a batched cycle (a sequence has at most 8)
struct AttnPrepLanes {
  AttnPrepArgs a[ATTN_LANES];
  int n = 0;
};
struct SelLanes {
  SelArgs a[ATTN_LANES];
  int n = 0;
};
struct AttnLanes {
  AttnArgs a[ATTN_LANES];
  int n = 0;
};
void attn_prep_lanes(const AttnPrepLanes&, cudaStream_t);
void qsa_select_lanes(const SelLanes&, cudaStream_t);
void attn_decode_lanes(const AttnLanes&, cudaStream_t);
bool qsa_select_long_on();
// QS (one-pass QSA select, env DGXI_QSA_ONEPASS=1): the T <= 8 rows of ONE sequence (row t at position ctl[0].pos + t, ctl rows consecutive) select in one score pass
// over the compressed keys + the exact long select; the sel rows are [T][2052] (the lane layout). ws = qsa_onepass_ws_floats(max_seq) floats, 16 B aligned.
struct QsOnePass {
  const FastCtl* ctl;  // [T] rows
  const bf16* iqq;     // [T][512]
  const bf16* ck;      // [nb][128]
  int32_t* sel;        // [T][2052]
  float* ws;
  int ld;              // pf_dec_ws_ld(max_seq)
  int T;
  int max_seq;
};
void qsa_select_onepass(const QsOnePass&, cudaStream_t);
// QB (batched cycle, DGXI_QSA_ONEPASS=1): up to 4 sequences, each a QsOnePass over ITS rows (row r of the cycle: ctl[r] own position, ws + r * ld, sel + r * 2052; the
// sequences' rows are consecutive from row 0 and their ws / ctl / sel pointers are the cycle's base + row0 * stride, which the launcher checks); each sequence
// reads its own ck / iqq. At most 8 rows in all.
struct QsOnePassLanes {
  QsOnePass a[4];
  int n = 0;
};
void qsa_select_onepass_b(const QsOnePassLanes&, cudaStream_t);
size_t qsa_onepass_ws_floats(int max_seq);
inline int qsa_onepass_ld(int max_seq) { return (max_seq / 4 + 1 + 3) / 4 * 4; }  // == pf_dec_ws_ld
bool qsa_onepass_on();
void qsa_onepass_set(bool on);
bool qsa_onepass_b_on();  // QB: the batched cycles use the one-pass select too (env DGXI_QSA_ONEPASS_B=1 and DGXI_QSA_ONEPASS=1)
void qsa_onepass_b_set(bool on);

// ---------------------------------------------------------------------------------------------- fast_moe.cu
struct MoeFastArgs {
  const bf16* bi;            // [2048] block input
  const bf16* router_w;      // [256][2048] bf16 (router logits GEMV is a separate launch)
  const bf16* rlog;          // [256] router logits followed by the shared-gate logit at [256]
  int32_t* ids;              // [8] expert ids, ascending (topk kernel output)
  float* wts;                // [8] routing weights in the same order
  const uint8_t *w13, *s13, *w2, *s2;
  const float* qs;           // f32[256][4]: gs1, alpha1, gs2, alpha2 (host-computed exactly as the reference)
  const bf16 *shg_w, *shu_w, *shd_w;  // shared expert BF16 [512][2048], [512][2048], [2048][512]
  float* hq;                 // f32[9][512]: A4-decoded (routed) / bf16 (shared) intermediate values
  const bf16* Xm;            // [8192] state the MoE output is combined into
  const bf16* inj;           // [4]
  bf16* Xout;                // [8192]
  bf16* moe_out = nullptr;      // optional [2048]
  bf16* dbg_shared = nullptr;   // optional [2048] bf16 shared expert output (before the gate)
  bf16* dbg_routed = nullptr;   // optional [2048]
};
void moe_topk(const bf16* rlog, int32_t* ids, float* wts, cudaStream_t);
void moe_gate_up(const MoeFastArgs&, cudaStream_t);
void moe_down_combine(const MoeFastArgs&, cudaStream_t);

// ---------------------------------------------------------------------------------------------- fast_misc.cu
void fast_set_pdl(bool on);
void embed_tok(const bf16* E, const FastCtl* ctl, bf16* X, cudaStream_t);
struct PleArgs {
  const FastCtl* ctl;
  const uint8_t* table;      // e4m3 rows [R][128]
  float scale;               // bf16 weight_scale as f32
  const int64_t *mult, *sizes, *offsets;  // device copies of the checkpoint hash buffers (3, 16, 16)
  int64_t eos;
  bf16* rows;                // [2048] decoded rows (16 x 128)
  int64_t* ids = nullptr;    // optional [16]
};
void ple_lookup_dev(const PleArgs&, cudaStream_t);
struct PleMixArgs {
  bf16* X;                   // [8192] updated in place
  const bf16* key;           // [8192] key_proj output
  const bf16* value;         // [2048]
  const float *norm_key, *norm_query, *norm_conv;  // f32[8192]
  const bf16* conv_w;        // bf16[8192][4]
  bf16* hist;                // bf16[9][8192] (shifted in place)
  float eps = 1e-6f;
  bf16* dbg_delta = nullptr;  // optional [8192]
};
void ple_mix(const PleMixArgs&, cudaStream_t);
// 1 block of 1024: reduce the ARGMAX partials, advance the control block: out_tok[step++] = tok_new.
void step_end(const float* am_val, const int* am_idx, int n_part, FastCtl* ctl, int32_t* out_tok, cudaStream_t);
void l2_flush_read(const void* p, size_t bytes, uint32_t* sink, cudaStream_t);
// synthetic KV fill for speed measurements: random small values into positions [0, n) of one attention layer's caches
void synth_fill(void* kc, void* vc, bf16* raw, bf16* ck, int n, bool fp8, uint32_t seed, cudaStream_t);
// compressed-key build from the raw indexer keys (the reference ops order): ck[b] = rope(rms(mean4(raw[4b..4b+3]))) for b < nb
// phase V: p3 = i32 [nrows][3] mRoPE positions of the prompt rows of an image sequence (null: text), off = rope offset of the rows after them
void ck_build(const bf16* raw, int nb, const bf16* ik_norm, bf16* ck, cudaStream_t, const int32_t* p3 = nullptr, int nrows = 0, int off = 0);

}  // namespace q4m
