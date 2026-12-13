#pragma once
// q4m reference engine (docs/qwen4_plan.md Q2): the slow, literal CUDA forward of qwen4_moe. One class owning the weights, the
// recurrent / KV state and a scratch arena; every public entry point takes and returns host arrays (bf16 as uint16 bit patterns)
// or runs end to end on the device. No kernel here is tuned: this is the correctness reference for Q3+.
#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "engine_q4m/ops.hpp"
#include "engine_q4m/weights.hpp"

namespace q4m {
struct RSeg;  // spec.hpp (DQ)

struct FastCtl;  // fast.hpp (Q5 declarations below only name pointers to it)
struct SpecDev;  // spec.hpp
struct RGemvParams;  // spec.hpp
struct ScrGroup;     // screen_head.hpp (SH2)
bool q_draft_default();  // spec.hpp (M1: sampled drafts for requests with temperature > 0; DGXI_SPEC_Q=0 turns it off)
int df_default_drafter();  // dflash_q4m.cpp (S2: 1 = DFlash2 block drafter by default; env DGXI_SPEC_DRAFTER=dflash or set_dflash_default(true); default 0 = MTP)
class PleStage;  // ple_q4m_stage.hpp (PLE n-gram offload)
class VisionTower;  // vis_q4m.hpp (phase V: image input)
struct PleStats;

struct HostTensor {
  std::string dtype;  // bf16 f32 i32 i64 u8
  std::vector<int64_t> shape;
  std::vector<uint8_t> data;
};

struct EngineConfig {
  std::vector<int> layers;  // empty = all
  bool load_ple = true, load_mtp = true, load_experts = true, load_lm_head = true, verify = false;
  int max_seq = 8192;
  bool kv_fp8 = false;
  int moe_mode = 0;      // 0 = NVFP4 experts through mma.sync block-scaled FP4 (A4 activations), 1 = exact fp32 emulation of the same operands
  size_t arena_mib = 6144;
  // ---- PLE n-gram table placement (csrc/engine_q4m/ple_q4m_stage.{hpp,cpp}; docs/qwen4_results.md "PLE n-gram table offload"). 0 = resident (the
  // default: unchanged speed and bits, none of the offload code runs), 1 = shadow (table resident, every reader also stages from the sidecar and
  // compares), 2 = disk (the 19 GiB table is not loaded; every reader is fed from the sidecar).
  int ngram_mode = 0;
  std::string ngram_sidecar;
  int ngram_threads = 128, ngram_lru_mib = 128, ngram_timeout_ms = 30000;
  bool ngram_early = true, ngram_direct = true;
  bool load_vision = false;  // phase V: load the vision tower (model.visual.*, 0.83 GiB) so that prompts may carry images
};

// Phase V: one image of a prompt as the text model sees it. `offset` = prompt row of its first <|image_pad|>; gh x gw = its token grid (after the 2x2
// merge), row-major; feat = bf16 [gh * gw][2048] vision features on the device, or null when none of its rows is prefilled (rows restored from the cache).
struct SeqImage {
  int offset = 0, gh = 0, gw = 0;
  std::shared_ptr<DeviceBuffer> feat;
};

class Engine {
 public:
  Engine(const std::string& model_dir, const EngineConfig& cfg);
  ~Engine();

  const ModelConfig& model() const { return c_; }
  const LoadReport& load_report() const { return rep_; }
  void reset();      // main model state: GDN, KV, PLE context, position
  void mtp_reset();  // MTP layer KV
  int pos() const { return pos_; }
  void set_tap(bool v) { tap_ = v; }
  void set_kv_fp8(bool v) { kv_fp8_ = v; }
  void set_moe_mode(int m) { moe_mode_ = m; }
  std::map<std::string, HostTensor> take_taps();

  // One decoder layer teacher-forced on a host state X [T,4H] (bf16 bits); `ids` are the new tokens (PLE at layer 1), pos0 the
  // position of row 0 (must equal the layer's KV length).
  std::vector<uint16_t> layer(int L, const std::vector<uint16_t>& X, const std::vector<int64_t>& ids, int pos0);
  // MoE block on x [T,H]: routed (bf16), shared (bf16, ungated) and the shared-gate logit [T] of layer L (or the MTP layer if L == n_layers).
  void moe(int L, const std::vector<uint16_t>& x, int T, std::vector<uint16_t>& routed, std::vector<uint16_t>& shared, std::vector<uint16_t>& gl);
  // MXFP8 / BF16 projection of layer L by name: gdn.out, gdn.qkv, gdn.z, attn.q/k/v/o (act-quantised when MXFP8)
  std::vector<uint16_t> linear(int L, const std::string& which, const std::vector<uint16_t>& x, int T);
  // Full forward over new tokens ids at position `start` (<0: continue); returns final-mixer rows [T,H] and the pre-mixer state [T,4H].
  void forward(const std::vector<int64_t>& ids, int start, std::vector<uint16_t>& hidden, std::vector<uint16_t>& X4);
  std::vector<uint16_t> logits(const std::vector<uint16_t>& hidden, int R);  // [R,V] bf16
  std::vector<int64_t> argmax_logits(const std::vector<uint16_t>& hidden, int R);
  // MTP drafter step as in the image: ids [T] next tokens, X4 [T,4H] the pre-mixer state of the previous step, pos0 first position.
  void mtp_forward(const std::vector<int64_t>& ids, const std::vector<uint16_t>& X4, int pos0, std::vector<uint16_t>& sample, std::vector<uint16_t>& X2);
  // NVFP4 activation quantiser probe (same kernel the experts use): x [R,K] bf16 -> packed codes [R,K/2] and e4m3 scale bytes [R,K/16]
  void quant_probe(const std::vector<uint16_t>& x, int R, int K, float gs, std::vector<uint8_t>& codes, std::vector<uint8_t>& sc);
  void gdn_state(int L, std::vector<uint16_t>& conv_hist, std::vector<float>& S);
  float ple_scale() const { return w_.ple.scale; }

  // ---- Q3 fast T = 1 decode (decode_fast.cpp). Shares the weights, the GDN / PLE state and the KV caches with the reference path;
  // the compressed indexer keys are a fast-path cache (rebuilt by fast_begin). The reference path stays the comparison oracle.
  void fast_begin(bool pdl);  // allocate on first use; (re)build the compressed keys and the device counters from the host state
  // One decode step on token `tok` at position pos(); returns the greedy next token (argmax of the bf16 logits, ties to the lowest id).
  int64_t fast_step(int64_t tok, bool graph, std::vector<uint16_t>* logits);
  std::vector<int64_t> fast_generate(int64_t tok, int n, bool graph);  // n steps with device-side token feedback
  std::vector<double> fast_time(int steps, bool graph);                // per-step GPU ms (events), device feedback
  void fast_synth(int n, uint32_t seed);  // synthetic KV / raw indexer keys for positions [0, n) and pos = n (speed measurements)
  // One layer on a host state X [4H] (bf16 bits) at position pos() with token `tok` as the current token (PLE at layer 1), taps on if set.
  // `ov` (test seam): stage-boundary overrides {attn_hc.block_input, attn_hc.inj_logits, mlp_hc.state_in, mlp_hc.block_input, mlp_hc.inj_logits}
  // replace the fast values by the reference's after they were tapped, so each stage is compared from bit-identical inputs.
  std::vector<uint16_t> fast_layer(int L, const std::vector<uint16_t>& X, int64_t tok,
                                   const std::map<std::string, std::vector<uint16_t>>& ov = {});
  void snapshot();            // GDN / PLE state, position and KV lengths
  void restore(int L = -1);   // all (-1) or the state one layer owns
  std::map<std::string, double> fast_kbench(const std::string& which, int iters, int pos);
  void set_pdl(bool v);
  void set_gdn_fast_rec(bool v) { gdn_fast_rec_ = v; }  // reference layer path with the new (Q3) GDN recurrence kernel
  // ================================================================================================================
  // Q4 fast chunked prefill (csrc/engine_q4m/pf_q4m_driver.cpp, kernels pf_q4m_*.cu). Self-contained section: new members only.
  // The state it reads and writes is the Q2 engine state (GDN hist / S [h][k][v], KV caches kc / vc / raw, PLE history, pos_), so decode
  // (Q2 reference path or the Q3 fast decode) continues from it.
  // ================================================================================================================
  struct PfOpts {
    int gdn_prec = 1;     // chunked GDN: 1 = hi + lo bf16 operands, 0 = single bf16 pass
    int moe_bm = 0;       // routed-expert CTA row tile: 0 auto, 64 / 96 / 128
    int sel_min_nb = 513;  // with the long-context workspace (max_seq > 16384): rows with at least this many blocks use the tiled select
    bool profile = false;  // per-scope GPU times (pf_profile)
    bool attn_psplit = false;  // investigation (Q4-LC): attention P as hi + lo bf16 in the PV product
    uint64_t slow_mask = 0;  // investigation (Q4-LC): bit L set = layer L of prefill() runs on the Q2 reference path (layer_dev), the rest on the fast kernels
    int tail_rows = 0;     // > 0: keep the last rows of every layer output state of the latest chunk (pf_tail), for long-context comparisons
  };
  void pf_configure(const PfOpts& o);
  // Chunked fast prefill of `ids` at position `start` (< 0: continue). Returns the last `tail` rows of the final-mixer output [tail, H]
  // and of the pre-mixer state [tail, 4H] (tail <= the size of the last chunk). Chunks of `chunk` rows (multiple of 64 for bitwise
  // chunk invariance; <= 0: 8192).
  void prefill(const std::vector<int64_t>& ids, int start, int chunk, int tail, std::vector<uint16_t>& hidden, std::vector<uint16_t>& X4);
  // One layer on the fast kernels, teacher-forced like layer() (same taps).
  std::vector<uint16_t> layer_fast(int L, const std::vector<uint16_t>& X, const std::vector<int64_t>& ids, int pos0);
  // MoE block on the fast kernels (like moe()).
  void moe_fast(int L, const std::vector<uint16_t>& x, int T, std::vector<uint16_t>& routed, std::vector<uint16_t>& shared, std::vector<uint16_t>& gl);
  std::map<int, std::vector<uint16_t>> pf_tail();  // layer -> [rows][4H] bf16 post-layer state of the last tail_rows rows (rows <= chunk)
  std::map<std::string, double> pf_profile();  // scope -> GPU ms accumulated since the last call (cleared)

  // ================================================================================================================
  // Q5 MTP speculative decoding (csrc/engine_q4m/spec.cpp, spec_*.cu). Self-contained section: new members only.
  // Greedy and exact-sampling cycles: verify T = 2..8 rows (bitwise the T = 1 fast step per row) + BF16 MTP drafter, one host sync per cycle.
  // State is shared with the Q2 / Q3 / Q4 paths; spec_end() writes the committed state back (position, GDN parity, PLE context).
  // ================================================================================================================
  struct SamplingParams {
    float temperature = 0.f, top_p = 1.f, min_p = 0.f, repetition_penalty = 1.f, presence_penalty = 0.f, frequency_penalty = 0.f;
    int top_k = 0;
    uint64_t seed = 0;
  };
  struct SpecOpts {
    std::shared_ptr<const std::vector<SeqImage>> images;  // phase V: the images of the prompt (null = text only)
    SamplingParams sp;       // used when `sample` is set (temperature > 0, or temperature 0 with penalties)
    int k = 3;               // drafts per cycle (1..7); <= 0: adaptive (auto-K from the cost table and the measured acceptance)
    float tau = 0.f;         // gating threshold on the prefix confidence of the drafts: > 0 fixed, 0 off, < 0 auto (cost model)
    bool graph = true;       // CUDA graphs (verify per T, one chain step)
    bool pdl = true;
    int max_new = 256;       // generation limit (tokens, the prefill token included)
    std::vector<int32_t> stop;
    int chunk = 1024;        // prefill chunk (also the drafter prefill chunk)
    int draft_vocab = 65536; // > 0: the drafter scores only the first N lm_head rows (a draft-vocabulary subset: BPE ids are roughly frequency ordered; the verify is exact either way); 0 = all rows
    bool sample = false;     // exact rejection sampling (SpecSampling) instead of greedy acceptance
    int drafter = df_default_drafter();  // S2: 0 = MTP chain drafter, 1 = DFlash2 block drafter (greedy requests of a single sequence; sampled / resumed / batched requests use MTP)
    bool q_draft = q_draft_default();  // M1: drafts of a request with temperature > 0 are drawn from the drafter's distribution q and verified with min(1, p / q) and the residual max(p - q, 0) (Leviathan); false: deterministic argmax drafts, accept with p(draft)
    // Q7 serving (csrc/engine_q4m/session.cpp). resume > 0: the state was restored (restore()) to a snapshot taken at position `resume` of the same
    // prompt (a multiple of the prefill chunk): spec_begin skips the reset and prefills only prompt[resume..). snap_at > 0 (multiple of the chunk,
    // > resume, < prompt size): snapshot() is taken when the prefill reaches that position. cancel: polled between prefill chunks (SpecCancelled).
    int resume = 0;
    int snap_at = 0;
    const std::atomic<bool>* cancel = nullptr;
    // Q8 multi-entry prefix cache (session.cpp). pre_write(a, b): called before the rows [a, b) of the KV caches (main layers and the drafter) are written by a
    // prefill chunk. on_boundary(c0): called at the top of every prefill chunk after `resume` (the state is that of a cold run's prefill at row c0).
    std::function<void(int, int)> pre_write;
    std::function<void(int)> on_boundary;
    // Q9b: rows computed per prefill step (a multiple of `chunk`; 0 or <= chunk: one chunk, as before). The snapshot grid stays `chunk`: a step never crosses
    // a row where on_boundary / snap_at wants to act. next_stop(c0): the first multiple of `chunk` above c0 at which on_boundary may act (INT_MAX: none).
    // The prefill is bitwise chunk invariant (Q4), so the state at every grid row is that of a 1024-row run.
    int compute_chunk = 0;
    std::function<int(int)> next_stop;
    // S4: the drafter ring (DFlash2 draft K / V ring, Engine::df_snap_bytes() bytes) saved in the restored snapshot (LightSnap::df); null = the entry has none (the
    // resumed request then uses MTP). Read by pf_start only, never kept.
    const DeviceBuffer* df_ring = nullptr;
  };
  struct SpecCancelled : std::runtime_error {
    SpecCancelled() : std::runtime_error("cancelled") {}
  };
  // review 3 (M5): thrown by spec_cycle_batch BEFORE any device work when the plan cannot include one slot (not decoding, no room, another draft vocabulary):
  // the Runner ends that request and runs the cycle again for the others (their state is untouched).
  struct BatchSlotError : std::runtime_error {
    int slot;
    BatchSlotError(int s, const std::string& m) : std::runtime_error(m), slot(s) {}
  };
  void inject_batch_fail(int slot) { inj_batch_slot_.store(slot); }  // test seam: the next batched plan that contains `slot` throws BatchSlotError for it (one shot)
  void set_sel_short(bool on) { sel_short_ = on; }  // Q9b test seam: false = every graph keeps the long-select kernels (the Q9 behaviour)
  int pf_pos() const;  // Q9b: rows of the resumable prefill done so far (bound slot)
  bool spec_snap_taken() const { return snap_taken_; }  // snapshot() taken by the latest spec_begin (at its snap_at)
  struct MemInfo {
    size_t free_b = 0, total_b = 0, mem_available = 0;
    size_t ple_resident_bytes = 0, ple_host_bytes = 0, ple_pinned_bytes = 0, ple_device_bytes = 0;  // the PLE table's placement
    int ple_mode = 0;
  };
  MemInfo mem_info();
  void mem_guard(size_t extra_bytes);  // throws unless MemAvailable >= 4 GiB + extra_bytes
  int max_seq() const { return cfg_.max_seq; }
  bool kv_fp8() const { return kv_fp8_; }
  // Prefill the prompt (Q4 fast chunked prefill + MTP prefill), take the first token (argmax of the reference lm_head, as the Q3 baseline
  // does) and produce the first drafts. Returns that token. spec_done() is true if it already stops the generation.
  int32_t spec_begin(const std::vector<int64_t>& prompt, const SpecOpts& o);
  // One cycle: verify the pending token + drafts, accept, commit, drafter catch-up and the chain of drafts for the next cycle.
  // Returns the emitted tokens (>= 1).
  std::vector<int32_t> spec_cycle();
  bool spec_done() const;
  // Writes the committed state back into the engine (position, PLE context, GDN state) so fast_step / reference paths continue from it.
  // Returns the pending token (generated, not yet consumed).
  int32_t spec_end();
  // Generates until max_new tokens or a stop token: the tokens emitted (prefill token first).
  std::vector<int32_t> spec_generate(const std::vector<int64_t>& prompt, const SpecOpts& o);
  std::map<std::string, double> spec_stats();  // cycles, tokens, histogram, per-position acceptance, timings (ms)
  std::map<std::string, double> spec_profile(int T, int iters, bool chain);  // per-stage GPU ms of a verify pass (T rows) / a chain step (needs spec_begin)
  // Test seams -----------------------------------------------------------------------------------------------------------------
  // Verify rows on `toks` (toks[0] = the pending token at pos(), the rest the drafts) from the current engine state. force_c > 0 forces the
  // committed rows. Fills logits [T][V] (bf16 bits), the argmax tokens, the committed count and the pre-mixer state rows [T][4H]. The state
  // afterwards is the committed one (spec_end() writes it back).
  void spec_test_verify(const std::vector<int32_t>& toks, int force_c, bool graph, bool pdl, std::vector<uint16_t>& logits,
                        std::vector<int32_t>& argmax, int& committed, std::vector<uint16_t>& x4);
  // Drafter step seam: MTP rows on (ids, X4 rows) at MTP position pos0 through the fast kernels; returns the sample hidden rows [T][H], states [T][4H].
  void spec_test_mtp(const std::vector<int32_t>& ids, const std::vector<uint16_t>& X4, int pos0, std::vector<uint16_t>& sample, std::vector<uint16_t>& X2);
  // Sampler: parameters + counts + prompt bitmap; one token from a logits row (the non-speculative sampled step: the same sampler and the
  // same Philox index as the verify rows, pos = the position of the token that was just consumed); counts of the generated tokens.
  void samp_setup(const SamplingParams& sp, const std::vector<int64_t>& prompt);
  int32_t samp_token(const std::vector<uint16_t>& logits, int pos);
  std::vector<int32_t> samp_counts();
  void set_vocab_valid(int v);
  int vocab_valid() const { return vocab_valid_; }
  // Speed hunt: draft-vocabulary order. `ids` = distinct token ids, most likely first. A request with draft_vocab = N <= ids.size() then scores the lm_head rows of
  // ids[0..N) (a contiguous gathered copy of those rows, the same bf16 values) instead of rows [0, N); a larger N (or no order) keeps the id order. Only the
  // proposals change; the verify (and so the output) is exact either way. Call before the first speculative cycle (it drops the captured graphs). Empty = off.
  void set_draft_order(const std::vector<int32_t>& ids);
  int draft_order_size() const { return (int)dv_ids_.size(); }
  void set_qsa_onepass(bool on);  // QS: one-pass QSA select for the verify rows of one sequence (env DGXI_QSA_ONEPASS=1 at start); does not drop graphs (bit-22 graph keys keep the two variants apart)
  void set_qsa_onepass_b(bool on, bool between_cycles = false);  // QB: the same select for the batched cycles (env DGXI_QSA_ONEPASS_B=1, needs DGXI_QSA_ONEPASS=1); the batched graph keys carry bit 16
  void set_attn_lanes(bool on);  // speed hunt: attention lanes in the batched cycle (default on); per row bitwise either way; drops the batched graphs
  void spec_sampler_test(const SamplingParams& sp, const uint16_t* logits, int R, const int32_t* counts, const uint32_t* pbits, const int32_t* vtok, int pos,
                         std::vector<float>& p, std::vector<float>& pacc, std::vector<int32_t>& res, std::vector<int32_t>& full, int flags);
  void spec_sampler_draws(const SamplingParams& sp, const uint16_t* row, int x, int n, std::vector<float>& pa, std::vector<int32_t>& rr,
                          std::vector<int32_t>& ff);
  // M1 seam: the production draft_sample / sample_rows / accept kernels on synthetic rows (p logits [L][V], q logits [L][nd] bf16 bits, optional position -> token map)
  void spec_m1_seam(const SamplingParams& sp, const uint16_t* plog, const uint16_t* qlog, int L, int V, int nd, const int32_t* map, int K, int n_trials,
                    std::vector<uint64_t>& h1, std::vector<uint64_t>& h2, std::vector<uint64_t>& hc);
  void pld_mtp_seam(const float* p, const float* q, const int32_t* dM, const int32_t* dP, const int32_t* mP, const int32_t* nM, int L, int V, int rule, int n_trials, uint64_t seed,
                    std::vector<uint64_t>& h1, std::vector<uint64_t>& h2, std::vector<uint64_t>& h23, std::vector<uint64_t>& hfirst, std::vector<uint64_t>& hsrc);  // PLD2
  void spec_accept_seam(const float* p, const int32_t* d, int L, int V, int K, int n_trials, uint64_t seed, std::vector<uint64_t>& h1, std::vector<uint64_t>& h2,
                        std::vector<uint64_t>& hc);

  // ================================================================================================================
  // Q8 fast drafter (MTP) prefill (csrc/engine_q4m/pf_q4m_mtp.cpp, pf_q4m_mtp.cu). Self-contained section: new members only.
  // spec_begin runs the drafter's prefill per main prefill chunk on the fast kernels (K / V / indexer state of the MTP layer straight from the device
  // resident pre-mixer state); false = the reference mtp_forward in chunks (the Q5 path, kept as the oracle).
  // ================================================================================================================
  void set_mtp_prefill_fast(bool v) { mtp_pf_fast_ = v; }
  bool mtp_prefill_fast() const { return mtp_pf_fast_; }
  // Timings of the latest spec_begin: rows, chunks, fast (0 / 1), ms_mtp_gpu (fast path, events), ms_mtp_host (reference path, host wall), ms_main_host.
  std::map<std::string, double> mtp_pf_info();
  // Test seams: rows [0, n) of the MTP layer state (0 = K, 1 = V, 2 = raw indexer key; bf16 bits, e4m3 bytes widened when the KV is fp8) and the
  // sample hidden [H] of the drafter's last prompt row (the one the first draft is taken from) of the latest spec_begin.
  std::vector<uint16_t> mtp_state_rows(int which, int n);
  std::vector<uint16_t> mtp_last_sample();

  // ================================================================================================================
  // PLE n-gram table offload (csrc/engine_q4m/ple_q4m_stage.cpp, ple_q4m_kernels.cu). Self-contained section: new members only.
  // ngram_mode 0 (EngineConfig): resident, nothing below runs. 1 shadow / 2 disk: every reader of the table (T = 1 step, speculative verify rows,
  // prefill chunks with read-ahead, reference path) stages its rows from the sidecar first; the kernels check the staged row ids.
  // ================================================================================================================
  bool ple_staged() const { return ple_ != nullptr; }  // rows are staged from the sidecar (and compared with the table in shadow mode)
  bool ple_disk() const { return w_.ple.staged; }      // the table is not in memory
  PleStats ple_stats();                                // safe from any thread
  void ple_check_now();                                // reads the staged-row check flag (synchronises); throws std::runtime_error if a check failed
  void ple_clear_err();                                // clears the device check flag (a failed request's flag must not fail the next)
  void ple_inject(int kind, int skip = 0);             // gates: flip one staged tag once (1 T=1, 2 verify, 3 prefill chunk, 4 reference path)
  void ple_reset_stats();                              // gates: zero the offload counters and histograms (a measurement window)
  void ple_clear_lru();                                // gates: cold sidecar reads (clears the host row cache)

 private:
  struct Arena {
    DeviceBuffer buf;
    size_t off = 0;
    void* get(size_t bytes);
  };
  struct HcOut {
    bf16 *xn = nullptr, *low = nullptr, *blk = nullptr, *inj = nullptr;
  };
  struct MoeOut {
    bf16 *routed = nullptr, *shared = nullptr, *gl = nullptr;
  };
  struct AttnCache {
    DeviceBuffer kc, vc, raw;
    int len = 0;
  };
  struct GdnState {
    DeviceBuffer hist, S;
  };
  template <class T>
  T* A(size_t n) {
    return static_cast<T*>(arena_.get(n * sizeof(T)));
  }
  void tap(const std::string& name, const void* d, const char* dtype, std::vector<int64_t> shape);
  void tap_kv(const std::string& name, const bf16* key, const bf16* value, int T);
  HcOut hc_mix(const HcW& w, const bf16* X, int T, bool inject, const std::string& pfx);
  bf16* gdn(int L, const LayerW& lw, const bf16* x, int T, const std::string& pfx);
  bf16* qsa(int L, const LayerW& lw, bool mtp, const bf16* x, int T, int pos0, const std::string& pfx);
  MoeOut moe_dev(const LayerW& lw, bool mtp, const bf16* x, int T, const std::string& pfx);
  void ple(bf16* X, int T, const std::vector<int64_t>& ids);
  void layer_dev(int L, bf16* X, int T, const std::vector<int64_t>& ids, int pos0);
  bf16* mixer_out(const HcW& hc, const bf16* X, int T, const std::string& pfx);
  struct FastCtx;
  std::shared_ptr<FastCtx> fast_;
  void fast_alloc();
  void fast_launch_ple(bf16* X);
  void fast_launch_layer(int L, bf16* Xin, bf16* Xout);
  void fast_launch_step();
  void ftap(const std::string& name, const void* d, const char* dtype, std::vector<int64_t> shape);
  const LayerW& lw_of(int L) const { return L == c_.n_layers ? w_.mtp.layer : w_.layers.at(L); }

  ModelConfig c_;
  EngineConfig cfg_;
  EngineWeights w_;
  LoadReport rep_;
  Arena arena_;
  bool tap_ = false, kv_fp8_ = false;
  int moe_mode_ = 0;
  bool gdn_fast_rec_ = false;
  int pos_ = 0;
  std::map<std::string, HostTensor> taps_;
  std::map<int, AttnCache> kv_;   // by layer index (n_layers = MTP)
  std::map<int, GdnState> gdn_;
  std::map<int, std::vector<float>> ws2_;  // per layer: [256][3] weight_scale_2 (host copy)
  DeviceBuffer ple_hist_;                    // bf16 [9][4H]
  int64_t ple_ctx_[2];

  // ---- Q4 fast prefill private state / helpers (pf_q4m_driver.cpp)
  struct PfImpl;
  std::shared_ptr<PfImpl> pf_;
  PfImpl& pf_ctx(int rows);
  // Q9b: prefill() split (one chunk of `n` rows of ids[c0..], starting at KV position pos0): begin = PLE read-ahead, tokens, embedding; layers = launches layers
  // [L, L + k) and advances L (true when all are launched); tail = wait, final mixer of the last `tail` rows (hidden, X4) and the PLE check
  void pf_chunk_begin(const std::vector<int64_t>& ids, size_t c0, int n, int CH);
  bool pf_chunk_layers(const std::vector<int64_t>& sub, int pos0, int n, int& L, int k);
  void pf_chunk_tail(int n, int tail, std::vector<uint16_t>& hidden, std::vector<uint16_t>& X4);
  void pf_hc(const HcW& hc, const bf16* X, int T, bool quant);
  void pf_gdn(int L, const LayerW& lw, int T, const bf16* X);
  void pf_qsa(int L, const LayerW& lw, int T, int pos0, const bf16* X);
  void pf_moe(int L, const LayerW& lw, int T, const bf16* Xm, bf16* Xout);
  void pf_ple(bf16* X, int T, const std::vector<int64_t>& ids);
  void pf_layer(int L, bf16* X, int T, int pos0);

  // ---- Q5 speculative decoding private state / helpers (spec.cpp)
  struct SpecCtx;
  std::shared_ptr<SpecCtx> spec_;
  bool snap_taken_ = false;
  int vocab_valid_ = 248320;  // ids >= vocab_valid_ are never sampled
  // ---- DQ: drafter weight compression (spec.cpp dq_init). Proposal-only: the target verifies every token. Env switches, all default off:
  // DGXI_MTP_EXP_FP4 (MTP routed experts NVFP4 W4A16), DGXI_MTP_DENSE_FP8 (MTP attention q/k/v/o + fc_embedding / fc_hidden W8A16),
  // DGXI_MTP_HEAD_FP8 (MTP draft head over the ordered draft vocabulary), DGXI_DF_HEAD_FP8 (DFlash draft head), DGXI_DF_MLP_FP4 (DFlash drafter MLP).
  struct DqW {
    bool exp4 = false, dense8 = false;
    Linear fc_e, fc_h, q, k, v, o;
    DeviceBuffer w13, s13, w2, s2, qs;
  } dq_;
  bool dq_head_mtp_ = false, dq_head_df_ = false;
  DeviceBuffer dv_q_, dv_s_;  // DQ: e4m3 [M][H] + ue8m0 [M][H / 32] copy of dv_w_
  void dq_init();
  void dq_head_build();
  void dq_head_seg(RSeg& g, int nd, bool df) const;
  DeviceBuffer dv_w_, dv_map_;    // speed hunt: bf16 [M][H] gathered lm_head rows, i32 [M] position -> token id
  std::vector<int32_t> dv_ids_;
  bool dv_on(int nd) const { return !dv_ids_.empty() && nd <= (int)dv_ids_.size(); }
  const int32_t* dv_map(int nd) const { return dv_on(nd) ? static_cast<const int32_t*>(dv_map_.ptr) : nullptr; }
  const uint8_t* dv_rows(int nd) const { return dv_on(nd) ? static_cast<const uint8_t*>(dv_w_.ptr) : nullptr; }
  void spec_alloc();
  void spec_launch_verify(int T);
  void spec_launch_chain(int = 0);
  void spec_launch_mtp_rows(int T, const bf16* hid, const FastCtl* ctl, bf16* Xout, const int32_t* act);
  void spec_launch_ple_rows(int T, bf16* X);
  bf16* tap_bi_ = nullptr;  // K1 fix 5: set by df_launch_verify around a tap layer: spec_launch_layer_rows' attn HC pair also writes its bi here
  void spec_launch_layer_rows(int T, int L, const bf16* Xin, bf16* Xout, const FastCtl* ctl, bool mtp, const int32_t* act);
  void spec_run_graph(int key, bool graph, void (Engine::*launch)(int), int arg);

  // ---- Q8 fast drafter prefill private state / helpers (pf_q4m_mtp.cpp)
  struct MtpPf;
  std::shared_ptr<MtpPf> mpf_;
  bool mtp_pf_fast_ = true;
  struct PfHandle {
    const bf16* X;      // pre-mixer state [rows of the latest prefill chunk][4H]
    const float* rope;  // f32 [max_seq][64]
  };
  PfHandle pf_handle();  // pf_q4m_driver.cpp
  void mtp_pf_chunk(const int64_t* next_ids, int m, int pos0);
  void mtp_pf_begin_stats();
  void mtp_pf_note(double ms_main, double ms_mtp_host, bool fast);
  void mtp_pf_set_sample(const std::vector<uint16_t>& smp);

  // ---- Q9 concurrency private state (slots.cpp)
  struct SlotX;  // the parts of a slot that live in FastCtx / PfImpl / SpecCtx (spec_ctx.hpp)
  struct Slot {
    int cap = 0;
    int pos = 0;
    int64_t ple_ctx[2] = {0, 0};
    std::map<int, AttnCache> kv;
    std::map<int, GdnState> gdn;
    DeviceBuffer ple_hist;
    std::shared_ptr<SlotX> x;
  };
  std::vector<Slot> slots_;
  int n_slots_ = 1, cur_ = 0, live_cap_ = 0;
  std::map<int, cudaGraphExec_t> bgraphs_;  // batched verify graphs by (slot mask, sampled mask)
  bool bg_pdl_ = false, bg_fp8_ = false;
  int bg_nd_ = 0;
  struct BPlan {
    int n = 0, rows = 0;
    int slot[4] = {0, 0, 0, 0}, row0[4] = {0, 0, 0, 0}, T[4] = {2, 2, 2, 2};
    bool samp[4] = {false, false, false, false};
    bool m1[4] = {false, false, false, false};  // M1: the sequence's drafts are sampled from q
    int nd = 65536;
    int row_group[16] = {0};  // TC2: rows of a batched cycle (up to 16)
  } bplan_;
  bool sel_needs_long() const;  // the launches being made now include the long-select kernels (engine max_seq beyond 65,536 rows and not the short-select variant)
  bool attn_lanes_ = true;  // speed hunt: batched cycles run the attention rows of different sequences in one launch per phase (set_attn_lanes)
  std::atomic<bool> sel_short_{true};  // review 2 (H6): written by the server thread, read by the worker
  struct BatchStats {
    long cycles = 0, rows = 0, captured = 0;
    double ms = 0, warm_ms = 0;
    // Q9b: prefill accounting (serving): steps (begin..end wall, includes decode rounds of an overlapped step), rows, the finish (first token + first draft)
    long pf_steps = 0, pf_rows = 0, pf_finishes = 0;
    double pf_step_ms = 0, pf_finish_ms = 0, pf_end_ms = 0;
  } bstats_;
  int live_cap() const { return live_cap_ ? live_cap_ : cfg_.max_seq; }  // rows of the bound slot's KV caches
  void slot_swap(Slot& s);
  void pf_slot_swap(SlotX& x);  // pf_q4m_driver.cpp: the prefill's compressed keys of the slot
  Slot& slot_ref(int i);  // the parked state of slot i (i must not be bound)
  std::map<int, AttnCache>& slot_kv(int i) { return i == cur_ ? kv_ : slots_.at(i).kv; }
  void spec_launch_verify_b(int key);
  // ---- SH2 (screen_head_q4m.cpp)
  struct ScrHead;
  std::shared_ptr<ScrHead> scr_;
  bool scr_ready_ = false;
  bool qb_cur_ = false;   // QB: the batched launches being made now use the one-pass select (read once per cycle / warm-up capture: part of the graph key, bit 16)
  bool scr_cur_ = false;  // the lm_head launch being made now is the screened one (set by ScrScope around a cycle / step; part of the graph key)
  void screen_build();
  void screen_report();
  bool fast_head_dump();                // decode_fast.cpp: DGXI_HEAD_DUMP is set (the screened step is not used)
  cudaGraphExec_t fast_graph_exec();  // decode_fast.cpp: the T = 1 step graph for the current scr_cur_
  bool scr_ok(const SpecOpts& o, bool sampling) const;
  int scr_lm_head(const RGemvParams& g, cudaStream_t s, const ScrGroup* grp, int ng, unsigned fillmask);
  int scr_verify(const RGemvParams& g, cudaStream_t s, int T);
  int scr_verify_b(const RGemvParams& g, cudaStream_t s);
  int scr_step_t1(cudaStream_t s);
  void ple_stage_batch();  // PLE offload: the rows of the batch plan (spec_batch.cpp)
  void pf_abort();         // drops the staged PLE chunks and the resumable prefill state of the bound slot (failed / cancelled prefill)
  void spec_launch_layer_rows_b(int L, const bf16* Xin, bf16* Xout, const FastCtl* ctl, bool mtp);
  void spec_launch_ple_rows_b(bf16* X);
  void spec_launch_mtp_rows_b(const bf16* hid, bf16* Xout);
  // ---- PLE offload private state / helpers (ple_q4m_stage.cpp)
  std::shared_ptr<PleStage> ple_;
  struct PleHost;
  std::shared_ptr<PleHost> plh_;
  void ple_validate_opts() const;
  void ple_preflight(const std::string& model_dir);   // before any weight is loaded: sidecar opens, is verified, matches the checkpoint
  void ple_open_store(const std::string& model_dir);  // after the weights: identity re-checked against the loaded parameters
  void ple_close_store();
  void ple_fill_mem_info(MemInfo& m);
  void ple_check_pf();                                // review 2 (C4): prefill-word check
  void ple_consume_check();                           // after a sync that followed ple_->enqueue_readback: throws like ple_check_now
  void ple_stage_t1(int64_t tok, const int64_t ctx[2]);
  void ple_t1_post_launch();
  void ple_stage_verify(const int32_t* vtok, int T, const int64_t ctx[2]);
  void ple_verify_post_launch(int T);
  void ple_spec_stage(const SpecDev& last, int T);
  void ple_vr_arm();  // disk mode: arms the late-staging flag of the verify rows before the graph is launched
  void ple_early_issue(const SpecDev* dev, int slot, cudaStream_t s);
  void ple_early_poll(int Kt);
  void ple_pf_ensure(int rows);
  void ple_pf_reset();
  void ple_pf_prefetch(const std::vector<int64_t>& toks, size_t from, int n, const int64_t ctx[2]);
  void ple_pf_ahead(const std::vector<int64_t>& toks, size_t from, int n, const int64_t ctx[2]);
  void ple_pf_chunk_begin(const std::vector<int64_t>& ids, size_t c0, int n, int CH);  // prefill(): read ahead around the chunk about to run
  void ple_pf_lookup(const std::vector<int64_t>& gid, const int64_t* gid_dev, int T, bf16* out);
  void ple_ref_lookup(const std::vector<int64_t>& gid, const int64_t* gid_dev, int T, bf16* out);
 public:
  // ================================================================================================================
  // Q8 multi-entry prefix cache (csrc/engine_q4m/state_snap_q4m.cpp). Self-contained section: new members only.
  // A light snapshot holds the recurrent state of a prefill chunk boundary (GDN conv history + state of the 30 linear layers, PLE history, position, PLE
  // context); the KV rows [0, pos) of the 10 attention layers and of the MTP drafter stay in the live caches and are referenced by 64-row pages
  // (the Runner versions them, copies a page out before another request overwrites it, and back before a restore).
  // ================================================================================================================
  static constexpr int kPageRows = 64;
  struct LightSnap {
    DeviceBuffer rec;  // [per GDN layer: hist, S][PLE history]
    int pos = 0;
    int64_t ple_ctx[2] = {0, 0};
    size_t bytes = 0;  // device bytes of the snapshot: rec (+ df)
    DeviceBuffer df;   // S4: DFlash2 draft K / V ring at `pos` (positions [pos - 2048, pos)); empty if the request that took the snapshot did not use DFlash
    bool has_df = false;
  };
  size_t snap_light_bytes() const;
  size_t page_bytes() const;  // bytes of one page over every attention entry (kc, vc, raw; the MTP drafter included)
  void snap_save_light(LightSnap& s);
  void snap_load_light(const LightSnap& s);  // state + position + KV lengths (main layers and drafter = s.pos)
  // Copies n pages p0.. of every KV tensor out of (out = true) or into the live caches. buf is laid out [tensor][cap pages][page bytes]; `off` = first slot.
  void pages_xfer(bool out, int p0, int n, void* buf, int cap, int off);
  // Position-weighted checksums of KV rows [0, rows): d[0] main layers, d[1] drafter; of the recurrent state: d[2] GDN, d[3] PLE history.
  void state_digest(int rows, uint64_t d[4]);
  uint64_t rows_hash(int rows);  // d[0] + d[1] mixed: a debug check of restored pages
  void pf_ck_reset();            // the prefill's compressed-key cache is rebuilt from the raw keys at the next chunk (after a restore)

  // ================================================================================================================
  // Q9 concurrency (csrc/engine_q4m/slots.cpp, spec_batch.cpp). Self-contained section: new members only.
  // Up to kMaxSlots resident sequences. The single-sequence code (prefill, spec_begin / spec_cycle, the cache, the snapshots) always works on the *bound* slot
  // (slot_bind): its state lives in the ordinary members; the other slots are parked in slots_. A batched cycle (spec_cycle_batch) parks the bound slot and
  // runs the verify of up to 8 rows (2 per sequence, K = 1) of several slots in one graph.
  // ================================================================================================================
  static constexpr int kMaxSlots = 4;
  void slots_init(int n, int cap_other);  // n slots (1..4): slot 0 keeps the engine's max_seq rows, slots 1.. get cap_other rows (<= max_seq). Call once, before use
  int n_slots() const { return n_slots_; }
  int slot_cap(int i) const;
  int cur_slot() const { return cur_; }
  bool slot_done(int i) const;  // the bound or a parked slot's speculation is done (after a cycle)
  void slot_bind(int i);  // makes slot i the bound one (parks the previous)
  void slot_park();       // parks the bound slot (nothing bound until the next slot_bind)
  // resumable spec_begin on the bound slot: pf_start = checks and the reset / resume; pf_step = one prefill chunk (true when the prompt is fully prefilled);
  // pf_finish = first token, drafter state, compressed keys, device control block (returns the first token). spec_begin == these three in a row.
  void pf_start(const std::vector<int64_t>& prompt, const SpecOpts& o);
  bool pf_step();
  // Q9b: pf_step in three parts, so that the Runner can run decode rounds between slices of the layer loop (the prefill kernels of the slices already launched
  // keep running while the decode graph of another slot runs on its own stream). pf_step == begin; layers(any); end.
  bool pf_step_begin();         // hooks, rows of the step, PLE read-ahead, embedding; true = the prompt was already complete (nothing to run)
  bool pf_step_layers(int k);   // launches up to k more layers (asynchronous); true when every layer of the step is launched
  bool pf_step_end();           // waits for the step, final state, drafter chunk; true when the prompt is fully prefilled
  int32_t pf_finish();
  void pf_abort_public() { pf_abort(); }
  void pf_drop_staged() { if (ple_) ple_pf_reset(); }  // Q9b: another prefill takes over: the chunks staged ahead for this one are dropped
  int pf_rows_left();  // prompt rows not yet prefilled (bound slot)
  // One batched cycle (verify 2 rows per sequence + drafter catch-up + first drafts) over the decoding slots `slots` (2..4, all spec_begin'ed, K = 1).
  // out[i] = the tokens emitted for slots[i] (empty if it was already done). Leaves no slot bound.
  void spec_cycle_batch(const std::vector<int>& slots, std::vector<std::vector<int32_t>>& out);
  std::atomic<int> inj_batch_slot_{-1};
  int slot_nd(int sl) const;  // the draft vocabulary of the sequence in slot sl (review 3, q10 H10)
  void ple_release_late();  // review 3 (q10 M2): releases a graph that waits for late-staged rows after a failed launch (no-op unless late staging)
  // Captures (no kernel runs) the batched verify graphs of every slot mask with 2..n_slots slots, greedy and all-sampled, for draft vocabulary `nd`: the first batched
  // cycle of a mask then does not pay the capture. Parks the bound slot.
  void batch_warm(int nd);
  std::map<std::string, double> batch_stats();  // cycles, rows, ms of the batched cycles (host wall), graphs captured
  // ---- SH2: certified screening lm_head (screen_head_q4m.cpp, docs/qwen4_screen_head_plan.md). the INT8 screening copy is built at load unless DGXI_SCREEN_HEAD=0.
  std::map<std::string, double> screen_stats(bool reset);  // scr_* counters (launches, fallbacks, candidates, bound violations in check mode)
  bool screen_ready() const { return scr_ready_; }
  std::map<std::string, double> screen_bench(const uint16_t* h, int R, int reps);  // timing seam
  void screen_probe(const uint16_t* h, int R, bool sampled, const SamplingParams& sp, const int32_t* counts, const uint32_t* pbits, const int32_t* vtok,
                    std::vector<uint16_t>& lfull, std::vector<uint16_t>& lscr, std::vector<int32_t>& tfull, std::vector<int32_t>& tscr, int& fb,
                    std::vector<int32_t>& ncand);  // test seam
  // D2D copy of n 64-row pages of the KV caches (main layers and drafter) from slot `src` to slot `dst` (either may be the bound one)
  void pages_copy(int src, int dst, int p0, int n);
  // review 2 (H2): the decoding sequence of slot src (speculation active, between cycles) continues in the free slot dst (larger capacity): KV rows, GDN state
  // (both parity buffers), PLE history, compressed keys, the speculative state and the sampler state are copied; its generation limit becomes new_max_new.
  // The engine is left with no slot bound (the caller binds one). The source slot is free afterwards.
  void slot_move(int src, int dst, int new_max_new);
  size_t slot_bytes(int cap) const;  // device bytes of one extra slot of `cap` rows
  // ================================================================================================================
  // Phase V: image input (csrc/engine_q4m/vis_q4m.{hpp,cu,cpp}, docs/qwen4_vision_plan.md). Self-contained section: new members only.
  // A prompt with images: the image rows take the vision features instead of embed_tokens (pf_start's SpecOpts.images), every rope uses the row's
  // mRoPE position (text (p, p, p); image row (st, st + r, st + c); the text after an image continues at st + max(gh, gw)), the PLE hash and the drafter
  // read the token ids (<|image_pad|>). Per slot: the 3D positions and the rope table of the prompt rows, and the decode offset (rope position = row + off).
  // Text-only sequences have off = 0 and no table: every kernel computes what it computed before.
  // ================================================================================================================
 public:
  VisionTower* vision() { return vis_.get(); }
  // Positions for a prompt of T rows on the bound slot (validates the image list; empty list = text only). Called by pf_start; public for the gates.
  void vis_seq_set(const std::vector<SeqImage>& imgs, int T);
  void vis_seq_clear();
  int vis_rope_off() const { return vseq_[vslot()].off; }
  // the per-row positions the bound slot uses, [rows][3] (rows = T of vis_seq_set; empty for a text-only sequence)
  std::vector<int32_t> vis_positions() const { return vseq_[vslot()].host_p3; }

 private:
  struct VisSeq {
    int T = 0, off = 0;
    std::vector<SeqImage> imgs;
    std::vector<int32_t> host_p3;
    DeviceBuffer p3;  // i32 [T][3]
    DeviceBuffer cs;  // f32 [T][64]
    bool on() const { return T > 0; }
  };
  int vslot() const { return cur_ >= 0 && cur_ < kMaxSlots ? cur_ : 0; }
  const float* vis_rope_cs(const float* global) const { return vseq_[vslot()].on() ? vseq_[vslot()].cs.as<float>() : global; }
  void vis_check_rows(int end) const {  // review 4 (H12): the sequence's rope table has V.T rows; a prefill chunk past it would read beyond the buffer
    const VisSeq& V = vseq_[vslot()];
    if (V.on() && end > V.T) throw std::runtime_error("images: a prefill chunk reaches row " + std::to_string(end) + " beyond the prompt's " + std::to_string(V.T) + " rows");
  }
  void vis_inject(bf16* X, int row0, int n, cudaStream_t s);  // rows [row0, row0 + n) of the chunk X: image rows <- features
  void vis_ck_build(const bf16* raw, int nb, const bf16* ik_norm, bf16* ck, cudaStream_t s);  // ck_build with the bound slot's positions
  void vis_rope(bf16* x, int T, int heads, long tstride, long hstride, int pos0, int pos_stride);  // Q2 reference rope with the bound slot's positions
  void vis_slot_move(int src, int dst);
  std::unique_ptr<VisionTower> vis_;
  VisSeq vseq_[kMaxSlots];

 public:
  // ================================================================================================================
  // S2 DFlash2 block drafter (csrc/engine_q4m/dflash_q4m.{hpp,cu,cpp}; docs/qwen4_dflash_plan.md). Self-contained section: new members only.
  // drafter of 5 small layers (W8A16 by default, BF16 with DGXI_DF_WFMT=bf16) reading the block_input of target layers 20 / 24 / 28 / 32 / 36; greedy solo cycle (SpecOpts.drafter = 1).
  // ================================================================================================================
  void df_load(const std::string& dir);  // checkpoint dir (config.json + model.safetensors); idempotent
  void df_autoload();                      // DGXI_SPEC_DRAFTER=dflash (default drafter): load DGXI_DFLASH_DIR now, throw if it cannot be loaded (called at engine / slots start)
  bool df_loaded() const { return df_ != nullptr; }
  struct DfSeamOut {
    std::vector<int32_t> draft, cand_tok, idx;
    std::vector<float> cand_val, scores;
    std::vector<uint16_t> hid;  // [k + 1][2048] final-normed hidden of the query rows
  };
  // Test seam: the drafter on explicit tap rows. taps [n][10240] bf16 bits = the context rows of positions pos0 .. pos0 + n - 1 (reset_ring: the ring is cleared first),
  // then a query block of k + 1 rows at positions pos0 + n .. with `anchor` as row 0. nd = rows of the head (0: all).
  DfSeamOut df_test_draft(const uint16_t* taps, int n, int pos0, int anchor, int k, bool reset_ring, int nd);
  struct DfRound {  // dump of one DFlash cycle (df_set_dump)
    int pos0 = 0, T = 0, c = 0, anchor = 0, k = 0;
    int kq = 0;  // A1: query width of the block whose drafts / scores / cand_* are recorded below (= k today; kept separate for the adaptive width)
    std::vector<uint16_t> taps;  // [T][10240] tap rows of the verify rows (empty with env DGXI_DF_DUMP_NOTAPS=1)
    std::vector<int32_t> draft, cand_tok;
    std::vector<float> cand_val, scores;
    // A1 (debug dump only): emit = the tokens this cycle committed (c of them); pacc[T - 1] = min(1, p/q) of each draft of THIS cycle's verify (sampled mode only);
    // qmax / qd / qsum [kq] = max q, q(draft) and sum q of each draft row of the block recorded here (= the NEXT cycle's drafts; sampled mode only, else empty)
    std::vector<int32_t> emit;
    std::vector<float> pacc, qmax, qd, qsum;
  };
  void df_set_skip(int mask);  // timing seam: skips stages of the drafter (output of the drafter is then meaningless, never exactness)
  void df_set_dump(bool on);
  // A2 (adaptive verify width, greedy DFlash requests with spec_k <= 0): env DGXI_DF_ADAPT (0 off = fixed k, 1 = P0 drop only kq 3, 2 = P1 default), DGXI_DF_KMAX (5), DGXI_DF_TAU (0.3).
  // df_adapt_kq: the query width kq of a request with these options (0 = not adaptive). df_force_t: warm-up / test seam, pins the verify width T of adaptive cycles (0 = policy).
  static int df_adapt_kq(const SpecOpts& o);
  void df_force_t(int T) { df_force_T_.store(T, std::memory_order_relaxed); }
  // PLD1 (greedy prompt-lookup drafting, DGXI_PLD=1, pld_live.hpp): warm-up / test seam df_pld_force(m, noq): the next DFlash cycles are PLD cycles with m (1..7) junk drafts
  // (noq: the graph without the query pass), 0 = off. Counters of the bound request in spec_stats: pld_cyc, pld_acc, pld_full, pld_zero, pld_flush.
  void df_pld_force(int m, bool noq) { df_pld_force_.store(m > 0 ? ((std::min(m, 7) & 15) | (noq ? 16 : 0)) : 0, std::memory_order_relaxed); }
  // PLD2 (DGXI_PLD_MTP=1): warm-up / test seam spec_pld_force(m): the next solo MTP cycle(s) are PLD cycles with m (1..7) junk drafts (pending token), 0 = off.
  void spec_pld_force(int m) { spec_pld_force_.store(m > 0 ? std::min(m, 7) : 0, std::memory_order_relaxed); }
  void pld_release();  // PLD1: frees the prompt-lookup state of the bound request (called when the request ends)
  std::vector<DfRound> df_dump_take();
  std::map<std::string, double> df_info();
  // S4 (prefix cache + DFlash): bytes of the drafter ring a snapshot of the bound slot carries now (0: the bound sequence does not use DFlash); the ring of the bound
  // sequence is brought up to the snapshot position and copied (called by snap_save_light); pf_start copies a restored ring back (SpecOpts.df_ring).
  size_t df_snap_bytes() const;
  void df_snap_save(LightSnap& s);
  bool df_active() const;  // the bound slot's sequence drafts with DFlash now (stats)
  uint64_t df_ring_hash() const { return df_ring_hash_; }  // test seam (env DGXI_DF_RING_HASH): hash of the ring rows of the last prefill's window, taken at pf_finish

 private:
  struct DfCtx;
  std::shared_ptr<DfCtx> df_;
  int df_owner_slot_ = -1;  // the slot whose sequence owns the (single, per engine) DFlash drafter state; -1 = none
  bool df_owner_busy();     // another slot's live DFlash sequence owns it
  bool df_ptap_ = false;  // prefill tap hook armed (pf_layer copies the attention-side block input of the tap layers into the drafter's tap ring)
  void df_alloc();
  void df_ensure();
  void df_launch_verify(int T);
  void df_ctx_run(int M, const bf16* const* xs, int xstride, const int32_t* posp);
  void df_ctx_ring(int pos_first, int M);
  void df_ctx_run_pg(int M, const bf16* a, const int32_t* posp);  // S4
  void df_query(int k);
  std::vector<int32_t> df_cycle();
  void df_first_draft();
  void df_sync_ring(int c);                // S4: context step over the prefill tap rows not yet in the ring, up to position c
  void df_ring_restore(const DeviceBuffer& b);
  uint64_t df_window_hash(int T);
  uint64_t df_ring_hash_ = 0;
  std::atomic<int> df_force_T_{0};  // A2 seam (written by Python, read by the Runner thread)
  std::atomic<int> spec_pld_force_{0};  // PLD2 seam
  std::atomic<int> df_pld_force_{0};  // PLD1 seam: m | 16 * noq (0 = off)
  void df_launch_query(int k);        // PLD1: the query pass as a graph of its own (after a PLD cycle that skipped it)
  void df_query_flush();              // PLD1: runs it, one sync, T_next from its scores
  void df_prefill_tap(int L, const bf16* bi, int T, int pos0);
};

}  // namespace q4m
