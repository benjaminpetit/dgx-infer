#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "engine_q4m/config.hpp"
#include "loader/common.hpp"
#include "loader/safetensors.hpp"
#include "loader/uploader.hpp"

// q4m weights: every tensor of the LIL checkpoint (docs/qwen4_plan.md Appendix A) in the layouts the specialised kernels
// will read. Formats are chosen from the checkpoint's quantized_layers map and cross-checked against the tensor dtypes.
namespace q4m {

enum class WFmt { BF16, MXFP8 };  // dense linears; routed experts are NVFP4 in MoeW, the PLE table is FP8 rows

// y[t,n] = sum_k x[t,k] W[n,k]
struct Linear {
  WFmt fmt = WFmt::BF16;
  int N = 0, K = 0;
  DeviceBuffer w;      // BF16 bf16[N,K]; MXFP8 u8 e4m3[N,K]
  DeviceBuffer scale;  // MXFP8 u8 ue8m0[N,K/32]
  bool a16 = false;    // DQ: MXFP8 weights with bf16 activations (W8A16, the drafter's compressed copies): rseg gives aq = 0
};

// Hyperconnection. hc_norm is BF16 on disk; stored as f32 holding the bf16-exact values (as the main engine does).
struct HcW {
  DeviceBuffer norm_w;  // f32[4H]
  Linear down;          // 256 x 4H bf16
  Linear inject;        // 4 x 4H bf16; N = 0 for the final mixer
  Linear up;            // 4H x 256 bf16
};

struct GdnW {
  Linear qkv, z, out;    // MXFP8: [8192,2048], [4096,2048], [2048,4096]
  Linear a, b;           // BF16 [32,2048]
  DeviceBuffer conv_w;   // bf16[8192][4]
  DeviceBuffer A_log;    // f32[32] (bf16 on disk)
  DeviceBuffer dt_bias;  // f32[32]
  DeviceBuffer norm_w;   // bf16[128]
};

struct QsaW {
  Linear q, k, v, o;  // MXFP8 [8192,2048], [512,2048], [512,2048], [2048,4096] (MTP: BF16)
  Linear idx;         // BF16 [640,2048] (rows 0..511 = 4 q heads x 128, 512..639 = the raw key)
  DeviceBuffer q_norm, k_norm;    // bf16[256]
  DeviceBuffer iq_norm, ik_norm;  // bf16[128]
  float k_scale = 1.f, v_scale = 1.f;  // per-layer FP8 KV scales (checkpoint k_proj.k_scale / v_proj.v_scale; MTP layer: 1.0)
};

struct MoeW {
  Linear router;       // BF16 [256,2048]
  Linear shared_gate;  // BF16 [1,2048]
  Linear sh_gate, sh_up, sh_down;  // BF16 [512,2048], [512,2048], [2048,512]
  // routed experts, NVFP4 (plain E4M3 scales, W4A4 with static input scales)
  DeviceBuffer w13, s13;  // u8 [256][1024][1024] (rows 0..511 gate, 512..1023 up), scales u8 e4m3 [256][1024][128]
  DeviceBuffer w2, s2;    // u8 [256][2048][256], scales [256][2048][32]
  DeviceBuffer ws2, in_scale;  // f32[256][3] (gate, up, down)
  std::vector<float> in_host;  // f32[256][3] checkpoint input_scale
  // MTP layer only: BF16 fused experts
  DeviceBuffer mtp_gate_up;  // bf16 [256][1024][2048] (gate rows 0..511, up rows 512..1023)
  DeviceBuffer mtp_down;     // bf16 [256][2048][512]
};

struct LayerW {
  int idx = 0;
  bool is_attn = false;
  HcW attn_hc, mlp_hc;
  GdnW gdn;
  QsaW qsa;
  MoeW moe;
  bool loaded = false;
};

struct MtpW {
  LayerW layer;  // layer index cfg.n_layers
  Linear fc_embedding, fc_hidden;  // BF16 [2048,2048]
  DeviceBuffer pre_norm_e;         // f32[2048] (bf16-exact)
  DeviceBuffer pre_norm_h;         // f32[8192]
  HcW final_hc;                    // MTP final mixer (no inject)
  bool loaded = false;
};

struct PleW {
  DeviceBuffer rows;  // u8 e4m3 [R][128], R = 128 x 1250028 = 160,003,584 (shards concatenated in index order)
  float scale = 1.f;  // BF16 scalar ngram_embedding.weight_scale
  int64_t R = 0;
  std::vector<int64_t> mult, sizes, offsets;  // 3, 16, 16 (checkpoint buffers)
  Linear key, value;                          // BF16 [8192,2048], [2048,2048]
  DeviceBuffer norm_key, norm_query, norm_conv;  // f32[4H] (bf16-exact)
  DeviceBuffer conv_w;                           // bf16[4H][4]
  bool loaded = false;
  bool staged = false;  // PLE offload (ngram_mode 2): `rows` is not allocated, the kernels read staged rows (ple_q4m_stage.hpp)
};

struct EngineOpts {
  std::vector<int> layers;  // empty = all
  bool load_ple = true, load_lm_head = true, load_mtp = true, load_experts = true;
  bool ple_table = true;    // false (PLE offload, disk mode): the 128 table shards are validated (dtype / shape) but neither read nor uploaded
  bool verify = true;       // device checksum of every uploaded tensor against the host bytes
};

struct EngineWeights {
  DeviceBuffer embed;  // bf16[vocab][H]
  Linear lm_head;      // BF16 [vocab, H]
  HcW final_hc;
  std::vector<LayerW> layers;
  PleW ple;
  MtpW mtp;
  bool has_embed = false;
};

struct GroupStat {
  int64_t tensors = 0;
  uint64_t bytes = 0;
};

// Result of a load: accounting against the schema derived from the config.
struct LoadReport {
  std::map<std::string, GroupStat> groups;  // experts / other_main / ple_proj / ple / mtp (disk bytes of the loaded tensors)
  int64_t tensors_loaded = 0, tensors_expected = 0, tensors_in_index = 0, visual_in_index = 0;
  uint64_t bytes_loaded = 0;
  std::vector<std::string> missing, unexpected, bad_shape, checksum_mismatch;
  int64_t checksum_checked = 0;
  uint64_t device_bytes = 0;  // cudaMalloc'ed by the weights
  double seconds = 0;
  bool ok() const { return missing.empty() && unexpected.empty() && bad_shape.empty() && checksum_mismatch.empty(); }
};

// Loads (a subset of) the checkpoint. The whole-model check (opts.layers empty and everything on) additionally requires
// that every index tensor besides model.visual.* is consumed exactly once ("unexpected" = in the index but not in the schema,
// "missing" = in the schema but not in the index).
LoadReport load_engine_weights(const std::string& model_dir, const EngineOpts& opts, EngineWeights& out, cudaStream_t s);

constexpr const char* kLMPrefix = "model.language_model.";

}  // namespace q4m
