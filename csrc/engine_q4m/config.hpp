#pragma once
#include <nlohmann/json.hpp>

#include <cstdint>
#include <string>
#include <vector>

// qwen4_moe (local-inference-lab/Qwen4-35B-A3B-NVFP4, "LIL") text-model dimensions (docs/qwen4_plan.md section 1).
// from_json reads text_config (if present) and ASSERTS every number the q4m kernels will hard-code; any other model
// is refused.
namespace q4m {

struct ModelConfig {
  int n_layers = 40;
  int H = 2048;          // hidden
  int S = 4;             // hyperconnection streams
  int HC4 = 8192;        // 4*H
  int lowrank = 256;
  int vocab = 248320;
  float eps = 1e-6f;
  int64_t eos = 248044;
  // GDN (2 value heads per key head)
  int gdn_kheads = 16, gdn_vheads = 32, gdn_dim = 128, gdn_conv = 4;
  int gdn_qkv = 8192, gdn_z = 4096;
  // QSA
  int q_heads = 16, kv_heads = 2, head_dim = 256, rope_dims = 64;
  float rope_theta = 1e7f;
  int idx_heads = 4, idx_dim = 128, idx_compress = 4, idx_budget = 2048;
  // MoE
  int n_experts = 256, topk = 8, moe_inter = 512, shared_inter = 512;
  // PLE
  int ple_layer = 1;  // layer index at which PLE runs (before the attn mix); config ple_layer_ids [2] is the 1-based position
  int ple_heads = 16, ple_head_dim = 128, ple_conv = 4, ple_dil = 3, ple_shards = 128;
  int64_t ple_shard_rows = 1250028;
  int64_t max_pos = 1048576;
  std::vector<bool> is_attn;  // [n_layers]
  int n_attn = 10, n_gdn = 30;

  static ModelConfig from_json(const nlohmann::json& cfg);
  bool attn_layer(int L) const { return L >= (int)is_attn.size() || is_attn[L]; }  // the MTP layer (index n_layers) is QSA
};

}  // namespace q4m
