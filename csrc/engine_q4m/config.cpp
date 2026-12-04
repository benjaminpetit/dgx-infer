#include "engine_q4m/config.hpp"

#include <stdexcept>
#include <string>

namespace q4m {
namespace {
template <class T>
void expect(const nlohmann::json& j, const char* key, T want) {
  if (!j.contains(key)) throw std::runtime_error(std::string("config missing ") + key);
  T got = j.at(key).get<T>();
  if (got != want)
    throw std::runtime_error(std::string("config mismatch for ") + key + ": got " + std::to_string(got) +
                             ", q4m engine expects " + std::to_string(want));
}
void fail(const std::string& m) { throw std::runtime_error("q4m config: " + m); }
}  // namespace

ModelConfig ModelConfig::from_json(const nlohmann::json& cfg) {
  const nlohmann::json& j = cfg.contains("text_config") ? cfg.at("text_config") : cfg;
  if (cfg.contains("model_type") && cfg.at("model_type").get<std::string>() != "qwen4_moe")
    fail("model_type is " + cfg.at("model_type").get<std::string>() + ", q4m engine supports qwen4_moe only");
  ModelConfig c;
  expect<int>(j, "num_hidden_layers", c.n_layers);
  expect<int>(j, "hidden_size", c.H);
  expect<int>(j, "hc_count", c.S);
  expect<int>(j, "hc_lowrank", c.lowrank);
  expect<int>(j, "vocab_size", c.vocab);
  expect<int>(j, "linear_num_key_heads", c.gdn_kheads);
  expect<int>(j, "linear_num_value_heads", c.gdn_vheads);
  expect<int>(j, "linear_key_head_dim", c.gdn_dim);
  expect<int>(j, "linear_value_head_dim", c.gdn_dim);
  expect<int>(j, "linear_conv_kernel_dim", c.gdn_conv);
  expect<int>(j, "num_attention_heads", c.q_heads);
  expect<int>(j, "num_key_value_heads", c.kv_heads);
  expect<int>(j, "head_dim", c.head_dim);
  expect<int>(j, "indexer_n_heads", c.idx_heads);
  expect<int>(j, "indexer_head_dim", c.idx_dim);
  expect<int>(j, "indexer_kv_heads", 1);
  expect<int>(j, "indexer_compress_ratio", c.idx_compress);
  expect<int>(j, "indexer_budget", c.idx_budget);
  expect<int>(j, "num_experts", c.n_experts);
  expect<int>(j, "num_experts_per_tok", c.topk);
  expect<int>(j, "moe_intermediate_size", c.moe_inter);
  expect<int>(j, "shared_expert_intermediate_size", c.shared_inter);
  expect<int>(j, "ple_embed_dim", c.H);
  expect<int>(j, "ple_conv_kernel_size", c.ple_conv);
  expect<int>(j, "heads_per_ngram", c.ple_heads / 2);
  expect<int>(j, "ngram_size", c.ple_dil);
  expect<int>(j, "split_ngram_parts", c.ple_shards);
  expect<int>(j, "mtp_num_hidden_layers", 1);
  expect<int>(j, "full_attention_interval", 4);
  expect<int64_t>(j, "max_position_embeddings", c.max_pos);
  expect<int64_t>(j, "ngram_vocab_size_base", 10000000);
  expect<int>(j, "make_ngram_vocab_size_divisible_by", 512);
  if (j.at("hidden_act").get<std::string>() != "silu") fail("hidden_act must be silu");
  if (j.at("output_gate_type").get<std::string>() != "sigmoid") fail("output_gate_type must be sigmoid");
  if (j.at("mamba_ssm_dtype").get<std::string>() != "float32") fail("mamba_ssm_dtype must be float32");
  if (j.at("tie_word_embeddings").get<bool>()) fail("tied embeddings unsupported");
  c.HC4 = c.H * c.S;
  c.gdn_qkv = 2 * c.gdn_kheads * c.gdn_dim + c.gdn_vheads * c.gdn_dim;
  c.gdn_z = c.gdn_vheads * c.gdn_dim;
  if (c.H != c.ple_heads * c.ple_head_dim) fail("PLE row layout needs ple_embed_dim == 16 * 128");
  c.eps = j.value("rms_norm_eps", 1e-6f);
  if (c.eps != 1e-6f) fail("rms_norm_eps must be 1e-6");
  const auto& eos = j.at("eos_token_id");
  c.eos = eos.is_array() ? eos.at(0).get<int64_t>() : eos.get<int64_t>();
  const auto& rp = j.at("rope_parameters");
  c.rope_theta = rp.at("rope_theta").get<float>();
  if (c.rope_theta != 1e7f) fail("rope_theta must be 1e7");
  if (rp.at("partial_rotary_factor").get<float>() * c.head_dim != c.rope_dims) fail("unexpected partial_rotary_factor");
  if (rp.at("rope_type").get<std::string>() != "default" || !rp.at("mrope_interleaved").get<bool>()) fail("unexpected rope type");
  const auto& ms = rp.at("mrope_section");
  if (ms.size() != 3 || ms[0] != 11 || ms[1] != 11 || ms[2] != 10) fail("unexpected mrope_section");
  if (j.at("ple_layer_ids").size() != 1 || j.at("ple_layer_ids")[0].get<int>() != 2)
    fail("unexpected ple_layer_ids (engine supports [2])");
  const auto& lt = j.at("layer_types");
  if ((int)lt.size() != c.n_layers) fail("layer_types size");
  c.is_attn.resize(c.n_layers);
  c.n_attn = c.n_gdn = 0;
  for (int i = 0; i < c.n_layers; ++i) {
    c.is_attn[i] = lt[i].get<std::string>() == "full_attention";
    if (c.is_attn[i] != ((i + 1) % 4 == 0)) fail("layer_types pattern differs from (i+1)%4");
    (c.is_attn[i] ? c.n_attn : c.n_gdn)++;
  }
  if (c.n_attn != 10 || c.n_gdn != 30) fail("layer counts");
  const auto& mtp = j.at("mtp");
  if (!mtp.at("hybrid").get<bool>() || mtp.at("num_hidden_layers").get<int>() != 1) fail("unexpected mtp block");
  if (!mtp.at("mtp_use_hidden_state_from_layer").is_null()) fail("mtp_use_hidden_state_from_layer must be null");
  // quantisation map: MXFP8 W8A8 (dynamic activations, group 32) for dense layers, NVFP4 W4A4 group 16 for the 40 expert
  // blocks, FP8 for the PLE table, FP8 static KV
  if (cfg.contains("quantization_config")) {
    const auto& q = cfg.at("quantization_config");
    if (q.value("quant_method", std::string()) != "modelopt") fail("quant_method must be modelopt");
    if (q.value("quant_algo", std::string()) != "MIXED_PRECISION") fail("quant_algo must be MIXED_PRECISION");
    if (!q.contains("kv_cache_scheme") || q["kv_cache_scheme"].value("num_bits", 0) != 8 ||
        q["kv_cache_scheme"].value("dynamic", true))
      fail("kv_cache_scheme must be static FP8");
    const auto& ql = q.at("quantized_layers");
    int mx = 0, nv = 0, fp8 = 0;
    for (auto& [k, v] : ql.items()) {
      std::string a = v.value("quant_algo", std::string());
      if (a == "MXFP8" && v.value("group_size", 0) == 32) ++mx;
      else if (a == "NVFP4" && v.value("group_size", 0) == 16) ++nv;
      else if (a == "FP8") ++fp8;
      else fail("unexpected quantized_layers entry " + k + " " + a);
    }
    // 30 GDN x 3 + 10 QSA x 4 = 130 MXFP8, 40 expert blocks, 1 PLE table
    if (mx != 130 || nv != 40 || fp8 != 1) fail("quantized_layers census " + std::to_string(mx) + "/" + std::to_string(nv) + "/" + std::to_string(fp8));
  }
  return c;
}

}  // namespace q4m
