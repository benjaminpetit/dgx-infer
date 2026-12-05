#include "engine_q4m/weights.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <set>
#include <stdexcept>

#include "engine_q4m/checksum.hpp"
#include "loader/quant_config.hpp"

namespace q4m {
namespace {

struct MissingTensor : std::runtime_error {
  using std::runtime_error::runtime_error;
};

std::string group_of(const std::string& n) {
  if (n.rfind("mtp.", 0) == 0) return "mtp";
  if (n.find(".ple.ple_embedding.ngram_embedding.shard_") != std::string::npos) return "ple";
  if (n.find(".ple.") != std::string::npos) return "ple_proj";
  if (n.find(".mlp.experts.") != std::string::npos) return "experts";
  return "other_main";
}

float bf16_to_f32(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

class Loader {
 public:
  Loader(SafetensorsModel& m, DeviceUploader& up, cudaStream_t s, const ModelConfig& c, LoadReport& rep, bool verify, size_t slot_cap)
      : m_(m), up_(up), s_(s), c_(c), qc_(QuantConfig::from_config(m.config())), rep_(rep), verify_(verify), cap_(slot_cap) {
    if (verify_) {
      slots_ = DeviceBuffer::alloc(cap_ * 8);
      CUDA_CHECK(cudaMemsetAsync(slots_.ptr, 0, cap_ * 8, s_));
    }
  }

  const std::set<std::string>& consumed() const { return consumed_; }
  void set_ple_skip_table(bool v) { ple_skip_table_ = v; }  // PLE offload (disk mode): the table is not uploaded

  TensorView take(const std::string& name, DType dt, const std::vector<int64_t>& shape) {
    if (!m_.has(name)) {
      rep_.missing.push_back(name);
      throw MissingTensor("missing tensor " + name);
    }
    TensorView v = m_.get(name);
    if (v.dtype != dt || v.shape != shape) {
      std::string got = std::string(dtype_name(v.dtype)) + "[";
      for (size_t i = 0; i < v.shape.size(); ++i) got += (i ? "," : "") + std::to_string(v.shape[i]);
      got += "]";
      rep_.bad_shape.push_back(name + ": file " + got);
      throw std::runtime_error("tensor " + name + " has " + got + ", schema expects " + dtype_name(dt));
    }
    if (!consumed_.insert(name).second) throw std::runtime_error("tensor consumed twice: " + name);
    rep_.tensors_loaded++;
    auto& g = rep_.groups[group_of(name)];
    g.tensors++;
    g.bytes += v.nbytes;
    rep_.bytes_loaded += v.nbytes;
    return v;
  }

  // Upload the tensor's bytes to dst (8-byte aligned) and, when verifying, queue the device checksum.
  void put(const TensorView& v, void* dst) {
    if ((reinterpret_cast<uintptr_t>(dst) & 7) != 0) throw std::runtime_error("unaligned destination for " + v.name);
    upload_tensor_into(v, up_, dst, s_);
    if (verify_) {
      if (host_sum_.size() >= cap_) throw std::runtime_error("checksum slot table full");
      size_t slot = host_sum_.size();
      host_sum_.push_back(host_checksum(v.data, v.nbytes));
      slot_name_.push_back(v.name);
      device_checksum(dst, v.nbytes, slots_.as<uint64_t>() + slot, s_);
    }
  }

  DeviceBuffer raw(const std::string& name, DType dt, const std::vector<int64_t>& shape) {
    TensorView v = take(name, dt, shape);
    DeviceBuffer b = DeviceBuffer::alloc(v.nbytes);
    rep_.device_bytes += v.nbytes;
    put(v, b.ptr);
    return b;
  }

  // BF16 vector on the host converted to a device f32 buffer holding the bf16-exact values.
  DeviceBuffer bf16_as_f32(const std::string& name, int64_t n) {
    TensorView v = take(name, DType::BF16, {n});
    std::vector<float> h(n);
    for (int64_t i = 0; i < n; ++i) {
      uint16_t b;
      std::memcpy(&b, v.data + 2 * i, 2);
      h[i] = bf16_to_f32(b);
    }
    DeviceBuffer d = DeviceBuffer::alloc(n * 4);
    rep_.device_bytes += n * 4;
    CUDA_CHECK(cudaMemcpyAsync(d.ptr, h.data(), n * 4, cudaMemcpyHostToDevice, s_));
    CUDA_CHECK(cudaStreamSynchronize(s_));  // h goes out of scope
    return d;
  }

  float scalar_f32(const std::string& name) {
    TensorView v = take(name, DType::F32, {});
    float f;
    std::memcpy(&f, v.data, 4);
    return f;
  }

  Linear linear(const std::string& base, int N, int K) {
    Linear l;
    l.N = N;
    l.K = K;
    const LayerQuant* q = qc_.find(base);
    bool mx = q && q->algo == QuantAlgo::MXFP8;
    if (q && !mx) throw std::runtime_error("unsupported quantisation for " + base + ": " + q->raw_algo);
    if (mx && q->group_size != 32) throw std::runtime_error("MXFP8 group size != 32 for " + base);
    if (mx) {
      l.fmt = WFmt::MXFP8;
      l.w = raw(base + ".weight", DType::F8_E4M3, {N, K});
      l.scale = raw(base + ".weight_scale", DType::U8, {N, K / 32});
    } else {
      l.fmt = WFmt::BF16;
      l.w = raw(base + ".weight", DType::BF16, {N, K});
    }
    return l;
  }

  void hc(const std::string& pfx, bool with_inject, HcW& o) {
    int H4 = c_.HC4;
    o.norm_w = bf16_as_f32(pfx + ".hc_norm.weight", H4);
    o.down = linear(pfx + ".input_mix_weight_down", c_.lowrank, H4);
    o.up = linear(pfx + ".input_mix_weight_up", H4, c_.lowrank);
    if (with_inject) o.inject = linear(pfx + ".block_inject_weight", c_.S, H4);
    for (Linear* l : {&o.down, &o.up, &o.inject})
      if (l->w.ptr && l->fmt != WFmt::BF16) throw std::runtime_error("HC weights must be BF16: " + pfx);
  }

  void gdn(const std::string& p, GdnW& g) {
    int H = c_.H;
    g.qkv = linear(p + ".in_proj_qkv", c_.gdn_qkv, H);
    g.z = linear(p + ".in_proj_z", c_.gdn_z, H);
    g.out = linear(p + ".out_proj", H, c_.gdn_z);
    g.a = linear(p + ".in_proj_a", c_.gdn_vheads, H);
    g.b = linear(p + ".in_proj_b", c_.gdn_vheads, H);
    if (g.qkv.fmt != WFmt::MXFP8 || g.z.fmt != WFmt::MXFP8 || g.out.fmt != WFmt::MXFP8 || g.a.fmt != WFmt::BF16 || g.b.fmt != WFmt::BF16)
      throw std::runtime_error("unexpected GDN formats at " + p);
    g.conv_w = raw(p + ".conv1d.weight", DType::BF16, {c_.gdn_qkv, 1, c_.gdn_conv});
    g.A_log = bf16_as_f32(p + ".A_log", c_.gdn_vheads);
    g.dt_bias = bf16_as_f32(p + ".dt_bias", c_.gdn_vheads);
    g.norm_w = raw(p + ".norm.weight", DType::BF16, {c_.gdn_dim});
  }

  void qsa(const std::string& p, QsaW& q, bool mtp) {
    int H = c_.H, hd = c_.head_dim;
    q.q = linear(p + ".q_proj", c_.q_heads * hd * 2, H);
    q.k = linear(p + ".k_proj", c_.kv_heads * hd, H);
    q.v = linear(p + ".v_proj", c_.kv_heads * hd, H);
    q.o = linear(p + ".o_proj", H, c_.q_heads * hd);
    q.idx = linear(p + ".indexer.index_qk_proj", (c_.idx_heads + 1) * c_.idx_dim, H);
    WFmt want = mtp ? WFmt::BF16 : WFmt::MXFP8;
    if (q.q.fmt != want || q.k.fmt != want || q.v.fmt != want || q.o.fmt != want || q.idx.fmt != WFmt::BF16)
      throw std::runtime_error("unexpected QSA formats at " + p);
    q.q_norm = raw(p + ".q_norm.weight", DType::BF16, {hd});
    q.k_norm = raw(p + ".k_norm.weight", DType::BF16, {hd});
    q.iq_norm = raw(p + ".indexer.q_layernorm.weight", DType::BF16, {c_.idx_dim});
    q.ik_norm = raw(p + ".indexer.k_layernorm.weight", DType::BF16, {c_.idx_dim});
    if (!mtp) {
      q.k_scale = scalar_f32(p + ".k_proj.k_scale");
      q.v_scale = scalar_f32(p + ".v_proj.v_scale");
      if (!(q.k_scale > 0 && std::isfinite(q.k_scale) && q.v_scale > 0 && std::isfinite(q.v_scale)))
        throw std::runtime_error("bad k/v scale at " + p);
    }
  }

  void moe_dense(const std::string& p, MoeW& w) {
    int H = c_.H, SI = c_.shared_inter;
    w.router = linear(p + ".gate", c_.n_experts, H);
    w.shared_gate = linear(p + ".shared_expert_gate", 1, H);
    w.sh_gate = linear(p + ".shared_expert.gate_proj", SI, H);
    w.sh_up = linear(p + ".shared_expert.up_proj", SI, H);
    w.sh_down = linear(p + ".shared_expert.down_proj", H, SI);
    for (Linear* l : {&w.router, &w.shared_gate, &w.sh_gate, &w.sh_up, &w.sh_down})
      if (l->fmt != WFmt::BF16) throw std::runtime_error("router / shared expert must be BF16: " + p);
  }

  void experts(const std::string& p, MoeW& w) {
    const int E = c_.n_experts, I = c_.moe_inter, H = c_.H;
    const size_t w13_row = H / 2, s13_row = H / 16, w2_row = I / 2, s2_row = I / 16;
    w.w13 = DeviceBuffer::alloc((size_t)E * 2 * I * w13_row);
    w.s13 = DeviceBuffer::alloc((size_t)E * 2 * I * s13_row);
    w.w2 = DeviceBuffer::alloc((size_t)E * H * w2_row);
    w.s2 = DeviceBuffer::alloc((size_t)E * H * s2_row);
    rep_.device_bytes += w.w13.bytes + w.s13.bytes + w.w2.bytes + w.s2.bytes;
    std::vector<float> ws2((size_t)E * 3), ins((size_t)E * 3);
    uint8_t* w13 = w.w13.as<uint8_t>();
    uint8_t* s13 = w.s13.as<uint8_t>();
    uint8_t* w2 = w.w2.as<uint8_t>();
    uint8_t* s2 = w.s2.as<uint8_t>();
    for (int e = 0; e < E; ++e) {
      std::string b = p + ".experts." + std::to_string(e) + ".";
      const char* nm[2] = {"gate_proj", "up_proj"};
      for (int j = 0; j < 2; ++j) {
        std::string t = b + nm[j];
        put(take(t + ".weight", DType::U8, {I, (int64_t)w13_row}), w13 + ((size_t)e * 2 * I + (size_t)j * I) * w13_row);
        put(take(t + ".weight_scale", DType::F8_E4M3, {I, (int64_t)s13_row}), s13 + ((size_t)e * 2 * I + (size_t)j * I) * s13_row);
        ws2[e * 3 + j] = scalar_f32(t + ".weight_scale_2");
        ins[e * 3 + j] = scalar_f32(t + ".input_scale");
      }
      std::string t = b + "down_proj";
      put(take(t + ".weight", DType::U8, {H, (int64_t)w2_row}), w2 + (size_t)e * H * w2_row);
      put(take(t + ".weight_scale", DType::F8_E4M3, {H, (int64_t)s2_row}), s2 + (size_t)e * H * s2_row);
      ws2[e * 3 + 2] = scalar_f32(t + ".weight_scale_2");
      ins[e * 3 + 2] = scalar_f32(t + ".input_scale");
      if (ws2[e * 3] != ws2[e * 3 + 1] || ins[e * 3] != ins[e * 3 + 1])
        rep_.bad_shape.push_back(b + "gate/up weight_scale_2 or input_scale differ");
      for (int j = 0; j < 3; ++j)
        if (!(ws2[e * 3 + j] > 0) || !(ins[e * 3 + j] > 0) || !std::isfinite(ws2[e * 3 + j]) || !std::isfinite(ins[e * 3 + j]))
          rep_.bad_shape.push_back(b + "non-positive or non-finite scalar");
    }
    if (!rep_.bad_shape.empty()) throw std::runtime_error("expert scalar check failed: " + rep_.bad_shape.back());
    w.ws2 = DeviceBuffer::alloc(ws2.size() * 4);
    w.in_scale = DeviceBuffer::alloc(ins.size() * 4);
    rep_.device_bytes += w.ws2.bytes + w.in_scale.bytes;
    CUDA_CHECK(cudaMemcpyAsync(w.ws2.ptr, ws2.data(), ws2.size() * 4, cudaMemcpyHostToDevice, s_));
    CUDA_CHECK(cudaMemcpyAsync(w.in_scale.ptr, ins.data(), ins.size() * 4, cudaMemcpyHostToDevice, s_));
    CUDA_CHECK(cudaStreamSynchronize(s_));
    w.in_host = std::move(ins);
  }

  void layer(int L, LayerW& lw, bool load_experts) {
    const std::string p = std::string(kLMPrefix) + "layers." + std::to_string(L) + ".";
    lw.idx = L;
    lw.is_attn = c_.is_attn[L];
    hc(p + "attn_hyper_connection", true, lw.attn_hc);
    hc(p + "mlp_hyper_connection", true, lw.mlp_hc);
    if (lw.is_attn) qsa(p + "self_attn", lw.qsa, false);
    else gdn(p + "linear_attn", lw.gdn);
    moe_dense(p + "mlp", lw.moe);
    if (load_experts) experts(p + "mlp", lw.moe);
    lw.loaded = true;
  }

  void ple(PleW& o) {
    const std::string p = std::string(kLMPrefix) + "layers." + std::to_string(c_.ple_layer) + ".ple.";
    const int H = c_.H, H4 = c_.HC4;
    o.key = linear(p + "key_proj", H4, H);
    o.value = linear(p + "value_proj", H, H);
    if (o.key.fmt != WFmt::BF16 || o.value.fmt != WFmt::BF16) throw std::runtime_error("PLE projections must be BF16");
    o.conv_w = raw(p + "conv1d.weight", DType::BF16, {H4, 1, c_.ple_conv});
    o.norm_key = bf16_as_f32(p + "norm_key.weight", H4);
    o.norm_query = bf16_as_f32(p + "norm_query.weight", H4);
    o.norm_conv = bf16_as_f32(p + "norm_conv.weight", H4);
    auto i64s = [&](const std::string& n, int64_t cnt) {
      TensorView v = take(p + "ple_embedding." + n, DType::I64, {cnt});
      std::vector<int64_t> r(cnt);
      std::memcpy(r.data(), v.data, cnt * 8);
      return r;
    };
    o.mult = i64s("layer_multipliers", c_.ple_dil);
    o.offsets = i64s("ngram_heads_offsets", c_.ple_heads);
    o.sizes = i64s("ngram_heads_vocab_sizes", c_.ple_heads);
    {
      TensorView v = take(p + "ple_embedding.ngram_embedding.weight_scale", DType::BF16, {1});
      uint16_t b;
      std::memcpy(&b, v.data, 2);
      o.scale = bf16_to_f32(b);
      if (!(o.scale > 0) || !std::isfinite(o.scale)) throw std::runtime_error("bad PLE weight_scale");
    }
    o.R = (int64_t)c_.ple_shards * c_.ple_shard_rows;
    const size_t shard_bytes = (size_t)c_.ple_shard_rows * c_.ple_head_dim;
    if (ple_skip_table_) {  // PLE offload (disk mode): every shard is still found and shape-checked (and counted as consumed), nothing is read or uploaded
      o.staged = true;
      for (int s = 0; s < c_.ple_shards; ++s)
        take(p + "ple_embedding.ngram_embedding.shard_" + std::to_string(s) + ".weight", DType::F8_E4M3, {c_.ple_shard_rows, c_.ple_head_dim});
    } else {
      o.rows = DeviceBuffer::alloc((size_t)o.R * c_.ple_head_dim);
      rep_.device_bytes += o.rows.bytes;
      for (int s = 0; s < c_.ple_shards; ++s)
        put(take(p + "ple_embedding.ngram_embedding.shard_" + std::to_string(s) + ".weight", DType::F8_E4M3,
                 {c_.ple_shard_rows, c_.ple_head_dim}),
            o.rows.as<uint8_t>() + (size_t)s * shard_bytes);
    }
    // hash buffers vs table size
    for (int h = 0; h < c_.ple_heads; ++h)
      if (o.offsets[h] < 0 || o.sizes[h] <= 0 || o.offsets[h] + o.sizes[h] > o.R)
        throw std::runtime_error("PLE head range outside the table");
    o.loaded = true;
  }

  void mtp(MtpW& o) {
    const int H = c_.H, hd = c_.head_dim, E = c_.n_experts, I = c_.moe_inter, H4 = c_.HC4;
    const std::string mp = "mtp.";
    o.fc_embedding = linear(mp + "fc_embedding", H, H);
    o.fc_hidden = linear(mp + "fc_hidden", H, H);
    o.pre_norm_e = bf16_as_f32(mp + "pre_fc_norm_embedding.weight", H);
    o.pre_norm_h = bf16_as_f32(mp + "pre_fc_norm_hidden.weight", H4);
    hc(mp + "hyper_connection_mixer", false, o.final_hc);
    LayerW& lw = o.layer;
    lw.idx = c_.n_layers;
    lw.is_attn = true;
    const std::string p = mp + "layers.0.";
    hc(p + "attn_hyper_connection", true, lw.attn_hc);
    hc(p + "mlp_hyper_connection", true, lw.mlp_hc);
    qsa(p + "self_attn", lw.qsa, true);
    moe_dense(p + "mlp", lw.moe);
    lw.moe.mtp_gate_up = raw(p + "mlp.experts.gate_up_proj", DType::BF16, {E, 2 * I, H});
    lw.moe.mtp_down = raw(p + "mlp.experts.down_proj", DType::BF16, {E, H, I});
    (void)hd;
    lw.loaded = true;
    o.loaded = true;
  }

  // Waits for the stream and compares every queued device checksum with the host one.
  void finish() {
    CUDA_CHECK(cudaStreamSynchronize(s_));
    if (!verify_ || host_sum_.empty()) return;
    std::vector<uint64_t> dev(host_sum_.size());
    CUDA_CHECK(cudaMemcpy(dev.data(), slots_.ptr, dev.size() * 8, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < dev.size(); ++i)
      if (dev[i] != host_sum_[i]) rep_.checksum_mismatch.push_back(slot_name_[i]);
    rep_.checksum_checked = (int64_t)dev.size();
  }

 private:
  SafetensorsModel& m_;
  DeviceUploader& up_;
  cudaStream_t s_;
  const ModelConfig& c_;
  QuantConfig qc_;
  LoadReport& rep_;
  bool verify_;
  bool ple_skip_table_ = false;
  size_t cap_;
  DeviceBuffer slots_;
  std::vector<uint64_t> host_sum_;
  std::vector<std::string> slot_name_;
  std::set<std::string> consumed_;
};

}  // namespace

LoadReport load_engine_weights(const std::string& model_dir, const EngineOpts& opts, EngineWeights& out, cudaStream_t s) {
  auto t0 = std::chrono::steady_clock::now();
  LoadReport rep;
  auto m = SafetensorsModel::open(model_dir);
  ModelConfig c = ModelConfig::from_json(m->config());
  DeviceUploader up;
  const bool whole = opts.layers.empty() && opts.load_ple && opts.load_lm_head && opts.load_mtp && opts.load_experts;
  Loader ld(*m, up, s, c, rep, opts.verify, 200000);
  ld.set_ple_skip_table(!opts.ple_table);
  try {
    {
      DevMemTag tag("q4m.embed");
      out.embed = ld.raw(std::string(kLMPrefix) + "embed_tokens.weight", DType::BF16, {c.vocab, c.H});
      out.has_embed = true;
    }
    if (opts.load_lm_head) {
      DevMemTag tag("q4m.lm_head");
      out.lm_head = ld.linear("lm_head", c.vocab, c.H);
      if (out.lm_head.fmt != WFmt::BF16) throw std::runtime_error("lm_head must be BF16");
    }
    ld.hc(std::string(kLMPrefix) + "hyper_connection_mixer", false, out.final_hc);
    std::vector<int> layers = opts.layers;
    if (layers.empty())
      for (int i = 0; i < c.n_layers; ++i) layers.push_back(i);
    out.layers.clear();
    out.layers.resize(c.n_layers);
    for (int L : layers) {
      if (L < 0 || L >= c.n_layers) throw std::runtime_error("layer index out of range");
      DevMemTag tag("q4m.layer");
      ld.layer(L, out.layers[L], opts.load_experts);
    }
    if (opts.load_ple) {
      DevMemTag tag("q4m.ple");
      ld.ple(out.ple);
    }
    if (opts.load_mtp) {
      DevMemTag tag("q4m.mtp");
      ld.mtp(out.mtp);
    }
    ld.finish();
  } catch (const MissingTensor&) {
    // recorded in rep.missing
  } catch (const std::exception& e) {
    rep.bad_shape.push_back(std::string("load failed: ") + e.what());
  }
  // index accounting (whole-model loads only: nothing in the index may be left over)
  {
    const auto& cfgj = m->config();
    (void)cfgj;
    nlohmann::json idx;
    std::ifstream f(model_dir + "/model.safetensors.index.json");
    f >> idx;
    for (auto& [k, v] : idx.at("weight_map").items()) {
      rep.tensors_in_index++;
      if (k.rfind("model.visual.", 0) == 0) {
        rep.visual_in_index++;
        continue;
      }
      if (whole && !ld.consumed().count(k)) rep.unexpected.push_back(k);
    }
  }
  rep.tensors_expected = rep.tensors_in_index - rep.visual_in_index;
  rep.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return rep;
}

}  // namespace q4m
