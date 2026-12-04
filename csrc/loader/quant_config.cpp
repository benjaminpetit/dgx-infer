#include "loader/quant_config.hpp"

#include <fnmatch.h>

#include <stdexcept>

using nlohmann::json;

static QuantAlgo map_algo(const std::string& s) {
  if (s == "NVFP4" || s == "W4A16_NVFP4") return QuantAlgo::NVFP4;
  if (s == "MXFP8") return QuantAlgo::MXFP8;
  return QuantAlgo::Other;
}

static LayerQuant parse_layer(const json& v) {
  LayerQuant q;
  q.raw_algo = v.value("quant_algo", std::string());
  q.algo = map_algo(q.raw_algo);
  q.group_size = v.value("group_size", 0);
  q.scale_encoding = v.value("weight_scale_encoding", std::string());
  return q;
}

QuantConfig QuantConfig::from_config(const json& cfg) {
  QuantConfig qc;
  if (!cfg.contains("quantization_config")) throw std::runtime_error("config.json has no quantization_config");
  const json& q = cfg["quantization_config"];
  if (q.value("quant_method", std::string()) != "modelopt")
    throw std::runtime_error("unsupported quant_method (want modelopt)");
  if (q.contains("quantized_layers")) {
    const json& ql = q["quantized_layers"];
    if (ql.is_object()) {
      for (auto& [k, v] : ql.items()) qc.layers_.emplace_back(k, parse_layer(v));
    } else if (ql.is_array()) {
      for (auto& v : ql) qc.layers_.emplace_back(v.at("name").get<std::string>(), parse_layer(v));
    } else {
      throw std::runtime_error("quantized_layers has unexpected type");
    }
  }
  if (q.contains("ignore"))
    for (auto& s : q["ignore"]) qc.ignore_.push_back(s.get<std::string>());
  return qc;
}

const LayerQuant* QuantConfig::find(const std::string& name) const {
  const LayerQuant* best = nullptr;
  size_t best_len = 0;
  for (auto& [k, v] : layers_) {
    bool match = name == k || (name.size() > k.size() && name.compare(0, k.size(), k) == 0 && name[k.size()] == '.');
    if (match && (!best || k.size() > best_len)) {
      best = &v;
      best_len = k.size();
    }
  }
  return best;
}

bool QuantConfig::ignored(const std::string& name) const {
  for (auto& p : ignore_)
    if (fnmatch(p.c_str(), name.c_str(), 0) == 0) return true;
  return false;
}
