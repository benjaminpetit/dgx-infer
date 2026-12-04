#pragma once
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

enum class QuantAlgo { None, NVFP4, MXFP8, Other };

struct LayerQuant {
  QuantAlgo algo = QuantAlgo::None;
  int group_size = 0;
  std::string scale_encoding;  // "csf" or "" (plain)
  std::string raw_algo;        // as written in config (e.g. W4A16_NVFP4)
};

class QuantConfig {
 public:
  static QuantConfig from_config(const nlohmann::json& cfg);
  // Longest key K with name == K or name starts with K + ".". nullptr if none.
  const LayerQuant* find(const std::string& tensor_name) const;
  bool ignored(const std::string& name) const;

 private:
  std::vector<std::pair<std::string, LayerQuant>> layers_;
  std::vector<std::string> ignore_;
};
