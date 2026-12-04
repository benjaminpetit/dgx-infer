// Q1 gate: loads the qwen4_moe checkpoint with the q4m weights loader and prints the LoadReport as JSON.
// usage: q4m_load_check --model DIR [--layers 0,1,3] [--no-ple] [--no-mtp] [--no-lm-head] [--no-experts] [--no-verify] [--out FILE]
// exit 0 = ok (zero missing / unexpected / bad shape / checksum mismatch), 1 = failed, 2 = usage.
#include <nlohmann/json.hpp>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>

#include "engine_q4m/weights.hpp"

int main(int argc, char** argv) {
  std::string model, out;
  q4m::EngineOpts o;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--model" && i + 1 < argc) model = argv[++i];
    else if (a == "--out" && i + 1 < argc) out = argv[++i];
    else if (a == "--layers" && i + 1 < argc) {
      std::stringstream ss(argv[++i]);
      std::string t;
      while (std::getline(ss, t, ',')) o.layers.push_back(std::stoi(t));
    } else if (a == "--no-ple") o.load_ple = false;
    else if (a == "--no-mtp") o.load_mtp = false;
    else if (a == "--no-lm-head") o.load_lm_head = false;
    else if (a == "--no-experts") o.load_experts = false;
    else if (a == "--no-verify") o.verify = false;
    else {
      std::fprintf(stderr, "bad argument %s\n", a.c_str());
      return 2;
    }
  }
  if (model.empty()) {
    std::fprintf(stderr, "usage: q4m_load_check --model DIR [...]\n");
    return 2;
  }
  try {
    cudaStream_t s;
    CUDA_CHECK(cudaStreamCreate(&s));
    q4m::EngineWeights w;
    q4m::LoadReport r = q4m::load_engine_weights(model, o, w, s);
    nlohmann::json j;
    j["ok"] = r.ok();
    j["tensors_loaded"] = r.tensors_loaded;
    j["tensors_expected_in_index_without_visual"] = r.tensors_expected;
    j["tensors_in_index"] = r.tensors_in_index;
    j["visual_in_index"] = r.visual_in_index;
    j["bytes_loaded"] = r.bytes_loaded;
    j["device_bytes"] = r.device_bytes;
    j["checksum_checked"] = r.checksum_checked;
    j["seconds"] = r.seconds;
    for (auto& [k, v] : r.groups) j["groups"][k] = {{"tensors", v.tensors}, {"bytes", v.bytes}};
    j["missing"] = r.missing;
    j["unexpected"] = r.unexpected;
    j["bad_shape"] = r.bad_shape;
    j["checksum_mismatch"] = r.checksum_mismatch;
    nlohmann::json kv = nlohmann::json::array();
    for (auto& l : w.layers)
      if (l.loaded && l.is_attn) kv.push_back({{"layer", l.idx}, {"k_scale", l.qsa.k_scale}, {"v_scale", l.qsa.v_scale}});
    j["kv_scales"] = kv;
    if (w.ple.loaded) {
      j["ple"] = {{"rows", w.ple.R}, {"scale", w.ple.scale}, {"mult", w.ple.mult}, {"offsets", w.ple.offsets}, {"sizes", w.ple.sizes}};
    }
    std::string txt = j.dump(1);
    if (!out.empty()) std::ofstream(out) << txt << "\n";
    std::cout << txt << std::endl;
    cudaStreamDestroy(s);
    return r.ok() ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "q4m_load_check: %s\n", e.what());
    return 1;
  }
}
