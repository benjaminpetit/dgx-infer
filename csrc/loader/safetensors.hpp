#pragma once
#include <nlohmann/json.hpp>

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

enum class DType { BF16, F16, F32, F64, F8_E4M3, F8_E5M2, F8_E8M0, U8, I8, U16, I16, U32, I32, U64, I64, BOOL, Unknown };

DType parse_dtype(const std::string& s);
size_t dtype_size(DType d);
const char* dtype_name(DType d);

struct TensorView {
  std::string name;
  DType dtype = DType::Unknown;
  std::string dtype_str;  // as written in the shard header
  std::vector<int64_t> shape;
  const uint8_t* data = nullptr;  // may be unaligned: only memcpy from it
  size_t nbytes = 0;
  int64_t numel() const {
    int64_t n = 1;
    for (auto s : shape) n *= s;
    return n;
  }
};

class SafetensorsModel {
 public:
  static std::unique_ptr<SafetensorsModel> open(const std::string& model_dir);
  ~SafetensorsModel() = default;
  bool has(const std::string& name) const;
  TensorView get(const std::string& name);
  const nlohmann::json& config() const { return config_; }
  const std::string& dir() const { return dir_; }
  // Drops the tensor's pages from the mapping (madvise) and the page cache (posix_fadvise).
  void release(const TensorView& t);

 private:
  struct Entry {
    DType dtype;
    std::string dtype_str;
    std::vector<int64_t> shape;
    uint64_t begin, end;  // relative to data_start
  };
  struct Shard {
    Shard() = default;
    Shard(const Shard&) = delete;
    Shard& operator=(const Shard&) = delete;
    ~Shard();
    std::string path;
    int fd = -1;
    uint8_t* map = nullptr;
    size_t size = 0;
    uint64_t data_start = 0;
    std::map<std::string, Entry> tensors;
  };
  Shard& shard_for(const std::string& file);
  SafetensorsModel() = default;

  std::string dir_;
  nlohmann::json config_;
  std::map<std::string, std::string> weight_map_;
  std::map<std::string, std::unique_ptr<Shard>> shards_;
  std::mutex mu_;
};

float read_scalar_f32(const TensorView& t);
