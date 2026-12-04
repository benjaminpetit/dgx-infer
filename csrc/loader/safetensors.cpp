#include "loader/safetensors.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>
#include <fstream>
#include <stdexcept>

using nlohmann::json;

DType parse_dtype(const std::string& s) {
  if (s == "BF16") return DType::BF16;
  if (s == "F16") return DType::F16;
  if (s == "F32") return DType::F32;
  if (s == "F64") return DType::F64;
  if (s == "F8_E4M3") return DType::F8_E4M3;
  if (s == "F8_E5M2") return DType::F8_E5M2;
  if (s == "F8_E8M0") return DType::F8_E8M0;
  if (s == "U8") return DType::U8;
  if (s == "I8") return DType::I8;
  if (s == "U16") return DType::U16;
  if (s == "I16") return DType::I16;
  if (s == "U32") return DType::U32;
  if (s == "I32") return DType::I32;
  if (s == "U64") return DType::U64;
  if (s == "I64") return DType::I64;
  if (s == "BOOL") return DType::BOOL;
  return DType::Unknown;
}

size_t dtype_size(DType d) {
  switch (d) {
    case DType::F64:
    case DType::U64:
    case DType::I64: return 8;
    case DType::F32:
    case DType::U32:
    case DType::I32: return 4;
    case DType::BF16:
    case DType::F16:
    case DType::U16:
    case DType::I16: return 2;
    case DType::F8_E4M3:
    case DType::F8_E5M2:
    case DType::F8_E8M0:
    case DType::U8:
    case DType::I8:
    case DType::BOOL: return 1;
    default: return 0;
  }
}

const char* dtype_name(DType d) {
  switch (d) {
    case DType::BF16: return "BF16";
    case DType::F16: return "F16";
    case DType::F32: return "F32";
    case DType::F64: return "F64";
    case DType::F8_E4M3: return "F8_E4M3";
    case DType::F8_E5M2: return "F8_E5M2";
    case DType::F8_E8M0: return "F8_E8M0";
    case DType::U8: return "U8";
    case DType::I8: return "I8";
    case DType::U16: return "U16";
    case DType::I16: return "I16";
    case DType::U32: return "U32";
    case DType::I32: return "I32";
    case DType::U64: return "U64";
    case DType::I64: return "I64";
    case DType::BOOL: return "BOOL";
    default: return "Unknown";
  }
}

static json read_json_file(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open " + path);
  return json::parse(f);
}

std::unique_ptr<SafetensorsModel> SafetensorsModel::open(const std::string& model_dir) {
  std::unique_ptr<SafetensorsModel> m(new SafetensorsModel());
  m->dir_ = model_dir;
  m->config_ = read_json_file(model_dir + "/config.json");
  json idx = read_json_file(model_dir + "/model.safetensors.index.json");
  for (auto& [k, v] : idx.at("weight_map").items()) {
    std::string f = v.get<std::string>();
    if (f.empty() || f[0] == '/' || f.find("..") != std::string::npos)
      throw std::runtime_error("unsafe shard filename in index: " + f);
    m->weight_map_[k] = f;
  }
  return m;
}

SafetensorsModel::Shard::~Shard() {
  if (map) munmap(map, size);
  if (fd >= 0) close(fd);
}

bool SafetensorsModel::has(const std::string& name) const { return weight_map_.count(name) != 0; }

static void pread_full(int fd, void* buf, size_t n, off_t off, const std::string& path) {
  size_t done = 0;
  while (done < n) {
    ssize_t r = pread(fd, static_cast<char*>(buf) + done, n - done, off + done);
    if (r <= 0) throw std::runtime_error("pread failed on " + path);
    done += r;
  }
}

SafetensorsModel::Shard& SafetensorsModel::shard_for(const std::string& file) {
  auto it = shards_.find(file);
  if (it != shards_.end()) return *it->second;
  auto s = std::make_unique<Shard>();
  s->path = dir_ + "/" + file;
  s->fd = ::open(s->path.c_str(), O_RDONLY);
  if (s->fd < 0) throw std::runtime_error("cannot open shard " + s->path);
  struct stat st;
  if (fstat(s->fd, &st) != 0) throw std::runtime_error("fstat failed " + s->path);
  s->size = st.st_size;
  if (s->size < 8) throw std::runtime_error("shard too small: " + s->path);
  uint64_t n = 0;
  pread_full(s->fd, &n, 8, 0, s->path);  // little-endian host assumed
  if (n > (100u << 20) || 8 + n > s->size) throw std::runtime_error("bad safetensors header size in " + s->path);
  std::string hdr(n, '\0');
  pread_full(s->fd, hdr.data(), n, 8, s->path);
  json h = json::parse(hdr);
  s->data_start = 8 + n;
  uint64_t data_len = s->size - s->data_start;
  for (auto& [k, v] : h.items()) {
    if (k == "__metadata__") continue;
    Entry e;
    e.dtype_str = v.at("dtype").get<std::string>();
    e.dtype = parse_dtype(e.dtype_str);
    e.shape = v.at("shape").get<std::vector<int64_t>>();
    auto off = v.at("data_offsets");
    e.begin = off.at(0).get<uint64_t>();
    e.end = off.at(1).get<uint64_t>();
    uint64_t numel = 1;
    for (auto d : e.shape) {
      if (d < 0 || __builtin_mul_overflow(numel, (uint64_t)d, &numel))
        throw std::runtime_error("bad shape for tensor " + k + " in " + s->path);
    }
    if (e.begin > e.end || e.end > data_len) throw std::runtime_error("bad offsets for tensor " + k + " in " + s->path);
    if (e.dtype != DType::Unknown) {
      uint64_t bytes;
      if (__builtin_mul_overflow(numel, (uint64_t)dtype_size(e.dtype), &bytes) || e.end - e.begin != bytes)
        throw std::runtime_error("size mismatch for tensor " + k + " in " + s->path);
    }
    s->tensors[k] = std::move(e);
  }
  void* p = mmap(nullptr, s->size, PROT_READ, MAP_PRIVATE, s->fd, 0);
  if (p == MAP_FAILED) throw std::runtime_error("mmap failed " + s->path);
  s->map = static_cast<uint8_t*>(p);
  madvise(s->map, s->size, MADV_RANDOM);
  Shard& ref = *s;
  shards_[file] = std::move(s);
  return ref;
}

TensorView SafetensorsModel::get(const std::string& name) {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = weight_map_.find(name);
  if (it == weight_map_.end()) throw std::runtime_error("tensor not in index: " + name);
  Shard& s = shard_for(it->second);
  auto t = s.tensors.find(name);
  if (t == s.tensors.end()) throw std::runtime_error("tensor " + name + " missing from shard " + it->second);
  if (t->second.dtype == DType::Unknown)
    throw std::runtime_error("unsupported dtype '" + t->second.dtype_str + "' for tensor " + name);
  TensorView v;
  v.name = name;
  v.dtype = t->second.dtype;
  v.dtype_str = t->second.dtype_str;
  v.shape = t->second.shape;
  v.data = s.map + s.data_start + t->second.begin;
  v.nbytes = t->second.end - t->second.begin;
  return v;
}

void SafetensorsModel::release(const TensorView& t) {
  if (!t.data || t.nbytes == 0) return;
  std::lock_guard<std::mutex> lk(mu_);
  auto it = weight_map_.find(t.name);
  if (it == weight_map_.end()) return;
  auto sh = shards_.find(it->second);
  if (sh == shards_.end()) return;
  Shard& s = *sh->second;
  uintptr_t page = sysconf(_SC_PAGESIZE);
  uintptr_t b = (reinterpret_cast<uintptr_t>(t.data) + page - 1) & ~(page - 1);
  uintptr_t e = (reinterpret_cast<uintptr_t>(t.data) + t.nbytes) & ~(page - 1);
  if (e > b) madvise(reinterpret_cast<void*>(b), e - b, MADV_DONTNEED);
  off_t foff = t.data - s.map;
  posix_fadvise(s.fd, foff, t.nbytes, POSIX_FADV_DONTNEED);
}

float read_scalar_f32(const TensorView& t) {
  if (t.dtype != DType::F32 || t.numel() != 1) throw std::runtime_error("expected F32 scalar: " + t.name);
  float f;
  std::memcpy(&f, t.data, 4);
  return f;
}
