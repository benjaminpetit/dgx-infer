// Phase 8.0 memory audit: a registry of live DeviceBuffer (and pinned staging) allocations by tag.
#include <mutex>
#include <unordered_map>

#include "loader/common.hpp"

namespace {
struct Ent {
  const char* tag;
  size_t bytes;
  bool host;
};
std::mutex& mu() {
  static std::mutex m;
  return m;
}
std::unordered_map<void*, Ent>& reg() {
  static std::unordered_map<void*, Ent> r;
  return r;
}
thread_local const char* t_tag = nullptr;
}  // namespace

void devmem_note(void* p, size_t n, bool alloc, bool host) {
  if (!p) return;
  std::lock_guard<std::mutex> lk(mu());
  if (alloc) reg()[p] = Ent{t_tag ? t_tag : "other", n, host};
  else reg().erase(p);
}

DevMemTag::DevMemTag(const char* tag) : prev(t_tag) { t_tag = tag; }
DevMemTag::~DevMemTag() { t_tag = prev; }

std::vector<DevMemRec> devmem_live() {
  std::lock_guard<std::mutex> lk(mu());
  std::vector<DevMemRec> v;
  v.reserve(reg().size());
  for (auto& kv : reg()) v.push_back(DevMemRec{kv.second.tag, kv.second.bytes, kv.second.host});
  return v;
}
