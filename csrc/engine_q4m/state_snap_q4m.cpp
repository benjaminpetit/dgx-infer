// Q8 multi-entry prefix cache, engine side (docs/qwen4_results.md "Q8"). For qwen4_moe.
//   * light snapshot: the recurrent state at a prefill chunk boundary (GDN conv history + state of the 30 linear layers, PLE history, position, PLE context).
//     The KV rows of the 10 attention layers and of the MTP drafter are NOT copied: the Runner (session.cpp) references the live rows by 64-row pages and copies
//     a page out before a different request overwrites it (copy-on-write), and back before a restore.
//   * pages_xfer: the page copy (one cudaMemcpy per tensor per run of pages).
//   * state_digest / rows_hash: position-weighted checksums (checksum.cu) of the KV rows and of the recurrent state: the bitwise comparison of the gates and
//     the debug check of restored pages.
#include <cuda_runtime.h>

#include <cstring>
#include <stdexcept>

#include "engine_q4m/checksum.hpp"
#include "engine_q4m/engine.hpp"

namespace q4m {
namespace {
constexpr size_t kRowK = (size_t)NKV * HD * 2;  // k / v row bytes (bf16-sized in both KV formats)
constexpr size_t kRowRaw = (size_t)IDX_D * 2;   // raw indexer key row
uint64_t mix(uint64_t h, uint64_t v) {
  h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
  return h * 0x100000001b3ull;
}
}  // namespace

// Q9: both sizes are layer-count constants (independent of which slot is bound; the maps below are empty while the engine is parked)
size_t Engine::snap_light_bytes() const {
  size_t n_gdn = 0;
  for (int L = 0; L < c_.n_layers; ++L)
    if (w_.layers[L].loaded && !w_.layers[L].is_attn) ++n_gdn;
  return (size_t)9 * H4 * 2 + n_gdn * ((size_t)3 * GDN_C * 2 + (size_t)GDN_NV * 128 * 128 * 4);
}

size_t Engine::page_bytes() const {
  size_t n = w_.mtp.loaded ? 1 : 0;
  for (int L = 0; L < c_.n_layers; ++L)
    if (w_.layers[L].loaded && w_.layers[L].is_attn) ++n;
  return (size_t)kPageRows * (2 * kRowK + kRowRaw) * n;
}

void Engine::snap_save_light(LightSnap& s) {
  if (ple_) ple_check_now();  // PLE offload (review F1): no snapshot is written from state computed with an unchecked staged row
  CUDA_CHECK(cudaDeviceSynchronize());
  s = LightSnap();
  DevMemTag tag("cache_snap");
  s.bytes = snap_light_bytes();
  s.rec = DeviceBuffer::alloc(s.bytes);
  uint8_t* d = static_cast<uint8_t*>(s.rec.ptr);
  for (const auto& [L, g] : gdn_) {
    CUDA_CHECK(cudaMemcpy(d, g.hist.ptr, g.hist.bytes, cudaMemcpyDeviceToDevice));
    d += g.hist.bytes;
    CUDA_CHECK(cudaMemcpy(d, g.S.ptr, g.S.bytes, cudaMemcpyDeviceToDevice));
    d += g.S.bytes;
  }
  CUDA_CHECK(cudaMemcpy(d, ple_hist_.ptr, ple_hist_.bytes, cudaMemcpyDeviceToDevice));
  s.pos = pos_;
  s.ple_ctx[0] = ple_ctx_[0];
  s.ple_ctx[1] = ple_ctx_[1];
  df_snap_save(s);  // S4: the DFlash drafter ring of the bound sequence (no-op without DFlash)
}

void Engine::snap_load_light(const LightSnap& s) {
  if (!s.rec.ptr || s.rec.bytes != snap_light_bytes()) throw std::runtime_error("snap_load_light: snapshot layout mismatch");
  if (s.pos < 0 || s.pos > live_cap()) throw std::runtime_error("snap_load_light: snapshot position out of range");
  CUDA_CHECK(cudaDeviceSynchronize());
  const uint8_t* d = static_cast<const uint8_t*>(s.rec.ptr);
  for (auto& [L, g] : gdn_) {
    CUDA_CHECK(cudaMemcpy(g.hist.ptr, d, g.hist.bytes, cudaMemcpyDeviceToDevice));
    d += g.hist.bytes;
    CUDA_CHECK(cudaMemcpy(g.S.ptr, d, g.S.bytes, cudaMemcpyDeviceToDevice));
    d += g.S.bytes;
  }
  CUDA_CHECK(cudaMemcpy(ple_hist_.ptr, d, ple_hist_.bytes, cudaMemcpyDeviceToDevice));
  pos_ = s.pos;
  ple_ctx_[0] = s.ple_ctx[0];
  ple_ctx_[1] = s.ple_ctx[1];
  for (auto& [L, c] : kv_) c.len = s.pos;  // the drafter's rows [0, pos) were all written by the prefill that took the snapshot
}

void Engine::pages_xfer(bool out, int p0, int n, void* buf, int cap, int off) {
  if (n <= 0) return;
  if (p0 < 0 || (size_t)(p0 + n) * kPageRows > (size_t)live_cap() || off < 0 || off + n > cap)
    throw std::runtime_error("pages_xfer: page range out of bounds");
  CUDA_CHECK(cudaDeviceSynchronize());
  uint8_t* base = static_cast<uint8_t*>(buf);
  auto mv = [&](void* tensor, size_t row_bytes) {
    const size_t blk = (size_t)kPageRows * row_bytes;  // bytes per page of this tensor
    uint8_t* st = static_cast<uint8_t*>(tensor) + (size_t)p0 * blk;
    uint8_t* b = base + (size_t)off * blk;
    if (out) CUDA_CHECK(cudaMemcpy(b, st, (size_t)n * blk, cudaMemcpyDeviceToDevice));
    else CUDA_CHECK(cudaMemcpy(st, b, (size_t)n * blk, cudaMemcpyDeviceToDevice));
    base += (size_t)cap * blk;
  };
  for (auto& [L, c] : kv_) {
    mv(c.kc.ptr, kRowK);
    mv(c.vc.ptr, kRowK);
    mv(c.raw.ptr, kRowRaw);
  }
}

void Engine::state_digest(int rows, uint64_t d[4]) {
  if (rows < 0 || rows > live_cap()) throw std::runtime_error("state_digest: rows out of range");
  CUDA_CHECK(cudaDeviceSynchronize());
  const size_t nslot = kv_.size() * 3 + gdn_.size() * 2 + 1;
  DeviceBuffer slots = DeviceBuffer::alloc(nslot * 8);
  CUDA_CHECK(cudaMemset(slots.ptr, 0, nslot * 8));
  uint64_t* sl = static_cast<uint64_t*>(slots.ptr);
  size_t k = 0;
  for (auto& [L, c] : kv_) {
    if (rows > 0) {
      device_checksum(c.kc.ptr, (size_t)rows * kRowK, sl + k, 0);
      device_checksum(c.vc.ptr, (size_t)rows * kRowK, sl + k + 1, 0);
      device_checksum(c.raw.ptr, (size_t)rows * kRowRaw, sl + k + 2, 0);
    }
    k += 3;
  }
  const size_t kg = k;
  for (auto& [L, g] : gdn_) {
    device_checksum(g.hist.ptr, g.hist.bytes, sl + k, 0);
    device_checksum(g.S.ptr, g.S.bytes, sl + k + 1, 0);
    k += 2;
  }
  device_checksum(ple_hist_.ptr, ple_hist_.bytes, sl + k, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<uint64_t> h(nslot);
  CUDA_CHECK(cudaMemcpy(h.data(), slots.ptr, nslot * 8, cudaMemcpyDeviceToHost));
  d[0] = d[1] = d[2] = d[3] = 0x84222325cbf29ce4ull;
  size_t i = 0;
  for (auto& [L, c] : kv_) {
    uint64_t& t = L == c_.n_layers ? d[1] : d[0];
    for (int j = 0; j < 3; ++j) t = mix(t, h[i + j]);
    i += 3;
  }
  for (; i < kg + gdn_.size() * 2; ++i) d[2] = mix(d[2], h[i]);
  d[3] = mix(d[3], h[nslot - 1]);
}

uint64_t Engine::rows_hash(int rows) {
  uint64_t d[4];
  state_digest(rows, d);
  return mix(d[0], d[1]);
}

}  // namespace q4m
