// Phase V vision tower: weights and the resumable encode job (docs/qwen4_vision_plan.md; kernels in vis_q4m.cu).
#include "engine_q4m/vis_q4m.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "loader/safetensors.hpp"

namespace q4m {
namespace {
constexpr int RL = 4096;  // patch rows per linear-layer unit (a multiple of 4: the merger groups 4 rows)
constexpr size_t kAttnScratch = (size_t)384 << 20;  // bytes of fp32 scores per attention unit

DeviceBuffer up(SafetensorsModel& m, const std::string& name, const std::vector<int64_t>& shape, size_t& total) {
  if (!m.has(name)) throw std::runtime_error("vision: missing tensor " + name);
  TensorView v = m.get(name);
  if (v.dtype != DType::BF16 || v.shape != shape) throw std::runtime_error("vision: unexpected dtype / shape of " + name);
  DeviceBuffer b = DeviceBuffer::alloc(v.nbytes);
  CUDA_CHECK(cudaMemcpy(b.ptr, v.data, v.nbytes, cudaMemcpyHostToDevice));
  total += v.nbytes;
  return b;
}
DeviceBuffer zeros(size_t bytes) {
  DeviceBuffer b = DeviceBuffer::alloc(bytes);
  CUDA_CHECK(cudaMemset(b.ptr, 0, bytes));
  return b;
}
}  // namespace

VisionTower::VisionTower(const std::string& model_dir) {
  DevMemTag tag("q4m.vision");
  auto m = SafetensorsModel::open(model_dir);
  const auto& cfg = m->config();
  const auto& vc = cfg.at("vision_config");
  auto need = [&](const char* k, int v) {
    if (vc.at(k).get<int>() != v) throw std::runtime_error(std::string("vision_config.") + k + " is not " + std::to_string(v));
  };
  need("depth", VIS_DEPTH);
  need("hidden_size", VIS_H);
  need("intermediate_size", VIS_INTER);
  need("num_heads", VIS_NH);
  need("patch_size", 16);
  need("temporal_patch_size", 2);
  need("spatial_merge_size", VIS_MERGE);
  need("out_hidden_size", VIS_OUT);
  need("num_position_embeddings", VIS_GRID * VIS_GRID);
  need("in_channels", 3);
  if (vc.at("hidden_act").get<std::string>() != "gelu_pytorch_tanh") throw std::runtime_error("vision_config.hidden_act is not gelu_pytorch_tanh");
  if (vc.contains("deepstack_visual_indexes") && !vc.at("deepstack_visual_indexes").empty()) throw std::runtime_error("vision deepstack is not supported");
  eps_ = cfg.at("text_config").at("rms_norm_eps").get<float>();  // the image builds the tower with norm_eps = text_config.rms_norm_eps
  const std::string p = "model.visual.";
  patch_w = up(*m, p + "patch_embed.proj.weight", {VIS_H, 3, 2, 16, 16}, wbytes_);
  patch_b = up(*m, p + "patch_embed.proj.bias", {VIS_H}, wbytes_);
  pos_embed = up(*m, p + "pos_embed.weight", {VIS_GRID * VIS_GRID, VIS_H}, wbytes_);
  blk_.resize(VIS_DEPTH);
  for (int L = 0; L < VIS_DEPTH; ++L) {
    const std::string b = p + "blocks." + std::to_string(L) + ".";
    Block& B = blk_[L];
    B.n1w = up(*m, b + "norm1.weight", {VIS_H}, wbytes_);
    B.n1b = up(*m, b + "norm1.bias", {VIS_H}, wbytes_);
    B.n2w = up(*m, b + "norm2.weight", {VIS_H}, wbytes_);
    B.n2b = up(*m, b + "norm2.bias", {VIS_H}, wbytes_);
    B.qkv_w = up(*m, b + "attn.qkv.weight", {3 * VIS_H, VIS_H}, wbytes_);
    B.qkv_b = up(*m, b + "attn.qkv.bias", {3 * VIS_H}, wbytes_);
    B.proj_w = up(*m, b + "attn.proj.weight", {VIS_H, VIS_H}, wbytes_);
    B.proj_b = up(*m, b + "attn.proj.bias", {VIS_H}, wbytes_);
    B.fc1_w = up(*m, b + "mlp.linear_fc1.weight", {VIS_INTER, VIS_H}, wbytes_);
    B.fc1_b = up(*m, b + "mlp.linear_fc1.bias", {VIS_INTER}, wbytes_);
    B.fc2_b = up(*m, b + "mlp.linear_fc2.bias", {VIS_H}, wbytes_);
    {  // fc2 [1152][4304] -> [1152][4320] (K must be a multiple of 32; the 16 extra columns are zero and meet zero activations)
      const std::string name = b + "mlp.linear_fc2.weight";
      if (!m->has(name)) throw std::runtime_error("vision: missing tensor " + name);
      TensorView v = m->get(name);
      if (v.dtype != DType::BF16 || v.shape != std::vector<int64_t>{VIS_H, VIS_INTER}) throw std::runtime_error("vision: unexpected dtype / shape of " + name);
      std::vector<uint16_t> host((size_t)VIS_H * VIS_INTERP, 0);
      for (int r = 0; r < VIS_H; ++r) std::memcpy(&host[(size_t)r * VIS_INTERP], v.data + (size_t)r * VIS_INTER * 2, (size_t)VIS_INTER * 2);
      B.fc2_w = DeviceBuffer::alloc(host.size() * 2);
      CUDA_CHECK(cudaMemcpy(B.fc2_w.ptr, host.data(), host.size() * 2, cudaMemcpyHostToDevice));
      wbytes_ += v.nbytes;
    }
  }
  mn_w = up(*m, p + "merger.norm.weight", {VIS_H}, wbytes_);
  mn_b = up(*m, p + "merger.norm.bias", {VIS_H}, wbytes_);
  m1_w = up(*m, p + "merger.linear_fc1.weight", {4 * VIS_H, 4 * VIS_H}, wbytes_);
  m1_b = up(*m, p + "merger.linear_fc1.bias", {4 * VIS_H}, wbytes_);
  m2_w = up(*m, p + "merger.linear_fc2.weight", {VIS_OUT, 4 * VIS_H}, wbytes_);
  m2_b = up(*m, p + "merger.linear_fc2.bias", {VIS_OUT}, wbytes_);
  CUDA_CHECK(cudaStreamCreate(&s_));
}

VisionTower::~VisionTower() {
  if (s_) cudaStreamDestroy(s_);
}

static int attn_rc(int N, int Np) {
  long rc = (long)(kAttnScratch / ((size_t)VIS_NH * Np * 4));
  rc = rc / 64 * 64;
  if (rc < 64) rc = 64;
  return (int)std::min<long>(rc, N);
}

size_t VisionTower::job_bytes(int gh, int gw) {
  const size_t N = (size_t)gh * gw, Np = (N + 31) / 32 * 32, rl = std::min<size_t>(N, RL), rc = attn_rc((int)N, (int)Np);
  return N * VIS_PIX * 2 + N * VIS_H * 2 * 2 + rl * (VIS_H + 3 * VIS_H + VIS_INTERP + VIS_H) * 2 + 2 * VIS_NH * N * VIS_HDP * 2 + VIS_NH * VIS_HD * Np * 2 +
         VIS_NH * rc * Np * 6 + N / 4 * VIS_OUT * 2;
}

std::shared_ptr<VisionTower::Job> VisionTower::begin(const float* pixels, int gh, int gw, bool tap) {
  if (gh < 2 || gw < 2 || gh % 2 || gw % 2) throw std::runtime_error("vision: the patch grid must be even and at least 2 x 2");
  if ((long)gh * gw > (1L << 22)) throw std::runtime_error("vision: the image is too large");
  DevMemTag tag("q4m.vision_job");
  auto jp = std::make_shared<Job>();
  Job& j = *jp;
  j.gh = gh;
  j.gw = gw;
  j.N = gh * gw;
  j.Np = (j.N + 31) / 32 * 32;
  j.ntok = j.N / 4;
  j.tap = tap;
  const size_t N = j.N, Np = j.Np, rl = std::min<size_t>(N, RL);
  j.rc = attn_rc(j.N, j.Np);
  j.pix = DeviceBuffer::alloc(N * VIS_PIX * 2);
  {
    DeviceBuffer f = DeviceBuffer::alloc(N * VIS_PIX * 4);
    CUDA_CHECK(cudaMemcpyAsync(f.ptr, pixels, N * VIS_PIX * 4, cudaMemcpyHostToDevice, s_));
    vis_f32_to_bf16(f.as<float>(), N * VIS_PIX, j.pix.as<bf16>(), s_);
    CUDA_CHECK(cudaStreamSynchronize(s_));
  }
  j.x = DeviceBuffer::alloc(N * VIS_H * 2);
  j.h = DeviceBuffer::alloc(rl * VIS_H * 2);
  j.qkv = DeviceBuffer::alloc(rl * 3 * VIS_H * 2);
  j.Q = DeviceBuffer::alloc((size_t)VIS_NH * N * VIS_HDP * 2);
  j.K = DeviceBuffer::alloc((size_t)VIS_NH * N * VIS_HDP * 2);
  j.Vt = zeros((size_t)VIS_NH * VIS_HD * Np * 2);
  j.ctx = DeviceBuffer::alloc(N * VIS_H * 2);
  j.mlp = zeros(rl * VIS_INTERP * 2);
  j.S = DeviceBuffer::alloc((size_t)VIS_NH * j.rc * Np * 4);
  j.P = DeviceBuffer::alloc((size_t)VIS_NH * j.rc * Np * 2);
  j.f1 = DeviceBuffer::alloc((rl / 4) * 4 * VIS_H * 2);
  j.out = DeviceBuffer::alloc((size_t)j.ntok * VIS_OUT * 2);
  return jp;
}

void VisionTower::tap_copy(Job& j, const std::string& name, const bf16* p, size_t n) {
  CUDA_CHECK(cudaStreamSynchronize(s_));
  std::vector<uint16_t> h(n);
  CUDA_CHECK(cudaMemcpy(h.data(), p, n * 2, cudaMemcpyDeviceToHost));
  j.taps[name] = std::move(h);
}

bool VisionTower::run_one(Job& j) {
  const int N = j.N, Np = j.Np;
  bf16* x = j.x.as<bf16>();
  if (j.stage == 0) {  // patch embed (Conv3d with stride = kernel == a 1536 -> 1152 linear), then the interpolated position embedding
    const int n = std::min(RL, N - j.row);
    VgParams g;
    g.M = n, g.K = VIS_PIX, g.N = VIS_H;
    g.a = j.pix.as<bf16>() + (size_t)j.row * VIS_PIX, g.lda = VIS_PIX;
    g.w = patch_w.as<bf16>();
    g.bias = patch_b.as<bf16>();
    g.y = x + (size_t)j.row * VIS_H, g.ldy = VIS_H;
    vg_gemm(g, s_);
    j.row += n;
    if (j.row >= N) {
      if (j.tap) tap_copy(j, "embed", x, (size_t)N * VIS_H);
      vis_pos_add(x, pos_embed.as<bf16>(), j.gh, j.gw, s_);
      if (j.tap) tap_copy(j, "pos", x, (size_t)N * VIS_H);
      j.pix.reset();
      j.stage = 1, j.layer = 0, j.sub = 0, j.row = 0;
    }
    return false;
  }
  if (j.stage == 1) {
    const Block& B = blk_[j.layer];
    if (j.sub == 0) {  // LN1 -> qkv -> rope, per-head Q / K / V^T
      const int n = std::min(RL, N - j.row);
      vis_layernorm(x + (size_t)j.row * VIS_H, B.n1w.as<bf16>(), B.n1b.as<bf16>(), n, eps_, j.h.as<bf16>(), s_);
      VgParams g;
      g.M = n, g.K = VIS_H, g.N = 3 * VIS_H;
      g.a = j.h.as<bf16>(), g.lda = VIS_H;
      g.w = B.qkv_w.as<bf16>();
      g.bias = B.qkv_b.as<bf16>();
      g.y = j.qkv.as<bf16>(), g.ldy = 3 * VIS_H;
      vg_gemm(g, s_);
      vis_split(j.qkv.as<bf16>(), j.row, n, N, Np, j.gh, j.gw, j.Q.as<bf16>(), j.K.as<bf16>(), j.Vt.as<bf16>(), s_);
      j.row += n;
      if (j.row >= N) j.sub = 1, j.row = 0;
    } else if (j.sub == 1) {  // attention over all patches of the image: scores (fp32) -> softmax -> bf16 P -> P V
      const int n = std::min(j.rc, N - j.row);
      VgParams g;
      g.M = n, g.K = VIS_HDP, g.N = N, g.nz = VIS_NH;
      g.a = j.Q.as<bf16>() + (size_t)j.row * VIS_HDP, g.lda = VIS_HDP, g.az = (long)N * VIS_HDP;
      g.w = j.K.as<bf16>(), g.wz = (long)N * VIS_HDP;
      g.epi = VE_F32;
      g.yf = j.S.as<float>(), g.ldyf = Np, g.yfz = (long)j.rc * Np;
      g.scale = 1.0f / std::sqrt((float)VIS_HD);
      vg_gemm(g, s_);
      vis_softmax(j.S.as<float>(), VIS_NH, n, j.rc, N, Np, j.P.as<bf16>(), s_);
      VgParams v;
      v.M = n, v.K = Np, v.N = VIS_HD, v.nz = VIS_NH;
      v.a = j.P.as<bf16>(), v.lda = Np, v.az = (long)j.rc * Np;
      v.w = j.Vt.as<bf16>(), v.wz = (long)VIS_HD * Np;
      v.y = j.ctx.as<bf16>() + (size_t)j.row * VIS_H, v.ldy = VIS_H, v.yz = VIS_HD;
      vg_gemm(v, s_);
      j.row += n;
      if (j.row >= N) j.sub = 2, j.row = 0;
    } else if (j.sub == 2) {  // x += proj(ctx)
      const int n = std::min(RL, N - j.row);
      VgParams g;
      g.M = n, g.K = VIS_H, g.N = VIS_H;
      g.a = j.ctx.as<bf16>() + (size_t)j.row * VIS_H, g.lda = VIS_H;
      g.w = B.proj_w.as<bf16>();
      g.bias = B.proj_b.as<bf16>();
      g.epi = VE_RES;
      g.res = x + (size_t)j.row * VIS_H, g.ldres = VIS_H;
      g.y = x + (size_t)j.row * VIS_H, g.ldy = VIS_H;
      vg_gemm(g, s_);
      j.row += n;
      if (j.row >= N) j.sub = 3, j.row = 0;
    } else {  // x += fc2(gelu_tanh(fc1(LN2(x))))
      const int n = std::min(RL, N - j.row);
      vis_layernorm(x + (size_t)j.row * VIS_H, B.n2w.as<bf16>(), B.n2b.as<bf16>(), n, eps_, j.h.as<bf16>(), s_);
      VgParams g;
      g.M = n, g.K = VIS_H, g.N = VIS_INTER;
      g.a = j.h.as<bf16>(), g.lda = VIS_H;
      g.w = B.fc1_w.as<bf16>();
      g.bias = B.fc1_b.as<bf16>();
      g.epi = VE_GELU_TANH;
      g.y = j.mlp.as<bf16>(), g.ldy = VIS_INTERP;
      vg_gemm(g, s_);
      VgParams f;
      f.M = n, f.K = VIS_INTERP, f.N = VIS_H;
      f.a = j.mlp.as<bf16>(), f.lda = VIS_INTERP;
      f.w = B.fc2_w.as<bf16>();
      f.bias = B.fc2_b.as<bf16>();
      f.epi = VE_RES;
      f.res = x + (size_t)j.row * VIS_H, f.ldres = VIS_H;
      f.y = x + (size_t)j.row * VIS_H, f.ldy = VIS_H;
      vg_gemm(f, s_);
      j.row += n;
      if (j.row >= N) {
        if (j.tap) tap_copy(j, "block" + std::to_string(j.layer), x, (size_t)N * VIS_H);
        j.sub = 0, j.row = 0;
        if (++j.layer >= VIS_DEPTH) j.stage = 2;
      }
    }
    return false;
  }
  if (j.stage == 2) {  // merger: LN -> groups of 4 consecutive patches (the 2x2 merge order) -> fc1 -> GELU -> fc2
    const int n = std::min(RL, N - j.row);  // patch rows, a multiple of 4
    vis_layernorm(x + (size_t)j.row * VIS_H, mn_w.as<bf16>(), mn_b.as<bf16>(), n, eps_, j.h.as<bf16>(), s_);
    VgParams g;
    g.M = n / 4, g.K = 4 * VIS_H, g.N = 4 * VIS_H;
    g.a = j.h.as<bf16>(), g.lda = 4 * VIS_H;
    g.w = m1_w.as<bf16>();
    g.bias = m1_b.as<bf16>();
    g.epi = VE_GELU_ERF;
    g.y = j.f1.as<bf16>(), g.ldy = 4 * VIS_H;
    vg_gemm(g, s_);
    VgParams f;
    f.M = n / 4, f.K = 4 * VIS_H, f.N = VIS_OUT;
    f.a = j.f1.as<bf16>(), f.lda = 4 * VIS_H;
    f.w = m2_w.as<bf16>();
    f.bias = m2_b.as<bf16>();
    f.y = j.out.as<bf16>() + (size_t)(j.row / 4) * VIS_OUT, f.ldy = VIS_OUT;
    vg_gemm(f, s_);
    j.row += n;
    if (j.row >= N) {
      if (j.tap) tap_copy(j, "out", j.out.as<bf16>(), (size_t)j.ntok * VIS_OUT);
      CUDA_CHECK(cudaStreamSynchronize(s_));
      j.x.reset(), j.h.reset(), j.qkv.reset(), j.Q.reset(), j.K.reset(), j.Vt.reset(), j.ctx.reset(), j.mlp.reset(), j.S.reset(), j.P.reset(), j.f1.reset();
      j.stage = 3;
      j.done = true;
      return true;
    }
    return false;
  }
  return true;
}

bool VisionTower::step(Job& j, double budget_ms) {
  if (j.done) return true;
  const auto t0 = std::chrono::steady_clock::now();
  ++j.steps;
  for (;;) {
    const bool fin = run_one(j);
    CUDA_CHECK(cudaStreamSynchronize(s_));
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (fin || ms >= budget_ms) {
      j.gpu_ms += ms;
      return fin;
    }
  }
}

}  // namespace q4m
