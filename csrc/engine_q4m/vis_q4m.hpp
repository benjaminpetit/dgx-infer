#pragma once
// Phase V (docs/qwen4_vision_plan.md): the vision tower of qwen4_moe (model.visual.*, the Qwen3-VL ViT: patch 16, temporal 2, hidden 1152, 27 blocks,
// 16 heads x 72, MLP 4304 gelu_pytorch_tanh, 2x2 patch merger to 2048; all BF16) on the GPU, still images only (grid t = 1).
// Self-contained: its own weights (loaded from the checkpoint here, not through weights.cpp, so the text model's load report is unchanged), its own stream
// and scratch. Arithmetic follows vLLM's Qwen3_VisionTransformer (third_party/ref_qwen4/vllm_image/vision/vllm/model_executor/models/qwen3_vl.py): bf16
// tensors between ops, fp32 accumulation inside a GEMM, one rounding per reference op (linear = bf16(acc + bias)).
// An encode is a resumable job: step() runs for about `budget_ms` of GPU time and returns, so the Runner can run decode rounds of other slots in between.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "loader/common.hpp"

namespace q4m {
using bf16 = __nv_bfloat16;

constexpr int VIS_H = 1152, VIS_NH = 16, VIS_HD = 72, VIS_HDP = 96, VIS_INTER = 4304, VIS_INTERP = 4320, VIS_DEPTH = 27, VIS_PIX = 1536, VIS_OUT = 2048,
              VIS_GRID = 48, VIS_MERGE = 2;

// ---- kernels (vis_q4m.cu)
enum : int { VE_STORE = 0, VE_GELU_TANH = 1, VE_GELU_ERF = 2, VE_RES = 3, VE_F32 = 4 };
// C[z][M][N] = A[z][M][K] * W[z][N][K]^T on tensor cores (bf16 m16n8k16, fp32 accumulate; the BF16 path of pf_q4m_gemm.cu, copied), nz problems per launch.
// K a multiple of 32; A rows and W rows 16 B aligned. Epilogues: STORE y = bf16(acc + bias); GELU_* y = bf16(act(bf16(acc + bias)));
// RES y = bf16(res + bf16(acc + bias)); F32 yf = acc * scale.
struct VgParams {
  int M = 0, K = 0, N = 0, nz = 1;
  const bf16* a = nullptr;
  long lda = 0, az = 0;  // elements between rows / between problems
  const bf16* w = nullptr;
  long wz = 0;
  int epi = VE_STORE;
  const bf16* bias = nullptr;  // [N] or null
  bf16* y = nullptr;
  long ldy = 0, yz = 0;
  const bf16* res = nullptr;
  long ldres = 0;
  float* yf = nullptr;
  long ldyf = 0, yfz = 0;
  float scale = 1.f;
};
void vg_gemm(const VgParams&, cudaStream_t);
void vis_f32_to_bf16(const float* x, size_t n, bf16* y, cudaStream_t);
// x[n][1152] += interpolated pos_embed (the image's Triton kernel arithmetic), patches in 2x2 merge order of a gh x gw grid
void vis_pos_add(bf16* x, const bf16* pos_embed, int gh, int gw, cudaStream_t);
void vis_layernorm(const bf16* x, const bf16* w, const bf16* b, int rows, float eps, bf16* y, cudaStream_t);
// qkv [rows][3456] = patch rows [r0, r0 + rows) of N -> rope on q / k (2D, 18 + 18 frequencies, bf16 arithmetic), Q [16][N][96], K [16][N][96], Vt [16][72][Np]
void vis_split(const bf16* qkv, int r0, int rows, int N, int Np, int gh, int gw, bf16* Q, bf16* K, bf16* Vt, cudaStream_t);
// P[z][r][0..Np) = bf16(softmax over the first N columns of S[z][r][..]), zero in the padding columns
void vis_softmax(const float* S, int nz, int rows, long ldr /*rows allocated per z*/, int N, int Np, bf16* P, cudaStream_t);

// ---- text-model side of an image prompt (mRoPE positions, embedding injection)
void vis_rope_table3(const int32_t* p3 /*[rows][3]*/, int rows, float* cs /*[rows][64]*/, cudaStream_t);
// the Q2 reference rope (ops_dense.cu rope, default stream) with per-row 3D positions: token t = logical row row0 + t * row_stride
void vis_rope3(bf16* x, int T, int heads, long tstride, long hstride, const int32_t* p3, int row0, int row_stride, int nrows, int off);
void vis_inject_rows(bf16* X /*[rows][8192]*/, const bf16* feat /*[rows][2048]*/, int rows, cudaStream_t);

// ---- tower (vis_q4m.cpp)
class VisionTower {
 public:
  explicit VisionTower(const std::string& model_dir);
  ~VisionTower();
  struct Job {
    int gh = 0, gw = 0, N = 0, Np = 0, ntok = 0;
    // program counter
    int stage = 0, layer = 0, sub = 0, row = 0;
    bool done = false;
    double gpu_ms = 0;  // wall time spent inside step()
    int steps = 0;
    DeviceBuffer pix, x, h, qkv, Q, K, Vt, ctx, mlp, S, P, f1, out;
    int rc = 0;  // attention query rows per chunk
    bool tap = false;
    std::map<std::string, std::vector<uint16_t>> taps;  // "embed", "pos", "block<L>", "out"
  };
  // pixels: f32 [gh * gw][1536], the processor's pixel_values rows of one image (2x2 merge order). gh, gw even, >= 2.
  std::shared_ptr<Job> begin(const float* pixels, int gh, int gw, bool tap = false);
  bool step(Job& j, double budget_ms);  // true when the job is finished: j.out = bf16 [ntok][2048]
  size_t weight_bytes() const { return wbytes_; }
  static size_t job_bytes(int gh, int gw);  // device scratch of one encode
  cudaStream_t stream() const { return s_; }

 private:
  struct Block {
    DeviceBuffer n1w, n1b, n2w, n2b, qkv_w, qkv_b, proj_w, proj_b, fc1_w, fc1_b, fc2_w /*[1152][4320] zero padded*/, fc2_b;
  };
  bool run_one(Job& j);  // launches the next unit of work; true when the job is finished
  void tap_copy(Job& j, const std::string& name, const bf16* p, size_t n);
  DeviceBuffer patch_w, patch_b, pos_embed, mn_w, mn_b, m1_w, m1_b, m2_w, m2_b;
  std::vector<Block> blk_;
  float eps_ = 1e-6f;
  size_t wbytes_ = 0;
  cudaStream_t s_ = nullptr;
};

}  // namespace q4m
