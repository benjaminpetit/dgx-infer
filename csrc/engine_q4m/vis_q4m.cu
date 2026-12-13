// Phase V vision tower kernels (docs/qwen4_vision_plan.md). The GEMM is the BF16 / direct-weights path of pf_q4m_gemm.cu (pg_kernel), copied and
// specialised: one bf16 A operand, one contiguous bf16 W, a batch (grid z) of independent problems, and the epilogues the ViT needs (bias, GELU, residual,
// fp32 scores). The other kernels are small and literal: fp32 math on bf16 values with the rounding points of the reference ops.
#include <stdexcept>
#include <string>

#include "engine_q4m/dequant.cuh"
#include "engine_q4m/mma_sm121.cuh"
#include "engine_q4m/vis_q4m.hpp"
#include "loader/common.hpp"

namespace q4m {
namespace {

constexpr int BN = 128, NTHR = 256, STAGES = 4, GROUP_M = 8;

__device__ __forceinline__ int swz64(int row, int ch) { return row * 64 + ((ch ^ ((row >> 1) & 3)) << 4); }
__device__ __forceinline__ float gelu_tanh_(float x) { return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x))); }
__device__ __forceinline__ float gelu_erf_(float x) { return 0.5f * x * (1.0f + erff(x * 0.7071067811865476f)); }

template <int BM, int EPI>
__global__ void __launch_bounds__(NTHR) vg_kernel(const VgParams p) {
  extern __shared__ __align__(128) uint8_t smem[];
  constexpr int MT = BM / 32;  // m16 tiles per warp
  constexpr int A_BYTES = BM * 64, B_BYTES = BN * 64, STAGE_BYTES = A_BYTES + B_BYTES;
  constexpr int KT_BYTES = 64;  // 32 bf16 per row per k-tile

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp >> 2, wn = warp & 3;
  const int ntm = (p.M + BM - 1) / BM;
  const int ntn = (p.N + BN - 1) / BN;
  int mt_i, nt_i;
  {
    const int pid = blockIdx.x, width = GROUP_M * ntn;
    const int gid = pid / width, first_m = gid * GROUP_M;
    const int gsz = min(ntm - first_m, GROUP_M);
    mt_i = first_m + (pid % width) % gsz;
    nt_i = (pid % width) / gsz;
  }
  const int m0 = mt_i * BM;
  const int z = blockIdx.z;
  const int nk = p.K / 32;
  const uint8_t* const A = reinterpret_cast<const uint8_t*>(p.a + (size_t)z * p.az);
  const uint8_t* const W = reinterpret_cast<const uint8_t*>(p.w + (size_t)z * p.wz);

  const uint8_t* abase[BM / 64];
  bool avalid[BM / 64];
  uint32_t adst[BM / 64];
#pragma unroll
  for (int r = 0; r < BM / 64; ++r) {
    const int i = tid + NTHR * r, row = i >> 2, ch = i & 3;
    const int grow = m0 + row;
    avalid[r] = grow < p.M;
    abase[r] = A + (size_t)(avalid[r] ? grow : 0) * p.lda * 2 + ch * 16;
    adst[r] = swz64(row, ch);
  }
  const uint8_t* bbase[2];
  bool bvalid[2];
  uint32_t bdst[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int i = tid + NTHR * r, row = i >> 2, ch = i & 3;
    const int gc = nt_i * BN + row;
    bvalid[r] = gc < p.N;
    bbase[r] = W + (size_t)(bvalid[r] ? gc : 0) * p.K * 2 + ch * 16;
    bdst[r] = swz64(row, ch);
  }
  auto load_tile = [&](int kt, int stage) {
    uint8_t* sa = smem + stage * STAGE_BYTES;
    uint8_t* sb = sa + A_BYTES;
#pragma unroll
    for (int r = 0; r < BM / 64; ++r) mma::cp_async16_zfill(sa + adst[r], abase[r] + (size_t)kt * KT_BYTES, avalid[r] ? 16 : 0);
#pragma unroll
    for (int r = 0; r < 2; ++r) mma::cp_async16_zfill(sb + bdst[r], bbase[r] + (size_t)kt * KT_BYTES, bvalid[r] ? 16 : 0);
  };

  float acc[MT][4][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < nk) load_tile(s, s);
    mma::cp_async_commit();
  }
  const int a_lrow = (lane & 7) + ((lane >> 3) & 1) * 8, a_lch = lane >> 4;
  const int b_lrow = (lane & 7) + (lane >> 4) * 8, b_lch = (lane >> 3) & 1;

  for (int kt = 0; kt < nk; ++kt) {
    mma::cp_async_wait<STAGES - 2>();
    __syncthreads();
    {
      const int nxt = kt + STAGES - 1;
      if (nxt < nk) load_tile(nxt, nxt % STAGES);
      mma::cp_async_commit();
    }
    const uint8_t* sa = smem + (kt % STAGES) * STAGE_BYTES;
    const uint8_t* sb = sa + A_BYTES;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      uint32_t af[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int row = wm * (BM / 2) + mt * 16 + a_lrow;
        mma::ldmatrix_x4(af[mt], sa + swz64(row, 2 * j + a_lch));
      }
      uint32_t bfr[4][2];
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        const int row = wn * 32 + np * 16 + b_lrow;
        uint32_t r4[4];
        mma::ldmatrix_x4(r4, sb + swz64(row, 2 * j + b_lch));
        bfr[2 * np][0] = r4[0];
        bfr[2 * np][1] = r4[1];
        bfr[2 * np + 1][0] = r4[2];
        bfr[2 * np + 1][1] = r4[3];
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) mma::mma_bf16_16816(acc[mt][nt], af[mt], bfr[nt]);
    }
  }

  const int g = lane >> 2, q = lane & 3;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int row = m0 + wm * (BM / 2) + mt * 16 + g + h * 8;
        const int gc = nt_i * BN + wn * 32 + nt * 8 + 2 * q;
        if (row >= p.M) continue;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int n = gc + e;
          if (n >= p.N) continue;
          const float v = acc[mt][nt][2 * h + e];
          if constexpr (EPI == VE_F32) {
            p.yf[(size_t)z * p.yfz + (size_t)row * p.ldyf + n] = v * p.scale;
          } else {
            const float t = bf16r(p.bias ? __fadd_rn(v, ldbf(p.bias + n)) : v);
            float o;
            if constexpr (EPI == VE_GELU_TANH) o = gelu_tanh_(t);
            else if constexpr (EPI == VE_GELU_ERF) o = gelu_erf_(t);
            else if constexpr (EPI == VE_RES) o = __fadd_rn(ldbf(p.res + (size_t)row * p.ldres + n), t);
            else o = t;
            p.y[(size_t)z * p.yz + (size_t)row * p.ldy + n] = __float2bfloat16_rn(o);
          }
        }
      }
}

template <int BM, int EPI>
void launch(const VgParams& p, cudaStream_t s) {
  constexpr size_t SMEM = (size_t)STAGES * (BM * 64 + BN * 64);
  static bool attr = false;
  if (!attr) {
    CUDA_CHECK(cudaFuncSetAttribute(vg_kernel<BM, EPI>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM));
    attr = true;
  }
  const int ntn = (p.N + BN - 1) / BN, ntm = (p.M + BM - 1) / BM;
  dim3 grid((unsigned)(ntm * ntn), 1, (unsigned)p.nz);
  vg_kernel<BM, EPI><<<grid, NTHR, SMEM, s>>>(p);
  CUDA_CHECK(cudaGetLastError());
}
template <int EPI>
void launch_bm(const VgParams& p, cudaStream_t s) {
  const long tiles128 = (long)((p.M + 127) / 128) * ((p.N + BN - 1) / BN) * p.nz;
  if (p.M <= 64 || tiles128 < 96) launch<64, EPI>(p, s);
  else launch<128, EPI>(p, s);
}

__global__ void f32_to_bf16_kernel(const float* x, size_t n, bf16* y) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = __float2bfloat16_rn(x[i]);
}

// The image's _bilinear_pos_embed_kernel (qwen3_vl.py): patch pid in 2x2 merge order; weights fp32 -> bf16; the sum in bf16 arithmetic, left to right.
__global__ void pos_add_kernel(bf16* x, const bf16* E, int gh, int gw, float h_scale, float w_scale) {
  const int pid = blockIdx.x;
  const int nbw = gw / VIS_MERGE;
  const int b = pid / (VIS_MERGE * VIS_MERGE), l = pid % (VIS_MERGE * VIS_MERGE);
  const int row = (b / nbw) * VIS_MERGE + l / VIS_MERGE, col = (b % nbw) * VIS_MERGE + l % VIS_MERGE;
  const float hfr = __fmul_rn((float)row, h_scale), wfr = __fmul_rn((float)col, w_scale);
  const int hf = (int)floorf(hfr), wf = (int)floorf(wfr);
  const int hc = min(hf + 1, VIS_GRID - 1), wc = min(wf + 1, VIS_GRID - 1);
  const float dh = __fsub_rn(hfr, (float)hf), dw = __fsub_rn(wfr, (float)wf);
  const float w11 = __fmul_rn(dh, dw), w10 = __fsub_rn(dh, w11), w01 = __fsub_rn(dw, w11), w00 = __fsub_rn(__fsub_rn(1.0f, dh), w01);
  const float c00 = bf16r(w00), c01 = bf16r(w01), c10 = bf16r(w10), c11 = bf16r(w11);
  const bf16* e00 = E + (size_t)(hf * VIS_GRID + wf) * VIS_H;
  const bf16* e01 = E + (size_t)(hf * VIS_GRID + wc) * VIS_H;
  const bf16* e10 = E + (size_t)(hc * VIS_GRID + wf) * VIS_H;
  const bf16* e11 = E + (size_t)(hc * VIS_GRID + wc) * VIS_H;
  for (int d = threadIdx.x; d < VIS_H; d += blockDim.x) {
    float v = bf16r(__fadd_rn(bf16r(__fmul_rn(c00, ldbf(e00 + d))), bf16r(__fmul_rn(c01, ldbf(e01 + d)))));
    v = bf16r(__fadd_rn(v, bf16r(__fmul_rn(c10, ldbf(e10 + d)))));
    v = bf16r(__fadd_rn(v, bf16r(__fmul_rn(c11, ldbf(e11 + d)))));
    bf16* dst = x + (size_t)pid * VIS_H + d;
    *dst = __float2bfloat16_rn(__fadd_rn(ldbf(dst), v));
  }
}

// LayerNorm over 1152 (fp32 statistics, one rounding): y = bf16((x - mean) / sqrt(var + eps) * w + b)
__global__ void __launch_bounds__(128) layernorm_kernel(const bf16* x, const bf16* w, const bf16* b, float eps, bf16* y) {
  __shared__ float red[128];
  __shared__ float stat[2];
  const int tid = threadIdx.x;
  const bf16* xr = x + (size_t)blockIdx.x * VIS_H;
  float v[VIS_H / 128];
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < VIS_H / 128; ++i) {
    v[i] = ldbf(xr + i * 128 + tid);
    s += v[i];
  }
  red[tid] = s;
  __syncthreads();
  if (tid == 0) {
    float t = 0.f;
    for (int i = 0; i < 128; ++i) t += red[i];
    stat[0] = t / (float)VIS_H;
  }
  __syncthreads();
  const float mean = stat[0];
  s = 0.f;
#pragma unroll
  for (int i = 0; i < VIS_H / 128; ++i) {
    const float d = v[i] - mean;
    s += d * d;
  }
  red[tid] = s;
  __syncthreads();
  if (tid == 0) {
    float t = 0.f;
    for (int i = 0; i < 128; ++i) t += red[i];
    stat[1] = 1.0f / sqrtf(t / (float)VIS_H + eps);
  }
  __syncthreads();
  const float r = stat[1];
  bf16* yr = y + (size_t)blockIdx.x * VIS_H;
#pragma unroll
  for (int i = 0; i < VIS_H / 128; ++i) {
    const int d = i * 128 + tid;
    yr[d] = __float2bfloat16_rn((v[i] - mean) * r * ldbf(w + d) + ldbf(b + d));
  }
}

// One block per (patch row, head), 96 threads. qkv row layout [3][16][72]. Rope (vLLM ApplyRotaryEmb, neox, bf16 arithmetic): pair (i, i + 36),
// i < 18 uses the patch row with frequency i, i >= 18 the patch column with frequency i - 18; inv_freq = 1 / 10000^(2 j / 36).
__global__ void __launch_bounds__(96) split_kernel(const bf16* qkv, int r0, int N, int Np, int gw, bf16* Q, bf16* K, bf16* Vt) {
  const int n = r0 + blockIdx.x, hd = blockIdx.y, d = threadIdx.x;
  const bf16* src = qkv + (size_t)blockIdx.x * (3 * VIS_H) + hd * VIS_HD;  // qkv holds rows [r0, r0 + rows) only
  bf16* qd = Q + ((size_t)hd * N + n) * VIS_HDP + d;
  bf16* kd = K + ((size_t)hd * N + n) * VIS_HDP + d;
  if (d >= VIS_HD) {
    *qd = __float2bfloat16_rn(0.f);
    *kd = __float2bfloat16_rn(0.f);
    return;
  }
  Vt[((size_t)hd * VIS_HD + d) * Np + n] = src[2 * VIS_H + d];
  const int nbw = gw / VIS_MERGE;
  const int b = n / (VIS_MERGE * VIS_MERGE), l = n % (VIS_MERGE * VIS_MERGE);
  const int prow = (b / nbw) * VIS_MERGE + l / VIS_MERGE, pcol = (b % nbw) * VIS_MERGE + l % VIS_MERGE;
  const int i = d % 36;  // pair index
  const int j = i < 18 ? i : i - 18;
  const float inv = 1.0f / powf(10000.0f, (float)(2 * j) / 36.0f);
  const float fr = __fmul_rn((float)(i < 18 ? prow : pcol), inv);
  const float c = bf16r(cosf(fr)), s = bf16r(sinf(fr));
  const bool lo = d < 36;
  const float q1 = ldbf(src + i), q2 = ldbf(src + i + 36);
  const float k1 = ldbf(src + VIS_H + i), k2 = ldbf(src + VIS_H + i + 36);
  if (lo) {
    *qd = __float2bfloat16_rn(__fsub_rn(bf16r(__fmul_rn(q1, c)), bf16r(__fmul_rn(q2, s))));
    *kd = __float2bfloat16_rn(__fsub_rn(bf16r(__fmul_rn(k1, c)), bf16r(__fmul_rn(k2, s))));
  } else {
    *qd = __float2bfloat16_rn(__fadd_rn(bf16r(__fmul_rn(q2, c)), bf16r(__fmul_rn(q1, s))));
    *kd = __float2bfloat16_rn(__fadd_rn(bf16r(__fmul_rn(k2, c)), bf16r(__fmul_rn(k1, s))));
  }
}

__global__ void __launch_bounds__(256) softmax_kernel(const float* S, long ldr, int N, int Np, bf16* P) {
  __shared__ float red[256];
  __shared__ float stat[2];
  const int tid = threadIdx.x;
  const size_t off = ((size_t)blockIdx.y * ldr + blockIdx.x) * Np;
  const float* sr = S + off;
  bf16* pr = P + off;
  float m = -INFINITY;
  for (int i = tid; i < N; i += 256) m = fmaxf(m, sr[i]);
  red[tid] = m;
  __syncthreads();
  if (tid == 0) {
    float t = -INFINITY;
    for (int i = 0; i < 256; ++i) t = fmaxf(t, red[i]);
    stat[0] = t;
  }
  __syncthreads();
  m = stat[0];
  float s = 0.f;
  for (int i = tid; i < N; i += 256) s += expf(sr[i] - m);
  red[tid] = s;
  __syncthreads();
  if (tid == 0) {
    float t = 0.f;
    for (int i = 0; i < 256; ++i) t += red[i];
    stat[1] = t;
  }
  __syncthreads();
  const float den = stat[1];
  for (int i = tid; i < Np; i += 256) pr[i] = __float2bfloat16_rn(i < N ? expf(sr[i] - m) / den : 0.f);
}


// ---- mRoPE helpers of the text model (interleaved sections [11, 11, 10]: frequency i reads component i % 3 of the row's (t, h, w) position)
// cs[row][0..32) = cos, [32..64) = sin, the arithmetic of pf_q4m_misc.cu rope_table_kernel / fast_common.cuh rope_pair on the component position
__global__ void rope_table3_kernel(const int32_t* p3, int rows, float* cs) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)rows * 32) return;
  const size_t row = i / 32;
  const int f = (int)(i % 32);
  const int pos = p3[row * 3 + f % 3];
  const float inv = 1.0f / powf(1.0e7f, (float)(2 * f) / (float)64);
  const float fr = (float)pos * inv;
  cs[row * 64 + f] = cosf(fr);
  cs[row * 64 + 32 + f] = sinf(fr);
}

// ops_dense.cu rope_kernel with per-row 3D positions: token t is logical row row0 + t * row_stride; rows < nrows read p3, later rows are text at row + off
__global__ void rope3_kernel(bf16* x, int heads, long tstride, long hstride, const int32_t* p3, int row0, int row_stride, int nrows, int off) {
  const long row = blockIdx.x;
  const long t = row / heads;
  const int h = (int)(row % heads);
  const int i = threadIdx.x;  // 0..31
  bf16* p = x + t * tstride + (long)h * hstride;
  const int lr = row0 + (int)t * row_stride;
  const int pos = lr < nrows ? p3[(size_t)lr * 3 + i % 3] : lr + off;
  const float inv = 1.0f / powf(1.0e7f, (float)(2 * i) / (float)64);
  const float fr = (float)pos * inv;
  const float c = cosf(fr), s = sinf(fr);
  const float x1 = ldbf(p + i), x2 = ldbf(p + i + 32);
  p[i] = __float2bfloat16_rn(__fsub_rn(__fmul_rn(x1, c), __fmul_rn(x2, s)));
  p[i + 32] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(x2, c), __fmul_rn(x1, s)));
}

// X[row][s * 2048 + i] = feat[row][i] for the 4 HC streams (what embed_streams does with an embedding row)
__global__ void inject_kernel(bf16* X, const bf16* feat) {
  const size_t r = blockIdx.x;  // review 4 (H12): rows on grid x (grid y is capped at 65,535)
  const int i = blockIdx.y * 256 + threadIdx.x;
  const bf16 v = feat[r * 2048 + i];
#pragma unroll
  for (int s = 0; s < 4; ++s) X[r * 8192 + s * 2048 + i] = v;
}

}  // namespace

void vg_gemm(const VgParams& p, cudaStream_t s) {
  auto bad = [](const std::string& m) { throw std::runtime_error("vg_gemm: " + m); };
  if (p.M <= 0 || p.N <= 0) return;
  if (p.K % 32) bad("K must be a multiple of 32");
  if ((((uintptr_t)p.a) & 15) || (p.lda * 2) % 16 || (p.az * 2) % 16) bad("A must be 16 B aligned");
  if ((((uintptr_t)p.w) & 15) || (p.wz * 2) % 16) bad("W must be 16 B aligned");
  if (p.epi == VE_F32 ? !p.yf : !p.y) bad("missing output");
  if (p.epi == VE_RES && !p.res) bad("missing residual");
  switch (p.epi) {
    case VE_STORE: launch_bm<VE_STORE>(p, s); break;
    case VE_GELU_TANH: launch_bm<VE_GELU_TANH>(p, s); break;
    case VE_GELU_ERF: launch_bm<VE_GELU_ERF>(p, s); break;
    case VE_RES: launch_bm<VE_RES>(p, s); break;
    case VE_F32: launch_bm<VE_F32>(p, s); break;
    default: bad("epilogue");
  }
}

void vis_f32_to_bf16(const float* x, size_t n, bf16* y, cudaStream_t s) {
  if (!n) return;
  f32_to_bf16_kernel<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(x, n, y);
  CUDA_CHECK(cudaGetLastError());
}

void vis_pos_add(bf16* x, const bf16* pos_embed, int gh, int gw, cudaStream_t s) {
  // the reference passes Python floats: (num_grid - 1) / (h - 1) in double, narrowed to fp32 at the kernel boundary
  const float hs = gh > 1 ? (float)((double)(VIS_GRID - 1) / (double)(gh - 1)) : 0.f;
  const float ws = gw > 1 ? (float)((double)(VIS_GRID - 1) / (double)(gw - 1)) : 0.f;
  pos_add_kernel<<<(unsigned)(gh * gw), 256, 0, s>>>(x, pos_embed, gh, gw, hs, ws);
  CUDA_CHECK(cudaGetLastError());
}

void vis_layernorm(const bf16* x, const bf16* w, const bf16* b, int rows, float eps, bf16* y, cudaStream_t s) {
  if (rows <= 0) return;
  layernorm_kernel<<<(unsigned)rows, 128, 0, s>>>(x, w, b, eps, y);
  CUDA_CHECK(cudaGetLastError());
}

void vis_split(const bf16* qkv, int r0, int rows, int N, int Np, int gh, int gw, bf16* Q, bf16* K, bf16* Vt, cudaStream_t s) {
  (void)gh;
  if (rows <= 0) return;
  split_kernel<<<dim3((unsigned)rows, VIS_NH), 96, 0, s>>>(qkv, r0, N, Np, gw, Q, K, Vt);
  CUDA_CHECK(cudaGetLastError());
}

void vis_softmax(const float* S, int nz, int rows, long ldr, int N, int Np, bf16* P, cudaStream_t s) {
  if (rows <= 0) return;
  softmax_kernel<<<dim3((unsigned)rows, (unsigned)nz), 256, 0, s>>>(S, ldr, N, Np, P);
  CUDA_CHECK(cudaGetLastError());
}

void vis_rope_table3(const int32_t* p3, int rows, float* cs, cudaStream_t s) {
  if (rows <= 0) return;
  rope_table3_kernel<<<(unsigned)(((size_t)rows * 32 + 255) / 256), 256, 0, s>>>(p3, rows, cs);
  CUDA_CHECK(cudaGetLastError());
}

void vis_rope3(bf16* x, int T, int heads, long tstride, long hstride, const int32_t* p3, int row0, int row_stride, int nrows, int off) {
  if (T == 0) return;
  rope3_kernel<<<(unsigned)((long)T * heads), 32>>>(x, heads, tstride, hstride, p3, row0, row_stride, nrows, off);
  CUDA_CHECK(cudaGetLastError());
}

void vis_inject_rows(bf16* X, const bf16* feat, int rows, cudaStream_t s) {
  if (rows <= 0) return;
  inject_kernel<<<dim3((unsigned)rows, 2048 / 256), 256, 0, s>>>(X, feat);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace q4m
