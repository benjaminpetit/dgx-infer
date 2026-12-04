// Small fast-decode kernels for qwen4_moe: token embedding, the PLE (hash + FP8 row lookup, gate / conv mix), step_end (device token / position
// counters), benchmark helpers.
#include <climits>
#include <stdexcept>
#include <string>

#include "engine_q4m/fast.hpp"
#include "engine_q4m/fast_common.cuh"

namespace q4m {
namespace {

__global__ void embed_tok_kernel(const bf16* E, const FastCtl* ctl, bf16* X) {
  pdl_wait();
  const int i = blockIdx.x * 256 + threadIdx.x;
  const bf16 v = E[(size_t)ctl->tok * H + i];
#pragma unroll
  for (int s = 0; s < S; ++s) X[s * H + i] = v;
}

__device__ __forceinline__ int64_t pymod(int64_t a, int64_t m) {
  int64_t r = a % m;
  return r < 0 ? r + m : r;
}

// 16 heads x 128 threads. The hash is the reference Engine::ple for T = 1 with the context (tok, ple_ctx) on the device: segments reset at EOS.
__global__ void __launch_bounds__(128) ple_lookup_kernel(const PleArgs a) {
  const int hd = blockIdx.x, d = threadIdx.x;
  pdl_wait();
  const int64_t t0 = a.ctl->tok, c0 = a.ctl->ple_ctx[0], c1 = a.ctl->ple_ctx[1];
  int64_t sh[3];
  sh[0] = t0;
  if (c1 == a.eos) {
    sh[1] = a.eos;
    sh[2] = a.eos;
  } else if (c0 == a.eos) {
    sh[1] = c1;
    sh[2] = a.eos;
  } else {
    sh[1] = c1;
    sh[2] = c0;
  }
  const int ng = hd < 8 ? 2 : 3;
  uint64_t mixed = (uint64_t)sh[0] * (uint64_t)a.mult[0];
  for (int j = 1; j < ng; ++j) mixed ^= (uint64_t)sh[j] * (uint64_t)a.mult[j];
  const int64_t gid = pymod((int64_t)mixed, a.sizes[hd]) + a.offsets[hd];
  if (a.ids && d == 0) a.ids[hd] = gid;
  const float v = bf16r(e4m3_to_f32(a.table[(size_t)gid * 128 + d]));
  a.rows[hd * 128 + d] = f2b_(__fmul_rn(v, a.scale));
}

// One block per stream: gate (reference ple_gate_kernel), conv-input norm, dilation-3 depthwise conv with the 9-row history, residual add.
__global__ void __launch_bounds__(256) ple_mix_kernel(const PleMixArgs a) {
  __shared__ float red[32];
  const int s = blockIdx.x, tid = threadIdx.x;
  pdl_wait();
  float kx[8], qx[8], gv[8];
  const size_t base = (size_t)s * H;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    kx[j] = ldbf(a.key + base + tid + 256 * j);
    qx[j] = ldbf(a.X + base + tid + 256 * j);
  }
  auto rms = [&](float* x, const float* w) {  // reference rms_kernel (per stream row of D = H): results as bf16-rounded floats
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) ss += x[j] * x[j];
    ss = block_sum<256>(ss, red);
    const float r = rsqrtf(__fadd_rn(__fdiv_rn(ss, (float)H), a.eps));
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float y = __fmul_rn(x[j], r);
      y = __fadd_rn(y, __fmul_rn(y, w[base + tid + 256 * j]));
      x[j] = bf16r(y);
    }
  };
  rms(kx, a.norm_key);
  rms(qx, a.norm_query);
  float d = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) d += __fmul_rn(kx[j], qx[j]);
  d = block_sum<256>(d, red);
  float g = __fdiv_rn(d, 45.254833995939045f);
  const float sign = g > 0.f ? 1.f : (g < 0.f ? -1.f : 0.f);
  g = __fmul_rn(sqrtf(fmaxf(fabsf(g), 1e-6f)), sign);
  const float sg = sigmoidf_(g);
#pragma unroll
  for (int j = 0; j < 8; ++j) gv[j] = bf16r(__fmul_rn(sg, ldbf(a.value + tid + 256 * j)));
  float gvn[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) gvn[j] = gv[j];
  rms(gvn, a.norm_conv);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const size_t c = base + tid + 256 * j;
    float hh[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) hh[i] = ldbf(a.hist + (size_t)i * H4 + c);
    const float hv[4] = {hh[0], hh[3], hh[6], gvn[j]};
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) acc += bf16r(__fmul_rn(hv[k], ldbf(a.conv_w + c * 4 + k)));
    const float cv = bf16r(siluf_(acc));
    const float od = bf16r(__fadd_rn(gv[j], cv));
    a.X[c] = f2b_(__fadd_rn(ldbf(a.X + c), od));
    if (a.dbg_delta) a.dbg_delta[c] = f2b_(od);
#pragma unroll
    for (int i = 0; i < 8; ++i) a.hist[(size_t)i * H4 + c] = f2b_(hh[i + 1]);
    a.hist[(size_t)8 * H4 + c] = f2b_(gvn[j]);
  }
}

__global__ void __launch_bounds__(1024) step_end_kernel(const float* am_val, const int* am_idx, int n, FastCtl* c, int32_t* out_tok) {
  __shared__ float sv[1024];
  __shared__ int si[1024];
  float bv = -INFINITY;
  int bi = INT_MAX;
  pdl_wait();
  for (int i = threadIdx.x; i < n; i += 1024) {
    const float v = am_val[i];
    const int ix = am_idx[i];
    if (v > bv || (v == bv && ix < bi)) {
      bv = v;
      bi = ix;
    }
  }
  sv[threadIdx.x] = bv;
  si[threadIdx.x] = bi;
  __syncthreads();
  for (int o = 512; o > 0; o >>= 1) {
    if (threadIdx.x < o) {
      const float ov = sv[threadIdx.x + o];
      const int oi = si[threadIdx.x + o];
      if (ov > sv[threadIdx.x] || (ov == sv[threadIdx.x] && oi < si[threadIdx.x])) {
        sv[threadIdx.x] = ov;
        si[threadIdx.x] = oi;
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const int tok = si[0] == INT_MAX ? 0 : si[0];  // review 3 (q10 H9): all -inf / NaN logits: token 0, not an out-of-table embedding row
    c->ple_ctx[0] = c->ple_ctx[1];
    c->ple_ctx[1] = c->tok;
    out_tok[c->step] = tok;
    c->step += 1;
    c->tok = tok;
    c->pos += 1;
  }
}

__global__ void l2_flush_kernel(const uint4* p, size_t n16, uint32_t* sink) {
  uint32_t acc = 0;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.x * blockDim.x) {
    uint4 v = p[i];
    acc += v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0x9e3779b9u) *sink = acc;
}

__device__ __forceinline__ uint32_t hash32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}
__global__ void synth_kernel(void* kc, void* vc, bf16* raw, size_t n, bool fp8, uint32_t seed) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;  // over n * 512 (k / v elements)
  if (i >= n * 512) return;
  auto val = [&](uint32_t salt) { return ((float)(hash32((uint32_t)i * 2654435761u + salt + seed) & 0xffff) / 65536.f - 0.5f) * 2.f; };
  const bf16 kb = f2b_(val(1)), vb = f2b_(val(2));
  if (fp8) {
    static_cast<uint8_t*>(kc)[i] = kv_q(kb);
    static_cast<uint8_t*>(vc)[i] = kv_q(vb);
  } else {
    static_cast<bf16*>(kc)[i] = kb;
    static_cast<bf16*>(vc)[i] = vb;
  }
  if (i < n * IDX_D) raw[i] = f2b_(val(3) * 2.f);
}
}  // namespace

void fast_set_pdl(bool on) { g_pdl = on; }
void embed_tok(const bf16* E, const FastCtl* ctl, bf16* X, cudaStream_t s) { launch_pdl(embed_tok_kernel, dim3(H / 256), dim3(256), 0, s, E, ctl, X); }
void ple_lookup_dev(const PleArgs& a, cudaStream_t s) { launch_pdl(ple_lookup_kernel, dim3(16), dim3(128), 0, s, a); }
void ple_mix(const PleMixArgs& a, cudaStream_t s) { launch_pdl(ple_mix_kernel, dim3(S), dim3(256), 0, s, a); }
void step_end(const float* am_val, const int* am_idx, int n_part, FastCtl* ctl, int32_t* out_tok, cudaStream_t s) {
  launch_pdl(step_end_kernel, dim3(1), dim3(1024), 0, s, am_val, am_idx, n_part, ctl, out_tok);
}
void l2_flush_read(const void* p, size_t bytes, uint32_t* sink, cudaStream_t s) {
  l2_flush_kernel<<<384, 512, 0, s>>>(static_cast<const uint4*>(p), bytes / 16, sink);
}
void synth_fill(void* kc, void* vc, bf16* raw, bf16* ck, int n, bool fp8, uint32_t seed, cudaStream_t s) {
  (void)ck;
  const size_t tot = (size_t)n * 512;
  synth_kernel<<<(unsigned)((tot + 255) / 256), 256, 0, s>>>(kc, vc, raw, (size_t)n, fp8, seed);
}

}  // namespace q4m
