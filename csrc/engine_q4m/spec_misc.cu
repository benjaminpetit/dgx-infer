// Q5 small kernels: row controls, embedding rows, PLE rows, greedy accept, commit, drafter pre-norm / merge / draft pick / controls.
#include <climits>
#include <stdexcept>

#include "engine_q4m/fast_common.cuh"
#include "engine_q4m/spec.hpp"
#include "engine_q4m/spec_accept.cuh"

namespace q4m {
namespace {

__global__ void spec_prep_kernel(SpecDev* s, FastCtl* ctl, int32_t* vtok, int T) {
  pdl_wait();
  if (threadIdx.x != 0) return;
  int32_t tk[TMAX];
  for (int t = 0; t < T; ++t) tk[t] = t == 0 ? s->tok : s->draft[t - 1];
  for (int t = 0; t < T; ++t) {
    ctl[t].tok = tk[t];
    ctl[t].pos = s->pos + t;
    ctl[t].step = 0;
    ctl[t].pad = s->pad;  // phase V: the sequence's rope offset (0 for text)
    if (t == 0) {
      ctl[t].ple_ctx[0] = s->ple_ctx[0];
      ctl[t].ple_ctx[1] = s->ple_ctx[1];
    } else if (t == 1) {
      ctl[t].ple_ctx[0] = s->ple_ctx[1];
      ctl[t].ple_ctx[1] = tk[0];
    } else {
      ctl[t].ple_ctx[0] = tk[t - 2];
      ctl[t].ple_ctx[1] = tk[t - 1];
    }
    vtok[t] = tk[t];
  }
  s->T = T;
}

__global__ void embed_rows_kernel(const bf16* E, const FastCtl* ctl, bf16* X) {
  pdl_wait();
  const int t = blockIdx.y;
  const int i = blockIdx.x * 256 + threadIdx.x;
  const bf16 v = E[(size_t)ctl[t].tok * H + i];
#pragma unroll
  for (int s = 0; s < S; ++s) X[(size_t)t * H4 + s * H + i] = v;
}

__global__ void argmax_rows_kernel(const float* am_val, const int* am_idx, int n, int stride, int32_t* out) {
  __shared__ float sv[1024];
  __shared__ int si[1024];
  const int t = blockIdx.x;
  float bv = -INFINITY;
  int bi = INT_MAX;
  pdl_wait();
  for (int i = threadIdx.x; i < n; i += 1024) {
    const float v = am_val[(size_t)t * stride + i];
    const int ix = am_idx[(size_t)t * stride + i];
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
  if (threadIdx.x == 0) out[t] = si[0] == INT_MAX ? 0 : si[0];  // review 3 (q10 H9): all -inf / NaN: token 0, not an out-of-table embedding row
}


__global__ void spec_accept_kernel(SpecDev* s, const int32_t* vtok, const int32_t* a, int T) {
  pdl_wait();
  if (threadIdx.x != 0) return;
  int n_acc = 0;
  while (n_acc < T - 1 && vtok[n_acc + 1] == a[n_acc]) ++n_acc;
  accept_finish(s, a, n_acc, T, nullptr);
}

__global__ void spec_commit_kernel(const RCommitArgs a) {
  pdl_wait();
  const int c = min(max(a.s->c, 1), a.T);
  const int by = blockIdx.y;
  const int n = blockIdx.x * 256 + threadIdx.x;
  if (by < a.n_gdn) {
    bf16* st = a.conv_hist[by];
    const bf16* rows = a.conv_rows[by];
    bf16 nw[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int j = c + k;
      nw[k] = j < 3 ? st[(size_t)j * 8192 + n] : rows[(size_t)(j - 3) * 8192 + n];
    }
#pragma unroll
    for (int k = 0; k < 3; ++k) st[(size_t)k * 8192 + n] = nw[k];
  } else if (by == a.n_gdn) {
    bf16 nw[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int j = c + i;
      nw[i] = j < 9 ? a.ple_hist[(size_t)j * 8192 + n] : a.ple_normed[(size_t)(j - 9) * 8192 + n];
    }
#pragma unroll
    for (int i = 0; i < 9; ++i) a.ple_hist[(size_t)i * 8192 + n] = nw[i];
  } else if (blockIdx.x == 0 && threadIdx.x == 0) {
    SpecDev* s = a.s;
    const int64_t c1 = s->ple_ctx[1];
    s->ple_ctx[0] = c >= 2 ? (int64_t)a.vtok[c - 2] : c1;
    s->ple_ctx[1] = (int64_t)a.vtok[c - 1];
    s->tok = a.a[c - 1];
    s->pos += c;
    s->par ^= 1;
  }
}

// PLE gate rows: grid (S, T). The T = 1 ple_mix_kernel up to gv / gvn (reference gate, norms), stored for the conv kernel and the commit.
__global__ void __launch_bounds__(256) rple_gate_kernel(const RPleArgs a) {
  __shared__ float red[32];
  const int s = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
  pdl_wait();
  float kx[8], qx[8], gv[8];
  const size_t base = (size_t)s * H;
  const size_t rb = (size_t)t * H4 + base;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    kx[j] = ldbf(a.key + rb + tid + 256 * j);
    qx[j] = ldbf(a.X + rb + tid + 256 * j);
  }
  auto rms = [&](float* x, const float* w) {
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
  for (int j = 0; j < 8; ++j) gv[j] = bf16r(__fmul_rn(sg, ldbf(a.value + (size_t)t * H + tid + 256 * j)));
  float gvn[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) gvn[j] = gv[j];
  rms(gvn, a.norm_conv);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    a.gv[rb + tid + 256 * j] = f2b_(gv[j]);
    a.gvn[rb + tid + 256 * j] = f2b_(gvn[j]);
  }
}

// PLE conv rows: grid (32, T). Row t window = {seq[t], seq[t + 3], seq[t + 6], gvn_t} of seq = [hist(9); gvn(T)].
__global__ void rple_conv_kernel(const RPleArgs a) {
  const int c = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
  pdl_wait();
  auto sq = [&](int j) { return j < 9 ? ldbf(a.hist + (size_t)j * H4 + c) : ldbf(a.gvn + (size_t)(j - 9) * H4 + c); };
  const float hv[4] = {sq(t), sq(t + 3), sq(t + 6), ldbf(a.gvn + (size_t)t * H4 + c)};
  float acc = 0.f;
#pragma unroll
  for (int k = 0; k < 4; ++k) acc += bf16r(__fmul_rn(hv[k], ldbf(a.conv_w + (size_t)c * 4 + k)));
  const float cv = bf16r(siluf_(acc));
  const float od = bf16r(__fadd_rn(ldbf(a.gv + (size_t)t * H4 + c), cv));
  a.X[(size_t)t * H4 + c] = f2b_(__fadd_rn(ldbf(a.X + (size_t)t * H4 + c), od));
}

// ---- drafter
// rms of D values (reference rms_kernel arithmetic: thread i sums elements i, i + 256, ...; weights f32 (bf16-exact), y + y * w)
template <int D>
__device__ __forceinline__ void rms_row(const bf16* in, const float* w, float eps, bf16* out, float* red) {
  float ss = 0.f;
  for (int i = threadIdx.x; i < D; i += 256) {
    const float v = ldbf(in + i);
    ss += v * v;
  }
  ss = block_sum<256>(ss, red);
  const float r = rsqrtf(__fadd_rn(__fdiv_rn(ss, (float)D), eps));
  for (int i = threadIdx.x; i < D; i += 256) {
    float y = __fmul_rn(ldbf(in + i), r);
    y = __fadd_rn(y, __fmul_rn(y, w[i]));
    out[i] = f2b_(y);
  }
}
__global__ void __launch_bounds__(256) mtp_pre_kernel(const MtpPreArgs a) {
  __shared__ float red[32];
  const int t = blockIdx.x, which = blockIdx.y;
  pdl_wait();
  if (which == 0) rms_row<H>(a.E + (size_t)a.ctl[t].tok * H, a.norm_e, a.eps, a.e1 + (size_t)t * H, red);
  else rms_row<H4>(a.X4 + (size_t)t * H4, a.norm_h, a.eps, a.h1 + (size_t)t * H4, red);
}
__global__ void mtp_merge_kernel(const bf16* h, const bf16* e, int T, bf16* X) {
  pdl_wait();
  const int idx = blockIdx.x * 256 + threadIdx.x;
  if (idx >= T * H4) return;
  const int t = idx / H4, i = idx % H;
  X[idx] = f2b_(__fadd_rn(b2f_(h[idx]), b2f_(e[(size_t)t * H + i])));
}

__global__ void select_row_kernel(const SpecDev* s, const bf16* rows, int stride, bf16* out) {
  pdl_wait();
  const int row = max(s->c, 1) - 1;
  for (int i = threadIdx.x; i < stride; i += blockDim.x) out[i] = rows[(size_t)row * stride + i];
}

__global__ void gather_rows_kernel(const bf16* W, const int32_t* ids, bf16* out) {
  const bf16* src = W + (size_t)ids[blockIdx.x] * H;
  bf16* dst = out + (size_t)blockIdx.x * H;
  for (int i = threadIdx.x; i < H; i += blockDim.x) dst[i] = src[i];
}

__global__ void __launch_bounds__(1024) draft_pick_kernel(SpecDev* s, const bf16* logits, int mode, int nv, const int32_t* map) {
  __shared__ float sv[1024];
  __shared__ int si[1024];
  __shared__ float sred[32];
  pdl_wait();
  if (mode == 1 && s->act == 0) return;
  float bv = -INFINITY;
  int bi = INT_MAX;
  for (int i = threadIdx.x; i < nv; i += 1024) {
    const float v = ldbf(logits + i);
    if (v > bv) {
      bv = v;
      bi = i;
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
  const float mx = sv[0];
  const int pos_ = si[0] >= nv ? 0 : si[0];
  const int tok = map ? map[pos_] : pos_;
  float sum = 0.f;
  for (int i = threadIdx.x; i < nv; i += 1024) sum += expf(ldbf(logits + i) - mx);
  sum = block_sum<1024>(sum, sred);
  if (threadIdx.x == 0) {
    const int k = mode == 0 ? 0 : s->n_prod;
    s->draft[k] = tok;
    s->conf[k] = 1.0f / sum;
    s->n_prod = k + 1;
  }
}

__global__ void mtp_catch_ctl_kernel(SpecDev* s, FastCtl* mctl, const int32_t* a, int T) {
  pdl_wait();
  if (threadIdx.x != 0) return;
  const int P = s->pos - s->c;  // position of verify row 0 (the commit already advanced pos)
  for (int t = 0; t < T; ++t) {
    mctl[t].tok = a[t];
    mctl[t].pos = P + t;
    mctl[t].step = 0;
    mctl[t].pad = s->pad;
  }
  s->mpos = s->pos;  // the first chain step sits after the last committed row
}

__global__ void mtp_chain_ctl_kernel(SpecDev* s, FastCtl* m1) {
  pdl_wait();
  if (threadIdx.x != 0) return;
  const int k = s->n_prod;
  float P = 1.f;
  for (int j = 0; j < k && j < 8; ++j) P *= s->conf[j];
  // review 4 (H5): a chain step never writes the drafter's rows at or beyond the slot's end
  const bool go = s->act != 0 && k >= 1 && k < 8 && s->mpos < s->max_seq && (s->conf_tau <= 0.f || P >= s->conf_tau);
  s->act = go ? 1 : 0;
  if (go) {
    m1->tok = s->draft[k - 1];
    m1->pos = s->mpos;
    m1->step = 0;
    m1->pad = s->pad;
    s->mpos += 1;
  } else {
    // review 4 (C2): the attention-side kernels of a skipped step still run (only the lm_head / pick read `act`). Point them at the pending token's own row of THIS sequence:
    // the next catch-up rewrites it, whereas the stale m1->pos of an earlier cycle (or of another slot: mctl1 is shared) was a committed row / past this slot's end
    m1->tok = s->tok;
    m1->pos = s->pos;
    m1->step = 0;
    m1->pad = s->pad;
  }
}
__global__ void mtp_chain_arm_kernel(SpecDev* s) {
  pdl_wait();
  if (threadIdx.x == 0) s->act = 1;
}

}  // namespace

void spec_prep(SpecDev* s, FastCtl* ctl, int32_t* vtok, int T, cudaStream_t st) { launch_pdl(spec_prep_kernel, dim3(1), dim3(32), 0, st, s, ctl, vtok, T); }
void embed_rows(const bf16* E, const FastCtl* ctl, bf16* X, int T, cudaStream_t st) { launch_pdl(embed_rows_kernel, dim3(H / 256, T), dim3(256), 0, st, E, ctl, X); }
void spec_accept(SpecDev* s, const int32_t* vtok, const int32_t* a, int T, cudaStream_t st) { launch_pdl(spec_accept_kernel, dim3(1), dim3(32), 0, st, s, vtok, a, T); }
void argmax_rows(const float* am_val, const int* am_idx, int n_part, int am_stride, int T, int32_t* out_tok, cudaStream_t st) {
  launch_pdl(argmax_rows_kernel, dim3(T), dim3(1024), 0, st, am_val, am_idx, n_part, am_stride, out_tok);
}
void spec_commit(const RCommitArgs& a, cudaStream_t st) { launch_pdl(spec_commit_kernel, dim3(8192 / 256, a.n_gdn + 2), dim3(256), 0, st, a); }
void rple_gate(const RPleArgs& a, cudaStream_t st) { launch_pdl(rple_gate_kernel, dim3(S, a.T), dim3(256), 0, st, a); }
void rple_conv(const RPleArgs& a, cudaStream_t st) { launch_pdl(rple_conv_kernel, dim3(H4 / 256, a.T), dim3(256), 0, st, a); }
void mtp_pre_norm(const MtpPreArgs& a, cudaStream_t st) { launch_pdl(mtp_pre_kernel, dim3(a.T, 2), dim3(256), 0, st, a); }
void mtp_merge_rows(const bf16* h, const bf16* e, int T, bf16* X, cudaStream_t st) {
  launch_pdl(mtp_merge_kernel, dim3((T * H4 + 255) / 256), dim3(256), 0, st, h, e, T, X);
}
void select_row(const SpecDev* s, const bf16* rows, int stride, bf16* out, cudaStream_t st) {
  launch_pdl(select_row_kernel, dim3(1), dim3(1024), 0, st, s, rows, stride, out);
}
void draft_pick(SpecDev* s, const bf16* logits, int mode, int nv, const int32_t* map, cudaStream_t st) {
  launch_pdl(draft_pick_kernel, dim3(1), dim3(1024), 0, st, s, logits, mode, nv, map);
}
void gather_rows(const bf16* W, const int32_t* ids, int n, bf16* out, cudaStream_t st) { gather_rows_kernel<<<n, 256, 0, st>>>(W, ids, out); }
void mtp_catch_ctl(SpecDev* s, FastCtl* mctl, const int32_t* a, int T, cudaStream_t st) { launch_pdl(mtp_catch_ctl_kernel, dim3(1), dim3(32), 0, st, s, mctl, a, T); }
void mtp_chain_arm(SpecDev* s, cudaStream_t st) { launch_pdl(mtp_chain_arm_kernel, dim3(1), dim3(32), 0, st, s); }
void mtp_chain_ctl(SpecDev* s, FastCtl* m1, cudaStream_t st) { launch_pdl(mtp_chain_ctl_kernel, dim3(1), dim3(32), 0, st, s, m1); }

}  // namespace q4m
