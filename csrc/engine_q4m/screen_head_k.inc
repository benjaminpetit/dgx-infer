// SH2 kernels of the certified screening lm_head (docs/qwen4_screen_head_plan.md). This file is #included by spec_gemv.cu inside its anonymous namespace, after
// rdot_bf16 / pk / lo_ / hi_: the exact recompute (K-R) shares rdot_bf16 and warp_sum with rgemv_kernel, so the arithmetic of a recomputed logit cannot drift
// from the reference GEMV's.
//
// Bound (section 2 of the plan): for the screen value Q (fp32, depth <= 69 roundings) of the INT8 copy and R = sum_b (s_b / 2) |h_b|_1 computed in round-up
// arithmetic, the reference logit S (the fp32 sum of the BF16 head in the reference order) satisfies |S - Q| <= E = R (1 + 2^-8) + 2^-120, hence
// lo = bf16_rd(Q - E) <= bf16_rn(S) <= hi = bf16_ru(Q + E).

constexpr float SCR_ONE_PLUS = 1.00390625f;  // 1 + 2^-8 (exact)

// ------------------------------------------------------------------------------------------------------------------------- load time: INT8 quantisation
// One warp per block of 32 weights: s = 2^e with e minimal such that amax <= 127 s, q = rint(W / s) (exact division), checked |W - q s| <= s / 2 in double.
__global__ void __launch_bounds__(256) scr_quant_kernel(const bf16* W, int V, int8_t* w8, uint8_t* sc8, unsigned long long* bad) {
  const int gw = (int)(((size_t)blockIdx.x * 256 + threadIdx.x) >> 5), lane = threadIdx.x & 31;
  if (gw >= V * 64) return;
  const int row = gw >> 6, blk = gw & 63;
  const float w = __bfloat162float(W[(size_t)row * 2048 + blk * 32 + lane]);
  int nb = 0;
  if (!isfinite(w)) nb = 1;
  float am = isfinite(w) ? fabsf(w) : 0.f;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
  int e;
  if (am == 0.f) {
    e = -100;
  } else {
    e = ilogbf(am) - 6;
    if (am > ldexpf(127.f, e)) ++e;
  }
  int byte = e + 127;
  if (byte < 20 || byte > 254) {
    nb = 1;
    byte = byte < 20 ? 20 : 254;
  }
  const float s = __uint_as_float((uint32_t)byte << 23);
  float qf = isfinite(w) ? rintf(w / s) : 0.f;
  qf = fminf(127.f, fmaxf(-127.f, qf));
  if (fabs((double)w - (double)qf * (double)s) > 0.5 * (double)s) nb = 1;
  w8[(size_t)row * 2048 + blk * 32 + lane] = (int8_t)(int)qf;
  if (lane == 0) sc8[(size_t)row * 64 + blk] = (uint8_t)byte;
  if (nb) atomicAdd(bad, 1ull);
}

// ------------------------------------------------------------------------------------------------------------------------- K-S: the screen GEMV
// One warp per output row (grid-stride); lane l owns the 16-weight chunks c = l + 32 i (i = 0..3) as in the MXFP8 rows. Per chunk a 16-term fma chain on the
// int8 codes (exact products), then one fma with the power-of-two block scale: every term passes through at most 16 + 4 + 5 roundings (<= 69, section 2.3 L3).
template <int T>
__global__ void __launch_bounds__(256, 2) scr_screen_kernel(const ScrArgs a) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  bf16* xh = reinterpret_cast<bf16*>(smem_raw);                           // [T][2048] raw bf16 activations
  float* l1 = reinterpret_cast<float*>(smem_raw + (size_t)T * 2048 * 2);  // [T][64] |h_b|_1 rounded up
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int V = a.V;
  const int stride = gridDim.x * 8;
  int r = blockIdx.x * 8 + warp;
  uint4 w[4];
  uint32_t sb[4];
  if (r < V) {
    const uint8_t* wr = a.w8 + (size_t)r * 2048;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      w[i] = ldg16(wr + (size_t)(lane + 32 * i) * 16);
      sb[i] = ldg_u8(a.sc8 + (size_t)r * 64 + ((lane + 32 * i) >> 1));
    }
  }
  pdl_wait();
  for (int idx = tid; idx < T * 256; idx += 256) {
    const int t = idx >> 8, q = idx & 255;
    *reinterpret_cast<uint4*>(xh + (size_t)t * 2048 + q * 8) = *reinterpret_cast<const uint4*>(a.h + (size_t)t * a.hstride + q * 8);
  }
  __syncthreads();
#pragma unroll
  for (int t = 0; t < T; ++t) {
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
      const int b = warp + 8 * jj;
      float v = fabsf(__bfloat162float(xh[(size_t)t * 2048 + b * 32 + lane]));
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v = __fadd_ru(v, __shfl_xor_sync(0xffffffffu, v, o));
      if (lane == 0) l1[t * 64 + b] = v;
    }
  }
  __syncthreads();
  pdl_trigger();
  for (; r < V; r += stride) {
    uint4 wn[4];
    uint32_t sn[4];
    const int rn = r + stride;
    if (rn < V) {
      const uint8_t* wr = a.w8 + (size_t)rn * 2048;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        wn[i] = ldg16(wr + (size_t)(lane + 32 * i) * 16);
        sn[i] = ldg_u8(a.sc8 + (size_t)rn * 64 + ((lane + 32 * i) >> 1));
      }
    }
    float acc[T], rp[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = rp[t] = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = lane + 32 * i;
      const float s = __uint_as_float(sb[i] << 23);
      const float sh = s * 0.5f;
      const uint32_t ww[4] = {w[i].x, w[i].y, w[i].z, w[i].w};
      float qf[16];
#pragma unroll
      for (int wi = 0; wi < 4; ++wi)
#pragma unroll
        for (int j = 0; j < 4; ++j) qf[4 * wi + j] = (float)(((int)(ww[wi] << (24 - 8 * j))) >> 24);
#pragma unroll
      for (int t = 0; t < T; ++t) {
        const bf16* xp = xh + (size_t)t * 2048 + c * 16;
        const uint4 x0 = *reinterpret_cast<const uint4*>(xp);
        const uint4 x1 = *reinterpret_cast<const uint4*>(xp + 8);
        const uint32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        float part = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          part = fmaf(lo_(xw[e]), qf[2 * e], part);
          part = fmaf(hi_(xw[e]), qf[2 * e + 1], part);
        }
        acc[t] = fmaf(part, s, acc[t]);
        if ((lane & 1) == 0) rp[t] = __fmaf_ru(sh, l1[t * 64 + (c >> 1)], rp[t]);
      }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
      const float Q = warp_sum(acc[t]);
      float R = rp[t];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) R = __fadd_ru(R, __shfl_xor_sync(0xffffffffu, R, o));
      const float E = __fmaf_ru(R, SCR_ONE_PLUS, 0x1p-120f);
      const bf16 lo = __float2bfloat16_rd(__fsub_rd(Q, E));
      const bf16 hi = __float2bfloat16_ru(__fadd_ru(Q, E));
      const bool bad = !(fabsf(Q) < 0x1p100f && E < 0x1p100f);
      if (lane == t) {
        a.w.lh[(size_t)t * V + r] = (uint32_t)__bfloat16_as_ushort(lo) | ((uint32_t)__bfloat16_as_ushort(hi) << 16);
        if ((a.fillmask >> t) & 1u) a.logits[(size_t)t * V + r] = __ushort_as_bfloat16((unsigned short)0xFF80);
        if (bad) atomicOr(&a.w.flag[t], 1);
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      w[i] = wn[i];
      sb[i] = sn[i];
    }
  }
}

// ------------------------------------------------------------------------------------------------------------------------- K-C: candidate selection
// Per-row policy and the sampler's processed-logit expression (a copy of ks_pen's: penalties on counts + earlier drafts, then temperature; monotone non-decreasing
// in the logit, so it maps the interval [lo, hi] to [x(lo), x(hi)]).
struct ScrPol {
  bool sampled, gpen, minp, ok;
  int K, tr, vvalid;
  SampDev sp;
  const int32_t* counts;
  const uint32_t* pbits;
  int dtok[8];
  float lnmp;
};
__device__ __forceinline__ void scr_pol(const ScrArgs& a, int t, ScrPol& P) {
  int gi = 0;
  for (int k = 0; k < a.ng; ++k)
    if (t >= a.g[k].r0 && t < a.g[k].r0 + a.g[k].T) gi = k;
  const ScrGroup& g = a.g[gi];
  P.tr = t - g.r0;
  P.sampled = g.sp != nullptr;
  P.gpen = P.minp = false;
  P.ok = true;
  P.K = 1;
  P.vvalid = a.V;
  P.lnmp = 0.f;
  P.counts = nullptr;
  P.pbits = nullptr;
#pragma unroll
  for (int j = 0; j < 8; ++j) P.dtok[j] = -1;
  if (P.sampled) {
    P.sp = *g.sp;
    P.gpen = (P.sp.flags & SAMP_F_GREEDY_PEN) != 0;
    const bool dok = P.sp.top_k > 0 && P.sp.top_k < a.V;
    P.minp = !P.gpen && P.sp.min_p > 0.f;
    P.K = (!P.gpen && dok) ? P.sp.top_k : 1;
    P.ok = P.gpen || dok || P.minp;
    P.vvalid = P.sp.v_valid;
    P.counts = g.counts;
    P.pbits = g.pbits;
#pragma unroll
    for (int j = 0; j < 8; ++j) P.dtok[j] = (g.vtok && j < g.T) ? g.vtok[j] : -1;
    if (P.minp) P.lnmp = logf(P.sp.min_p) - 1e-3f;
  }
}
__device__ __forceinline__ float scr_x(const ScrPol& P, int i, float x) {
  if (!P.sampled) return x;
  int cnt = P.counts[i];
#pragma unroll
  for (int j = 1; j < 8; ++j)
    if (j <= P.tr) cnt += P.dtok[j] == i;
  if (P.sp.rep != 1.0f) {
    const bool inp = (P.pbits[i >> 5] >> (i & 31)) & 1u;
    if (inp || cnt > 0) x = x > 0.f ? x / P.sp.rep : x * P.sp.rep;
  }
  if (P.sp.freq != 0.f) x = __fsub_rn(x, __fmul_rn(P.sp.freq, (float)cnt));
  if (P.sp.pres != 0.f && cnt > 0) x = __fsub_rn(x, P.sp.pres);
  if (!P.gpen) x = x / P.sp.temperature;
  return x;
}
__device__ __forceinline__ float scr_blkmax(float v, float* sred) {  // 256 threads
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  __syncthreads();
  if ((threadIdx.x & 31) == 0) sred[threadIdx.x >> 5] = v;
  __syncthreads();
  float r = sred[0];
  for (int i = 1; i < 8; ++i) r = fmaxf(r, sred[i]);
  return r;
}

// 1. x(lo) block maxima; zero the histogram; flag ineligible sampler parameters
__global__ void __launch_bounds__(256) scr_kc1(const ScrArgs a) {
  __shared__ float sred[8];
  const int tid = threadIdx.x, b = blockIdx.x, t = blockIdx.y, V = a.V;
  pdl_wait();
  pdl_trigger();
  ScrPol P;
  scr_pol(a, t, P);
  const int sl = (V + SCR_G - 1) / SCR_G;
  const int lo = min(V, b * sl), hi = min(V, lo + sl);
  float mx = -INFINITY;
  for (int i = lo + tid; i < min(hi, P.vvalid); i += 256) {
    const uint32_t u = a.w.lh[(size_t)t * V + i];
    mx = fmaxf(mx, scr_x(P, i, __uint_as_float(u << 16)));
  }
  mx = scr_blkmax(mx, sred);
  if (tid == 0) a.w.bmax[t * SCR_G + b] = mx;
  for (int j = b * 256 + tid; j < SCR_NB; j += SCR_G * 256) a.w.hist[(size_t)t * SCR_NB + j] = 0u;
  if (b == 0 && tid == 0 && !P.ok) atomicOr(&a.w.flag[t], 2);
}

// 2. histogram of d = X - x(lo) in 1/64 steps over [0, 64) (rows that need the K-th largest, K > 1)
__global__ void __launch_bounds__(256) scr_kc2(const ScrArgs a) {
  __shared__ uint32_t sh[SCR_NB];
  const int tid = threadIdx.x, b = blockIdx.x, t = blockIdx.y, V = a.V;
  pdl_wait();
  pdl_trigger();
  ScrPol P;
  scr_pol(a, t, P);
  if (P.K <= 1 || !P.ok) return;
  float X = -INFINITY;
  for (int k = 0; k < SCR_G; ++k) X = fmaxf(X, a.w.bmax[t * SCR_G + k]);
  for (int j = tid; j < SCR_NB; j += 256) sh[j] = 0u;
  __syncthreads();
  const int sl = (V + SCR_G - 1) / SCR_G;
  const int lo = min(V, b * sl), hi = min(V, lo + sl);
  for (int i = lo + tid; i < min(hi, P.vvalid); i += 256) {
    const uint32_t u = a.w.lh[(size_t)t * V + i];
    const float d = __fsub_rn(X, scr_x(P, i, __uint_as_float(u << 16)));
    if (d >= 0.f && d < 64.f) atomicAdd(&sh[(int)(d * 64.f)], 1u);
  }
  __syncthreads();
  for (int j = tid; j < SCR_NB; j += 256)
    if (sh[j]) atomicAdd(&a.w.hist[(size_t)t * SCR_NB + j], sh[j]);
}

// 3. the candidate threshold, membership, per-CTA candidate slabs; the last CTA decides the fallback
__global__ void __launch_bounds__(256) scr_kc3(const ScrArgs a) {
  __shared__ uint32_t ss[256], pre[256];
  __shared__ int s_cnt, s_bin, s_last, s_any;
  const int tid = threadIdx.x, b = blockIdx.x, t = blockIdx.y, V = a.V;
  pdl_wait();
  pdl_trigger();
  ScrPol P;
  scr_pol(a, t, P);
  float X = -INFINITY;
  for (int k = 0; k < SCR_G; ++k) X = fmaxf(X, a.w.bmax[t * SCR_G + k]);
  float Lp = X;  // K = 1: the maximum of x(lo)
  if (P.K > 1) {
    uint32_t s = 0;
    for (int j = 0; j < 16; ++j) s += a.w.hist[(size_t)t * SCR_NB + tid * 16 + j];
    ss[tid] = s;
    if (tid == 0) s_bin = -1;
    __syncthreads();
    if (tid == 0) {
      uint32_t run = 0;
      for (int k = 0; k < 256; ++k) {
        pre[k] = run;
        run += ss[k];
      }
    }
    __syncthreads();
    if (pre[tid] < (uint32_t)P.K && pre[tid] + ss[tid] >= (uint32_t)P.K) {
      uint32_t run = pre[tid];
      for (int j = 0; j < 16; ++j) {
        run += a.w.hist[(size_t)t * SCR_NB + tid * 16 + j];
        if (run >= (uint32_t)P.K) {
          s_bin = tid * 16 + j;
          break;
        }
      }
    }
    __syncthreads();
    // entries of bins <= s_bin have fl(X - x) < (s_bin + 1) / 64, so x > X - (s_bin + 2) / 64 >= Lp: at least K entries have x(lo) >= Lp
    Lp = s_bin < 0 ? -INFINITY : __fsub_rd(X, (float)(s_bin + 2) * 0.015625f);
  }
  if (b == 0 && tid == 0 && !(X > -INFINITY)) atomicOr(&a.w.flag[t], 4);
  if (tid == 0) s_cnt = 0;
  __syncthreads();
  const int sl = (V + SCR_G - 1) / SCR_G;
  const int lo = min(V, b * sl), hi = min(V, lo + sl);
  int32_t* slab = a.w.slab + ((size_t)t * SCR_G + b) * SCR_CAP;
  for (int i = lo + tid; i < min(hi, P.vvalid); i += 256) {
    const uint32_t u = a.w.lh[(size_t)t * V + i];
    const float xh = scr_x(P, i, __uint_as_float(u & 0xffff0000u));
    const bool m = xh > -INFINITY && (xh >= Lp || (P.minp && __fsub_rn(xh, X) >= P.lnmp));
    if (m) {
      const int pos = atomicAdd(&s_cnt, 1);
      if (pos < SCR_CAP) slab[pos] = i;
    }
  }
  __syncthreads();
  if (tid == 0) a.w.cnt[t * SCR_G + b] = s_cnt;
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    const int total = gridDim.x * gridDim.y;
    s_last = atomicAdd(&a.w.fb[1], 1) == total - 1;
    s_any = 0;
  }
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  if (tid < a.T) {
    int tot = 0;
    for (int k = 0; k < SCR_G; ++k) tot += __ldcg(&a.w.cnt[tid * SCR_G + k]);
    const int fl = atomicExch(&a.w.flag[tid], 0);
    if (a.force) a.w.flag[TMAX + tid] = fl;  // check mode: the flags of this launch for scr_check (a row skipped there is a flagged one: it takes the fallback)
    const bool cap = tot > SCR_CAP;
    if (fl || cap) atomicOr(&s_any, 1);
    atomicAdd(&a.w.stats[SCR_ST_ROWS], 1ull);
    if (fl & 1) atomicAdd(&a.w.stats[SCR_ST_NONFINITE], 1ull);
    if (fl & 2) atomicAdd(&a.w.stats[SCR_ST_INELIG], 1ull);
    if (cap) atomicAdd(&a.w.stats[SCR_ST_CAP], 1ull);
    atomicAdd(&a.w.stats[SCR_ST_CAND], (unsigned long long)tot);
    atomicMax(&a.w.stats[SCR_ST_CANDMAX], (unsigned long long)tot);
  }
  __syncthreads();
  if (tid == 0) {
    const int fb = (s_any || a.force) ? 1 : 0;
    a.w.fb[0] = fb;
    a.w.fb[1] = 0;
    atomicAdd(&a.w.stats[SCR_ST_LAUNCH], 1ull);
    if (fb) atomicAdd(&a.w.stats[SCR_ST_FALLBACK], 1ull);
  }
}

// ------------------------------------------------------------------------------------------------------------------------- K-R: exact recompute
// One CTA per candidate slab: one warp per candidate, today's per-row code (load_row's chunk mapping + rdot_bf16 + warp_sum + bf16_rn). Writes the logit and the
// argmax partial (value descending, index ascending) of block blockIdx.x for every row. Does nothing when the full GEMV ran.
__global__ void __launch_bounds__(256, 1) scr_recompute_kernel(const ScrArgs a) {
  constexpr int K = 2048;
  constexpr int KPB = K + K / 32 * 8;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  __shared__ float red_v[TMAX][8];
  __shared__ int red_i[TMAX][8];
  bf16* xr = reinterpret_cast<bf16*>(smem_raw);  // [T][KPB]
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, V = a.V;
  pdl_wait();
  pdl_trigger();
  if (*a.w.fb) return;
  for (int idx = tid; idx < a.T * (K / 8); idx += 256) {
    const int t = idx / (K / 8), q = idx % (K / 8);
    *reinterpret_cast<uint4*>(xr + (size_t)t * KPB + pk(q * 8)) = *reinterpret_cast<const uint4*>(a.h + (size_t)t * a.hstride + q * 8);
  }
  __syncthreads();
  for (int t = 0; t < a.T; ++t) {
    float bv = -INFINITY;
    int bi = INT_MAX;
    const int n = min(a.w.cnt[t * SCR_G + blockIdx.x], SCR_CAP);
    const int32_t* slab = a.w.slab + ((size_t)t * SCR_G + blockIdx.x) * SCR_CAP;
    for (int j = warp; j < n; j += 8) {
      const int v = slab[j];
      const uint8_t* wr = reinterpret_cast<const uint8_t*>(a.w16) + (size_t)v * K * 2;
      uint4 wv[K / 256];
#pragma unroll
      for (int i = 0; i < K / 256; ++i) wv[i] = ldg16(wr + (size_t)(lane + 32 * i) * 16);
      float acc = 0.f;
#pragma unroll
      for (int i = 0; i < K / 256; ++i) {
        const int c = lane + 32 * i;
        acc = rdot_bf16(wv[i], xr + (size_t)t * KPB + pk(c * 8), acc);
      }
      const float a0 = warp_sum(acc);
      if (lane == 0) {
        const bf16 bb = __float2bfloat16_rn(a0);
        a.logits[(size_t)t * V + v] = bb;
        const float val = __bfloat162float(bb);
        if (val > bv || (val == bv && v < bi)) {
          bv = val;
          bi = v;
        }
      }
    }
    if (lane == 0) {
      red_v[t][warp] = bv;
      red_i[t][warp] = bi;
    }
  }
  __syncthreads();
  if (tid < a.T) {
    const int t = tid;
    float mv = red_v[t][0];
    int mi = red_i[t][0];
    for (int w = 1; w < 8; ++w)
      if (red_v[t][w] > mv || (red_v[t][w] == mv && red_i[t][w] < mi)) {
        mv = red_v[t][w];
        mi = red_i[t][w];
      }
    a.am_val[(size_t)t * a.am_stride + blockIdx.x] = mv;
    a.am_idx[(size_t)t * a.am_stride + blockIdx.x] = mi;
  }
}

// check mode: the exact logits (the full GEMV ran) against the screen's interval
__global__ void __launch_bounds__(256) scr_check_kernel(const ScrArgs a) {
  __shared__ unsigned long long s_v;
  const int tid = threadIdx.x, b = blockIdx.x, t = blockIdx.y, V = a.V;
  pdl_wait();
  pdl_trigger();
  if (a.w.flag[TMAX + t] & 1) {  // flagged non-finite row (check mode: recorded by scr_kc3): counted, not compared
    if (tid == 0) atomicAdd(&a.w.stats[SCR_ST_SKIPPED], 1ull);
    return;
  }
  if (tid == 0) s_v = 0ull;
  __syncthreads();
  const int sl = (V + SCR_G - 1) / SCR_G;
  const int lo = min(V, b * sl), hi = min(V, lo + sl);
  unsigned long long viol = 0;
  for (int i = lo + tid; i < hi; i += 256) {
    const uint32_t u = a.w.lh[(size_t)t * V + i];
    const float ref = __bfloat162float(a.logits[(size_t)t * V + i]);
    const float l = __uint_as_float(u << 16), h = __uint_as_float(u & 0xffff0000u);
    if (!(l <= ref && ref <= h)) ++viol;  // no exemption: an unflagged row has a finite reference inside [lo, hi]
  }
  if (viol) atomicAdd(&s_v, viol);
  __syncthreads();
  if (tid == 0) {
    if (s_v) atomicAdd(&a.w.stats[SCR_ST_VIOL], s_v);
    atomicAdd(&a.w.stats[SCR_ST_CHECKED], (unsigned long long)(hi - lo));
  }
}
