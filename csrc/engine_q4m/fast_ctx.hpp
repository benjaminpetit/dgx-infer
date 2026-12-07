#pragma once
// Engine::FastCtx (Q3 fast-decode buffers), moved out of decode_fast.cpp unchanged so the Q5 speculative-decoding code (spec.cpp) can use
// the same buffers (compressed indexer keys, expert scalars, PLE device tables, the stream). Include after engine.hpp and fast.hpp.
#include <cuda_runtime.h>

#include <map>
#include <memory>
#include <stdexcept>
#include <vector>

#include "engine_q4m/engine.hpp"
#include "engine_q4m/fast.hpp"

namespace q4m {

struct Engine::FastCtx {
  // review 3 (q10 H12): the graph and the stream are released with the context (the buffers are DeviceBuffers); the caller has synchronised the device
  ~FastCtx() {
    if (gexec) cudaGraphExecDestroy(gexec);
    if (gexec_s) cudaGraphExecDestroy(gexec_s);
    if (s) cudaStreamDestroy(s);
  }
  cudaStream_t s = nullptr;
  cudaGraphExec_t gexec = nullptr;
  bool g_pdl_key = false, g_fp8_key = false;
  cudaGraphExec_t gexec_s = nullptr;  // SH2: the T = 1 step graph with the screened lm_head (own key)
  bool gs_pdl_key = false, gs_fp8_key = false;
  bool pdl = false;
  int ck_pos = -1;  // position the compressed-key caches are valid for
  DeviceBuffer pool;
  size_t off = 0;
  template <class T>
  T* take(size_t n) {
    const size_t a = (n * sizeof(T) + 255) & ~size_t(255);
    if (off + a > pool.bytes) throw std::runtime_error("q4m fast pool exhausted");
    T* p = reinterpret_cast<T*>(static_cast<char*>(pool.ptr) + off);
    off += a;
    return p;
  }
  FastCtl* ctl;
  int32_t* out_tok;
  float* am_val;
  int* am_idx;
  bf16 *X0, *X1, *Xm;
  // HC
  float *part, *rr;
  bf16 *bi, *inj_a, *inj_m, *xn_dbg, *low_dbg;
  // GDN
  bf16 *qkv, *conv_out, *z, *ba, *core, *attn_out, *ydbg;
  // QSA
  bf16 *qg, *kk, *vv, *iq, *qn, *gate, *iqq, *ao, *kdbg;
  int32_t* sel;
  float* attn_part;
  // MoE
  bf16 *rlog, *moe_out, *sh_dbg, *rt_dbg;
  int32_t* ids;
  float *wts, *hq;
  // PLE / lm head
  bf16 *ple_rows, *ple_key, *ple_val, *ple_delta;
  int64_t* ple_ids;
  DeviceBuffer ple_mult, ple_sizes, ple_off;
  bf16* logits;
  std::vector<DeviceBuffer> qs;  // per layer f32[256][4]
  std::map<int, DeviceBuffer> ck;
  DeviceBuffer sel_ws;  // LX (1M context): decode / verify select score workspace (max_seq > 65536 only)
  // snapshot
  std::map<int, DeviceBuffer> snap_hist, snap_S;
  DeviceBuffer snap_ple;
  int snap_pos = 0;
  int64_t snap_ctx[2] = {0, 0};
  std::map<int, int> snap_len;
  // bench
  DeviceBuffer flush;
  uint32_t* sink = nullptr;
  std::map<std::string, std::vector<uint16_t>> ov;  // stage-boundary overrides of fast_layer
};

}  // namespace q4m
