// q4m fast T = 1 decode driver (docs/qwen4_plan.md Q3): static buffers, the per-layer launch sequence, the CUDA-graph step with PDL, the
// synthetic-context fill and the kernel benches. No allocation and no host synchronisation inside a step, so the whole step is captured into
// one graph; position / token / PLE context live in the device control block (FastCtl) and advance in step_end.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>

#include "engine_q4m/engine.hpp"
#include "engine_q4m/fast.hpp"
#include "engine_q4m/fast_ctx.hpp"
#include "engine_q4m/pf_q4m_ops.hpp"  // LX: pf_dec_ws_bytes
#include "engine_q4m/screen_head.hpp"  // SH2
#include "engine_q4m/ple_q4m_stage.hpp"  // PLE offload

namespace q4m {
void gemv_warm();

namespace {
std::string lname(int L, const char* tail) {
  char b[64];
  std::snprintf(b, sizeof b, "L%02d.%s", L, tail);
  return b;
}
GemvSeg mkseg(const Linear& l, uint8_t epi, bf16* y) {
  GemvSeg g{};
  g.w = static_cast<const uint8_t*>(l.w.ptr);
  g.sc = static_cast<const uint8_t*>(l.scale.ptr);
  g.rows = l.N;
  g.fmt = l.fmt == WFmt::MXFP8 ? GFMT_MXFP8 : GFMT_BF16;
  g.aq = l.fmt == WFmt::MXFP8 ? 1 : 0;
  g.epi = epi;
  g.y = y;
  return g;
}
void finish(GemvParams& p) {
  p.row0[0] = 0;
  for (int i = 0; i < p.nseg; ++i) p.row0[i + 1] = p.row0[i] + p.seg[i].rows;
}
}  // namespace



void Engine::set_pdl(bool v) {
  fast_alloc();  // review 3 (q10 M3): before the context exists the global flag changed but FastCtx::pdl did not (graph cache keys desynchronised)
  fast_set_pdl(v);
  if (fast_) fast_->pdl = v;
}

void Engine::fast_alloc() {
  if (fast_) return;
  auto f = std::make_shared<FastCtx>();
  {  // Q9b: the decode stream has the highest priority, so that its (small) kernels get SMs before the queued blocks of a prefill that runs beside it
    int least = 0, greatest = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
    CUDA_CHECK(cudaStreamCreateWithPriority(&f->s, cudaStreamNonBlocking, greatest));
  }
  f->pool = DeviceBuffer::alloc((size_t)48 << 20);
  f->ctl = f->take<FastCtl>(1);
  f->out_tok = f->take<int32_t>(4096);
  f->am_val = f->take<float>(4096);
  f->am_idx = f->take<int>(4096);
  f->X0 = f->take<bf16>(H4);
  f->X1 = f->take<bf16>(H4);
  f->Xm = f->take<bf16>(H4);
  f->part = f->take<float>(4 * (LOWRANK + 4));
  f->rr = f->take<float>(4);
  f->bi = f->take<bf16>(H);
  f->inj_a = f->take<bf16>(8);
  f->inj_m = f->take<bf16>(8);
  f->xn_dbg = f->take<bf16>(H4);
  f->low_dbg = f->take<bf16>(LOWRANK);
  f->qkv = f->take<bf16>(GDN_C);
  f->conv_out = f->take<bf16>(GDN_C);
  f->z = f->take<bf16>(4096);
  f->ba = f->take<bf16>(64);
  f->core = f->take<bf16>(4096);
  f->attn_out = f->take<bf16>(H);
  f->ydbg = f->take<bf16>(4096);
  f->qg = f->take<bf16>(NQ * HD * 2);
  f->kk = f->take<bf16>(NKV * HD);
  f->vv = f->take<bf16>(NKV * HD);
  f->iq = f->take<bf16>((IDX_H + 1) * IDX_D);
  f->qn = f->take<bf16>(NQ * HD);
  f->gate = f->take<bf16>(NQ * HD);
  f->iqq = f->take<bf16>(IDX_H * IDX_D);
  f->ao = f->take<bf16>(NQ * HD);
  f->kdbg = f->take<bf16>(NKV * HD);
  f->sel = f->take<int32_t>(2052);
  f->attn_part = f->take<float>(ATTN_PART_ROW);
  f->rlog = f->take<bf16>(NE + 8);
  f->moe_out = f->take<bf16>(H);
  f->sh_dbg = f->take<bf16>(H);
  f->rt_dbg = f->take<bf16>(H);
  f->ids = f->take<int32_t>(8);
  f->wts = f->take<float>(8);
  f->hq = f->take<float>((TOPK + 1) * INTER);
  f->ple_rows = f->take<bf16>(H);
  f->ple_key = f->take<bf16>(H4);
  f->ple_val = f->take<bf16>(H);
  f->ple_delta = f->take<bf16>(H4);
  f->ple_ids = f->take<int64_t>(16);
  f->logits = f->take<bf16>(VOCAB);
  f->sink = f->take<uint32_t>(4);
  if (w_.ple.loaded) {
    f->ple_mult = DeviceBuffer::alloc(3 * 8);
    f->ple_sizes = DeviceBuffer::alloc(16 * 8);
    f->ple_off = DeviceBuffer::alloc(16 * 8);
    CUDA_CHECK(cudaMemcpy(f->ple_mult.ptr, w_.ple.mult.data(), 3 * 8, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(f->ple_sizes.ptr, w_.ple.sizes.data(), 16 * 8, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(f->ple_off.ptr, w_.ple.offsets.data(), 16 * 8, cudaMemcpyHostToDevice));
  }
  f->qs.resize(c_.n_layers);
  // ---- LX (1M context) begin
  if (cfg_.max_seq / 4 + 1 > QSA_ONCHIP_MAX_NB) f->sel_ws = DeviceBuffer::alloc(pf_dec_ws_bytes(cfg_.max_seq));
  // ---- LX end
  for (int L = 0; L < c_.n_layers; ++L) {
    if (w_.layers[L].loaded && w_.layers[L].is_attn) f->ck[L] = DeviceBuffer::alloc((size_t)(cfg_.max_seq / IDX_G + 1) * IDX_D * 2);
    if (!w_.layers[L].loaded || !w_.layers[L].moe.ws2.ptr) continue;
    const MoeW& m = w_.layers[L].moe;
    const std::vector<float>& ws2 = ws2_.at(L);
    std::vector<float> h((size_t)NE * 4);
    for (int e = 0; e < NE; ++e) {  // exactly the reference moe_dev host arithmetic
      const double in_g = m.in_host[e * 3 + 0], in_d = m.in_host[e * 3 + 2];
      h[e * 4 + 0] = (float)(1.0 / in_g);
      h[e * 4 + 1] = (float)((double)ws2[e * 3 + 0] * in_g);
      h[e * 4 + 2] = (float)(1.0 / in_d);
      h[e * 4 + 3] = (float)((double)ws2[e * 3 + 2] * in_d);
    }
    f->qs[L] = DeviceBuffer::alloc(h.size() * 4);
    CUDA_CHECK(cudaMemcpy(f->qs[L].ptr, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
  }
  fast_ = f;
  gemv_warm();
}

void Engine::fast_begin(bool pdl) {
  fast_alloc();
  FastCtx& f = *fast_;
  fast_set_pdl(pdl);
  f.pdl = pdl;
  CUDA_CHECK(cudaStreamSynchronize(f.s));
  CUDA_CHECK(cudaDeviceSynchronize());
  const int nb = pos_ / IDX_G;
  for (auto& [L, buf] : f.ck) {
    const LayerW& lw = w_.layers[L];
    vis_ck_build(kv_.at(L).raw.as<bf16>(), nb, lw.qsa.ik_norm.as<bf16>(), buf.as<bf16>(), f.s);
  }
  FastCtl h{};
  h.tok = 0;
  h.pos = pos_;
  h.pad = vis_rope_off();  // phase V: rope position = row + offset (0 for text)
  h.step = 0;
  h.ple_ctx[0] = ple_ctx_[0];
  h.ple_ctx[1] = ple_ctx_[1];
  CUDA_CHECK(cudaMemcpyAsync(f.ctl, &h, sizeof h, cudaMemcpyHostToDevice, f.s));
  CUDA_CHECK(cudaStreamSynchronize(f.s));
  f.ck_pos = pos_;
}

// --------------------------------------------------------------------------------------------------- launch sequence
void Engine::ftap(const std::string& name, const void* d, const char* dtype, std::vector<int64_t> shape) {
  if (!tap_) return;
  CUDA_CHECK(cudaStreamSynchronize(fast_->s));
  tap(name, d, dtype, std::move(shape));
}

void Engine::fast_launch_ple(bf16* X) {
  FastCtx& f = *fast_;
  const PleW& p = w_.ple;
  cudaStream_t s = f.s;
  ftap("ple.in", X, "bf16", {1, H4});
  // PLE offload: shadow = resident kernel + the ids it hashes (compared with the staged tags); disk = the staged kernel (the caller staged the row)
  PleArgs pa{f.ctl, p.rows.as<uint8_t>(), p.scale, f.ple_mult.as<int64_t>(), f.ple_sizes.as<int64_t>(), f.ple_off.as<int64_t>(), c_.eos,
             f.ple_rows, (tap_ || (ple_ && ple_->shadow())) ? f.ple_ids : nullptr};
  if (p.staged) ple_lookup_dev_staged(pa, ple_->dev(ple_->t1), s);
  else ple_lookup_dev(pa, s);
  ftap("ple.ids", f.ple_ids, "i64", {1, 16});
  ftap("ple.ngram_embedding", f.ple_rows, "bf16", {1, H});
  GemvParams g{};
  g.K = 2048;
  g.x = f.ple_rows;
  g.nseg = 2;
  g.seg[0] = mkseg(p.key, EPI_STORE, f.ple_key);
  g.seg[1] = mkseg(p.value, EPI_STORE, f.ple_val);
  finish(g);
  gemv(g, s);
  PleMixArgs pm{X, f.ple_key, f.ple_val, p.norm_key.as<float>(), p.norm_query.as<float>(), p.norm_conv.as<float>(), p.conv_w.as<bf16>(),
                ple_hist_.as<bf16>(), c_.eps, tap_ ? f.ple_delta : nullptr};
  ple_mix(pm, s);
  ftap("ple.out_delta", f.ple_delta, "bf16", {1, H4});
  ftap("ple.out", X, "bf16", {1, H4});
}

void Engine::fast_launch_layer(int L, bf16* Xin, bf16* Xout) {
  FastCtx& f = *fast_;
  const LayerW& lw = w_.layers[L];
  cudaStream_t s = f.s;
  const std::string P = lname(L, "");
  const std::string T3 = P.substr(0, 3);
  ftap(P + "attn_hc.state_in", Xin, "bf16", {1, H4});

  // ---- attention-side hyperconnection mix
  HcFastArgs hc{};
  hc.X = Xin;
  hc.norm_w = lw.attn_hc.norm_w.as<float>();
  hc.eps = c_.eps;
  hc.down = lw.attn_hc.down.w.as<bf16>();
  hc.inject = lw.attn_hc.inject.w.as<bf16>();
  hc.up = lw.attn_hc.up.w.as<bf16>();
  hc.part = f.part;
  hc.rr = f.rr;
  hc.bi = f.bi;
  hc.inj = f.inj_a;
  hc.dbg_xn = tap_ ? f.xn_dbg : nullptr;
  hc.dbg_lowrank = tap_ ? f.low_dbg : nullptr;
  hc_down(hc, s);
  hc_up_mix(hc, s);
  ftap(P + "attn_hc.xn", f.xn_dbg, "bf16", {1, H4});
  ftap(P + "attn_hc.lowrank", f.low_dbg, "bf16", {1, LOWRANK});
  ftap(P + "attn_hc.block_input", f.bi, "bf16", {1, H});
  ftap(P + "attn_hc.inj_logits", f.inj_a, "bf16", {1, S});
  auto override_ = [&](const char* key, void* dst, size_t n) {
    auto it = f.ov.find(key);
    if (it == f.ov.end() || it->second.size() != n) return;
    CUDA_CHECK(cudaStreamSynchronize(s));
    CUDA_CHECK(cudaMemcpy(dst, it->second.data(), n * 2, cudaMemcpyHostToDevice));
  };
  override_("attn_hc.block_input", f.bi, H);
  override_("attn_hc.inj_logits", f.inj_a, S);

  if (!lw.is_attn) {
    const GdnW& g = lw.gdn;
    GdnState& st = gdn_.at(L);
    GemvParams p{};
    p.K = 2048;
    p.x = f.bi;
    p.nseg = 4;
    p.seg[0] = mkseg(g.qkv, EPI_GDNCONV, f.qkv);
    p.seg[1] = mkseg(g.z, EPI_STORE, f.z);
    p.seg[2] = mkseg(g.b, EPI_STORE, f.ba);
    p.seg[3] = mkseg(g.a, EPI_STORE, f.ba + 32);
    finish(p);
    p.conv_w = g.conv_w.as<bf16>();
    p.conv_state = st.hist.as<bf16>();
    p.conv_out = f.conv_out;
    gemv(p, s);
    ftap(P + "gdn.qkv", f.qkv, "bf16", {1, GDN_C});
    ftap(P + "gdn.conv_out", f.conv_out, "bf16", {1, GDN_C});
    GdnStepArgs ga{f.conv_out, f.ba, f.ba + 32, g.A_log.as<float>(), g.dt_bias.as<float>(), st.S.as<float>(), f.core};
    gdn_step(ga, s);
    ftap(P + "gdn.core_out_prenorm", f.core, "bf16", {1, 4096});
    GemvParams o{};
    o.K = 4096;
    o.x = f.core;
    o.pro = PRO_GDNNORM;
    o.z = f.z;
    o.gnorm_w = g.norm_w.as<bf16>();
    o.eps = c_.eps;
    o.dbg_y = tap_ ? f.ydbg : nullptr;
    o.nseg = 1;
    o.seg[0] = mkseg(g.out, EPI_COMBINE, f.attn_out);
    finish(o);
    o.Xres = Xin;
    o.inj = f.inj_a;
    o.Xout = f.Xm;
    gemv(o, s);
    ftap(P + "gdn.out_proj_in", f.ydbg, "bf16", {1, 4096});
  } else {
    const QsaW& q = lw.qsa;
    AttnCache& c = kv_.at(L);
    const bool fp8 = kv_fp8_;
    GemvParams p{};
    p.K = 2048;
    p.x = f.bi;
    p.nseg = 4;
    p.seg[0] = mkseg(q.q, EPI_STORE, f.qg);
    p.seg[1] = mkseg(q.k, EPI_STORE, f.kk);
    p.seg[2] = mkseg(q.v, EPI_STORE, f.vv);
    p.seg[3] = mkseg(q.idx, EPI_STORE, f.iq);
    finish(p);
    gemv(p, s);
    AttnPrepArgs ap{};
    ap.ctl = f.ctl;
    ap.qg = f.qg;
    ap.k = f.kk;
    ap.v = f.vv;
    ap.iq = f.iq;
    ap.q_norm = q.q_norm.as<bf16>();
    ap.k_norm = q.k_norm.as<bf16>();
    ap.iq_norm = q.iq_norm.as<bf16>();
    ap.ik_norm = q.ik_norm.as<bf16>();
    ap.qn = f.qn;
    ap.gate = f.gate;
    ap.iqq = f.iqq;
    ap.kc = c.kc.ptr;
    ap.vc = c.vc.ptr;
    ap.raw = c.raw.as<bf16>();
    ap.ck = f.ck.at(L).as<bf16>();
    ap.fp8 = fp8;
    ap.ks = q.k_scale;
    ap.vs = q.v_scale;
    ap.dbg_k = tap_ ? f.kdbg : nullptr;
    attn_prep(ap, s);
    ftap(P + "attn.q", f.qn, "bf16", {1, NQ, HD});
    ftap(P + "attn.gate", f.gate, "bf16", {1, NQ, HD});
    ftap(P + "attn.k", f.kdbg, "bf16", {1, NKV, HD});
    ftap(P + "attn.v", f.vv, "bf16", {1, NKV, HD});
    SelArgs sa{f.ctl, f.iqq, f.ck.at(L).as<bf16>(), f.sel, cfg_.max_seq, f.sel_ws.as<float>()};  // LX: ws
    qsa_select(sa, s);
    AttnArgs aa{};
    aa.q = f.qn;
    aa.gate = f.gate;
    aa.kc = c.kc.ptr;
    aa.vc = c.vc.ptr;
    aa.sel = f.sel;
    aa.part = f.attn_part;
    aa.fp8 = fp8;
    aa.scale = (float)(0.0625 * (fp8 ? (double)q.k_scale : 1.0));
    aa.vs = fp8 ? q.v_scale : 1.0f;
    aa.ao = f.ao;
    attn_decode(aa, s);
    ftap(P + "attn.o_proj_in", f.ao, "bf16", {1, NQ * HD});
    GemvParams o{};
    o.K = 4096;
    o.x = f.ao;
    o.nseg = 1;
    o.seg[0] = mkseg(q.o, EPI_COMBINE, f.attn_out);
    finish(o);
    o.Xres = Xin;
    o.inj = f.inj_a;
    o.Xout = f.Xm;
    gemv(o, s);
  }
  ftap(P + "attn.out", f.attn_out, "bf16", {1, H});
  ftap(P + "mlp_hc.state_in", f.Xm, "bf16", {1, H4});
  override_("mlp_hc.state_in", f.Xm, H4);

  // ---- MLP-side mix and MoE
  HcFastArgs hm = hc;
  hm.X = f.Xm;
  hm.norm_w = lw.mlp_hc.norm_w.as<float>();
  hm.down = lw.mlp_hc.down.w.as<bf16>();
  hm.inject = lw.mlp_hc.inject.w.as<bf16>();
  hm.up = lw.mlp_hc.up.w.as<bf16>();
  hm.inj = f.inj_m;
  hm.dbg_xn = tap_ ? f.xn_dbg : nullptr;
  hm.dbg_lowrank = tap_ ? f.low_dbg : nullptr;
  hc_down(hm, s);
  hc_up_mix(hm, s);
  ftap(P + "mlp_hc.xn", f.xn_dbg, "bf16", {1, H4});
  ftap(P + "mlp_hc.lowrank", f.low_dbg, "bf16", {1, LOWRANK});
  ftap(P + "mlp_hc.block_input", f.bi, "bf16", {1, H});
  ftap(P + "mlp_hc.inj_logits", f.inj_m, "bf16", {1, S});
  override_("mlp_hc.block_input", f.bi, H);
  override_("mlp_hc.inj_logits", f.inj_m, S);
  const MoeW& m = lw.moe;
  GemvParams r{};
  r.K = 2048;
  r.x = f.bi;
  r.nseg = 2;
  r.seg[0] = mkseg(m.router, EPI_STORE, f.rlog);
  r.seg[1] = mkseg(m.shared_gate, EPI_STORE, f.rlog + NE);
  finish(r);
  gemv(r, s);
  ftap(T3 + ".router_logits", f.rlog, "bf16", {1, NE});
  moe_topk(f.rlog, f.ids, f.wts, s);
  ftap(T3 + ".router_topk_ids", f.ids, "i32", {1, TOPK});
  ftap(T3 + ".router_topk_weights", f.wts, "f32", {1, TOPK});
  MoeFastArgs ma{};
  ma.bi = f.bi;
  ma.rlog = f.rlog;
  ma.ids = f.ids;
  ma.wts = f.wts;
  ma.w13 = m.w13.as<uint8_t>();
  ma.s13 = m.s13.as<uint8_t>();
  ma.w2 = m.w2.as<uint8_t>();
  ma.s2 = m.s2.as<uint8_t>();
  ma.qs = f.qs[L].as<float>();
  ma.shg_w = m.sh_gate.w.as<bf16>();
  ma.shu_w = m.sh_up.w.as<bf16>();
  ma.shd_w = m.sh_down.w.as<bf16>();
  ma.hq = f.hq;
  ma.Xm = f.Xm;
  ma.inj = f.inj_m;
  ma.Xout = Xout;
  ma.moe_out = tap_ ? f.moe_out : nullptr;
  ma.dbg_shared = tap_ ? f.sh_dbg : nullptr;
  ma.dbg_routed = tap_ ? f.rt_dbg : nullptr;
  moe_gate_up(ma, s);
  moe_down_combine(ma, s);
  ftap(T3 + ".moe.routed", f.rt_dbg, "bf16", {1, H});
  ftap(T3 + ".moe.shared_raw", f.sh_dbg, "bf16", {1, H});
  ftap(T3 + ".moe.shared_gate_logit", f.rlog + NE, "bf16", {1, 1});
  ftap(P + "moe.out", f.moe_out, "bf16", {1, H});
  ftap(P + "post_state", Xout, "bf16", {1, H4});
}

// SH2: the T = 1 step graph (screened lm_head when scr_cur_, else today's), captured on first use / after a key change. Not executed while capturing.
bool Engine::fast_head_dump() {
  static const bool d = std::getenv("DGXI_HEAD_DUMP") != nullptr;
  return d;
}
cudaGraphExec_t Engine::fast_graph_exec() {
  FastCtx& f = *fast_;
  cudaGraphExec_t& ge = scr_cur_ ? f.gexec_s : f.gexec;
  bool& kp = scr_cur_ ? f.gs_pdl_key : f.g_pdl_key;
  bool& kf = scr_cur_ ? f.gs_fp8_key : f.g_fp8_key;
  if (!ge || kp != f.pdl || kf != kv_fp8_) {
    CUDA_CHECK(cudaStreamSynchronize(f.s));
    if (ge) cudaGraphExecDestroy(ge);
    ge = nullptr;
    // capture on a scratch pass: the captured launches are not executed, so no state moves
    cudaGraph_t g;
    CUDA_CHECK(cudaStreamBeginCapture(f.s, cudaStreamCaptureModeThreadLocal));
    try {  // review 2 (C3): a failed capture must not leave the stream in capture mode
      fast_launch_step();
    } catch (...) {
      cudaStreamEndCapture(f.s, &g);
      throw;
    }
    CUDA_CHECK(cudaStreamEndCapture(f.s, &g));
    { const cudaError_t ie_ = cudaGraphInstantiate(&ge, g, 0); if (ie_ != cudaSuccess) { cudaGraphDestroy(g); CUDA_CHECK(ie_); } }  // review 3 (q10 H12): no leaked cudaGraph_t
    cudaGraphDestroy(g);
    kp = f.pdl;
    kf = kv_fp8_;
  }
  return ge;
}

void Engine::fast_launch_step() {
  FastCtx& f = *fast_;
  cudaStream_t s = f.s;
  embed_tok(w_.embed.as<bf16>(), f.ctl, f.X0, s);
  bf16* cur = f.X0;
  bf16* nxt = f.X1;
  for (int L = 0; L < c_.n_layers; ++L) {
    if (L == c_.ple_layer) fast_launch_ple(cur);
    fast_launch_layer(L, cur, nxt);
    std::swap(cur, nxt);
  }
  HcFastArgs hf{};
  hf.X = cur;
  hf.norm_w = w_.final_hc.norm_w.as<float>();
  hf.eps = c_.eps;
  hf.down = w_.final_hc.down.w.as<bf16>();
  hf.inject = nullptr;
  hf.up = w_.final_hc.up.w.as<bf16>();
  hf.part = f.part;
  hf.rr = f.rr;
  hf.bi = f.bi;
  hf.inj = nullptr;
  hc_down(hf, s);
  hc_up_mix(hf, s);
  if (scr_cur_) {  // SH2: screened lm_head (the graph with it is f.gexec_s)
    const int nblk = scr_step_t1(s);
    step_end(f.am_val, f.am_idx, nblk, f.ctl, f.out_tok, s);
    return;
  }
  GemvParams g{};
  g.K = 2048;
  g.x = f.bi;
  g.nseg = 1;
  g.seg[0] = mkseg(w_.lm_head, EPI_ARGMAX, f.logits);
  finish(g);
  g.am_val = f.am_val;
  g.am_idx = f.am_idx;
  const int nblk = gemv(g, s);
  step_end(f.am_val, f.am_idx, nblk, f.ctl, f.out_tok, s);
}

// --------------------------------------------------------------------------------------------------------- drivers
namespace {
void to_host_ctl(Engine*, int) {}
}  // namespace

int64_t Engine::fast_step(int64_t tok, bool graph, std::vector<uint16_t>* logits) {
  if (!fast_ || fast_->ck_pos != pos_) throw std::runtime_error("q4m fast_step: call fast_begin after reference steps / reset");
  if (pos_ + 1 > live_cap()) throw std::runtime_error("q4m fast_step: max_seq exceeded");
  FastCtx& f = *fast_;
  CUDA_CHECK(cudaDeviceSynchronize());
  FastCtl h{};
  h.tok = (int32_t)tok;
  h.pos = pos_;
  h.pad = vis_rope_off();  // phase V: rope position = row + offset (0 for text)
  h.step = 0;
  h.ple_ctx[0] = ple_ctx_[0];
  h.ple_ctx[1] = ple_ctx_[1];
  if (ple_) ple_stage_t1(tok, ple_ctx_);  // PLE offload: this step's 16 rows (the host knows the token and the context)
  CUDA_CHECK(cudaMemcpyAsync(f.ctl, &h, sizeof h, cudaMemcpyHostToDevice, f.s));
  // SH2: with the screening head ready, the step without logits for the host (and without the dump hook / taps) runs the screened lm_head: its own graph
  ScrScope scr_scope_(scr_cur_, scr_ready_ && !logits && !tap_ && !fast_head_dump());
  if (graph && !tap_) {
    CUDA_CHECK(cudaGraphLaunch(fast_graph_exec(), f.s));
  } else {
    fast_launch_step();
  }
  if (ple_) ple_t1_post_launch();  // PLE offload: shadow compare, the staged-row flag rides along with the sync below
  FastCtl o{};
  CUDA_CHECK(cudaMemcpyAsync(&o, f.ctl, sizeof o, cudaMemcpyDeviceToHost, f.s));
  if (logits) {
    logits->resize(VOCAB);
    CUDA_CHECK(cudaMemcpyAsync(logits->data(), f.logits, (size_t)VOCAB * 2, cudaMemcpyDeviceToHost, f.s));
  }
  CUDA_CHECK(cudaStreamSynchronize(f.s));
  {  // screen-head study (docs/qwen4_screen_head_plan.md): DGXI_HEAD_DUMP=<file> appends one record per step, the lm_head input f.bi
     // (H bf16) then the step's bf16 logits (V bf16). Unset (the default): nothing happens. Reads only, after the step's synchronisation.
    static const char* hd = std::getenv("DGXI_HEAD_DUMP");
    if (hd && hd[0]) {
      std::vector<uint16_t> rec((size_t)H + VOCAB);
      CUDA_CHECK(cudaMemcpy(rec.data(), f.bi, (size_t)H * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(rec.data() + H, f.logits, (size_t)VOCAB * 2, cudaMemcpyDeviceToHost));
      if (FILE* fp = std::fopen(hd, "ab")) {
        std::fwrite(rec.data(), 2, rec.size(), fp);
        std::fclose(fp);
      }
    }
  }
  if (ple_) ple_consume_check();  // PLE offload: nothing of this step is used (token, logits, position) when a staged-row check failed
  pos_ = o.pos;
  ple_ctx_[0] = o.ple_ctx[0];
  ple_ctx_[1] = o.ple_ctx[1];
  f.ck_pos = pos_;
  for (auto& [L, c] : kv_)
    if (L != c_.n_layers) c.len = pos_;
  return o.tok;
}

std::vector<int64_t> Engine::fast_generate(int64_t tok, int n, bool graph) {
  if (!fast_ || fast_->ck_pos != pos_) throw std::runtime_error("q4m fast_generate: call fast_begin first");
  if (n > 4096 || pos_ + n > live_cap()) throw std::runtime_error("q4m fast_generate: too many steps");
  if (ple_) {  // PLE offload: the rows of a step depend on the token the previous step produced, so the host runs one step at a time (fast_step stages and checks)
    std::vector<int64_t> out;
    int64_t t = tok;
    for (int i = 0; i < n; ++i) {
      t = fast_step(t, graph, nullptr);
      out.push_back(t);
    }
    return out;
  }
  FastCtx& f = *fast_;
  CUDA_CHECK(cudaDeviceSynchronize());
  FastCtl h{};
  h.tok = (int32_t)tok;
  h.pos = pos_;
  h.pad = vis_rope_off();  // phase V: rope position = row + offset (0 for text)
  h.ple_ctx[0] = ple_ctx_[0];
  h.ple_ctx[1] = ple_ctx_[1];
  CUDA_CHECK(cudaMemcpyAsync(f.ctl, &h, sizeof h, cudaMemcpyHostToDevice, f.s));
  ScrScope scr_scope_(scr_cur_, scr_ready_ && !fast_head_dump());  // SH2: the screened lm_head when ready (its own graph)
  if (graph) {
    cudaGraphExec_t ge = fast_graph_exec();
    for (int i = 0; i < n; ++i) CUDA_CHECK(cudaGraphLaunch(ge, f.s));
  } else {
    for (int i = 0; i < n; ++i) fast_launch_step();
  }
  std::vector<int32_t> out(n);
  FastCtl o{};
  CUDA_CHECK(cudaMemcpyAsync(out.data(), f.out_tok, (size_t)n * 4, cudaMemcpyDeviceToHost, f.s));
  CUDA_CHECK(cudaMemcpyAsync(&o, f.ctl, sizeof o, cudaMemcpyDeviceToHost, f.s));
  CUDA_CHECK(cudaStreamSynchronize(f.s));
  pos_ = o.pos;
  ple_ctx_[0] = o.ple_ctx[0];
  ple_ctx_[1] = o.ple_ctx[1];
  f.ck_pos = pos_;
  for (auto& [L, c] : kv_)
    if (L != c_.n_layers) c.len = pos_;
  return std::vector<int64_t>(out.begin(), out.end());
}

std::vector<double> Engine::fast_time(int steps, bool graph) {
  if (!fast_ || fast_->ck_pos != pos_) throw std::runtime_error("q4m fast_time: call fast_begin first");
  if (steps > 4096 || pos_ + steps > live_cap()) throw std::runtime_error("q4m fast_time: too many steps");
  if (w_.ple.staged) throw std::runtime_error("q4m fast_time: not available with ngram_mode 2 (the steps are device-fed; use fast_generate / spec)");
  FastCtx& f = *fast_;
  CUDA_CHECK(cudaDeviceSynchronize());
  FastCtl h{};
  h.tok = 1000;
  h.pos = pos_;
  h.pad = vis_rope_off();  // phase V: rope position = row + offset (0 for text)
  h.ple_ctx[0] = ple_ctx_[0];
  h.ple_ctx[1] = ple_ctx_[1];
  CUDA_CHECK(cudaMemcpyAsync(f.ctl, &h, sizeof h, cudaMemcpyHostToDevice, f.s));
  CUDA_CHECK(cudaStreamSynchronize(f.s));
  ScrScope scr_scope_(scr_cur_, scr_ready_ && !fast_head_dump());  // SH2
  cudaGraphExec_t ge = graph ? fast_graph_exec() : nullptr;
  std::vector<cudaEvent_t> ev(steps + 1);
  for (auto& e : ev) CUDA_CHECK(cudaEventCreate(&e));
  CUDA_CHECK(cudaEventRecord(ev[0], f.s));
  for (int i = 0; i < steps; ++i) {
    if (graph) CUDA_CHECK(cudaGraphLaunch(ge, f.s));
    else fast_launch_step();
    CUDA_CHECK(cudaEventRecord(ev[i + 1], f.s));
  }
  CUDA_CHECK(cudaStreamSynchronize(f.s));
  std::vector<double> ms(steps);
  for (int i = 0; i < steps; ++i) {
    float t;
    CUDA_CHECK(cudaEventElapsedTime(&t, ev[i], ev[i + 1]));
    ms[i] = t;
  }
  for (auto& e : ev) cudaEventDestroy(e);
  FastCtl o{};
  CUDA_CHECK(cudaMemcpy(&o, f.ctl, sizeof o, cudaMemcpyDeviceToHost));
  pos_ = o.pos;
  ple_ctx_[0] = o.ple_ctx[0];
  ple_ctx_[1] = o.ple_ctx[1];
  f.ck_pos = -1;  // the synthetic / timed steps did not extend the compressed keys the reference expects; callers re-begin
  f.ck_pos = pos_;
  for (auto& [L, c] : kv_)
    if (L != c_.n_layers) c.len = pos_;
  return ms;
}

void Engine::fast_synth(int n, uint32_t seed) {
  fast_alloc();
  FastCtx& f = *fast_;
  if (n + 8 > live_cap()) throw std::runtime_error("q4m fast_synth: n too large for max_seq");
  CUDA_CHECK(cudaDeviceSynchronize());
  for (auto& [L, c] : kv_) {
    if (L == c_.n_layers) continue;
    synth_fill(c.kc.ptr, c.vc.ptr, c.raw.as<bf16>(), nullptr, n, kv_fp8_, seed + (uint32_t)L * 7919u, f.s);
  }
  CUDA_CHECK(cudaStreamSynchronize(f.s));
  for (auto& [L, g] : gdn_) {
    CUDA_CHECK(cudaMemset(g.hist.ptr, 0, g.hist.bytes));
    CUDA_CHECK(cudaMemset(g.S.ptr, 0, g.S.bytes));
  }
  CUDA_CHECK(cudaMemset(ple_hist_.ptr, 0, ple_hist_.bytes));
  ple_ctx_[0] = ple_ctx_[1] = c_.eos;
  pos_ = n;
  for (auto& [L, c] : kv_)
    if (L != c_.n_layers) c.len = n;
}

// -------------------------------------------------------------------------------------------- layer seam + snapshots
std::vector<uint16_t> Engine::fast_layer(int L, const std::vector<uint16_t>& Xh, int64_t tok,
                                         const std::map<std::string, std::vector<uint16_t>>& ov) {
  if (!fast_) throw std::runtime_error("q4m fast_layer: call fast_begin first");
  FastCtx& f = *fast_;
  CUDA_CHECK(cudaDeviceSynchronize());
  const LayerW& lw = w_.layers.at(L);
  if (!lw.loaded) throw std::runtime_error("layer not loaded");
  // the compressed keys of this layer must cover [0, pos): rebuild them (cheap) so that the test seam works from any state
  if (lw.is_attn) {
    CUDA_CHECK(cudaDeviceSynchronize());
    vis_ck_build(kv_.at(L).raw.as<bf16>(), pos_ / IDX_G, lw.qsa.ik_norm.as<bf16>(), f.ck.at(L).as<bf16>(), f.s);
  }
  FastCtl h{};
  h.tok = (int32_t)tok;
  h.pos = pos_;
  h.pad = vis_rope_off();  // phase V: rope position = row + offset (0 for text)
  h.ple_ctx[0] = ple_ctx_[0];
  h.ple_ctx[1] = ple_ctx_[1];
  CUDA_CHECK(cudaMemcpyAsync(f.ctl, &h, sizeof h, cudaMemcpyHostToDevice, f.s));
  CUDA_CHECK(cudaMemcpyAsync(f.X0, Xh.data(), H4 * 2, cudaMemcpyHostToDevice, f.s));
  f.ov = ov;
  if (ple_ && L == c_.ple_layer) ple_stage_t1(tok, ple_ctx_);  // PLE offload
  if (L == c_.ple_layer) fast_launch_ple(f.X0);
  fast_launch_layer(L, f.X0, f.X1);
  std::vector<uint16_t> out(H4);
  CUDA_CHECK(cudaMemcpyAsync(out.data(), f.X1, H4 * 2, cudaMemcpyDeviceToHost, f.s));
  CUDA_CHECK(cudaStreamSynchronize(f.s));
  if (ple_ && L == c_.ple_layer) ple_check_now();  // PLE offload
  f.ov.clear();
  if (lw.is_attn) kv_.at(L).len = pos_ + 1;
  return out;
}

void Engine::snapshot() {
  if (ple_) ple_check_now();  // PLE offload (review F1): no snapshot is taken from state computed with an unchecked staged row
  fast_alloc();
  FastCtx& f = *fast_;
  CUDA_CHECK(cudaDeviceSynchronize());
  for (auto& [L, g] : gdn_) {
    if (!f.snap_hist.count(L)) {
      f.snap_hist[L] = DeviceBuffer::alloc(g.hist.bytes);
      f.snap_S[L] = DeviceBuffer::alloc(g.S.bytes);
    }
    CUDA_CHECK(cudaMemcpy(f.snap_hist[L].ptr, g.hist.ptr, g.hist.bytes, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(f.snap_S[L].ptr, g.S.ptr, g.S.bytes, cudaMemcpyDeviceToDevice));
  }
  if (!f.snap_ple.ptr) f.snap_ple = DeviceBuffer::alloc(ple_hist_.bytes);
  CUDA_CHECK(cudaMemcpy(f.snap_ple.ptr, ple_hist_.ptr, ple_hist_.bytes, cudaMemcpyDeviceToDevice));
  f.snap_pos = pos_;
  f.snap_ctx[0] = ple_ctx_[0];
  f.snap_ctx[1] = ple_ctx_[1];
  f.snap_len.clear();
  for (auto& [L, c] : kv_) f.snap_len[L] = c.len;
}

void Engine::restore(int L) {
  if (!fast_) throw std::runtime_error("q4m restore: no snapshot");
  FastCtx& f = *fast_;
  CUDA_CHECK(cudaDeviceSynchronize());
  for (auto& [l, g] : gdn_) {
    if (L >= 0 && l != L) continue;
    CUDA_CHECK(cudaMemcpy(g.hist.ptr, f.snap_hist.at(l).ptr, g.hist.bytes, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(g.S.ptr, f.snap_S.at(l).ptr, g.S.bytes, cudaMemcpyDeviceToDevice));
  }
  if (L < 0 || L == c_.ple_layer) CUDA_CHECK(cudaMemcpy(ple_hist_.ptr, f.snap_ple.ptr, ple_hist_.bytes, cudaMemcpyDeviceToDevice));
  if (L < 0) {
    pos_ = f.snap_pos;
    ple_ctx_[0] = f.snap_ctx[0];
    ple_ctx_[1] = f.snap_ctx[1];
    for (auto& [l, c] : kv_) c.len = f.snap_len.at(l);
  } else if (kv_.count(L)) {
    kv_.at(L).len = f.snap_len.at(L);
  }
}

// --------------------------------------------------------------------------------------------------------- kernel bench
std::map<std::string, double> Engine::fast_kbench(const std::string& which, int iters, int pos) {
  fast_alloc();
  FastCtx& f = *fast_;
  cudaStream_t s = f.s;
  if (!f.flush.ptr) f.flush = DeviceBuffer::alloc((size_t)512 << 20);
  CUDA_CHECK(cudaDeviceSynchronize());
  // deterministic non-trivial activations: the block input and the residual stream
  {
    std::mt19937 rng(7);
    std::vector<uint16_t> h(H4 + 8);
    for (auto& v : h) {
      const float x = ((int)(rng() & 0xffff) - 32768) / 32768.f * 2.f;
      uint32_t u;
      std::memcpy(&u, &x, 4);
      v = (uint16_t)(u >> 16);
    }
    CUDA_CHECK(cudaMemcpy(f.X0, h.data(), H4 * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(f.X1, h.data(), H4 * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(f.Xm, h.data(), H4 * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(f.bi, h.data(), H * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(f.core, h.data(), 4096 * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(f.z, h.data(), 4096 * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(f.ao, h.data(), 4096 * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(f.inj_a, h.data(), 8, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(f.inj_m, h.data(), 8, cudaMemcpyHostToDevice));
  }
  int Lg = -1, Lq = -1;
  for (int L = 0; L < c_.n_layers; ++L) {
    if (!w_.layers[L].loaded) continue;
    if (!w_.layers[L].is_attn && Lg < 0) Lg = L;
    if (w_.layers[L].is_attn && Lq < 0) Lq = L;
  }
  const LayerW& lg = w_.layers.at(Lg < 0 ? 0 : Lg);
  const LayerW* lqp = Lq >= 0 ? &w_.layers[Lq] : nullptr;
  std::function<void()> launch, pre = [] {};
  double bytes = 0;
  GemvParams gp{};
  MoeFastArgs ma{};
  HcFastArgs hc{};
  std::vector<int32_t> hid(8);
  std::mt19937 rng(11);
  if (which == "gdn_gemv") {
    const GdnW& g = lg.gdn;
    gp.K = 2048;
    gp.x = f.bi;
    gp.nseg = 4;
    gp.seg[0] = mkseg(g.qkv, EPI_GDNCONV, f.qkv);
    gp.seg[1] = mkseg(g.z, EPI_STORE, f.z);
    gp.seg[2] = mkseg(g.b, EPI_STORE, f.ba);
    gp.seg[3] = mkseg(g.a, EPI_STORE, f.ba + 32);
    finish(gp);
    gp.conv_w = g.conv_w.as<bf16>();
    gp.conv_state = gdn_.at(Lg).hist.as<bf16>();
    gp.conv_out = f.conv_out;
    bytes = (double)8192 * (2048 + 64) + 4096 * (2048 + 64) + 64.0 * 4096;
    launch = [&] { gemv(gp, s); };
  } else if (which == "gdn_out") {
    gp.K = 4096;
    gp.x = f.core;
    gp.pro = PRO_GDNNORM;
    gp.z = f.z;
    gp.gnorm_w = lg.gdn.norm_w.as<bf16>();
    gp.eps = c_.eps;
    gp.nseg = 1;
    gp.seg[0] = mkseg(lg.gdn.out, EPI_COMBINE, f.attn_out);
    finish(gp);
    gp.Xres = f.X0;
    gp.inj = f.inj_a;
    gp.Xout = f.Xm;
    bytes = (double)2048 * (4096 + 128);
    launch = [&] { gemv(gp, s); };
  } else if (which == "qsa_gemv" && lqp) {
    const QsaW& q = lqp->qsa;
    gp.K = 2048;
    gp.x = f.bi;
    gp.nseg = 4;
    gp.seg[0] = mkseg(q.q, EPI_STORE, f.qg);
    gp.seg[1] = mkseg(q.k, EPI_STORE, f.kk);
    gp.seg[2] = mkseg(q.v, EPI_STORE, f.vv);
    gp.seg[3] = mkseg(q.idx, EPI_STORE, f.iq);
    finish(gp);
    bytes = (double)(8192 + 1024) * (2048 + 64) + 640.0 * 4096;
    launch = [&] { gemv(gp, s); };
  } else if (which == "qsa_o" && lqp) {
    gp.K = 4096;
    gp.x = f.ao;
    gp.nseg = 1;
    gp.seg[0] = mkseg(lqp->qsa.o, EPI_COMBINE, f.attn_out);
    finish(gp);
    gp.Xres = f.X0;
    gp.inj = f.inj_a;
    gp.Xout = f.Xm;
    bytes = (double)2048 * (4096 + 128);
    launch = [&] { gemv(gp, s); };
  } else if (which == "router") {
    gp.K = 2048;
    gp.x = f.bi;
    gp.nseg = 2;
    gp.seg[0] = mkseg(lg.moe.router, EPI_STORE, f.rlog);
    gp.seg[1] = mkseg(lg.moe.shared_gate, EPI_STORE, f.rlog + NE);
    finish(gp);
    bytes = 257.0 * 4096;
    launch = [&] { gemv(gp, s); };
  } else if (which == "ple_kv") {
    gp.K = 2048;
    gp.x = f.ple_rows;
    gp.nseg = 2;
    gp.seg[0] = mkseg(w_.ple.key, EPI_STORE, f.ple_key);
    gp.seg[1] = mkseg(w_.ple.value, EPI_STORE, f.ple_val);
    finish(gp);
    bytes = (8192.0 + 2048.0) * 4096;
    launch = [&] { gemv(gp, s); };
  } else if (which == "lm_head") {
    gp.K = 2048;
    gp.x = f.bi;
    gp.nseg = 1;
    gp.seg[0] = mkseg(w_.lm_head, EPI_ARGMAX, f.logits);
    finish(gp);
    gp.am_val = f.am_val;
    gp.am_idx = f.am_idx;
    bytes = (double)VOCAB * 4096;
    launch = [&] { gemv(gp, s); };
  } else if (which == "hc_down" || which == "hc_up" || which == "hc_pair") {
    hc.X = f.X0;
    hc.norm_w = lg.attn_hc.norm_w.as<float>();
    hc.eps = c_.eps;
    hc.down = lg.attn_hc.down.w.as<bf16>();
    hc.inject = lg.attn_hc.inject.w.as<bf16>();
    hc.up = lg.attn_hc.up.w.as<bf16>();
    hc.part = f.part;
    hc.rr = f.rr;
    hc.bi = f.bi;
    hc.inj = f.inj_a;
    if (which == "hc_down") {
      bytes = 260.0 * 8192 * 2;
      launch = [&] { hc_down(hc, s); };
    } else if (which == "hc_up") {
      bytes = 8192.0 * 256 * 2;
      launch = [&] { hc_up_mix(hc, s); };
    } else {
      bytes = 260.0 * 8192 * 2 + 8192.0 * 256 * 2;
      launch = [&] {
        hc_down(hc, s);
        hc_up_mix(hc, s);
      };
    }
  } else if (which == "moe_gate_up" || which == "moe_down" || which == "moe_pair" || which == "moe_topk") {
    const MoeW& m = lg.moe;
    ma.bi = f.bi;
    ma.rlog = f.rlog;
    ma.ids = f.ids;
    ma.wts = f.wts;
    ma.w13 = m.w13.as<uint8_t>();
    ma.s13 = m.s13.as<uint8_t>();
    ma.w2 = m.w2.as<uint8_t>();
    ma.s2 = m.s2.as<uint8_t>();
    ma.qs = f.qs[Lg < 0 ? 0 : Lg].as<float>();
    ma.shg_w = m.sh_gate.w.as<bf16>();
    ma.shu_w = m.sh_up.w.as<bf16>();
    ma.shd_w = m.sh_down.w.as<bf16>();
    ma.hq = f.hq;
    ma.Xm = f.Xm;
    ma.inj = f.inj_m;
    ma.Xout = f.X1;
    // random distinct experts every iteration (cold)
    pre = [&] {
      std::vector<int> all(NE);
      for (int i = 0; i < NE; ++i) all[i] = i;
      std::shuffle(all.begin(), all.end(), rng);
      std::sort(all.begin(), all.begin() + 8);
      for (int i = 0; i < 8; ++i) hid[i] = all[i];
      float w8[8];
      for (int i = 0; i < 8; ++i) w8[i] = 0.125f;
      CUDA_CHECK(cudaMemcpy(f.ids, hid.data(), 32, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(f.wts, w8, 32, cudaMemcpyHostToDevice));
    };
    pre();
    moe_gate_up(ma, s);  // realistic hq for the down kernel (and a warm-up of both)
    CUDA_CHECK(cudaStreamSynchronize(s));
    if (which == "moe_gate_up") {
      bytes = 8.0 * (1024.0 * 1024 + 1024 * 128) + 2.0 * 512 * 4096;
      launch = [&] { moe_gate_up(ma, s); };
    } else if (which == "moe_down") {
      bytes = 8.0 * 2048 * (256 + 32) + 2048.0 * 1024;
      launch = [&] { moe_down_combine(ma, s); };
    } else if (which == "moe_topk") {
      bytes = 512;
      launch = [&] { moe_topk(f.rlog, f.ids, f.wts, s); };
    } else {
      bytes = 8.0 * (1024.0 * 1024 + 1024 * 128) + 2.0 * 512 * 4096 + 8.0 * 2048 * (256 + 32) + 2048.0 * 1024;
      launch = [&] {
        moe_gate_up(ma, s);
        moe_down_combine(ma, s);
      };
    }
  } else if (which == "gdn_step") {
    GdnStepArgs ga{f.conv_out, f.ba, f.ba + 32, lg.gdn.A_log.as<float>(), lg.gdn.dt_bias.as<float>(), gdn_.at(Lg).S.as<float>(), f.core};
    bytes = 32.0 * 128 * 128 * 4 * 2;
    launch = [&, ga] { gdn_step(ga, s); };
  } else if ((which == "select" || which == "attn" || which == "attn_prep") && lqp) {
    FastCtl h{};
    h.pos = pos;
    h.ple_ctx[0] = h.ple_ctx[1] = c_.eos;
    CUDA_CHECK(cudaMemcpy(f.ctl, &h, sizeof h, cudaMemcpyHostToDevice));
    const QsaW& q = lqp->qsa;
    AttnCache& c = kv_.at(Lq);
    const int nb = pos / IDX_G;
    ck_build(c.raw.as<bf16>(), nb, q.ik_norm.as<bf16>(), f.ck.at(Lq).as<bf16>(), s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    SelArgs sa{f.ctl, f.iqq, f.ck.at(Lq).as<bf16>(), f.sel, cfg_.max_seq, f.sel_ws.as<float>()};  // LX: ws
    AttnArgs aa{};
    aa.q = f.qn;
    aa.gate = f.gate;
    aa.kc = c.kc.ptr;
    aa.vc = c.vc.ptr;
    aa.sel = f.sel;
    aa.part = f.attn_part;
    aa.fp8 = kv_fp8_;
    aa.scale = (float)(0.0625 * (kv_fp8_ ? (double)q.k_scale : 1.0));
    aa.vs = kv_fp8_ ? q.v_scale : 1.0f;
    aa.ao = f.ao;
    AttnPrepArgs ap{};
    ap.ctl = f.ctl;
    ap.qg = f.qg;
    ap.k = f.kk;
    ap.v = f.vv;
    ap.iq = f.iq;
    ap.q_norm = q.q_norm.as<bf16>();
    ap.k_norm = q.k_norm.as<bf16>();
    ap.iq_norm = q.iq_norm.as<bf16>();
    ap.ik_norm = q.ik_norm.as<bf16>();
    ap.qn = f.qn;
    ap.gate = f.gate;
    ap.iqq = f.iqq;
    ap.kc = c.kc.ptr;
    ap.vc = c.vc.ptr;
    ap.raw = c.raw.as<bf16>();
    ap.ck = f.ck.at(Lq).as<bf16>();
    ap.fp8 = kv_fp8_;
    ap.ks = q.k_scale;
    ap.vs = q.v_scale;
    // inputs for the selection / attention at this position: run the prep once so q / iqq are real
    std::vector<uint16_t> hh(1024, 0x3c00);
    CUDA_CHECK(cudaMemcpy(f.qg, hh.data(), 2048, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(f.kk, hh.data(), 1024, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(f.vv, hh.data(), 1024, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(f.iq, hh.data(), 1280, cudaMemcpyHostToDevice));
    attn_prep(ap, s);
    qsa_select(sa, s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    int32_t cnt = 0;
    CUDA_CHECK(cudaMemcpy(&cnt, f.sel + 2051, 4, cudaMemcpyDeviceToHost));
    const double kvb = kv_fp8_ ? 1.0 : 2.0;
    if (which == "select") {
      bytes = (nb <= 512) ? 0.0 : (double)nb * 256;
      launch = [&, sa] { qsa_select(sa, s); };
    } else if (which == "attn") {
      bytes = (double)cnt * 2 * 256 * kvb * 2;  // K and V of the selected keys, both kv heads
      launch = [&, aa] { attn_decode(aa, s); };
    } else {
      bytes = 1;
      launch = [&, ap] { attn_prep(ap, s); };
    }
    f.ck_pos = -1;
    CUDA_CHECK(cudaStreamSynchronize(s));
    ma.qs = nullptr;
    (void)hh;
    if (which == "select" || which == "attn") bytes = std::max(bytes, 1.0);
    // the kernel under test is launched below
    std::map<std::string, double> r0;
    r0["count"] = cnt;
    // fallthrough to timing with the same harness
    std::vector<double> ts;
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    for (int it = 0; it < iters + 3; ++it) {
      l2_flush_read(f.flush.ptr, f.flush.bytes, f.sink, s);
      CUDA_CHECK(cudaEventRecord(e0, s));
      launch();
      CUDA_CHECK(cudaEventRecord(e1, s));
      CUDA_CHECK(cudaEventSynchronize(e1));
      float t;
      CUDA_CHECK(cudaEventElapsedTime(&t, e0, e1));
      if (it >= 3) ts.push_back(t * 1000.0);
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    std::sort(ts.begin(), ts.end());
    r0["us"] = ts[ts.size() / 2];
    r0["bytes"] = bytes;
    r0["gbs"] = bytes / (ts[ts.size() / 2] * 1e-6) / 1e9;
    return r0;
  } else {
    throw std::runtime_error("q4m fast_kbench: unknown kernel " + which);
  }
  std::vector<double> ts;
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  for (int it = 0; it < iters + 3; ++it) {
    pre();
    l2_flush_read(f.flush.ptr, f.flush.bytes, f.sink, s);
    CUDA_CHECK(cudaEventRecord(e0, s));
    launch();
    CUDA_CHECK(cudaEventRecord(e1, s));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float t;
    CUDA_CHECK(cudaEventElapsedTime(&t, e0, e1));
    if (it >= 3) ts.push_back(t * 1000.0);
  }
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  std::sort(ts.begin(), ts.end());
  std::map<std::string, double> r;
  r["us"] = ts[ts.size() / 2];
  r["us_min"] = ts.front();
  r["bytes"] = bytes;
  r["gbs"] = bytes / (ts[ts.size() / 2] * 1e-6) / 1e9;
  return r;
}

}  // namespace q4m
