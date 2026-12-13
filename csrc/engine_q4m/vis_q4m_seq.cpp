// Phase V: the text model's side of an image prompt (docs/qwen4_vision_plan.md): per-slot mRoPE positions, embedding injection, compressed-key
// builds and the Q2 reference rope with 3D positions. The position rule is vLLM's Qwen3VLForConditionalGeneration._get_mrope_input_positions
// (third_party/ref_qwen4/vllm_image/vision/vllm/model_executor/models/qwen3_vl.py:2682).
#include <algorithm>
#include <stdexcept>
#include <string>

#include "engine_q4m/engine.hpp"
#include "engine_q4m/fast.hpp"
#include "engine_q4m/vis_q4m.hpp"

namespace q4m {

void Engine::vis_seq_clear() {
  VisSeq& V = vseq_[vslot()];
  if (!V.on() && V.off == 0) return;
  CUDA_CHECK(cudaDeviceSynchronize());  // no kernel may still read the tables
  V = VisSeq();
}

void Engine::vis_seq_set(const std::vector<SeqImage>& imgs, int T) {
  if (imgs.empty()) {
    vis_seq_clear();
    return;
  }
  auto bad = [](const std::string& m) { throw std::runtime_error("images: " + m); };
  constexpr int kTail = 4;  // text rows required after the last image: a compressed-key group completed by a decode row starts at row >= T - 3, which must be text
  int prev_end = 0;
  for (const SeqImage& im : imgs) {
    if (im.gh < 1 || im.gw < 1) bad("empty grid");
    const long n = (long)im.gh * im.gw;
    if (im.offset < prev_end) bad("images overlap or are out of order");
    if (im.offset + n > (long)T - kTail) bad("an image needs at least 4 prompt tokens after it");
    if (im.feat && im.feat->bytes < (size_t)n * H * 2) bad("feature buffer too small");
    prev_end = im.offset + (int)n;
  }
  std::vector<int32_t> p3((size_t)T * 3);
  int st = 0, st_idx = 0;
  auto text = [&](int upto) {
    for (int r = st; r < upto; ++r) {
      const int p = st_idx + (r - st);
      p3[(size_t)r * 3] = p3[(size_t)r * 3 + 1] = p3[(size_t)r * 3 + 2] = p;
    }
    st_idx += upto - st;
    st = upto;
  };
  for (const SeqImage& im : imgs) {
    text(im.offset);
    for (int r = 0; r < im.gh; ++r)
      for (int c = 0; c < im.gw; ++c) {
        const size_t row = (size_t)im.offset + (size_t)r * im.gw + c;
        p3[row * 3] = st_idx;
        p3[row * 3 + 1] = st_idx + r;
        p3[row * 3 + 2] = st_idx + c;
      }
    st_idx += std::max(im.gh, im.gw);
    st = im.offset + im.gh * im.gw;
  }
  text(T);
  CUDA_CHECK(cudaDeviceSynchronize());
  VisSeq& V = vseq_[vslot()];
  V = VisSeq();  // off until every buffer below exists (review 4 C5: a failed allocation must not leave a sequence that is on with null device pointers)
  VisSeq nv;
  nv.T = T;
  nv.off = st_idx - T;  // rope position of a row after the prompt = row + off (vLLM's mrope_position_delta)
  nv.imgs = imgs;
  nv.p3 = DeviceBuffer::alloc(p3.size() * 4);
  nv.cs = DeviceBuffer::alloc((size_t)T * 64 * 4);
  CUDA_CHECK(cudaMemcpy(nv.p3.ptr, p3.data(), p3.size() * 4, cudaMemcpyHostToDevice));
  vis_rope_table3(nv.p3.as<int32_t>(), T, nv.cs.as<float>(), 0);
  CUDA_CHECK(cudaStreamSynchronize(0));
  nv.host_p3 = std::move(p3);
  V = std::move(nv);
}

void Engine::vis_inject(bf16* X, int row0, int n, cudaStream_t s) {
  const VisSeq& V = vseq_[vslot()];
  if (!V.on()) return;
  for (const SeqImage& im : V.imgs) {
    const int a = std::max(row0, im.offset), b = std::min(row0 + n, im.offset + im.gh * im.gw);
    if (a >= b) continue;
    if (!im.feat) throw std::runtime_error("images: no features for an image whose rows are prefilled");
    vis_inject_rows(X + (size_t)(a - row0) * H4, im.feat->as<bf16>() + (size_t)(a - im.offset) * H, b - a, s);
  }
}

void Engine::vis_ck_build(const bf16* raw, int nb, const bf16* ik_norm, bf16* ck, cudaStream_t s) {
  const VisSeq& V = vseq_[vslot()];
  if (!V.on()) ck_build(raw, nb, ik_norm, ck, s);
  else ck_build(raw, nb, ik_norm, ck, s, V.p3.as<int32_t>(), V.T, V.off);
}

void Engine::vis_rope(bf16* x, int T, int heads, long tstride, long hstride, int pos0, int pos_stride) {
  const VisSeq& V = vseq_[vslot()];
  if (!V.on()) rope(x, T, heads, tstride, hstride, pos0, pos_stride);
  else vis_rope3(x, T, heads, tstride, hstride, V.p3.as<int32_t>(), pos0, pos_stride, V.T, V.off);
}

void Engine::vis_slot_move(int src, int dst) {
  if (src < 0 || dst < 0 || src >= kMaxSlots || dst >= kMaxSlots) return;
  vseq_[dst] = std::move(vseq_[src]);
  vseq_[src] = VisSeq();
}

}  // namespace q4m
