// SH2 host launchers (included by spec_gemv.cu inside namespace q4m, after the anonymous namespace that holds the kernels; see screen_head_k.inc).

namespace {
template <int T>
int scr_nb() {
  const size_t smem = (size_t)T * (2048 * 2 + 64 * 4);
  static int nb = 0;
  if (!nb) {
    if (smem > 48 * 1024) cudaFuncSetAttribute(scr_screen_kernel<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, scr_screen_kernel<T>, 256, smem) != cudaSuccess || nb < 1) {
      cudaGetLastError();
      nb = 1;
    }
  }
  return nb;
}
template <int T>
void scr_screen_t(const ScrArgs& a, cudaStream_t s) {
  const size_t smem = (size_t)T * (2048 * 2 + 64 * 4);
  const int nb = scr_nb<T>();
  const int warps = nb * num_sms() * 8;
  const int per_warp = std::max(1, (a.V + warps - 1) / warps);
  const int blocks = (a.V + 8 * per_warp - 1) / (8 * per_warp);
  launch_pdl(scr_screen_kernel<T>, dim3(blocks), dim3(256), smem, s, a);
}
}  // namespace

void scr_warm_rows() { scr_nb<1>(); scr_nb<2>(); scr_nb<3>(); scr_nb<4>(); scr_nb<5>(); scr_nb<6>(); scr_nb<7>(); scr_nb<8>(); scr_nb<9>(); scr_nb<10>(); scr_nb<11>(); scr_nb<12>(); scr_nb<13>(); scr_nb<14>(); scr_nb<15>(); scr_nb<16>(); }

void scr_quantize(const bf16* w16, int V, int8_t* w8, uint8_t* sc8, unsigned long long* bad, cudaStream_t s) {
  const size_t warps = (size_t)V * 64;
  scr_quant_kernel<<<(unsigned)((warps * 32 + 255) / 256), 256, 0, s>>>(w16, V, w8, sc8, bad);
}

void scr_screen(const ScrArgs& a, cudaStream_t s) {
  switch (a.T) {
    case 1: return scr_screen_t<1>(a, s);
    case 2: return scr_screen_t<2>(a, s);
    case 3: return scr_screen_t<3>(a, s);
    case 4: return scr_screen_t<4>(a, s);
    case 5: return scr_screen_t<5>(a, s);
    case 6: return scr_screen_t<6>(a, s);
    case 7: return scr_screen_t<7>(a, s);
    case 8: return scr_screen_t<8>(a, s);
    case 9: return scr_screen_t<9>(a, s);
    case 10: return scr_screen_t<10>(a, s);
    case 11: return scr_screen_t<11>(a, s);
    case 12: return scr_screen_t<12>(a, s);
    case 13: return scr_screen_t<13>(a, s);
    case 14: return scr_screen_t<14>(a, s);
    case 15: return scr_screen_t<15>(a, s);
    case 16: return scr_screen_t<16>(a, s);
  }
  throw std::runtime_error("scr_screen: T must be 1..16");
}

void scr_select(const ScrArgs& a, cudaStream_t s) {
  const dim3 grid(SCR_G, a.T);
  launch_pdl(scr_kc1, grid, dim3(256), 0, s, a);
  launch_pdl(scr_kc2, grid, dim3(256), 0, s, a);
  launch_pdl(scr_kc3, grid, dim3(256), 0, s, a);
}

void scr_recompute(const ScrArgs& a, cudaStream_t s) {
  if (tc_rows_on() && tc_try_scr_recompute(a, s)) return;  // TC1
  const size_t smem = (size_t)a.T * (2048 + 2048 / 32 * 8) * sizeof(bf16);
  launch_pdl(scr_recompute_kernel, dim3(SCR_G), dim3(256), smem, s, a);
}

void scr_check(const ScrArgs& a, cudaStream_t s) { launch_pdl(scr_check_kernel, dim3(SCR_G, a.T), dim3(256), 0, s, a); }

void scr_warm() {
  num_sms();
  scr_nb<1>();
  scr_nb<2>();
  scr_nb<3>();
  scr_nb<4>();
  scr_nb<5>();
  scr_nb<6>();
  scr_nb<7>();
  scr_nb<8>();
  scr_warm_rows();  // review 4 (H7): T = 9..16 too, outside any stream capture
  // review 4 (H7): the recompute kernel of T >= 10 rows needs more than the default 48 KB of dynamic shared memory
  cudaFuncSetAttribute(scr_recompute_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 16 * (2048 + 2048 / 32 * 8) * (int)sizeof(bf16));
  cudaGetLastError();
  rgemv_warm();
}
