#pragma once
// TC1 hooks for the existing launchers: with DGXI_TC_ROWS=1 a call whose weights are registered main-model weights runs on the TC kernels
// (tc_rows.cu); the hook returns false otherwise and the launcher continues with its own kernel.
#include "engine_q4m/screen_head.hpp"
#include "engine_q4m/spec.hpp"
#include "engine_q4m/tc_rows.hpp"

namespace q4m {
bool tc_try_gemv(const GemvParams&, cudaStream_t, int* blocks);
bool tc_try_rgemv(const RGemvParams&, cudaStream_t, int* blocks);
bool tc_try_hc_down(const HcFastArgs&, cudaStream_t);
bool tc_try_hc_up(const HcFastArgs&, cudaStream_t);
bool tc_try_rhc_down(const RHcArgs&, cudaStream_t);
bool tc_try_rhc_up(const RHcArgs&, cudaStream_t);
bool tc_try_moe_gate_up(const MoeFastArgs&, cudaStream_t);
bool tc_try_moe_down(const MoeFastArgs&, cudaStream_t);
bool tc_try_rmoe_gate_up(const RMoeArgs&, cudaStream_t);
bool tc_try_rmoe_down(const RMoeArgs&, cudaStream_t);
bool tc_try_scr_recompute(const ScrArgs&, cudaStream_t);  // SH2 K-R with the TC lm_head arithmetic
}  // namespace q4m
