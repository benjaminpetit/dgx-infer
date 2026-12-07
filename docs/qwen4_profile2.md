# Qwen4-35B-A3B engine (`csrc/engine_q4m`) with the DFlash2 drafter: Nsight Systems / Nsight Compute profile of the current speculative cycle

Purpose: where the time of one greedy speculative cycle goes now (main `d9d99f5`: S2 DFlash2 block drafter in the q4m engine, FP8 W8A16 drafter weights, 65,536-row ordered draft head, k = 3 = T 4 verify rows; k = 7 = T 8 for the verify table; contexts 128, 8K, 32K), how far each kernel class is from its byte floor, and a ranked list of exact fixes.
Measurement only: no engine code was changed (the driver and report scripts are new files under `tools/q4m_cuda/` on the box, not in the repo). Method as in `docs/qwen4_profile.md` (times from nsys graph runs, bytes / occupancy / stalls from ncu sampled launch windows of the eager cycle).

Box: GX10 (GB10, sm_121a, 48 SMs), image `vllm/vllm-openai:v0.34.0-aarch64`, nsys 2025.3.2, ncu 2025.3.1 (host trees bind-mounted, container as root with `--cap-add SYS_ADMIN`, as in the first profile). Work dir `~/src/dgx-infer-q4m-prof2` (copy of the S2 tree; `csrc/engine_q4m` is md5-identical to `main` d9d99f5, `build/v7` = the S2 build with the review fixes). Every GPU window ran through `tools/q4m_cuda/run_gpu_prof.sh` (flock `/tmp/q4m-gpu.lock`, 60 GiB MemAvailable floor, watchdog on its own container only). `dgxi` on :8000 stayed down; no container I did not create was touched. Prompts: strata128 (168 tokens), strata8k (8,040), `l32k` of the long goldens (32,768 tokens); greedy, `DGXI_SPEC_DRAFTER=dflash`, `DGXI_DFLASH_DIR=~/models/qwen4-dflash2`, draft vocabulary 65,536 ordered rows, bf16 KV, graph + PDL.

## 0. Summary

* **Cycle at k = 3, 128 context: 29.72 ms GPU** (711 launches, 100 % busy inside the graph) + **0.32 ms host gap** (last kernel to first kernel of the next cycle) = 30.04 ms period. Split: verify 25.73 ms (incl. 0.22 ms of tap HC), drafter context step 0.17, accept + GDN replay + commit 0.46 (0.07 when all rows are accepted, 0.65 on a partial accept), drafter query pass 3.46 ms. 8K: 30.64 ms, 32K: 32.39 ms (all of the growth is in the QSA select / attention split kernels). k = 7 (T = 8): 39.15 / 40.34 / 41.32 ms.
* **Byte floor of the same cycle: 24.7 ms at B = 234.0 GB/s** (reference weights, ncu cold bytes of every kernel); the cycle runs at **83 %** of it at T = 4 (verify 85 %, drafter query pass 67 %) and **71 %** at T = 8 (verify 76 %, drafter 47 %). The 5.0 ms gap at T = 4 is spread: MoE 1.4 ms (down 0.9), drafter layers 1.2, GDN 1.1, HC 1.0, QSA 0.3, router / PLE 0.2, accept / replay 0.2.
* **The new dflash kernels, never profiled before, have one real defect: the drafter MLP down GEMV (`df_gemv_fp8_kernel` with the SwiGLU prologue) takes 187 us per layer at 4 rows against a 57 us byte floor (30 % of B, 348 us at 8 rows)**: every one of its 2048 output-row warps recomputes `bf16(silu(g) * u)` for all 6144 k and all rows (50 M `expf` + divides per launch). Hoisting the SwiGLU is bitwise-neutral and is worth 0.58 ms per cycle at k = 3 and 1.3 ms at k = 7 (about +1.8 / +4 tok/s). The drafter head (268.6 MB bf16, 1.07 ms) and the gate/up / qkv / o GEMVs are at their floors (the head at 100 % or a little above: its tail is still in L2 from the previous cycle).
* **Main-model kernels** are as in the first profile after Q10 / SH: `lm_head` 99 % of B, MoE gate/up 95 % (T = 4) / 81 % (T = 8), GDN and QSA in-proj GEMVs 90 %, MoE down 72 % / 70 % (84 us gap per layer at T = 4), HC rows 72 - 78 % (still the 1.38-wave tail: 132 / 128 CTAs, 2 per SM), GDN out_proj / QSA o_proj 70 - 82 %.
* **Long context:** QSA is now one launch per phase for all rows (SH.5 lanes), the per-row launches are gone (4 `attn_prep` launches of 2.5 us stay). What remains is the select kernel (4 CTAs of 1024 threads, one per row, shared-memory bound: 1.3 / 31 / 105 us per layer at 128 / 8K / 32K = 0.01 / 0.31 / 1.05 ms per cycle) and `attn_split` (13 / 55 / 57 us per layer, 49 - 53 % of B): +0.9 ms at 8K and +2.7 ms at 32K over the 128 cycle.
* **Host:** one `cudaGraphLaunch` per cycle (310 us of CPU time for the 711-node graph, which is also the 0.32 ms the GPU waits), one `cudaStreamSynchronize` (29.7 ms, i.e. the whole cycle), one 5 us `cudaMemcpyAsync` (result readback). Nothing else on the host.
* **Ranked exact fixes (section 6):** total about 3.3 ms of 29.7 at k = 3 (29.7 -> 26.4, 86 -> 97 tok/s) at 128 context, about 4.3 ms at 32K; of which 2.4 ms is exact for the drafter proposals too and 0.9 ms (head FP8, attention split) changes the drafter's numerics (output stays exact, acceptance to be re-measured).

## 1. Per-cycle anatomy (nsys, graph + PDL, median of 12 cycles after 2 dropped, `prof/rep/df_pdl_*.txt`)

| ctx | k (T) | GPU cycle ms | verify | drafter ctx step | accept + replay + commit | drafter query pass | gap to next cycle (us) | launches | host call ms | committed / cycle (this run) |
|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 3 (4) | **29.72** | 25.73 | 0.17 | 0.46 | 3.46 | 324 | 711 | 30.05 | 2.79 |
| 128 | 7 (8) | **39.15** | 33.25 | 0.30 | 0.68 | 5.01 | 344 | 755 | 39.47 | 2.93 |
| 8K | 3 (4) | **30.64** | 26.23 | 0.18 | 0.54 | 3.51 | 324 | 711 | 30.96 | 2.29 |
| 8K | 7 (8) | **40.34** | 34.44 | 0.31 | 0.68 | 5.05 | 364 | 755 | 40.69 | 2.79 |
| 32K | 3 (4) | **32.39** | 28.67 | 0.21 | 0.59 | 3.64 | 328 | 711 | 32.76 | 2.79 |
| 32K | 7 (8) | **41.32** | 35.43 | 0.30 | 0.67 | 5.01 | 347 | 755 | 41.66 | 2.57 |

(phases are critical-path shares: end - max(start, latest earlier end), they add up to the GPU cycle; "verify" includes the 5 duplicate tap HC pairs, the drafter's context step is split out; "accept + replay + commit" is `spec_accept`, up to 30 `rgdn_rec` replay launches, `spec_commit`: 0.065 ms when all rows are accepted, 0.64 - 0.69 ms on a partial accept. The graph's own gaps are 0.001 ms: the cycle is 100 % busy.)
Cross-checks: the driver's host wall per cycle (eager call into the graph) is 30.16 ms (128), 31.06 (8K), 32.76 (32K) at k = 3; S2.6 / S2.8 give 29.6 / 30.6 ms. No-PDL graph at k = 3: 30.62 / 31.43 / 32.61 ms wall (0.385 ms of launch gaps), i.e. PDL saves 0.9 / 0.8 / 0.2 ms; eager + PDL (strata128) 30.57 ms.

**Host / CPU-GPU sync per cycle** (nsys CUDA API trace): `cudaGraphLaunch` 310 - 345 us (CPU time of the launch of the 711 / 755-node graph, runs after the previous result is read), `cudaStreamSynchronize` once (blocks for the whole cycle), `cudaMemcpyAsync` 5 us (the `SpecDev` readback). The GPU idles for 288 - 364 us (1.1 % of the cycle) between the last kernel of one cycle and the first of the next; this is the host path (sync return, readback, Python / engine bookkeeping, graph launch).

### 1.1 Verify by kernel class, k = 3, PDL critical path ms per cycle

| role (launches) | 128 | 8K | 32K |
|---|---|---|---|
| MoE gate/up (40) | 5.46 | 5.42 | 5.91 |
| MoE down + combine (40) | 3.47 | 3.39 | 3.68 |
| `lm_head` GEMV (1) | 4.48 | 4.49 | 4.57 |
| GDN in-proj GEMV (30) | 3.70 | 3.68 | 3.87 |
| GDN out_proj GEMV (30) | 1.60 | 1.57 | 1.62 |
| GDN recurrence (30) | 0.45 | 0.45 | 0.47 |
| HC down + inject (81) | 1.16 | 1.15 | 1.22 |
| HC up + mix (81) | 2.30 | 2.27 | 2.45 |
| DFlash tap HC, 5 duplicate pairs (10) | 0.22 | 0.22 | 0.23 |
| QSA in-proj GEMV (10) | 1.04 | 1.03 | 1.05 |
| QSA o_proj GEMV (10) | 0.54 | 0.58 | 0.61 |
| QSA prep (40) | 0.09 | 0.09 | 0.10 |
| QSA select (10) | 0.01 | **0.30** | **1.16** |
| QSA attn split (10) | 0.13 | **0.54** | **0.62** |
| QSA attn combine (10) | 0.06 | 0.06 | 0.06 |
| router + shared-gate GEMV (40) | 0.17 | 0.17 | 0.18 |
| MoE top-k + union (40) | 0.27 | 0.27 | 0.27 |

(under PDL the split between neighbours is distorted, e.g. HC down / up and MoE gate/up / down; the clean per-kernel numbers of section 2 come from the no-PDL graph.)

### 1.2 Drafter by kernel, k = 3 vs k = 7 (PDL ms per cycle, strata128)

| kernel (launches) | k = 3 (4 rows) | k = 7 (8 rows) |
|---|---|---|
| draft head `rgemv<2048,k>` over 65,536 rows (1) | 1.085 | 1.098 |
| MLP down `df_gemv_fp8` + SwiGLU prologue (5) | **0.932** (186 us each) | **1.738** (348 us) |
| MLP gate/up `df_gemv_fp8` (5) | 0.562 (112 us) | 0.909 (182 us) |
| qkv `df_gemv_fp8` (5) | 0.157 (31 us) | 0.276 (55 us) |
| o_proj `df_gemv_fp8` (5) | 0.123 (25 us) | 0.215 (43 us) |
| attention part `df_attn_part` (5) | 0.301 (60 us) | 0.325 (65 us) |
| conv-kernel projection / selector `df_gemv` bf16 (11) | 0.189 (17 us) | 0.319 (29 us) |
| context step: fc `df_gemv_fp8` (1) / fused K/V (1) | 0.143 / 0.028 | 0.243 / 0.050 |
| top-16 part + merge (2), walk (1) | 0.032, 0.012 | 0.032, 0.021 |
| norm / conv / embed / rope / attn-combine (about 70 launches of 1.5 - 2.5 us) | about 0.09 | about 0.09 |

## 2. Per kernel (ncu bytes, occupancy, stalls; nsys no-PDL time), k = 3, 128 context

Bytes are L2 fills from memory after a cache flush (`lts__d_sectors_fill_sysmem` x 32 B; the GB10 has no `dram__*` counters), i.e. the cold unique bytes of the kernel; the written-bytes counter is not shown: ncu's flush makes it include the write-back of earlier dirty lines (the drafter gate/up row shows "39 MB written" for a 98 KB output). B = **234.0 GB/s**, measured today with `bwbench` (best read 234.0, GEMV rows 232.2, `lm_head` achieves 231 in the graph; the first profile used 238.4 on a faster day). Floor us = MB / B; %B = floor / nsys us. ncu durations are 1.3 - 1.6x the real ones and are not used. Windows: layers 0 - 3 (launches 0 - 74), layer 39 + final HC + lm_head + accept + 30 replays + commit + the whole drafter (launches 570 - 710), MoE gate/up and down of all 40 layers, QSA layer at 8K / 32K. Full per-instance tables: `prof/rep/ncu_K{3,7}_*.txt`, joined table `prof/rep/table_K3_128_nopdl.txt`.

### 2.1 Every kernel class above 1 % of the cycle (no-PDL graph, critical path)

| role | n | ms / cycle | % | us / launch | MB read | floor us | % of B | grid x block, regs, waves | occupancy ach / theo | top stalls (% of stall) |
|---|---|---|---|---|---|---|---|---|---|---|
| MoE gate/up `rmoe_gate_up<0,4>` | 40 | 5.31 | 17.5 | 132.7 | 29.8 (21.1 - 40.0) | 127.5 | 96 | 544 x 256, 128, 5.67 | 32.2 / 33 | no_instruction 30, long_sb 16, barrier 14 |
| `lm_head` GEMV | 1 | 4.41 | 14.6 | 4412 | 1017.7 | 4349 | 99 | 96 x 256, 128, 1.0 | 33.2 / 33 | long_sb 51, short_sb 32 |
| GDN in-proj `rgemv<2048,4>` | 30 | 3.74 | 12.4 | 124.7 | 26.4 | 112.9 | 90 | 91 x 256, 128, 0.95 | 30.6 / 33 | long_sb 62, no_instruction 12 |
| MoE down + combine `rmoe_down_nv<4>` | 40 | 3.50 | 11.6 | 87.5 | 14.8 (10.6 - 20.0) | 63.2 | **72** | 96 x 256, 128, 1.0 | 31.9 / 33 | long_sb 43, short_sb 9, wait 9 |
| HC up + mix `rhc_up_mix` | 81 | 2.08 | 6.9 | 25.7 | 4.34 | 18.5 | **72** | 128 x 256, 125, **1.33** | 32.1 / 33 | long_sb 73 |
| HC down + inject `rhc_down` | 81 | 1.94 | 6.4 | 24.0 | 4.38 | 18.7 | 78 | 132 x 256, 117, **1.38** | 30.6 / 33 | long_sb 61, barrier 10 |
| GDN out_proj `rgemv<4096,4>` | 30 | 1.62 | 5.4 | 54.0 | 8.9 | 37.9 | **70** | 86 x 256, 128, 0.90 | 29.4 / 33 | long_sb 36, lg_throttle 20, no_instruction 15 |
| **drafter head** `rgemv<2048,3>`, 65,536 rows | 1 | 1.07 | 3.5 | 1074 | 269.2 | 1150 | 100+ (107) | 96 x 256, 128, 1.0 | 32.9 / 33 | long_sb 53, short_sb 33 |
| QSA in-proj `rgemv<2048,4>` | 10 | 1.05 | 3.5 | 105.4 | 22.3 | 95.2 | 90 | 95 x 256, 128, 0.99 | 32.2 / 33 | long_sb 58, no_instruction 16 |
| **drafter MLP down** `df_gemv_fp8<4>` + SwiGLU | 5 | **0.94** | 3.1 | **187.6** | 13.3 | 56.7 | **30** | 512 x 128, 101, 2.67 | 32.0 / 33 | long_sb 39, wait 18, short_sb 13 |
| **drafter MLP gate/up** `df_gemv_fp8<4>` | 5 | 0.58 | 1.9 | 115.9 | 26.1 | 111.6 | 96 | 3072 x 128, 101, 16.0 | 31.8 / 33 | long_sb 58, wait 14 |
| QSA o_proj `rgemv<4096,4>` | 10 | 0.46 | 1.5 | 46.1 | 8.9 | 37.9 | 82 | 86 x 256, 128, 0.90 | 29.3 / 33 | long_sb 35, lg_throttle 20, no_instruction 15 |
| GDN recurrence `rgdn_rec` | 30 | 0.46 | 1.5 | 15.2 | 2.19 | 9.4 | 61 | 64 x 256, 86, 0.67 | 22.1 / 33 | long_sb 68 |
| GDN replay `rgdn_rec` (after accept) | 30 | 0.45 | 1.5 | 15.0 | 2.17 | 9.3 | 62 | 64 x 256, 86, 0.67 | 22.1 / 33 | long_sb 70 |
| router + shared-gate `rgemv<2048,4>` | 40 | 0.37 | 1.2 | 9.1 | 1.17 | 5.0 | 55 | 33 x 256, 128, 0.34 | 16.5 / 33 | **no_instruction 70** |
| **drafter attention part** `df_attn_part` | 5 | 0.31 | 1.0 | 61.2 | 0.25 | 1.1 | n/a (latency) | 34 x 256, 136, 0.71 | 16.6 / 17 | wait 40, selected 30 |
| MoE top-k + union | 40 | 0.28 | 0.9 | 7.0 | 0.03 | | | 4 x 256, 36 | 16 / 100 | barrier 31, wait 25 |
| DFlash tap HC (5 duplicate pairs) | 10 | 0.25 | 0.8 | 24.8 | 4.35 | 18.6 | 75 | as HC | | |
| **drafter bf16 GEMV** (conv-kernel proj, selector) `df_gemv<4>` | 11 | 0.19 | 0.6 | 17.3 | 2.17 | 9.3 | 53 | 128 x 128, 109, 0.67 | 21.2 / 33 | long_sb 58, no_instruction 25 |
| PLE GEMV | 1 | 0.18 | 0.6 | 178.5 | 42.1 | 180 | 100 | 92 x 256, 128, 0.96 | 30.7 / 33 | long_sb 49, short_sb 26 |
| **drafter context fc** `df_gemv_fp8<4>` (5 tap segments) | 1 | 0.16 | 0.5 | 161.2 | 21.9 | 93.4 | 58 | 512 x 128, 101, 2.67 | 32.7 / 33 | long_sb 77 |
| **drafter qkv** `df_gemv_fp8<4>` | 5 | 0.16 | 0.5 | 32.1 | 5.56 | 23.8 | 74 | 640 x 128, 101, 3.33 | 31.8 / 33 | long_sb 60 |
| QSA attn split `attn_split` | 10 | 0.13 | 0.4 | 12.8 | 0.44 | | | 384 x 256, 99, 4.0 | 31.7 / 33 | barrier 26, long_sb 25 |
| **drafter o_proj** `df_gemv_fp8<4>` | 5 | 0.13 | 0.4 | 25.4 | 4.47 | 19.1 | 75 | 512 x 128, 101, 2.67 | 32.0 / 33 | long_sb 57, lg_throttle 12 |
| QSA prep (4 launches / layer) | 40 | 0.10 | 0.3 | 2.5 | 0.06 | | | 23 x 256, 28, 0.08 | 16.6 / 100 | long_sb 52 |
| all other (about 330 launches of 1 - 12 us: GDN norm / conv, PLE, commit, accept, walk, top-16, drafter norm / conv / rope / attn-combine, ...) | | 0.38 | | | | | | | | |
| **total** | 711 | **30.27** | | | | **24.69** | **82 %** | | | |

Notes on the table:
* **MoE** (all 40 layers measured, T = 4): gate/up reads 29.8 MB per layer on average (21.1 - 40.0, the expert union is 21 on average as in the first profile) and is at 95 % of B; down reads 14.8 MB (10.6 - 20.0) in 87.5 us against a 63 us floor: 96 CTAs x 256 threads, 128 registers, one wave, 43 % `long_scoreboard`: the per-(expert, row) latency chain is still the limit after Q10.
* **HC rows:** 132 / 128 CTAs of 256 threads, 117 / 125 registers: two CTAs per SM, so 1.38 / 1.33 waves and a 36-CTA tail wave in each of the 81 pairs (+ 5 tap pairs): 49.7 us per pair against a 37.2 us floor, **1.0 ms per cycle**.
* **Drafter down GEMV** (`df_gemv_fp8_kernel<4>` with `swiglu = 1`): 512 CTAs x 128 threads, one warp per output row; in the K loop every warp loads the 4 rows' gate and up activations from L2 and evaluates `bfr(g / (1 + expf(-g)) * u)` for all 6144 k: 2048 rows x 6144 x 4 = 50 M SFU evaluations per launch (and 2 x 98 KB of L2 loads per warp). The same kernel without the prologue (o_proj: K = 2048) reaches 75 %, gate/up 96 %. ncu: 13.3 MB read, 283 us (ncu time) = 70 GB/s, stalls long_sb 40 / wait 18 / short_sb 13 (the dependent `expf`/divide chains), 2.67 waves.
* **Drafter attention part** (`df_attn_part`): 17 key chunks x 2 kv heads = 34 CTAs of 256 threads on 48 SMs (one CTA each, 0.71 waves), reads only 0.25 MB; it is a compute / latency chain (wait 40 %, selected 30 %): 60 us per layer for 2056 keys x 8 heads x 4 rows.
* **Drafter bf16 GEMV** (conv-kernel projection and selector, N = 512 / 64, K = 2048; 128 CTAs x 128 threads, one row per warp): 17 us each, 11 per cycle, at 53 % of B: latency of one 16 B x 8 chunk wave per lane.
* **Context fc** (K = 10,240 from 5 tap segments, N = 2048, 21.9 MB of FP8): 58 % of B, long_sb 77 %.
* **Accept / replay:** the 30 replay launches are 15 us each (62 % of B: the 4.3 MB state r/w is partly L2-resident; the profile of the first report had 82 %); they run only on a partial accept (8 of the 12 cycles here).

### 2.2 MoE at T = 4 and T = 8 (all 40 layers, ncu bytes; time: nsys, T = 4 no-PDL, T = 8 PDL critical path)

| | T = 4 gate/up | T = 4 down | T = 8 gate/up | T = 8 down |
|---|---|---|---|---|
| grid x block, regs, waves | 544 x 256, 128, 5.67 | 96 x 256, 128, 1.0 | 1056 x 256, 128, 11.0 | 48 x 512, 128, 1.0 |
| MB per layer: mean (min - max) | 29.5 (21.1 - 40.0) | 14.8 (10.6 - 20.0) | 41.5 (28.6 - 59.3) | 20.7 (14.3 - 29.6) |
| us per launch / floor us / % of B | 132.7 / 126 / 95 | 87.5 / 63 / 72 | 218 / 177 / 81 | 127 / 89 / 70 |
| ms per cycle | 5.31 | 3.50 | 8.72 | 5.10 |
| occupancy ach / theo | 32.2 / 33 | 31.9 / 33 | 32.5 / 33 | 32.7 / 33 |
| top stalls | no_instruction 30, long_sb 16, barrier 14 | long_sb 43 - 51 | no_instruction 37, long_sb 12 | long_sb 46 |

### 2.3 QSA rows at 128 / 8K / 32K (k = 3: one launch per phase for all 4 rows since SH.5; nsys no-PDL us per launch, ncu cold MB)

| kernel (per layer, x 10) | 128 | 8K | 32K | ncu MB (8K / 32K) | ncu grid, stalls |
|---|---|---|---|---|---|
| `attn_prep` x 4 rows | 2.5 each | 2.5 | 2.5 | 0.06 | 23 x 256, 28 regs, long_sb 50 |
| `qsa_select` (one CTA of 1024 threads per row) | 1.3 | **31.0** | **105.5** | 0.64 / 2.29 | 4 x 1024, 64 regs, **mio_throttle 60 / 68** (shared-memory bound) |
| `attn_split` | 12.8 | **54.8** | **57.3** | 6.43 / 8.32 | 384 x 256, 99 regs, 4.0 waves, long_sb 46 - 54, 47 - 53 % of B |
| `attn_combine` | 4.2 | 4.2 | 4.1 | 3.23 | 64 x 256, long_sb 86 |
| `rquant_rows` | 1.2 | 1.2 | 1.2 | | |
| o_proj `rgemv<4096,4>` | 46.1 | 53.4 | 54.8 | 8.9 | 86 x 256 |

At k = 7 (T = 8, 32K ncu): select 8 CTAs 199 us ncu (1.03 ms per cycle in nsys), split 768 CTAs 134 us ncu (94 us nsys), 8 `attn_prep` launches.

## 3. Byte floor of the whole cycle, reference weights (B = 234.0 GB/s)

Floor = sum of (ncu cold bytes x launches) / B, with the exact numerics as they run (NVFP4 experts, MXFP8 / BF16 dense weights, BF16 `lm_head`; drafter FP8 weights and bf16 head as shipped by S2).

| phase / class | actual ms (no-PDL) | floor ms | gap ms | % of floor |
|---|---|---|---|---|
| MoE (gate/up, down, top-k + union) | 9.09 | 7.67 | 1.42 | 84 |
| drafter 5 layers + top-16 + walk | 2.41 | 1.18 | **1.23** | 49 |
| GDN (in-proj, out_proj, recurrence, conv, norm) | 5.95 | 4.84 | 1.11 | 81 |
| HC (81 pairs) | 4.03 | 3.02 | 1.01 | 75 |
| QSA (in-proj, o_proj, prep / select / attn) | 1.81 | 1.50 | 0.31 | 83 |
| router, PLE, embed, ctl | 0.58 | 0.38 | 0.19 | 66 |
| accept + GDN replay + commit | 0.47 | 0.29 | 0.19 | 61 |
| drafter context step | 0.20 | 0.12 | 0.08 | 60 |
| DFlash tap HC (5 pairs) | 0.25 | 0.19 | 0.06 | 75 |
| `lm_head` (verify) | 4.41 | 4.35 | 0.06 | 99 |
| drafter head (65,536 rows) | 1.07 | 1.15 | -0.08 | 107 (L2 tail) |
| **total, k = 3, 128 ctx** | **30.27** (PDL wall 29.72) | **24.69** | **5.58** | **82 %** (83 % with PDL) |

k = 7 (PDL): floor 28.2 ms (verify 25.5, drafter query pass 2.4, accept 0.3, ctx 0.1) against 39.15 ms = **72 %**: verify 76 % (MoE gate/up 81 %, down 70 %, GDN in-proj 80 %, GDN out_proj 57 %, QSA o_proj 60 %, HC up/mix 55 % at 34.5 us), **drafter query pass 5.0 ms against 2.4 (47 %)**: the 8-row drafter GEMVs become compute-bound (down 348 us, gate/up 182 us).
At 8K / 32K the floor grows by only 0.04 / 0.06 ms (KV blocks 10 - 14 MB per cycle) while the cycle grows by 0.9 / 2.7 ms (section 2.3). The 0.32 ms host gap is outside the GPU cycle and the floor.

## 4. Host and graph

* Launches per cycle: 711 (k = 3), 755 (k = 7); graph + PDL saves 0.9 ms against a no-PDL graph at 128 context (0.8 at 8K, 0.2 at 32K); eager + PDL costs about +0.8 ms (30.57 vs 29.72 at strata128).
* 324 us (k = 3) to 364 us (k = 7, 8K) between cycles; it is `cudaGraphLaunch` (310 - 345 us) after the previous result readback. The device carries the speculation state (tokens, pos, pending token, `n_prod`), so the next cycle could be launched before the previous result is read (see fix 4).

## 5. Method, limits

* nsys: `--trace=cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=repeat`, driver `q4m_prof_df.py` (cuProfilerStart/Stop + NVTX range per cycle, 14 cycles after 3 warm-ups, `spec_begin` with tau 0 and fixed k, real acceptance: the mix of full / partial accepts is the run's own: committed per cycle 2.3 - 2.9 on average; variants: PDL graph k = 3 / 7 x 3 contexts, no-PDL graph k = 3 x 3 contexts, eager k = 3 at 128). Roles come from kernel names, neighbours and grid shapes (`prof2_nsys_df.py`; the 5 tap pairs are the runs of two consecutive HC pairs).
* ncu: eager cycle, `--cache-control all --clock-control none --replay-mode kernel`, sections Occupancy, WarpStateStats, LaunchStats + the `lts__*` counters; sampled windows only (3.3 - 6 s per kernel): K3 launches 0 - 74 and 570 - 710, MoE regex over 40 layers, QSA layer at 8K and 32K (26 launches each); K7 the same plus a 30-launch QSA window at 32K. Layers 4 - 38 of the verify (other than MoE) are identical in shape to the sampled ones.
* **Memory incident (mine):** the first ncu window was stopped by my own watchdog (MemAvailable < 10 GiB at the first kernel; ncu's snapshot of the 19 GiB resident PLE table + weights leaves about 10 GiB headroom with the S2 arena of 6144 MiB). Second attempt also killed at 9 GiB. Third and later windows used `arena_mib` 3072 and `max_seq` 9728 (34,816 only for the 32K windows): kernels and shapes are unchanged by this (the minimum was 14 GiB). No other container was affected. The first nsys window was also lost to a driver error (`max_new` too large) before any measurement and rerun.
* GPU time of my windows: nsys 2.2 min, ncu K3 30 min, ncu K7 28 min (plus a 100 s and a 70 s aborted ncu start), all under the lock, each below 45 min.
* Limits: ncu windows are one cycle (acceptance pattern of that cycle; GDN replay kernels in ncu are the partial-accept kind); %B of the head can exceed 100 % because its last MB are L2-resident from the previous cycle; k = 7 has no no-PDL nsys run (its per-launch times are PDL critical-path shares); tok/s gains below use tokens per cycle constant (`tok/s x ms / cycle`), baseline S2.4: 86.2 tok/s at 29.7 ms (k = 3, head 65,536, FP8 drafter). The 32K prompt is a text document from the long goldens (acceptance 2.79 tokens per cycle in 14 cycles, not a tuned figure).

## 6. Ranked exact fixes (output bitwise unchanged)

"Exact" = the committed tokens stay bitwise equal to non-speculative decoding (always true for any drafter change: the verify decides). Class E: the drafter's proposals are bitwise unchanged too; M: a main-model kernel with unchanged arithmetic order; D: the drafter's numerics change (proposals may differ, acceptance has to be re-measured with `s2_gates.py acc`). Gains are per cycle at k = 3, 128 context from the measured per-launch times and floors; tok/s = 86.2 x 29.7 / (29.7 - g).

| # | fix | where | class | ms per cycle (k = 3 / k = 7) | tok/s at k = 3 |
|---|---|---|---|---|---|
| 1 | **Drafter MLP down GEMV: compute `h = bf16(silu(g) * u)` once** (a 4 x 6144 elementwise kernel of about 3 us, or in the gate/up epilogue with interleaved gate / up rows) and run the plain GEMV (like o_proj, 75 % of B): 187 -> about 70 us per layer (floor 57). Same expression, same rounding: bitwise | `dflash_q4m.cu` `df_gemv_fp8_kernel`, `dflash_q4m.cpp` | E | **0.58 / 1.3** | +1.7 / (+4.2 at k = 7) |
| 2 | **MoE down + combine multi-row**: 72 % (T = 4) / 70 % (T = 8) of B, 84 us gap per layer at T = 4 (63 us floor): three weight buffers in flight, split the expert groups of one output row over two warps, reduce-scatter butterfly across rows (the Q10 ideas not tried); to 85 % | `spec_moe.cu` | M | 0.50 / 0.9 | +1.5 |
| 3 | **HC rows**: 132 / 128 CTAs = 1.38 / 1.33 waves (2 CTAs per SM): try a grid of at most 96 CTAs (more rows per CTA; the `launch_bounds(256,3)` variant spilled and lost 3.1 ms in Q10), 49.7 -> about 42 us per pair (floor 37) | `spec_hc.cu` | M | 0.5 / 1.0 (T = 8: up + mix 34.5 us) | +1.5 |
| 4 | **Launch the next graph before reading the result** (the device carries tokens / pos / pending token; the host needs only the stop test one cycle late): hides the 324 us gap and the 310 us `cudaGraphLaunch` | `session.cpp`, `spec.cpp` `df_cycle` | E | 0.32 | +0.9 |
| 5 | **QSA select at long context**: 4 (8 at T = 8) CTAs of 1024 threads, shared-memory bound (mio_throttle 60 - 68 %), 31 us at 8K and 105 us at 32K per layer: split each row's selection over several CTAs (or a two-level top-k); same selected set. Plus `attn_split` 55 -> about 30 us (6.4 - 8.3 MB cold, 47 - 53 % of B, 4 waves) | `fast_attn.cu` | M | 8K: 0.45; **32K: 1.0** (select -0.8, split -0.25); 128: 0 | 8K +1.3, 32K +3 |
| 6 | **Tap HC pairs as a copy**: the 5 duplicate `rhc_down` + `rhc_up_mix` pairs (0.22 ms PDL, 0.25 no-PDL) recompute `B.bi` that the layer's own pair has just written: copy it (5 x 4 rows x 2048 bf16, about 2 us each, the `df_tapcopy` kernel exists) instead. Touches `df_launch_verify` only (S6 item 4's hook option; the owner decision of S2.7.5) | `dflash_q4m.cpp` | E | 0.22 / 0.28 | +0.6 |
| 7 | **GDN out_proj / QSA o_proj rows** (`rgemv<4096,T>`, 70 % / 82 % of B at T = 4, 57 % / 60 % at T = 8; lg_throttle 20 %, no_instruction 15 %): 54 -> about 44 us | `spec_gemv.cu` | M | 0.30 / 0.6 | +0.9 |
| 8 | **Drafter attention part**: 34 CTAs (one per SM, 0.71 wave) for a 0.25 MB read, 60 us per layer: 64 chunks of 32 keys (136 CTAs) and a bigger combine, about 20 us. The fp32 combine order changes | `dflash_q4m.cu` | D | 0.20 / 0.2 | +0.6 |
| 9 | **FP8 draft head** (e4m3 + ue8m0 per 32 k, W8A16 like the layers): 268.6 -> about 142 MB, 1.07 -> about 0.56 ms; the top-16 candidate set can change (S2.3: head size moves acceptance by 3.5 - 4 pp per position, FP8 weights of the layers did not) | `dflash_q4m.cpp`, weights | D | 0.50 / 0.5 | +1.5 |
| 10 | Small drafter / verify kernels: the 11 bf16 `df_gemv` (17 us, 53 % of B) to the FP8 / wider-grid variant; top-k + union fused into the router GEMV epilogue (7 us x 40); ~70 launches of 1.5 - 2.5 us in the drafter fused (norm + conv, rope + store, attn-combine + o_proj prologue) | `dflash_q4m.cu`, `spec_moe.cu` | E / M | 0.25 / 0.4 | +0.7 |
| - | below 0.1 ms each: drafter context fc (161 -> 110 us, 0.06), GDN in-proj 90 -> 95 % (0.2 total), GDN recurrence / replay at 61 % (0.15 each; 8 of 12 cycles replay), router GEMV 33 CTAs (0.1) | | | | |

Not on the list: `lm_head` (99 % of B, 4.4 ms, 15 % of the cycle: only a precision change would shrink it, which is the main model's numerics), MoE gate/up (95 %), drafter gate/up and qkv (96 / 74 %), the draft head's bandwidth (100 %), PDL (already used).
Items 1 - 4, 6, 7 (E and M only): **about 2.4 ms: 29.7 -> 27.3 ms (86.2 -> 94 tok/s)** at 128 context; with 5 (long contexts) at 32K the same set is worth 3.4 ms of 32.4. All ten: about 3.3 ms at 128 (29.7 -> 26.4, **86 -> 97 tok/s**), and at k = 7 about 5.5 ms of 39.2 (drafter down 1.3 ms alone), which moves the k = 3 / k = 7 comparison further towards deeper k. The floor-level ceiling (24.7 ms + 0.3 ms host) would be about 102 tok/s at the same tokens per cycle; the realistic figure after these fixes is about 97.

## 7. Files left on the box (`~/src/dgx-infer-q4m-prof2`, 689 MB; disk 63 GB free after)

* `prof/nsys/df_pdl.{1..6}.nsys-rep` (k = 3 / 7 x strata128, strata8k, long32k; order: s128 K3, s128 K7, s8k K3, s8k K7, l32k K3, l32k K7), `df_nopdl.{1..3}` (k = 3), `df_eager` (+ `.sqlite` exports), 16 MB.
* `prof/ncu/df_K3_{a,b,moe,q8k,q32k}.ncu-rep`, `df_K7_{a,b,moe,q32k}.ncu-rep`, 573 MB (each loadable with `ncu --import`).
* `prof/json/` (driver outputs `df_pdl.json`, `df_nopdl.json`, `df_eager.json`, `bw.json` bwbench), `prof/rep/` (per-run anatomy `df_*.txt|json`, ncu tables `ncu_K{3,7}_*.txt|json`, `table_K3_128_nopdl.txt`, `df_pdl1_seq.txt` = the kernel sequence of one cycle), `prof/logs/` (`status.txt`, window logs).
* Scripts (new, `tools/q4m_cuda/`, not in the repo): `q4m_prof_df.py` (driver), `prof2_nsys.sh`, `prof2_ncu.sh` (windows), `prof2_nsys_df.py` (cycle anatomy), `prof2_table.py` (join of ncu bytes with nsys times), `prof2_md.py`, `run_gpu_prof.sh` (copy of the first profile's with the drafter mount and env), `prof_ncu_report.py`.
* Reproduce: `cd ~/src/dgx-infer-q4m-prof2; GOLD=$HOME/src/dgx-infer-q4m-q4/goldens BUILD=build/v7 tools/q4m_cuda/run_gpu_prof.sh wN tools/q4m_cuda/prof2_nsys.sh "pdl nopdl eager"` (nsys, 3 min) and `... prof2_ncu.sh "a3 b3 moe3 q8k q32k"` / `"a7 b7 moe7 q32k7"` (ncu, 30 min each); then `python3 tools/q4m_cuda/prof2_nsys_df.py prof/nsys/df_pdl.1.nsys-rep --committed prof/json/df_pdl.json,df_strata128_K3_graph_pdl`.
