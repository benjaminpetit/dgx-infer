# Qwen4-35B-A3B engine (`csrc/engine_q4m`, `_dgxi_q4m`): Nsight Systems / Nsight Compute profile

Purpose: find where the time goes in T = 1 decode, in the multi-row verify step of the MTP speculative cycle (T = 2, 3, 4, 8), in chunked prefill and in the
HTTP server, and what to fix before serving 4 concurrent requests. No kernel was changed. No diagnostic hook was needed in `csrc/engine_q4m` (nothing was added there).

Box: GX10 (GB10, sm_121, 48 SMs, 24 MiB L2 per NVIDIA's spec), CUDA 13.0 image `vllm/vllm-openai:v0.34.0-aarch64`, nsys 2025.3.2, ncu 2025.3.1. Work tree `~/src/dgx-infer-q4m-prof` (a copy of
`~/src/dgx-infer-q4m-deploy`, built with `-j 8`), all reports in `~/src/dgx-infer-q4m-prof/prof/` (about 400 MB, not in git). Every GPU window ran under
`flock /tmp/q4m-gpu.lock` with the 60 GiB MemAvailable floor and a watchdog that only stops its own container (`tools/q4m_cuda/run_gpu_prof.sh`). The live server
was not touched (it was not running when I started, nothing was taken down; a `dgxi` container showed up on the box later, started by someone else).

## 0. Summary

* **ncu counters work.** The profiling container ran as root with `--cap-add SYS_ADMIN` and the host's `/opt/nvidia/nsight-systems` and `/opt/nvidia/nsight-compute` bind-mounted read-only at
  the same paths (the `/usr/local/cuda-13.0/bin/{nsys,ncu}` wrappers just exec those, so the two trees are all that is needed). `RmProfilingAdminOnly=1` is no obstacle then.
  Two limits of the GB10: **no `dram__*` counters** (`dram__bytes_read.sum` is n/a), so "DRAM bytes" below are L2 fills from memory (`lts__d_sectors_fill_sysmem` x 32 B, caches flushed before every
  kernel, i.e. the cold unique bytes) and memory writes (`lts__t_sectors_aperture_sysmem_op_write`); and **no nsys GPU-metrics sampling** (`--gpu-metrics-devices` produced no table).
  ncu replay costs 3.3 - 7 s per kernel (ncu saves and restores the written memory on every pass), so the full cycles I first tried were replaced by sampled launch windows (section 8).
  ncu's own kernel durations are 1.3 - 1.6x longer than the real ones (counter collection); **times in this document come from nsys** (graph-mode, real runs), **bytes, L2 hit rates, occupancy and stall reasons from ncu**.
* **The box was about 5 % slower than in the Q3 report** on the same binary and bench (`q4m_fast_bench.py`: graph + PDL 19.08 ms at 128 context, Q3: 18.21; `lm_head` 4404 us = 230.9 GB/s, Q3: 4160 us). All kernels moved together, so ranking and percentages are unaffected;
  "% of B" against B = 238.4 GB/s is about 5 % pessimistic in absolute terms. Everything below is measured today.
* **T = 1 decode is already at 90 - 92 % of the byte floor** (19.18 ms in the graph with PDL, floor 17.68 ms for the 4.21 GB the step moves at B = 238.4). Launch overhead and gaps are not an issue (0.05 % of the step with PDL, 1.2 % without).
  The remaining loss is spread over many kernels (HC 0.5 ms, MoE down 0.37, MoE gate/up 0.30, GDN out_proj 0.24, router 0.14, top-k 0.15, lm_head 0.14). Realistic T = 1 headroom is about 0.7 ms (3.6 %).
* **The verify step is where the room is.** Verify cost vs T (graph + PDL, 128 context): T=1 19.2 ms, T=2 22.2, T=3 24.7, T=4 28.0, T=8 40.7 ms; i.e. about 3 ms per extra row, and the efficiency against the byte floor falls from 92 % (T=1) to 87 % (T=2), 79 % (T=4), 66 % (T=8).
  **Why T=4 is 32.5 ms and not 18.7:** of the +12.1 ms (31.3 - 19.2) in a real graph, +8.7 ms are the 3 extra rows (MoE +6.3, GDN +1.3, attention rows +0.7, HC +0.5), +0.7 ms is accept / GDN replay / commit and +2.6 ms is the drafter catch-up and first draft (work a T = 1 step does not have). About +3.8 ms of the MoE growth is inherent
  (21 distinct experts per layer instead of 8: 1.74 GB instead of 0.84 GB of expert weights); about 6 ms of the 8.7 are not: they are kernel efficiency of the multi-row kernels (below). Q5's 32.5 ms was measured eagerly with events between stages and PDL off; the same work in a PDL graph is 31.3 ms (33.6 ms with the eager stage profiler on this box).
* **The single worst kernel is the multi-row MoE down+combine (`rmoe_down_nv_kernel`, `rmoe_down_bf_kernel`)**: 2.0x its byte floor at T=4 (119 us against 61 us for 14.5 MB), 2.4x at T=8, 1.7x at T=2. It is launched `__launch_bounds__(256, 1)` with 168 registers and one CTA per SM (grid 48 = the SM count): 8 warps per SM, 16.7 % theoretical occupancy, 63 % `long_scoreboard`. This is the "about 2x its byte floor" of Q5, now with the cause.
  The MoE gate/up kernel next to it is at 89 - 95 % of B (544 CTAs, 2 per SM). Fixing the down kernel alone is worth about 1.0 / 2.0 / 4.5 ms per verify at T = 2 / 4 / 8.
* **Other multi-row inefficiencies:** GDN out_proj and QSA o_proj rows (76 us and 74 us at T=4 against 45 / 41 us at T=1 and a 38 / 37 us floor; 33 - 39 % `no_instruction` stalls), the single-thread MoE `union` kernel (12 us per layer at T=4, 36 us at T=8: 0.5 / 1.4 ms per verify),
  per-row QSA attention launches (4 kernels x T rows x 10 layers: +0.3 ms at 128 context, +1.5 ms at 8K for T=4, +3.4 ms at 8K for T=8 against T=1; the top-k select is one CTA per row), HC rows (132 / 128 CTAs = 1.38 waves, +0.5 ms at T=4).
* **Not a problem:** weight bytes (every GEMV / MoE kernel reads within 1 - 5 % of its weight bytes: no excess traffic anywhere), launch gaps, graph vs eager (eager + PDL is only 0.45 ms slower than graph + PDL), `lm_head` (96 % of B, read once for all rows), GDN / QSA in-proj GEMVs (93 - 98 % of B at every T).
* **Prefill:** at chunk 1024 the whole 26 % loss against chunk 8192 is the routed-expert grouped GEMM (8K: 187 -> 665 ms; everything else together is 18 ms *faster* at 1024). Each 1024-row chunk touches all 256 experts and re-streams 18 GB of expert weights (83 ms per chunk, 91 % of B); at 8192 rows the same kernels are compute-bound (187 ms per 8 chunks of work).
  A compute chunk of 4096 - 8192 on the 1024 snapshot grid recovers it (8K: 1.75 -> 1.29 s, 64K: 15.3 -> 11.5 s). HC (rms-norm + down GEMM + mix GEMM) is 23 - 26 % of a large-chunk prefill.
* **Server:** the HTTP path adds about 0.3 ms per cycle (1.2 %) between the end of one graph and the start of the next (period 24.88 ms against 24.57 ms of GPU work at K = 1); no other host effect is visible.
* **For 4 concurrent sequences** (section 7): the expert union does not get worse than it already is for 4 rows of one sequence (measured: rows from unrelated text or random tokens cost the same MoE time within 5 - 9 %, never more than +5 %); what does change is GDN state traffic (4 states, +0.5 GB per step), attention rows (4 independent KV caches, no L2 sharing between rows, and they can then be batched into one launch), and the drafter chain (T = 4 rows per step, one shared draft `lm_head`).
  Estimated aggregate decode at 128 context: 142 tok/s for 4 sequences in one T = 4 verify (today's kernels, no speculation) against 52 tok/s for one sequence (75 tok/s with today's single-stream K = 1 speculation), about 165 tok/s with K = 1 speculation per sequence (T = 8); about 165 / 205 tok/s after the first four fixes below.

## 1. T = 1 decode, graph mode, 128 and 8K context

Driver: `tools/q4m_cuda/q4m_prof_driver.py decode` (synthetic context as `q4m_fast_bench.py`, 24 timed steps per variant inside a `cuProfilerStart/Stop` range, nsys `--capture-range=cudaProfilerApi`, `--cuda-graph-trace=node`, no CPU sampling). Reports `prof/nsys/decode.{1..8}.nsys-rep`, analysis `prof/rep/decode.*.txt`.

### 1.1 Step time, gaps, PDL (per step, median of 23; 478 kernel launches per step)

| variant | ctx 128: wall | gaps (wall - busy) | PDL overlap (sum of kernel durations - busy) | ctx 8K: wall | gaps |
|---|---|---|---|---|---|
| graph + PDL | **19.18 ms** (52.1 tok/s) | 9 us (0.05 %) | 7.95 ms | 19.82 ms | 5 us |
| graph, no PDL | 19.67 ms | 245 us (1.24 %), 0.51 us per launch, no gap over 2 us | 0 | 20.27 ms | 243 us |
| eager + PDL | 19.63 ms | 0.7 us | 10.0 ms | 20.18 ms | 0.6 us |
| eager, no PDL | 20.44 ms | 1100 us (5.4 %), 321 gaps over 2 us (843 us) | 0 | 21.08 ms | 1091 us |

(`q4m_fast_bench.py` on the same box, outside nsys: graph 19.87 / 20.12 ms, graph + PDL 19.08 / 19.64 ms, eager 20.30 / 20.90 ms at 128 / 8K.)

* **Launch overhead / gaps:** in a graph the consecutive kernels start 0.5 us after each other (no gap over 2 us in any of the 23 measured steps); with PDL the gaps vanish (9 us per step) because the next kernel is already resident. The whole launch overhead of the graph path is 0.25 ms (1.2 %); between consecutive steps there is no gap at all (fast_time replays back to back). Eager + PDL keeps the GPU just as busy: the host launches 478 kernels in less than the 19.6 ms the GPU needs.
* **PDL effectiveness:** 0.49 ms per step in the graph (2.5 %), 0.45 ms at 8K, 0.81 ms eager. The kernels overlap by 7.95 ms in sum (each kernel's prologue, the weight prefetch before `griddepcontrol.wait`, runs under its predecessor's tail), but only about 0.5 ms of that shows up as shorter steps, because in the no-PDL graph there are only 0.25 ms of gaps to remove and the rest of every kernel's ramp / tail is bandwidth-idle either way.
  **Upper bound for any further launch-side work (fewer launches, fusion for latency): about 1.2 % of the step.**
* **8K vs 128:** +0.62 ms (graph + PDL: +0.64): QSA select +0.33 ms (10 layers x 33 us, one CTA of 1024 threads, 8K compressed positions), attention +0.20 ms, o_proj +0.03; everything else identical. 32K adds the select kernel's 97 us per layer (Q3).

### 1.2 Time per kernel class (graph, no PDL so that kernel durations add up; 128 context; critical-path share = duration here)

| class (launches / step) | ms | % of step busy time | MB / launch (ncu, cold) | us / launch | GB/s | % of B | ideal ms |
|---|---|---|---|---|---|---|---|
| lm_head GEMV (1) | 4.44 | 22.9 | 1025 | 4442 | 231 | 97 | 4.30 |
| GDN in-proj GEMV qkv+z+b+a (30) | 3.56 | 18.3 | 27.6 | 118.6 | 233 | 98 | 3.47 |
| MoE gate/up, 8 NVFP4 + BF16 shared (40) | 2.65 | 13.6 | 13.95 | 66.1 | 211 | 88 | 2.34 |
| HC down + inject (81) | 1.74 | 8.9 | 4.34 | 21.5 | 202 | 85 | 1.48 |
| HC up + mix (81) | 1.71 | 8.8 | 4.30 | 21.1 | 204 | 86 | 1.46 |
| MoE down + combine (40) | 1.55 | 8.0 | 7.00 | 38.7 | 181 | **76** | 1.18 |
| GDN out_proj, gated-norm prologue (30) | 1.36 | 7.0 | 8.95 | 45.4 | 197 | **83** | 1.13 |
| QSA in-proj q,k,v,idx (10) | 0.98 | 5.0 | 22.5 | 97.8 | 230 | 96 | 0.94 |
| QSA o_proj (10) | 0.41 | 2.1 | 8.96 | 41.0 | 218 | 92 | 0.38 |
| GDN recurrence, state r+w (30) | 0.36 | 1.8 | 4.24 | 12.0 | 355 | L2 hits | 0.53 |
| router + shared-gate GEMV (40) | 0.33 | 1.7 | 1.14 | 8.3 | 138 | **58** | 0.19 |
| PLE key+value GEMV (1) | 0.18 | 0.9 | 42.3 | 183 | 231 | 97 | 0.18 |
| MoE top-k (40) | 0.16 | 0.8 | 0.03 | 3.9 | | | 0.01 |
| QSA prep / select / attention split+combine (10 + 10 + 20) | 0.12 | 0.6 | | 2.7 / 1.1 / 4.1 | | | 0.09 |
| PLE mix, embed, step_end | 0.04 | 0.2 | | | | | |
| **sum** | **19.57** | | 4215 total | | | 90 | **17.68** |

Step wall 19.67 ms = 19.43 busy + 0.25 gaps. With PDL 19.18 ms. **Achieved vs ideal: 17.68 ms at B = 238.4 GB/s (4.21 GB per token); achieved 19.18 ms = 92 %** (95 % against the 231 GB/s today's `lm_head` reaches).
By group: GDN layers (in-proj + out_proj + recurrence) 5.3 ms (27 %), MoE (gate/up + down + top-k) 4.4 ms (22 %), lm_head 4.4 ms (23 %), HC 3.4 ms (18 %), QSA 1.5 ms (8 %), router + PLE 0.5 ms.
Loss against the byte floor (ms per step, no-PDL graph): HC 0.51, MoE down 0.37, MoE gate/up 0.30, GDN out_proj 0.24, router 0.14, top-k 0.15, lm_head 0.14, in-proj 0.11, GDN recurrence -0.18 (the 4.2 MB state hits L2), launch gaps 0.25: about 2.0 ms in total (19.67 - 17.68).

## 2. Speculative cycle: verify T = 2, 3, 4, 8, drafter, accept / commit

Driver: `q4m_prof_driver.py spec` (strata128 = 168-token thinking prompt, strata8k = 8040 tokens, from `q4m_spec_bench.build_prompts`; fixed K with tau 0 so that every cycle has T = K + 1 rows; graph + PDL; 12 timed cycles after 3 warm-up cycles; NVTX range per cycle). Reports `prof/nsys/spec.{1..4}`, `spec_k27.{1..4}`, `spec_eager.{1..4}`.
ncu: sampled launch windows of the eager cycle (section 8). Alpha_1 of the profiled runs: 0.86 (128) and 0.71 / 0.86 (8K, K = 1 / 3), as in Q5.

### 2.1 Anatomy of one cycle (ms, graph + PDL, median)

| context | K (T) | verify | accept + GDN replay + commit | drafter catch-up + first draft | chain steps | **GPU cycle** | cycle incl. host sync (driver) | launches |
|---|---|---|---|---|---|---|---|---|
| 128 | 1 (2) | 22.17 | 0.12 | 2.22 | 0 | **24.35** | 24.69 | 698 |
| 128 | 2 (3) | 24.66 | 0.38 | 2.37 | 1.92 | **29.56** | 29.95 | 771 |
| 128 | 3 (4) | 27.98 | 0.68 | 2.60 | 1.95 + 1.93 | **35.54** | 35.98 | 844 |
| 128 | 7 (8) | 40.73 | 0.70 | 3.19 | 6 x 1.93 | **56.22** | 56.67 | 1136 |
| 8K | 1 (2) | 23.32 | 0.25 | 2.37 | 0 | **25.93** | 26.51 | 698 |
| 8K | 2 (3) | 26.39 | 0.39 | 2.54 | 1.97 | **31.42** | 31.75 | 771 |
| 8K | 3 (4) | 29.98 | 0.60 | 2.84 | 2.0 + 2.0 | **37.43** | 37.95 | 844 |
| 8K | 7 (8) | 44.49 | 0.69 | 3.63 | 6 x 1.95 | **60.60** | 61.15 | 1136 |

For reference T = 1: 19.18 ms (128) / 19.82 ms (8K). Gaps inside a cycle are 0.1 - 0.5 % (median 5 gaps over 2 us per cycle at T=4, 17 us in total); the cycle is GPU-bound. Eager launching (`spec_eager.*`, which also uses PDL) is 0.5 - 0.9 ms slower per cycle than the graph (36.08 vs 35.54 ms at T=4, 25.25 vs 24.35 ms at T=2). A chain step is 28 launches and 1.9 ms, of which the draft lm_head is 1.16 ms.
Marginal verify cost per row: 3.0 (T 1 -> 2), 2.5, 3.3, then 3.2 ms per row up to T = 8, i.e. +16 % of a T = 1 step per row.

### 2.2 Why T = 4 costs 32.5 ms and not 18.7 ms

Q5's "32.5 ms verify + catch-up (T = 4) against 18.7 ms (T = 1)" was measured with the eager stage profiler (events between stages, PDL off); on this box the same profiler gives 33.6 ms (`prof/json/spec_graph.json`, `stage_prof_T`). The same work in the real PDL graph:

| group (ms per verify, graph + PDL, 128 ctx) | T=1 | T=2 | T=3 | T=4 | T=8 | T=4 ideal (bytes at B) | T=4 / ideal |
|---|---|---|---|---|---|---|---|
| MoE (gate/up, down, top-k, union, requant) | 4.39 | 6.80 | 8.53 | **10.71** | 19.88 | 7.30 | 68 % |
| GDN (in-proj, out_proj, recurrence, conv) | 5.41 | 5.89 | 6.21 | 6.71 | 8.09 | 5.28 | 79 % |
| HC (down + up/mix) | 3.03 | 2.97 | 3.22 | 3.51 | 4.64 | 3.03 | 86 % |
| QSA (in-proj, o_proj, prep, select, attention rows) | 1.52 | 1.76 | 1.97 | 2.22 | 3.22 | 1.78 | 80 % |
| lm_head | 4.46 | 4.42 | 4.39 | 4.44 | 4.42 | 4.40 | 99 % |
| router GEMV, PLE, embed, ctl | 0.48 | 0.33 | 0.35 | 0.39 | 0.48 | 0.40 | |
| **verify total** | **19.28** | **22.17** | **24.66** | **27.98** | **40.72** | **22.2** | **79 %** |
| at 8K (QSA only differs) | 19.92 | 23.32 | 26.39 | 29.98 | 44.48 | | |

(T=4 ideal = ncu bytes of the kernels at T = 4 / 238.4 GB/s; the T=1 ideal is 17.7 ms, T=2 about 19.4, T=8 about 26.9 ms: 92 % / 87 % / 79 % / 66 % efficiency at T = 1 / 2 / 4 / 8.)

From T=1 (19.2) to the 31.3 ms of verify + accept/replay + catch-up at T=4: **+8.7 ms rows (MoE +6.3, GDN +1.3, QSA +0.7, HC +0.5), +0.7 ms accept / replay / commit, +2.6 ms drafter catch-up and first draft.** Of the 8.7 ms, about 4.5 ms are bytes you cannot avoid with 4 rows (the expert union grows from 8 to 21 experts per layer: +0.9 GB = +3.8 ms; attention rows, GDN state / conv, lm_head writes +0.7 ms) and **about 4.2 ms are efficiency** (T = 4 loses 5.8 ms against its byte floor, T = 1 already loses 1.6): the verify's absolute loss is MoE 3.4 ms (down 2.3 = 119 vs 61 us x 40, union / top-k / requant 0.7, gate/up 0.35), GDN 1.4 (out_proj 1.0), HC 0.5, QSA rows 0.45.
The 0.68 ms accept / replay / commit is 30 launches of the GDN replay kernel (21.7 us each at 82 % of B: it re-runs the committed rows from the old state after a partial accept; it is a 3.5 us no-op when all rows are committed, as in the K = 1 runs); it is at its byte floor, the only way to remove it is to avoid partial accepts or to snapshot per-row states (more bytes).
The drafter catch-up (2.6 ms) is the MTP layer over T rows: draft `lm_head` over the first 65536 rows 1.18 ms (268.6 MB bf16, 95 % of B), drafter MoE with BF16 experts 0.73 ms (105 + 53 MB per catch-up at T = 4, 90 % of B), the rest (GEMVs, HC, attention) 0.7 ms. Each chain step is 1.93 ms (lm_head 1.16 ms, MoE 0.25, rest 0.5).

### 2.3 Per kernel, T = 4, 128 context (ncu bytes + nsys time; one verify pass has 40 layers)

ncu: eager cycle, `--cache-control all --clock-control none`, windows = first 90 launches (embed, layers 0 - 3 with the first QSA layer, PLE) and launches 690 - 800 (last layer, final HC, lm_head, accept, 30 replay kernels, commit, drafter catch-up, first draft, first chain step); the MoE gate/up and down kernels of all 40 layers come from the union run (section 2.4).
"MB" = bytes filled from memory, which equals the kernel's weight / state bytes within 1 - 5 % everywhere: **no kernel reads more than its ideal bytes**, so the whole gap to the floor is time efficiency, not traffic. us and % of B use the nsys critical-path time per launch (under PDL the HC down / up split is distorted by attribution, so HC is given per pair).

| kernel (per layer unless noted) | grid x block, regs, waves | MB read / written | ideal us | us (nsys) | GB/s, % of B | L2 hit | occupancy ach / theo | top stalls (% of stall) |
|---|---|---|---|---|---|---|---|---|
| GDN in-proj GEMV `rgemv<2048,4>` (30) | 91 x 256, 128, 0.95 | 26.4 / 1.5 | 117 | 123 | 226, 95 % | 9 % | 30 / 33 | long_scoreboard 66 |
| GDN conv rows (30) | 128 x 256, 25, 0.44 | 0.2 / 0.1 | | 2 | | 62 | 43 / 100 | long_scoreboard 57 |
| GDN recurrence rows `rgdn_rec` (30, state in registers over T rows) | 64 x 256, 86, 0.67 | 2.2 / 2.1 | 18 | 22 | 195, 82 % | 3 | 22 / 33 | long_scoreboard 66, barrier 11 |
| GDN out_proj rows `rgemv<4096,4>` (30) | 86 x 256, 128, 0.90 | 9.1 / 0.9 | 38 | **76** | 131, **55 %** | 35 | 29.5 / 33 | **no_instruction 35**, long_sb 25, lg_throttle 11 |
| HC down + up/mix `rhc_*` (81 pairs) | 132 / 128 x 256, 107 / 125, **1.38 / 1.33** | 8.7 / 0.2 | 37 | 43.4 | 205, 86 % | 42 / 18 | 30 / 33 | long_scoreboard 74 |
| router + shared-gate GEMV (40) | 33 x 256, 128, 0.34 | 1.2 / 0 | 5 | 4 | | 41 | 16.5 / 33 | no_instruction 52, lg_throttle 20 |
| MoE top-k (40) | 4 x 256 | 0 | | 3.5 | | | | wait 35 |
| MoE union `rmoe_union` (40; **1 CTA, 1 thread works**) | 1 x 32 | 0 | | **12.2** | | | 2 / 50 | long_sb 41, wait 40 |
| MoE gate/up `rmoe_gate_up<0,4>` (40) | 544 x 256, 128, 5.67 | **29.0** (13.5 - 39.0) / 0.5 | 122 | 130 | 213, 89 % | 24 | 32 / 33 | no_instruction 25, barrier 18, long_sb 14 |
| MoE requant (40) | 36 x 32 | 0.1 / 0.14 | | 2.6 | | | | |
| MoE down + combine `rmoe_down_nv` (40) | **48 x 256, 168, 1.0** | **14.5** (11.7 - 17.6) / 0.3 | 61 | **119** | 117, **49 %** | 14 | **16.7 / 16.7** | long_sb 63, wait 13 |
| QSA in-proj GEMV (10) | 95 x 256, 128, 0.99 | 22.2 / 1.1 | 93 | 105 | 224, 94 % | 9 | 32 / 33 | long_sb 60 |
| QSA rows: prep / select / split / combine (4 rows x 10) | 23 / 1 / 96 / 16 CTAs | 0.06 / 0.07 / 0.40 / 0.82 | | 2.6 / 1.1 / 3.9 / 5.3 per row | | | | long_sb 35 - 76 |
| QSA o_proj rows (10) | 86 x 256, 128, 0.90 | 8.9 / 0.9 | 37 | **74** | 132, **55 %** | 26 | 30 / 33 | no_instruction 36, lg_throttle 16 |
| `lm_head` GEMV (1, T rows share the read) | 96 x 256, 128, 1.0 | 1017.8 / 31 (written bytes include write-backs of lines dirtied by earlier kernels) | 4270 | 4445 | 229, 96 % | 3 | 33 / 33 | long_sb 52, short_sb 31 |
| draft `lm_head` over 65536 rows (1 per draft) | 96 x 256, 104 | 268.6 / 2 | 1127 | 1183 | 227, 95 % | 1 | 33 / 33 | long_sb 95 |
| drafter MoE, BF16 experts, catch-up T=4 (gate/up + down) | 544 x 256 / 96 x 256 | 105.0 + 52.6 | 661 | 733 (473 + 260) | 215, 90 % | 1 / 5 | 15 / 17, 31 / 33 | long_sb 90 / 73 |
| GDN replay `rgdn_rec` (30, after partial accept) | 64 x 256 | 2.2 / 2.1 | 18 | 21.7 | 195, 82 % | 3 | 22 / 33 | long_sb 73 |

Reading the stall column: `long_scoreboard` is "waiting for a global load"; the GEMV kernels are memory-latency-bound with about one third occupancy (128 registers, 2 CTAs of 8 warps per SM, one wave) and still reach 93 - 98 % of B, so that is not a defect by itself. The multi-row kernels that fall below 85 % do so for different reasons:
MoE down (one CTA per SM, 8 warps, each (expert, row) pair is a dot product with a 4-step shuffle reduction executed one after the other: not enough loads in flight per SM, 49 % of B), the 4-row `<4096,4>` GEMVs (33 - 39 % `no_instruction`, i.e. instruction-fetch stalls in the T-unrolled body, 55 % of B; the QSA o_proj has no prologue and shows the same), HC (1.38 waves: with 107 / 125 registers only 2 CTAs fit per SM, so 132 CTAs leave a 36-CTA tail wave), router (33 CTAs on 48 SMs; 4 us, nothing to win).

### 2.4 T = 2 and T = 8 (same kernels)

| | T=2 | T=4 | T=8 |
|---|---|---|---|
| distinct experts per layer (union; mean, min - max over 40 layers, real consecutive tokens) | **13.3** | **21.2** (13.5 - 29.7) | **34.6** (16.8 - 53.1) |
| MoE gate/up MB per layer, ideal us at B / measured us (nsys) | 19.8 / 83 / 88.6 (95 %) | 29.0 / 122 / 130 (89 %) | 44.7 / 188 / 217 (87 %) |
| MoE down MB, ideal us / measured us | 9.9 / 42 / **70.7** (59 %) | 14.5 / 61 / **119** (49 %) | 22.2 / 93 / **237** (39 %) |
| MoE union kernel us x 40 | 4.7 x 40 = 0.19 ms | 12.2 x 40 = 0.49 ms | 36 x 40 = 1.43 ms |
| GDN out_proj us / launch (floor 38) | 62 | 76 | 105 |
| gate/up grid | 288 CTAs | 544 | 1056 |
| verify total (graph + PDL) / byte floor | 22.17 / 19.4 | 27.98 / 22.2 | 40.73 / 26.6 |

Union sizes come from the ncu byte counts (gate/up = 4.19 MB BF16 shared expert + 1.17 MB per routed expert, down = 2.10 MB + 0.59 MB per expert), T = 2 from the first window of the T = 2 cycle, T = 4 / 8 from all 40 layers of `spec_test_verify` on the real continuation of strata128.
32 (T = 4) or 64 (T = 8) uniform random expert draws out of 256 would give 30 or 57 distinct experts, so the real routing is strongly skewed (some experts are chosen by many rows); the union grows 8 -> 13 -> 21 -> 35 experts for T = 1 -> 2 -> 4 -> 8 and the MoE bytes per generated token fall accordingly.

### 2.5 8K context (ncu T = 4, first window)

QSA rows at 8K: `qsa_select` 0.62 MB read, 57 - 70 us in ncu (30 us in the real run; 1 CTA x 1024 threads, 40 % `mio_throttle`: it is shared-memory-bound, not bandwidth-bound), `attn_split` reads 4.25 MB (the top-512 blocks; constant for every context above 2K): 33 us for the first row (cold, 158 GB/s in ncu), about 20 us for rows 2 - 4 of the same sequence, which re-read the same blocks from L2; `attn_prep` and `attn_combine` 2.6 / 5.3 us.
Per row and layer about 54 us at T = 4 (65 us for a lone T=1 row). The MoE, GDN, HC kernels are identical to 128 context (union 21.2 -> 20.5, down 14.1 MB). Total QSA: 3.96 ms at T = 4 (2.22 ms at 128), 6.46 ms at T = 8 (3.18 ms), 2.69 ms at T = 2.

## 3. The T = 1 kernels that our own benches put below 85 % of B (ncu, in-graph numbers)

`q4m_fast_bench.py --kernels` (cold L2, events around single launches; today: `prof/json/fast_bench.log`) understates short kernels by the event / launch overhead (2 - 3 us). Same bytes (ncu) over the in-graph time (nsys, no PDL):

| kernel | bench % of B (today / Q3) | in graph, % of B | MB (ncu) | grid x block, regs, waves | occupancy ach / theo | stalls | what limits it | realistic gain |
|---|---|---|---|---|---|---|---|---|
| MoE down + combine `moe_down_combine_kernel` | 64 / 65 | **76** (38.7 us, floor 29.4) | 7.0 | 96 x 256, 128, 1.0 | 39 / 33 | long_sb 32, lg_throttle 30, mio_throttle 9 | stall profile says LSU queues (lg_throttle + mio_throttle 39 %): many small loads in the combine / shared-expert part; one wave of 96 CTAs | 38.7 -> 32 us: 0.27 ms |
| router + shared-gate GEMV | 44 / 49 | **58** (8.3 us, floor 4.8) | 1.14 | **33 x 256**, 109, 0.34 | 23 / 33 | no_instruction 34 - 69, long_sb 24 | 15 of 48 SMs idle, 8 us of latency; 40 launches | 8.3 -> 5.5 us: 0.11 ms |
| HC down + inject | 77 / 80 | **85** (21.5 us, floor 18.2) | 4.34 | 132 x 256, 64, 0.69 | 50 / 67 | mio_throttle 27, lg_throttle 21 | LSU-bound (many 16 B loads per thread) | to 90 %: 0.09 ms |
| HC up + mix | 72 / 75 | **86** (21.1 us, floor 18.0) | 4.30 | 128 x 256, 75, 0.89 | 39 / 50 | long_sb 65, lg_throttle 16 | latency-bound (0.89 wave) | to 90 %: 0.08 ms |
| GDN out_proj (gated-norm prologue) | 74 / 79 | **83** (45.4 us, floor 37.6) | 8.95 | 86 x 256, 112, 0.90 | 31 / 33 | long_sb 36, lg_throttle 28 | probably the gated-norm prologue (4096 values, computed inside the GEMV kernel) ahead of the first weight load; lg_throttle 28 % | to 92 %: 0.12 ms |
| MoE gate/up (reported for completeness) | 79 / 82 | 88 | 13.95 | 96 x 256, 128, 1.0 | 31 / 33 | no_instruction 41, long_sb 22 | | to 92 %: 0.1 ms |

So at T = 1 the "below 85 %" list shrinks to MoE down (76 %) and the router (58 %), HC and out_proj sit at 83 - 86 % in the graph. **Everything at T = 1 together is worth about 0.7 ms (3.6 %, +1.9 tok/s)**; the multi-row versions of the same kernels (section 2) are where the money is.

## 4. Chunked prefill, 8K and 64K

Driver `q4m_prof_driver.py prefill` (prefixes of the frozen `l128k` prompt, bf16 KV, `pf_configure()` defaults, one warm-up, one prefill per report; `prof/nsys/prefill.{1..4}.nsys-rep`, analysis `prof/rep/prefill.*.txt`, roles assigned by `prof_nsys_prefill.py`).

| | 8K, chunk 8192 | 8K, chunk 1024 | 64K, chunk 8192 | 64K, chunk 1024 |
|---|---|---|---|---|
| wall (tok/s) | 1292 ms (5937) | 1752 ms (4676) | 11537 ms (5680) | 15349 ms (4270) |
| GPU busy | 99.7 % | 98.7 % | 99.7 % | 98.7 % |
| idle gaps < 20 us / >= 20 us (count) | 3 ms / 0.3 ms (11) | 23 ms / 0.6 ms (20) | 33 ms / 2 ms (68) | 192 ms / 7 ms (242) |
| kernel launches | 1344 | 9787 | 13587 | 80531 |
| **MoE routed experts** (grouped NVFP4 GEMM gate/up + down) | 187 ms (14.5 %) | **665 ms (38.5 %)** | 1500 ms (13.0 %) | **5290 ms (34.9 %)** |
| MoE other (finalize, route / quant / sort, shared expert, router GEMM) | 171 (13.3 %) | 167 | 1370 (11.9 %) | 1342 |
| HC (rms-norm, down GEMM, split-K reduce, mix GEMM) | 332 (25.8 %) | 256 (14.8 %) | 2664 (23.2 %) | 2069 (13.7 %) |
| attention projections (in-proj MXFP8, out_proj, small GEMMs) | 266 (20.7 %) | 299 | 2134 (18.6 %) | 2437 |
| GDN core (conv, prep, chunk recurrence, gated norm) | 156 (12.1 %) | 150 | 1261 (11.0 %) | 1221 |
| QSA attention + select / indexer + prepare | 162 (12.6 %) | 175 | 2472 (21.5 %) | 2668 |
| PLE / embed / other | 13 | 16 | 101 | 124 |

* **Gaps and launch overhead are not the story**: the GPU is busy 98.7 - 99.7 % of the wall; at chunk 1024 there are 6 - 9 x more launches but the idle time is 1.3 % (23 ms at 8K, 192 ms at 64K, an average of 2.4 us per launch); the 242 gaps of 20 us or more sum to 7 ms (the host between chunks).
* **MoE prefill vs GEMM:** at chunk 8192 the routed-expert grouped GEMMs are 13.0 - 14.5 % of the time (compute-bound: 187 ms for 18 GB of weights = 40 % of B; 22.8 us per token), the dense GEMMs and HC together are the largest block (attention projections 19 - 21 %, HC 23 - 26 %), and attention grows with context (QSA attention + select 12.6 % at 8K, 21.5 % at 64K; Q4 measured 3.8 s attention + 2.6 s select at 128K).
* **The chunk-1024 overhead is entirely the MoE experts: +478 ms at 8K** (the total difference is +460 ms; the other classes are 18 ms faster at 1024, HC even 76 ms faster, because the 1024 x 8192 bf16 activation (16.8 MB) fits in the L2, which is 24 MiB per NVIDIA's spec; not read from the device here). A 1024-row chunk routes 8192 (token, expert) pairs over 256 experts, so every expert is touched in every layer: **each chunk streams all 256 x (1.17 + 0.59) MB x 40 layers = 18 GB** of expert weights = 76 ms at B; measured 83 ms per chunk (665 / 8) = 91 % of B.
  At 8192 rows the same kernels take 187 ms for the whole 8K prompt. Model: expert time per chunk = max(76 - 83 ms weight stream, 22.8 us x rows); the crossover is about 3.5K rows, so **chunk 4096 should already get ~97 % of the chunk-8192 benefit** (23 us per token against 81 us at 1024; 2048 would still be 40 us per token, +145 ms at 8K).
* **Q8's 26 - 31 %** is reproduced (26.3 % lower throughput at 8K, 24.8 % at 64K). Fix options: (a) a compute chunk of 4096 - 8192 with the snapshot taken on the 1024 grid (the GDN chunk kernel and the cache writes are chunk-invariant bitwise, Q4-5); (b) with several concurrent prompts, concatenate their MoE rows (the MoE is row-wise independent; GDN / attention stay per sequence), 4 x 1024 rows = the 4096 case.
* **HC in prefill (23 - 26 % at large chunks)**: per HC module and 8192-row chunk the `rms_kernel` writes xn (134 MB read + 134 MB written in 1.1 ms: at B), the down GEMM with split-K 4 reads it again (134 MB in 1.35 ms = 42 % of B) and the HC-mix GEMM a third time (about 200 MB in 1.53 ms = 55 % of B); 81 modules per chunk. Fusing the rms-norm into the HC-down GEMM prologue (about 6 % of prefill) and bringing the two GEMMs towards B would be worth about 5 - 12 % of prefill.

## 5. HTTP server under one request

`prof_http.sh` (the `nsys launch` session flow was rejected by nsys: `--cpuctxsw` is not accepted by `launch`, so the fallback ran: `nsys profile` over the whole server lifetime, `--trace=cuda,nvtx,osrt`), server `python3 -m server --max-seq 16384 --kv-fmt bf16 --cache-gib 1`, two 64-token warm-up requests, then one 192-token chat completion (non-streaming, `x-dgxi-debug: 1`, 46-token prompt, K auto, default settings). Report `prof/nsys/http_full.nsys-rep` (16 MB).
Server's own stats: TTFT 86.3 ms, decode 2497 ms for 191 emitted tokens in 100 cycles (76.5 tok/s, 24.97 ms per cycle), alpha_1 0.91 (91 of 100 drafts accepted), 99 of 100 cycles with K = 1 (auto-K). Wall of the request 2586 ms.
From the kernel timeline (166 cycles incl. the warm-ups, 698 kernels per K = 1 cycle):

* period between consecutive cycle starts (`spec_prep_kernel` to `spec_prep_kernel`): median 24.88 ms (p10 24.20, p90 26.09);
* GPU work of a cycle (first to last kernel): median 24.57 ms; the same cycle in the profiling driver is 24.35 ms;
* **gap between the last kernel of a cycle and the first kernel of the next: median 307 us (p90 341 us, max 707 us) = 1.2 % of the cycle**: the host sync (`cudaMemcpyAsync` of `SpecDev` + stream sync), the `Runner` / Python bookkeeping and the next graph launch (not separated further). Nothing else (no long host stalls, no idle periods inside the request).
* Pipelining the next graph launch behind the result read (the device already carries the state; only K and the stop test need the host) would give back at most 0.3 ms per cycle: +0.9 tok/s at 75 tok/s. Streaming (SSE) was not measured here.

## 6. Ranked fix list

Gain per verify (graph + PDL, 128 context unless noted); tok/s at the single-stream operating points K = 1 (cycle 24.7 ms, 75 tok/s) and K = 3 (35.9 ms, 67 tok/s): tok/s gain = tok/s x ms / cycle. "4 seq" = value when 4 sequences are verified in one T = 4 or 8 step. Estimates assume the fixed kernels reach about 85 - 90 % of B.

| # | fix | where | gain ms per verify T=2 / 4 / 8 | tok/s at K=1 / K=3 | effort | 4 seq |
|---|---|---|---|---|---|---|
| 1 | **MoE down + combine, multi-row**: more CTAs / warps per SM (drop `__launch_bounds__(256,1)` and the 168 registers: 2 - 4 CTAs per SM, or split each expert's output rows over more warps), overlap the per-(expert, row) shuffle reductions; arithmetic unchanged, bitwise as before. Same for `rmoe_down_bf_kernel` (drafter) | `spec_moe.cu` | **1.0 / 2.0 / 4.5** | +3.0 / +3.7 | S - M | high: +4.5 ms at T = 8 |
| 2 | **QSA rows in one launch** (prep for all rows, then select / attention for all rows with the causal row mask, rows of different sequences are independent): removes 4 x T x 10 tiny launches and the one-CTA select per row | `spec.cpp` loop, `fast_attn.cu` | 128 ctx: 0.1 / 0.3 / 0.8; **8K: 0.4 / 1.2 / 3.0**; 32K: ~3 at T=4 | +0.3 (128), +1.1 (8K) / +0.6, +2.1 | M | essential at 8K - 32K |
| 3 | **GDN out_proj and QSA o_proj multi-row kernels** (`rgemv<4096,T>`: 76 / 74 us at T=4 vs 45 / 41 at T=1, floor 38 / 37): fix the instruction-fetch stalls (smaller T-unrolled body or split rows over warps), compute the gated norm once per row instead of once per CTA | `spec_gemv.cu` | 0.5 / 1.0 / 2.2 | +1.5 / +1.9 | M | high |
| 4 | **Fuse MoE top-k + union + requant** (3 kernels, the union is one thread: 12 us at T=4, 36 us at T=8, x 40 layers) | `spec_moe.cu` | 0.25 / 0.65 / 1.5 | +0.8 / +1.2 | S | +1.5 ms at T=8 |
| 5 | **Draft `lm_head` and drafter MoE in a smaller format** (FP8 or NVFP4 copy of the 65536-row head: 268.6 MB bf16 = 1.18 ms per draft; BF16 drafter experts 0.73 ms at T=4 catch-up, 0.25 ms per chain step) | `spec.cpp`, weights | K=1: 0.55 + 0.3; K=3: 1.7 + 0.8 | +2.6 / +4.7 (acceptance must be re-checked) | M - L | the head is read once per chain step for all sequences: halves the per-sequence share |
| 6 | **HC rows**: 107 / 125 registers -> 2 CTAs per SM -> 132 / 128 CTAs = 1.38 waves; get to <= 96 CTAs or <= 85 registers (3 CTAs per SM) | `spec_hc.cu` | 0.1 / 0.5 / 1.5 | +0.3 / +0.9 | S - M | +1.5 ms at T=8 |
| 7 | Prefill: compute chunk 4096 - 8192 on the 1024 snapshot grid, or concatenate MoE rows of concurrent prefills | `session.cpp`, `pf_q4m_driver.cpp` | n/a (TTFT: -460 ms at 8K, -3.8 s at 64K, -24 % time) | | M | big: 4 x 1024 rows share the expert stream |
| 8 | Prefill HC: fuse rms-norm into the HC-down GEMM, one pass for down + mix (HC 23 - 26 % at 8192-row chunks, ~40 % of B) | `pf_q4m_*.cu` | n/a (5 - 10 % of prefill) | | M - L | |
| 9 | Host: launch the next graph before reading the previous result (device state carries) | `session.cpp`, `spec.cpp` | 0.3 ms per cycle | +0.9 / +0.5 | S - M | per cycle, so amortised over 4 sequences |
| 10 | T = 1 kernels (MoE down 0.27, gate/up 0.1, router 0.11, HC 0.17, out_proj 0.12 ms) | `fast_*.cu` | 0.7 ms per T=1 step | +1.9 tok/s at T=1 (52 -> 54) | M each, small | the same kernels at T = 1 are the chain steps |
| - | GDN replay (0.65 ms at T = 4), `lm_head`, GDN / QSA in-proj, PLE | | at the floor (82 - 98 % of B) | | | `lm_head` is shared by all rows: the best amortised kernel |

Items 1 - 4 together: **about -1.8 ms at T = 2 (22.2 -> 20.4), -3.9 ms at T = 4 (28.0 -> 24.1, 92 % of the byte floor, the T = 1 efficiency) and -9 ms at T = 8 (40.7 -> 31.7)** at 128 context, for the same arithmetic; at 8K add the larger QSA gain (T = 8: -11 ms). Items 5 and 9 add 1 - 2.5 ms per cycle at K >= 2. At the single-stream operating points items 1 - 4 are worth -1.8 ms of 24.7 (75 -> 80 tok/s) at K = 1 and -3.9 ms of 35.9 (67 -> 74 tok/s) at K = 3.

## 7. What changes when the rows come from 4 different sequences

(measured where stated, otherwise estimated from the kernel structure and the numbers above)

1. **MoE expert union.** Measured: for T = 4 the verify of 4 consecutive real tokens (one sequence) touches 21.2 distinct experts per layer on average (13.5 - 29.7); `nsys` on the same verify with 4 tokens taken from unrelated text and with 4 uniformly random vocabulary ids gives about the **same** MoE time (gate/up 5.38 / 5.47 / 5.35 ms, down 4.62 / 4.87 / 4.59 ms at T = 4, within 5 %; T = 8: 8.71 / 7.90 / 9.10 and 9.45 / 8.83 / 9.62 ms: unrelated text -9 %, random ids +4 %).
   Rows of different sequences therefore do not enlarge the union beyond what 4 rows of one sequence already cost (in this routing the rows of one sequence are already nearly independent draws from a skewed distribution); expect T = 4: ~21 - 23 experts, T = 8 (4 sequences x 2 rows): ~35 - 38. The bytes per generated token still fall: 21.0 MB per layer for one T = 1 token, 10.9 MB per token at T = 4, 8.4 MB per token at T = 8.
   MoE kernel behaviour is as in section 2.4 (gate/up at 87 - 95 % of B, down at 39 - 59 %: fix 1 matters more the more rows). The union kernel and the per-layer `n_u` / mask tables are per step, not per sequence: they carry a (row -> expert slot) mask for all rows, so ragged rows from several sequences need no change there.
2. **Attention rows.** Rows of one sequence read the same selected KV blocks (the top-512 blocks, 4.25 MB per layer, constant above 2K context), so rows 2 - 4 hit L2 (attention split + combine about 21 us per row-layer in a T = 4 verify against 31.6 us cold, Q3 bench). Rows of 4 sequences read 4 different KV caches: every row is cold (+0.3 ms per verify at 8K) and the KV traffic is 4 x 42 MB = 170 MB per step (0.7 ms at B). In exchange the rows are **independent** (no write-then-read ordering inside the verify), so all rows of all sequences can go in one launch per phase: the select kernel (one CTA of 1024 threads per row, 30 us at 8K, 97 us at 32K) then runs on 4 SMs in parallel instead of in series.
   At 8K the serial per-row QSA cost is 3.96 ms at T = 4 and 6.46 ms at T = 8 against 2.08 ms at T = 1; with one launch per phase it falls to the cost of one row (~1.5 - 2.5 ms). Context lengths differ per sequence (positions in `FastCtl` are per row already); the select kernel's cost follows each sequence's length.
3. **GDN rows.** In a single-sequence verify the recurrent state (2.2 MB read + 2.1 MB written per layer) is read once for all T rows (registers carry it over the T sequential rows), 0.13 GB per step. Four sequences have four states: **0.52 GB per step = +0.4 GB = +1.6 ms at B**; the conv state and replay are per sequence, and a partial accept in one sequence requires a replay of that sequence only (21.7 us per layer each, but a replay launch could take the 4 sequences' counts as a vector). The recurrence kernel today has 64 CTAs at 22 % occupancy and is serial over rows; with 4 sequences it has 256 CTAs and can run the sequences in parallel, so the time grows less than the bytes (22 us -> ~30 us per layer, +0.3 ms) but the state traffic is what bounds it. GDN in-proj / out_proj weights are read once for all rows regardless of sequence.
4. **HC, in-proj GEMVs, router, lm_head, PLE**: weights read once for all rows: unchanged (lm_head 4.4 ms at T = 1 .. 8, 96 % of B), HC rows scale with the row count only through the wave quantisation (fix 6); the `lm_head` cost per generated token falls from 4.4 ms to 1.1 ms.
5. **Drafter.** One catch-up over T rows and K - 1 chain steps with T' = sequences rows: the draft `lm_head` (1.16 ms) and the BF16 drafter experts' weights are read once per chain step for all sequences, so per-sequence draft cost drops with the number of sequences. The drafter MoE union grows with the rows (T = 4: 105 + 53 MB read per catch-up, 0.73 ms; chain step 0.25 ms). Graphs: one per (rows, K) shape; with per-sequence K chosen by auto-K a mixed batch needs masking to a common shape (the existing `active` flag skips GEMVs only, not the HC / MoE kernels).
6. **Accept / commit / sampling** are per sequence (`SpecDev` x 4); one host sync per cycle for all sequences stays. The 0.3 ms host gap is shared, i.e. 4x cheaper per request.
7. **Prefill of the 4th request while 3 decode** is a separate problem: a 1024-row prefill chunk costs ~215 ms (1752 ms / 8 chunks at 8K, 83 ms of it the expert stream) and would stall the decode of the others for that long; chunk interleaving needs smaller prefill slices or the prefill MoE batched over requests (fix 7).

Aggregate decode throughput at 128 context (GPU time per step from the table in 2.1, 4 independent sequences; "per request" = / 4):

| scheme | step time | tokens per step | aggregate tok/s | per request |
|---|---|---|---|---|
| one request at a time, T = 1 | 19.2 ms | 1 | 52 | 52 (others wait) |
| one request at a time, K = 1 speculation (today) | 24.7 ms (host included) | 1.9 | 75 | 75 / 4 shared = 19 each when 4 are queued |
| 4 sequences in one T = 4 verify, no speculation (needs the multi-sequence engine state) | 28.0 + 0.1 | 4 | **142** | 36 |
| 4 sequences, K = 1 each (T = 8; no chain step at K = 1) | 40.7 + 0.7 + 3.2 + 0.4 = 45.0 ms | 7.4 | **165** | 41 |
| same after fixes 1 - 4 (T = 4 no speculation / T = 8 with K = 1) | ~24.2 / ~36 | 4 / 7.4 | **~165 / ~205** | 41 / 51 |
| T = 8 (K = 1) at 8K contexts, today's kernels (+1.6 ms GDN states, +0.4 ms cold KV) | ~51 | 7.4 | ~145 | 36 |
| T = 8 (K = 1) at 8K after fixes 1 - 4 | ~40 | 7.4 | ~185 | 46 |

(8K: 44.5 + 0.7 + 3.6 + 0.4 + 1.6 + 0.4 ms; per-row QSA serialisation is 6.5 ms of the T = 8 verify, fix 2 removes most of it.) Against today's one-at-a-time speculative serving (75 tok/s total) the batched step gives 1.9x (T = 4 without speculation) to 2.2x (T = 8, K = 1); K > 1 per sequence loses: each extra row costs ~3.2 ms (+16 % of a T = 1 step) and buys 0.2 - 0.5 expected tokens (Q5: alpha_2 about 0.45).

## 8. Method, limits, files

* Windows (all under the lock, all as root + `SYS_ADMIN`, `prof/logs/status.txt`): w1 (20:50 - 20:53 CET) nsys decode / spec / spec_eager / prefill; w2 (22:00 - 22:58 CET) fast bench, HTTP, nsys K = 2, 7, union variants, GPU-metrics try, ncu. Total lock time 61 min; memory floor check and watchdog as required; no other container touched.
* **nsys:** `--trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node`, capture range via `cuProfilerStart/Stop` around the measured steps / cycles. Kernel time shares are **critical-path shares** (end - max(start, latest previous end)), which add up to the busy time; with PDL the raw durations of consecutive kernels overlap (sum 27.1 ms for a 19.2 ms step), so per-kernel numbers of a PDL graph move time between neighbours (HC down / up, MoE gate/up / down at T=1); group totals are exact. For T = 1 kernel efficiency the no-PDL graph was used.
* **ncu:** `--clock-control none --cache-control all --replay-mode kernel`, sections Occupancy, WarpStateStats, LaunchStats plus `lts__d_sectors_fill_sysmem`, `lts__t_sectors_aperture_sysmem_op_{read,write}`, `lts__t_sectors_srcunit_tex_op_{read,write}`, `lts__t_sector_hit_rate`, `lts__throughput`, `sm__warps_active`. The first attempt (all kernels of a decode step and of 4 cycles, 16 passes per kernel) ran at 3.3 s per kernel and was stopped after 67 kernels (the decode window of layers 0 - 4 is `decode128.ncu-rep`, loadable); the spec cycles were then profiled in launch windows (`--launch-skip / --launch-count`): T = 4 at 128 context (launches 0 - 90 and 690 - 800), T = 4 at 8K (0 - 90), T = 2 at 128 (0 - 70), T = 1 tail (440 - 478), and the MoE gate/up and down kernels of all 40 layers at T = 4 and T = 8 (`spec_test_verify` on real tokens). **Not profiled with ncu:** T = 2 at 8K, T = 1 at 8K (nsys only), the middle layers of the T = 4 verify other than the MoE (identical kernels, same shapes), the union variants B / C (nsys only), PC sampling / source counters.
* ncu replay includes the memory save / restore of the sampled kernel, so ncu times are 1.3 - 1.6x the real ones; GB/s in ncu rows are not used.
* The union-size estimate assumes 1.17 MB per NVFP4 expert in gate/up and 0.59 MB in down (from the T = 1 kernel: 13.8 MB = 4.19 MB BF16 shared expert + 8 x 1.2 MB); it matches the T = 1 byte counts to 1 %.
* Prompts are strata128 / strata8k as in Q5; at 8K the cycle includes the acceptance of that prompt (alpha_1 0.71 at K = 1, 0.86 at K = 3), which moves the number of partial accepts and with it the replay cost (0.12 - 0.7 ms) but not the verify.
* Estimates in sections 6 and 7 are extrapolations from measured per-kernel times and bytes, not measurements; the fixed kernels are assumed to reach 85 - 90 % of B.

Files (box, `~/src/dgx-infer-q4m-prof/`): `prof/nsys/*.nsys-rep` (+ `.sqlite` exports), `prof/ncu/*.ncu-rep`, `prof/json/*.json` (driver outputs, bench), `prof/rep/*.txt|json` (analysis), `prof/logs/*.log` (`status.txt`, `nsys.log`, `ncu.log`, `http*.log`).
Scripts (new, in `tools/q4m_cuda/`, not committed): `run_gpu_prof.sh` (lock window, root + SYS_ADMIN, Nsight mounts), `prof_env.sh`, `prof_smoke.sh`, `prof_w1.sh` / `prof_w2.sh` (window scripts), `prof_nsys.sh`, `prof_ncu.sh` (the second half is the sampled-window set that actually ran; steps were dropped during the run through `prof/skip.txt`, honoured by `q4m_prof_driver2.py`, which is `q4m_prof_driver.py` plus that switch), `prof_http.sh`, `prof_http_client.py`, `q4m_prof_driver.py` (decode / spec / union / prefill modes), `prof_nsys_report.py`, `prof_nsys_prefill.py`, `prof_ncu_report.py`, `prof_ncu_roles.py`, `prof_compare.py`.
Reproduce: `ssh gx10`, `cd ~/src/dgx-infer-q4m-prof`, `tools/q4m_cuda/run_gpu_prof.sh w1 tools/q4m_cuda/prof_w1.sh` (nsys), `... w2 tools/q4m_cuda/prof_w2.sh` (HTTP, extra nsys, ncu), then e.g. `python3 tools/q4m_cuda/prof_nsys_report.py prof/nsys/spec.2.nsys-rep --top 40` and `python3 tools/q4m_cuda/prof_ncu_roles.py --nsys prof/rep/spec.2.json --phase verify prof/ncu/spec128_K3_w1.ncu-rep prof/ncu/spec128_K3_w3.ncu-rep`.
