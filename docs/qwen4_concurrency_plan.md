# Qwen4 concurrency plan: aggregate decode tok/s at 2-4 concurrent requests (desk study, no implementation)

Status: 2026-12-04. Plan only. No GPU was used, the box was read over ssh (router-id files and docs only), nothing was changed or committed.
Labels: **M** measured (source named), **E** estimated (arithmetic shown). Base: `docs/qwen4_results.md` Q3-Q8b
Everything is in `csrc/engine_q4m`.
Metric (owner, final): **aggregate decode tok/s at 2-4 concurrent requests**; per-user speed may fall; one active request must stay at today's 65-78 tok/s.
vLLM's number at 1/2/4/8 is being measured elsewhere: section 2.3 gives the odds as a function of it. TensorFold figures (124.7 tok/s at 1 stream, 240 aggregate at 4 on a
Qwen3.6-35B-A3B NVFP4, one Spark) are as reported, not verified; the ratio 1.92x is used only as a sanity check.

## 0. Verdict

| | |
|---|---|
| Best design | **Batched speculative verify with K = 1 (2 rows per sequence), 4 sequences = 8 rows = today's `TMAX`.** E: aggregate **137 tok/s at 4** (range 122-159), **110 at 2** (104-116), 131 at 3, against 73 for time-slicing (the single-user rate). x1.86 at 4, x1.50 at 2. Per user at 4: 34. |
| Why it works here | The 8-row verify kernels, the union MoE and the row-parallel QSA loop already take a per-row control block (`FastCtl`) and per-launch state pointers. A cross-sequence batch is mostly a **host-side change**: one verify graph per set of live slots, per-sequence launches for the sequence-coupled pieces (GDN conv/recurrence, PLE, accept, commit). Zero new arithmetic; probably zero kernel edits for the first version (section 3). |
| Effort | Slots + scheduler (needed by every design) 7-10 d; batched verify +8-11 d. **About 15-21 engineer-days to 137 tok/s at 4.** Time-slicing alone buys residency and fairness, not aggregate. |
| Single user | Same graphs, same kernels, same state: **0 % by construction**, budget up to 1-2 % for host indirection; gate at >= 98 % of today. A sequence alone in the batch mode is routed to today's path. |
| Beat vLLM at 4? | Depends on its number: about 70 % if vLLM at 4 is 120, 45 % at 140, 20 % at 160 (table 2.3). Cross-sequence expert overlap is low (rho_x = 0.062, 2.0x uniform) but it hurts little: the model moves -9 % with fully uniform routing. |
| Do not do | Batched T=1 without drafts (117 at 4: below K=1 batched, same plumbing); more than 8 rows (K = 2 at 3-4 sequences is **worse**, 92-100); lazy/paged KV before the 1M work needs it. |

## 1. Cost model for Qwen4

### 1.1 Bytes per step (E from the Q3 per-kernel table, checked against the 4.0 GB / 18.7 ms of Q3)

| item | MB per T=1 step | shared across sequences? | note |
|---|---|---|---|
| `lm_head` BF16 248,320 x 2048 | 1017 | **yes** (read once for all rows) | 4.4 ms of 18.7 (M, Q5.3) |
| GDN projections qkv+z+b+a (26.2 MB) and out_proj (8.65 MB), 30 layers | 1046 | yes | |
| QSA q/k/v/idx (22.1 MB) and o_proj (8.65 MB), 10 layers | 307 | yes | |
| HC down/up/inject, 80 modules x 8.4 MB | 671 | yes | 75-81 % of B |
| BF16 shared expert, 40 layers x 6.3 MB | 252 | yes | |
| router + shared gate, PLE key/value (one layer) | 84 | yes | |
| **shared total** | **3378** | | 82 % of the step |
| routed experts, 8 x 1.76 MB x 40 | 563 | **only the union**: 70.4 MB per "unit of U" (one more distinct expert in every layer) | NVFP4 weights + scales; 1.17 MB gate/up + 0.59 MB down per expert (from 13.6 / 6.8 MB per layer minus the shared expert) |
| GDN state read + write, 30 layers x 4.2 MB | 126 | **no**, per sequence | 62.9 MB state per sequence |
| QSA attention (top-512 blocks, 4.2 MB x 10) + select reads | 42 + ctx-dependent | no, **per row** | select 14 / 31 / 97 us per layer at 2K / 8K / 32K (M), about 390 us at 128K (E, linear) |
| **step total** | **4108** (M: about 4.0 GB) | | |

So only 14 % of a step's bytes (experts 563 MB) grow with the number of unrelated rows, and 4 % (state) with the number of sequences. The rest is amortised.
Routed experts per row: 8 of 256 (3.1 %). Expected union for R unrelated sequences x T rows, uniform: U = 256 (1 - (1 - 8/256)^(R T)): 8.0 (1 row), 15.8 (2), 30.5 (4), 57.4 (8), 102 (16).

### 1.2 Time model (E), calibrated on Q5 measurements

`cycle(R, K) = [18.5 + 5.6 K] (one sequence, M) + sum over added sequences i = 2..R of ( S + 0.3 + T r + m dU_i + T c_ctx ) + (K - 1) 2.0 + 0.1, then x 1.06 at >= 8 rows`, T = K + 1 rows per sequence.

| symbol | value | basis |
|---|---|---|
| single-sequence cycle | 18.5 + 5.6 K ms | Q5.3: K = 1 / 2 / 3 model 24.1 / 29.7 / 35.3 vs M 24.3 / 29.8 / 35.0 |
| m, ms per unit U | 0.36 | 70.4 MB / (0.82 x 238 GB/s); MoE kernels reach 65-82 % of B in isolation |
| r, ms per extra row, non-expert (HC, GEMV rows, per-row QSA launches, drafter catch-up) | 2.0 | the measured 3.6 ms per extra same-sequence verify row (Q5.3) minus 4.5 units of U x 0.36 (T = 2..4 union growth, section 2) |
| S, per added sequence | 0.9 + 0.3 | GDN recurrence 30 x 15 us + QSA attention 10 x 31 us + extra per-sequence launches |
| c_ctx, select + attention per row over the ctx-128 figure | 0 / 0.6 / 1.3 / 4.1 ms at 128 / 8K / 32K / 128K | Q3 (M at 8K, 32K), 128K extrapolated and consistent with the measured fall from 75 to 59.4 tok/s (Q7.4) |
| derate at 8 rows | x 1.06 | the measured solo T = 8 verify (44.3 ms eager) is 6 % above this model |
| drafter at K = 1 | first-draft `lm_head` over 65,536 rows batched over sequences: +0.1 per sequence | `rgemv` takes T <= 8 rows; today `lh.T = 1` (spec.cpp:625) |

Validation: solo K = 1 / 3 give 76.8 / 65.7 tok/s (M: 76.3 / 66.3). Sensitivity band used below: m 0.30-0.45, r 1.6-2.4, S 0.8-1.2, derate 1.0-1.06.
Note on the Q5 doc: it says the draft-vocabulary slice is 134 MB; 65,536 x 2048 x 2 B is 268 MB (1.2 ms at B, consistent with the measured 1.2 ms).

### 1.3 Cross-sequence expert overlap, measured on CPU (script `tools/eval/spec/q4m_expert_overlap.py`, 40 layers / 256 experts / top-8)

Data: `goldens/q4m/cutlass_a` p0-p4 and `cutlass_p5` p5 on the box (router_topk_ids and tokens.json only, 10 MB copied, read-only). 419 content rows after removing the 16-token shared
chat prefix and the template tail; three usable topics (code 53 rows, French 250, prose 116 = p3 + p4, the last 64 rows each); the "hello" group (30 rows) is below the 32-row floor and excluded.

| quantity | measured |
|---|---|
| **rho_x**, pooled over 96,800 cross-topic row pairs | **0.062** |
| equal weight per topic pair / bootstrap 95 % CI (rows resampled) | 0.055 / 0.052-0.058 |
| topic pairs code-French / code-prose / French-prose | 0.048 / 0.046 / 0.072 |
| uniform independent routing (8 of 256) | 0.031 |
| **ratio to uniform** | **1.97x** (1.76x equal weight) |
| rho_x with the third topic's 32 hottest experts removed | 0.043 (about 1.4x uniform) |
| experts never routed to in 419 rows (of 256 per layer) | 56 |
| two rows with the same input token | 0.127 (0.4 % of pairs) |
| **same-sequence rho(T)**, T = 2 / 4 / 8 | **0.72 / 0.66 / 0.69** |

Cross-sequence rho_x is about 2x uniform (a hot set), so unrelated rows add almost as many new experts as independent draws. The surprise is the **same-sequence** overlap:
consecutive rows of one sequence share 72 % of their experts at T = 2. Drafts are therefore cheap in expert bytes
(union per layer 8.0 / 13.1 / 17.5 / 21.4 / 33.9 for T = 1 / 2 / 3 / 4 / 8; the Q5 doc's estimate "about 25 at T = 4" was high) and a new sequence's rows are comparatively expensive. This is why one-draft-per-sequence beats deeper drafts once there are several sequences.

Mean distinct experts per layer U(R x T) (6000 draws; "mixed" = topics drawn with replacement, windows of the same prompt >= 16 rows apart, so it includes same-topic windows and is the upper bound on overlap for truly unrelated requests):

| R x T (rows) | distinct topics | mixed | one prompt, far apart | uniform | measured popularity |
|---|---|---|---|---|---|
| 1 x 2 (2) | 13.2 | 13.1 | | 15.8 | 14.9 |
| 2 x 1 (2) | 15.6 | 15.3 | 14.5 | 15.8 | 14.9 |
| 3 x 1 (3) | 22.7 | 21.9 | 19.7 | 23.3 | 21.0 |
| 4 x 1 (4) | | 27.9 | 24.0 | 30.5 | 26.5 |
| 2 x 2 (4) | 25.2 | 24.6 | 23.2 | 30.5 | 26.5 |
| 3 x 2 (6) | 36.3 | 34.7 | 29.8 | 44.4 | 36.2 |
| **4 x 2 (8)** | | **43.5** | 35.6 | 57.4 | 44.5 |
| 2 x 4 (8) | 40.0 | 39.0 | 36.1 | 57.4 | 44.5 |
| 4 x 4 (16) | | 65.5 | 51.8 | 102.0 | 69.5 |
| 1 x 8 (8, one sequence) | 33.9 | | | 57.4 | 44.5 |

Caveats: prefill rows, not decode rows (decode captures: only c1, c2 per prompt, token-confounded); three topics; p3/p4 are one story. Related requests (subagents of one repo) sit in the "mixed" to "one prompt" columns, i.e. cheaper. Bytes at 4 x 2 rows: 3.38 GB shared + 43.5 x 70.4 MB = 3.06 GB experts + 4 x 0.17 GB state + about 0.4 GB drafter = 7.5 GB per cycle for 7.4 tokens (1.0 GB per token, against 2.2 GB per token solo with spec). At the modelled 54 ms that is 140 GB/s, **59 % of B**: the 8-row batch is far from bandwidth-bound, the headroom is per-row latency and launch structure, not bytes (ceiling at 85 % of B: about 190 tok/s).

## 2. Estimated aggregate and per-user tok/s

### 2.1 By design, context 128 (aggregate / per user, tok/s; E unless marked)

Time-slicing uses 73.5 = 0.98 x the measured solo auto-K 75 (M, Q5.3 strata128). Solo K = 1 batched row is 76.8 (M: 76.3).

| users | (a) time-slice (resident slots) | (b) batched T=1, no drafts | **(c) batched verify, K = 1 (2 rows/seq)** | (c) best alternative K within 8 rows | (c) beyond 8 rows (K = 2, derated 0.85) |
|---|---|---|---|---|---|
| 1 | 73.5 / 73.5 (M 75) | 53.5 / 53.5 (M) | 76.8 / 76.8 (same path as today) | | |
| 2 | 73.5 / 36.8 | 82.9 / 41.4 | **110.3 / 55.2** | K = 3 (8 rows): 79.7 / 39.8 | |
| 3 | 73.5 / 24.5 | 102.4 / 34.1 | **130.7 / 43.6** (6 rows) | K = 2 (9 rows): above the cap | 92 / 31 |
| 4 | 73.5 / 18.4 | 116.7 / 29.2 | **137.0 / 34.3** (8 rows) | | 100 / 25 |
| **vs (a) at 4 / at 2** | 1.00 | x1.59 / x1.13 | **x1.86 / x1.50** | | x1.36 |

Arithmetic, 4 sequences K = 1: each added sequence costs S+0.3 (1.2) + 2 rows x r (4.0) + 0.36 x dU + 0.1, with dU at T = 2 from the mixed column (24.6 - 13.1 = 11.5, 34.7 - 24.6 = 10.1, 43.5 - 34.7 = 8.8):
9.44 + 8.94 + 8.47 = 26.85 ms on top of the solo 24.1; (24.1 + 26.85) x 1.06 (8 rows) = **54.0 ms** per cycle for 4 x 1.85 = 7.4 tokens, 137 tok/s. At 3 users (6 rows, no derate) 24.1 + 9.44 + 8.94 = 42.5 ms, 131 tok/s; at 2 users 33.5 ms, 110 tok/s. Model script: scratch `q4conc_model.py` (inputs are the tables above).

Sensitivity (aggregate, ctx 128): 4 users K = 1: **122 / 137 / 159** (low / central / high parameters); 2 users K = 1: 104 / 110 / 116; batched T=1 at 4: 105 / 117 / 127. With **uniform** routing instead of the measured U: 125 at 4 (-9 %), 4-user T=1 114. The result is insensitive to rho_x; it is sensitive to r and S, i.e. to per-row and per-sequence launch structure.

### 2.2 By context (aggregate / per user)

| ctx | (a) 4 users | (c) K=1, 2 users | (c) K=1, 3 users | (c) K=1, 4 users | (c) 4 users + row-parallel attention/select (stage 4, E: per-row ctx cost x 0.35) |
|---|---|---|---|---|---|
| 128 | 73.5 / 18.4 | 110.3 / 55.2 | 130.7 / 43.6 | 137.0 / 34.3 | 137 (no change) |
| 8K | 69.6 / 17.4 | 102.9 / 51.5 | 120.5 / 40.2 | 125.2 / 31.3 | 133 / 33.2 |
| 32K | 64.7 / 16.2 | 95.5 / 47.8 | 110.4 / 36.8 | 113.8 / 28.5 | 128 / 32.0 |
| 128K | 58.2 / 14.6 | 74.1 / 37.0 | 82.7 / 27.6 | 83.4 / 20.8 | 112 / 28.0 |

At long context every row pays its own select and attention (4.1 ms per row at 128K, M-extrapolated), the per-row launch loop is the cost, and batching saves only the weight bytes. A multi-row select/attention launch (row-to-slot table, TensorFold's "one-launch attention") is worth +34 % at 128K and nothing at 128 context.

### 2.3 Odds against vLLM at 4 concurrent requests (the number is pending)

| vLLM aggregate at 4 | 100 | 120 | 140 | 160 | 180 |
|---|---|---|---|---|---|
| P(ours >= it), (c) K=1 at ctx 128, E | 90 % | 70 % | 45 % | 20 % | 8 % |
| same after stage 4 and kernel tuning (+10 %) | 95 % | 85 % | 65 % | 35 % | 15 % |

How it was set: central 137, uniform-ish error band +-12 % (122-159 from the parameter sweep, model unvalidated at R > 1), i.e. roughly normal with sigma 12. Anchors for a prior on vLLM: our solo is 75, TensorFold-class engines get 1.9x from 1 to 4 streams; if vLLM's solo MTP rate on Qwen4 is X, expect about 1.9 X at 4 (X = 65 gives 125, X = 80 gives 150). **Fill in with the measured 1/2/4 values; if vLLM at 2 is above 110 or at 4 above 160 the goal is out of reach without stage 4 + kernel tuning.**
Also prefill: vLLM's concurrent numbers include prefill batching; ours are decode-only (section 4.5 for what interleaved prefill costs).

### 2.4 Prefill interleaving (what a new arrival costs the others), E from M prefill speeds

Serving chunk 1024 rows runs at 4064 tok/s (M, Q8.3) = 0.25 s. Decode cycles at 3 live users K = 1: 42.5 ms (E).

| decode cycles between prefill chunks (m) | prefill speed | decode share of wall | aggregate decode while a prefill runs (3 users) | worst inter-token stall |
|---|---|---|---|---|
| 0 (prefill first, as today) | 4064 tok/s | 0 | 0 | 0.25 s per chunk, whole prompt (e.g. 12 s at 50K) |
| 4 | 2440 | 40 % | 52 | 0.25 s |
| 8 | 1735 | 58 % | 76 | 0.25 s |
| 16 | 1090 | 73 % | 96 | 0.25 s |

Interleaving conserves work; it only bounds the stall to one chunk (0.25 s, 0.5 s at chunk 2048, which is bitwise-equal output, M Q4/Q7) and picks who waits. Keep chunk 1024 (the snapshot grid); a 2048 compute chunk with 1024-grid snapshots is the Q8 open item (26-31 % faster prefill).

## 3. Engine changes (csrc/engine_q4m, line numbers on this checkout)

Key observation: nearly every row kernel already receives a per-row `FastCtl` (spec.cpp:524 `spec_prep`) or a per-launch state pointer, and the sequence-coupled work is already launched in per-layer / per-row host loops. A batch of rows from several sequences is a different host loop over the same kernels.

| area | today (file:line) | change | kernel edit? |
|---|---|---|---|
| **per-sequence state slots** | `engine.hpp:254-260`: `pos_`, `ple_ctx_`, `kv_` (map layer -> kc/vc/raw, 11 entries incl. the drafter), `gdn_` (hist, S), `ple_hist_`; `spec.cpp:80-127` `SpecCtx`: `dev` (SpecDev), `ctl/mctl`, `S2` (GDN ping-pong, 63 MB, alloc `spec.cpp:214`), `mck` (drafter compressed keys, `:215`), `counts/pbits/samp`, `T_next/K_next`, `last`; `decode_fast.cpp:111` `f.ck` (compressed keys per attention layer) | `struct SeqSlot` = all of these; `Engine::slots_[4]`, `cur_` pointer; the existing 36 `kv_` / 22 `gdn_` / 20 `ple_hist_` / 45 `pos_` / 42 `ple_ctx_` / 29 `SpecCtx::dev` uses become `cur().x` (mechanical, same file set). Slot 0 is the existing storage: the single-sequence path is textually the same code | no |
| fixed bytes per slot | | GDN S 63 MB + S2 63 MB + conv hist 1.5 MB + PLE hist 0.15 MB + `counts` 1 MB + ctl = **about 0.13 GiB**; KV 26 KB per token (11 entries x 2304 B + compressed keys 704 B): 3.2 GiB at 128K | |
| **KV layout across slots** | flat `[max_seq]` per layer, allocated at load (`engine.cpp:61-77`) | stage 1: static slots, per-slot capacity (e.g. 1 x long + 3 x 128K, section 5); `cfg_.max_seq` in `SelArgs` (`spec.cpp:378`, `decode_fast.cpp:299`) and `mck/ck` sizing become per-slot. Stage 6 only: paged pool shared with the prefix cache (pages are already 64 rows x 11 entries = 1.62 MB, `kPageRows`, `state_snap_q4m.cpp`); needs block-table support in `attn_prep`, `qsa_select`, `attn_decode`, `pf_q4m_attn/select` (12-18 d, E) | stage 6 only |
| row-to-sequence for **attention / select** | the verify loops per row (`spec.cpp:356`), each row launches prep, select, decode with `c.kc`, `c.vc`, `c.raw`, `ck` | pick the slot's pointers per row: the loop already exists. Row order = sequence-major | **no** (v1). Stage 4: one launch over all rows with a device row-to-slot table, edits in `attn_prep`, `qsa_select`, `attn_decode` |
| **GDN** conv + recurrence | `spec.cpp:317-318`, `:605-606`: `Sa/Sb` and `&S.dev->par` per launch, T rows of one sequence | one launch set per sequence with row-offset pointers into `g_qkv/g_conv/g_ba/core` and that slot's `S/S2/hist/par/nrow = &dev[i].c` | no (30 layers x 3 kernels x R launches, inside the graph) |
| **PLE** rows, **HC**, router, GEMV rows, **union MoE**, final HC, `lm_head` | row-parallel kernels, per-row arithmetic independent of other rows | PLE per sequence (history `ple_hist_` per slot); the rest are called once with N = sum of rows <= 8. Union buffers `u_exp[64]` hold 8 rows x 8 experts, so `R x T <= 8` cannot overflow | no |
| **control and accept** | `SpecDev` single (`spec.hpp:129`), `spec_prep/accept/commit` take `SpecDev*` (`spec.cpp:524`, `:602-613`) | `SpecDev dev[4]`, `ctl[]` row blocks sequence-major; per-sequence launches of `spec_prep`, `spec_accept`, `spec_commit`, `mtp_catch_ctl`, `select_row`, `draft_pick` with `dev + i` and row offsets | no |
| **sampler / acceptance** | `sample_rows` + `spec_accept_samp` (`spec.cpp:565-584`), Philox keyed (seed, generated-token index) | per sequence: `samp`, `counts` (1 MB), `pbits`, `scr` rows offset, `pacc/res/full` offset. Draws depend only on seed and position: **independent of neighbours** | no. Cost of the sampled mode per row is unmeasured (open item) |
| **drafter batching** | catch-up `spec_launch_mtp_rows(T, ...)` (`spec.cpp:471`) = the layer path with `mtp = true`; first draft `lh.T = 1` (`:625`); chain `:639` | catch-up: same N rows through the MTP layer, QSA loop per row with the slot's drafter cache and `mck`. First-draft `lm_head`: one `rgemv` with T = R rows over 65,536 vocab rows (1.2 ms once), then `draft_pick` per sequence. K = 1 needs **no chain step**. K > 1 would run the chain per sequence (2.0 ms each): not used | no |
| **CUDA graph keys** | `spec_run_graph` (`spec.cpp:659`): key = T (+32 sampled), chain = 100; graphs bake slot pointers; rebuilt on PDL/FP8/draft-vocab change | key = (slot mask 1..15, sampled) with a fixed T = 2 per sequence (a sequence without a draft sends a dead draft that is never accepted): **30 graphs**, captured lazily, pre-captured at warm-up (about 2-3 s, E). Single live slot: today's keys per slot (slot id in the key). A device-side slot table (stage 4) shrinks the set to (R, sampled) = 8 | no |
| **Runner / scheduler** | `Runner::loop` (`session.cpp:840`) pops one session and `run_gen` (`:681`) runs it to completion; FIFO; `server/engine.py:154` rejects at `depth() >= max_queue` (16) | round scheduler (below). `spec_begin` (`spec.cpp:708`) split into resumable `prefill_step(slot, chunk)` + `begin_finish(slot)` (the drafter first-token reference path at `:773-790` stays a host call per sequence); `spec_cycle` (`:856`) becomes `spec_round(mask)` returning tokens per sequence; `spec_end` (`:910`) per slot | no |
| **prefix cache with several live sequences** | `pver_` page versions and `pre_write/claim` (`session.cpp:522-545`) assume one live KV; entries reference its pages; CoW store content-addressed by (page, version) | `pver_[slot]`, page key (slot, page, version); a live sequence appends beyond its prompt so its entries stay valid; a new request in a free slot restores by copying live pages from the entry's slot (`pages_xfer`, D2D, about 3.3 GB at 128K = 30 ms, E; an 11K shared system block 280 MB = 2 ms) or from the store. Snapshot grid, keys, GreedyDual eviction unchanged | no |
| **memory admission** | `Engine::mem_guard` 4 GiB reserve; cache budget auto = MemAvailable - 4 - 2 GiB, cap 32 GiB (`session.cpp:274`, Q8b.5) | slot pool accounted in the budget: admit a request if free slot with capacity >= prompt + max_new; else queue. Budget formula in section 5 | no |

Scheduler (round-based, single worker thread as today; the process-global PDL flag and the single stream stay safe):
1. Admit: queued requests take a free slot (cache lookup/restore as today, per slot). Shortest-prompt-first among queued requests.
2. If any slot is prefilling: run **one chunk** (1024 rows) of the shortest remaining prefill, then **m decode rounds** (m = 8 default, table 2.4), then the next chunk.
3. Decode round: all decoding slots in one batched verify (mask graph), K = 1; one slot alone runs today's spec cycle with auto-K. The set of live slots can change between rounds (finish, cancel, arrival): the graph key changes, nothing else.
4. Fairness: every decoding slot gets one cycle per round by construction (aggregate-optimal and fair); max_new / stop / cancel per slot; a cancelled slot is dropped from the mask at the next round (cancel latency one round, <= 55 ms, plus one chunk if prefilling, 0.12 s today).
5. Preemption is not needed (all four are resident); no swap path; a fifth request queues.

## 4. Exactness

| contract | survives? | basis / gate |
|---|---|---|
| each verify row == the T=1 fast step, bitwise (Q5 G1, 126/126) | **yes, per row**, regardless of which other rows are in the call | per-(expert, row) arithmetic and per-row quantisation in the union MoE, per-row GEMV chains, per-row HC; the row kernels never read other rows. New composition to gate: rows from different sequences in one call |
| greedy output of each sequence == its solo run (Q5 G3 `generate_spec` == `generate_fast`, 105/105) | **yes, bitwise**, any neighbours, any K | accept/commit are per sequence, tokens do not depend on K. Gate: 4 sequences x 5 prompts x randomised arrival and finish order, tokens and `state_digest` equal to solo |
| partial accepts, state commit/replay (G2, 210/210) | yes, per sequence (`nrow = &dev[i].c`) | extend G2 to mixed accept patterns across the batch (every (c_1..c_4) combination at K = 1 is 16) |
| restore == cold (Q8b, bitwise) | yes, unchanged | per slot; cross-slot page copy compared with `state_digest` |
| chunk-invariant prefill at multiples of 64 | yes | interleaving between chunks only reorders work |
| FP8 KV rows | as today (non-default) | |
| **sampled** output | **distribution-exact, not bitwise vs a solo run** | same status as sampled spec vs non-spec today (Q5 G5/G6). The realised draws depend on K, and K is capped by neighbours (R x T <= 8). Gate: per-sequence chi-square against the non-spec sampler under 4 live neighbours (G6 protocol, p > 1e-3) and same seed + same neighbours = same tokens |
| drafter output | not bitwise vs reference anyway (G4 rr 1.3e-2); affects only acceptance | acceptance is measured per sequence |
| noise-band gate | only if a later stage changes arithmetic: row-parallel attention must keep the per-row reduction order (then it is bitwise and needs no band); an 8+ row GEMV retile likewise. The e2e teacher-forced band is not re-run unless a gate above fails | |

**Owner decisions** (flagged in section 7): sampled determinism under neighbours; K = 1 only in batch mode; slot capacities.

## 5. Memory admission (E, bf16 KV, no change to the weights footprint)

KV 26 KB per token (25,344 B in pages, M Q8b.5, plus 704 B of compressed keys, E = 26,048 B), so 3.18 GiB at 128K, 6.37 GiB at 256K, 25.5 GiB at 1M; plus 0.13 GiB fixed per slot.
Pool for slots = MemAvailable after load and warm-up (59.5 GiB, M Q8b.5, assumed to be the "about 60 GiB live" figure with the cache still empty; the cache then fills toward its budget) + the base slot's KV 3.2 GiB (already counted in that figure) - 4 GiB reserve - 2 GiB slack - cache budget C.

| cache budget C | pool for slots | 128K slots (3.31 GiB each) | 256K slots (6.5) | 4 x 256K | 1M + 3 x 128K (35.5 GiB) |
|---|---|---|---|---|---|
| 32 GiB (today's cap) | 24.7 GiB | 7 | 3 | no (26) | no |
| 16 GiB | 40.7 | 12 | 6 | yes | yes |
| 8 GiB | 48.7 | 14 | 7 | yes | yes |
| with the 19 GiB PLE table moved to disk, if it frees resident memory (other agent decides): add 19 GiB to the pool | | | | yes at C = 32 | yes at C = 32 (43.7) |

So **4 x 128K fits today with the 32 GiB cache** (13.2 GiB). Longer contexts and the cache compete: recommend the budget formula `C = min(32, MemAvailable - 6 - slot_pool)` with the slot pool sized at startup from `--slots` and `--slot-ctx` (e.g. `3x131072 + 1x262144`), heterogeneous static slots in v1. Admission = free slot with capacity >= prompt + max_new, else queue. Paged KV is only worth it if 1M contexts must coexist with several short ones; coordinate with the 1M agent: whatever allocation they introduce must be per slot (capacity argument), and `ck`/`mck` sizing already scales with max_seq.

## 6. Staged plan (ranked by aggregate per unit effort; effort in engineer-days, E; gates written before measuring)

| # | stage | effort | agg at 2 / at 4 | gate (go / no-go) |
|---|---|---|---|---|
| 0 | **Numbers first, 1 GPU-hour on the box when free.** (i) vLLM c = 1/2/4/8 (in progress). (ii) *Fake batch*: run today's 8-row verify graph with 8 draft tokens taken from 4 unrelated prompts' continuations (`spec_test_verify`, `spec_profile(T = 8)`): measures real ms of an 8-row verify with a 43-expert union and the union kernel at unions of 40-64 (`MAXU` 64). (iii) `cudaDevAttrMaxSharedMemoryPerBlockOptin` (cap at 8 rows). (iv) 4-slot graph switch cost: capture T=2 verify on two `SeqState`-like buffers, alternate 1000 times. | 1-2 | | **Go to stage 2 if (ii) gives <= 40 ms per 8-row cycle (model: 54 ms for the whole batch, the 8-row solo part is about 38 ms) and the union kernel stays bitwise**; stop if vLLM at 4 is >= 160 (then only stage 4 + tuning could reach it) |
| 1 | **Slots + round scheduler, time-sliced** (`SeqSlot`, per-slot SpecDev/graphs/cache keys, resumable prefill steps, shortest-prefill-first, chunk/decode interleave). 4 resident conversations, fair, bounded stall, no head-of-line blocking behind a 128K prefill. Mandatory scaffold for stage 2 | **7-10** | 36.8 / 18.4 per user, aggregate 73.5 (= today, -2 % worst) | solo regression: sbench strata128 / strata8k >= 98 % of today (75.2 / 71.3); per-slot greedy == solo on 11 prompts x randomised interleavings; cache gates A-F and Q7 G1-G7 unchanged; 300-request soak with 4 slots; memory table above |
| 2 | **Batched K = 1 verify across live slots** (mask graphs, per-sequence launches, drafter catch-up and first draft batched, accept/commit per sequence). **The aggregate win.** | **8-11** | **110 / 137** (x1.5 / x1.86) | per-row bitwise vs solo (G1 extended across sequences), greedy tokens == solo under every join/leave order, sampled chi-square; **aggregate >= 100 at 2 and >= 120 at 4 on strata128 + chat1 + code2**; single-slot path >= 98 % of today. Abort and keep stage 1 if 4-user aggregate < 95 |
| 3 | Prefix cache with live slots + admission by tokens (`pver_[slot]`, cross-slot page copy, budget with slot pool) | 4-6 | 0 | restore == cold per slot (A-F rerun), soak, memory table; TTFT of cached follow-ups unchanged (0.27-0.67 s) |
| 4 | **Row-parallel select + attention + QSA prep over a row-to-slot table** (one launch per layer; same per-row reduction order = bitwise) | 8-12 | long ctx only: 8K +6 %, 32K +12 %, **128K +34 % at 4** (83 -> 112) | bitwise vs the per-row loop at 2K / 8K / 32K / 128K; only if the 128K case matters (Claude Code at 100K+) |
| 5 | Kernel tuning that helps every row: HC at 75-81 % of B, GDN out 79 %, MoE down 65 %, router 49 %; sampled-mode `sample_rows` for 8 rows | 5-10 | about +5-10 % (E) | per-kernel bandwidth, bitwise per stage |
| - | **Rejected:** > 8 rows (K = 2-3 at 3-4 sequences, 12-16-row retile): model gives 92-100 at 4 vs 137 for K = 1, **no-go**; batched T=1 as a separate stage (117 at 4, same plumbing as stage 2); paged KV (memory only, 12-18 d); two-stream spatial overlap (decode is bandwidth-bound at 92 % of B, expected <= 2 %) | | | |

Ranking by aggregate gain per day at 4: stage 2 (+63 tok/s for 8-11 d, about 6-8 tok/s per day, but needs stage 1) > stage 5 > stage 4 (+4..29 depending on context) > stage 3 (no aggregate gain, needed for the cache). Fastest useful first delivery: **stage 1 in about 2 weeks** (four resident conversations, fair interleaving, no stalls), stage 2 about 2 weeks later.

What the single-user path pays (owner asked): nothing measurable by design (same kernels and graphs; one host indirection per cycle), gate at 2 %. The only structural cost is memory (0.13 GiB per extra slot, 30 graphs, +2-3 s warm-up) and a slightly longer startup. If one slot is alone but is not slot 0, it uses that slot's own graph set (captured lazily), so no copy is needed.

## 7. Open items and decisions for the owner

1. **Batch mode fixes K = 1** (model optimum at every R >= 2, and it keeps the graph set small); one request alone keeps auto-K (65-78 tok/s). Accept?
2. **Sampled streams depend on neighbours through K** (distribution-exact, not reproducible-across-load). Greedy is bitwise. Accept, or force K = 1 for all sampled requests to make them load-independent (costs the solo spec gain for sampled solo requests, about -5 %)?
3. **Slot layout:** startup flags `--slots 4 --slot-ctx` heterogeneous, e.g. 3 x 128K + 1 x 256K; and who wins memory between slots and the 32 GiB cache. Needs the 1M and PLE agents' final numbers (they change both the per-slot KV and the free pool).
4. **Prefill vs decode share** during a prefill (m = 8: decode keeps 58 % of its rate, prefill at 43 % of speed). Aggregate-optimal for decode metrics is a large m; TTFT-optimal is small.
5. The model is calibrated on single-sequence measurements; the 8-row batch is its largest extrapolation (+-12 %). Stage 0 (ii) resolves most of that for one GPU hour; **do it before committing 15+ days**.
6. Not measured anywhere: sampled-mode cost per row at 8 rows; decode-row (not prefill-row) expert overlap; 128K select time (extrapolated); graph-switch overhead at 4 slots.
