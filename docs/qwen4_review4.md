# Codebase Review 4: Full Audit of `dgx-infer` (`csrc/`, `server/`, `docker/`, Build)

**Date:** 2026-12-13  
**Base:** `main` on 2026-12-13  
**Scope:** Full repository static review (~40K LoC):
- `csrc/engine_q4m/*` (engine core, decode, fast prefill, MTP, DFlash2, PLD1/PLD2, SH2 screen head, TC1/TC2 tensor-core row kernels, multi-slot concurrency, prefix cache & COW, vision tower & mRoPE, nanobind bindings)
- `csrc/engine_q4m/ngram_q4m/*`, `csrc/engine_q4m/ple_q4m_{stage,kernels}.*` (PLE n-gram NVMe sidecar & async staging)
- `csrc/loader/*`, `csrc/apps/q4m_load_check.cpp`
- `server/*` (OpenAI, Anthropic, Responses APIs, tokenizer, templates, tool parsing, vision preprocessing, SSRF image fetcher, admission & fatal latch)
- `docker/*`, `CMakeLists.txt`, `csrc/engine_q4m/ngram_q4m/CMakeLists.txt`, `scripts/sync.sh`, `tools/q4m_ref/build.sh`, `tools/server/run_cpu.sh`

**Method:** Line-by-line static code reading across five domain audits, followed by direct verification of all Critical and High findings against `HEAD`. No GPU kernels were executed.

**Counts:** **5 CRITICAL, 20 HIGH, 20 MEDIUM, 13 LOW**

### What Checked Out Clean
- **Long-context (512K–1M) offset math:** KV cache, raw indexer key, compressed key, score workspace, and RoPE table offsets widen properly to `size_t` / `long` across decode and prefill kernels.
- **Core CUDA & quantization math:** NVFP4/MXFP8 quantization, `mma_sm121` fragment layouts, chunked GDN recurrence (including partial tail sub-chunks `T % 64 != 0`), 1M prefill attention shared-memory layout (`ATTN_SMEM` / `ubits` aliasing / `cp.async` pipelining), and SH2 certified screening bounds (`__fadd_ru`/`__fmaf_ru` + `__threadfence()`/`__ldcg`) are sound.
- **Speculative decoding math (normal paths):** Greedy verification, Philox RNG stream separation across `(pos, purpose)`, Leviathan rejection sampling on normal paths, GDN ping-pong rollback, and DFlash's 2056-slot sliding ring buffer are mathematically consistent.

---

## Summary Table

| ID | Sev | Area | Location | Summary |
|---|---|---|---|---|
| **C1** | Critical | Slots / KV | `csrc/engine_q4m/slots.cpp:235-238` | `slot_move` copies KV using stale `A.pos` (prompt length), dropping generated KV rows beyond `T + 64` |
| **C2** | Critical | Spec / MTP | `csrc/engine_q4m/spec_misc.cu:286-301`, `spec.cpp:488-534, 679-685` | Chain-skip (`*act == 0`) still runs `attn_prep`/`qsa_select*`/`attn_decode`/`rmoe_*` on stale/shared `S.mctl1` |
| **C3** | Critical | Spec / GEMV | `csrc/engine_q4m/spec_gemv.cu:445-463`, `screen_head_q4m.cpp:100-104` | `rgemv` chunking for `T > 8` with `EPI_ARGMAX` returns last chunk's block count (`nb1 != nb0`), corrupting rows `0..7` |
| **C4** | Critical | CUDA / GDN | `csrc/engine_q4m/fast_gdn.cu:24-30, 61, 83, 94-102` | PDL data race in `gdn_rec_seq` when `g_pdl == true` (reads `a.S` before `pdl_wait`, triggers before storing `a.S`) |
| **C5** | Critical | Vision | `csrc/engine_q4m/vis_q4m_seq.cpp:61-72` | `vis_seq_set` sets `V.T = T` before allocating `V.p3`/`V.cs`, leaving null GPU pointers on OOM/failure |
| **H1** | High | Slots / Cache | `csrc/engine_q4m/session_conc.cpp:801, 810-812` | Heap OOB read of `pvers_[old]` and premature `pvers_[dst]` mutation in `Runner::try_move` |
| **H2** | High | Slots / Graphs | `csrc/engine_q4m/slots.cpp:255-306` | `slot_move` corrupts `xb.gnd`, leaves stale `xb.fatal` and `pst.sk_slot`, and mutates state before `cudaMemcpy` |
| **H3** | High | Spec / Sampling | `csrc/engine_q4m/spec_sample.cu:1247`, `spec.cpp:1088-1092`, `spec_batch.cpp:834` | Stale non-zero `q` outside `draft_vocab` in `S.qtok` breaks lossless rejection sampling after sampled DFlash → MTP handoff |
| **H4** | High | Spec / DFlash | `csrc/engine_q4m/spec_batch.cpp:829-883` | `spec_cycle_batch` mutates DFlash slots before `BatchSlotError` checks, leaves MTP KV uninitialized, and leaves `pld_noq` active |
| **H5** | High | Spec / MTP | `csrc/engine_q4m/spec.cpp:1168`, `spec_misc.cu:286-301` | Active MTP chain steps can write OOB past `live_cap()` into `kv_[c_.n_layers]` |
| **H6** | High | Spec / Screen | `csrc/engine_q4m/screen_head_q4m.cpp:178-235`, `spec.cpp:1732-1767`, `spec_sample.cu:170-236` | Host stack/heap overflows in `screen_probe`/`spec_sampler_test` and smem OOB read in `sample_rows_kernel` for `R = 9..16` |
| **H7** | High | Screen Head | `csrc/engine_q4m/screen_head_api.inc:28, 64-83` | `scr_recompute_kernel` exceeds 48 KB dynamic smem for `T >= 10` without `cudaFuncSetAttribute`; `scr_warm` skips `T = 9..16` |
| **H8** | High | Core / RAII | `csrc/engine_q4m/engine.cpp:49-176`, `tc_rows.cu:110-166` | `Engine::Engine` leaks `cudaStream_t`, 3–19 GiB global TC repacks (permanent process lockout), and PLE host resources on throw |
| **H9** | High | Runner | `csrc/engine_q4m/session_conc.cpp:169-206`, `session.cpp:294-303` | `run_logprobs` session is untracked in `running_s_`/`running_`/`slot_state_`; `shutdown()` hangs without cancelling it |
| **H10** | High | Runner / Samp | `csrc/engine_q4m/session.cpp:72-80, 892-941` | `run_logprobs` ignores `e_.vocab_valid()`, allowing `HostSampler` to emit untrained reserved IDs `[248077, 248320)` |
| **H11** | High | Runner / Vision | `csrc/engine_q4m/session_conc.cpp:434, 571-645` | Cancelling an image request in `encode_images()` falls outside `catch (SpecCancelled&)` and is misclassified as `"error"` |
| **H12** | High | Vision | `csrc/engine_q4m/pf_q4m_driver.cpp:401, 423`, `engine.cpp:617-633`, `vis_q4m.cu:352-358` | OOB read past `V.cs` in fast/MTP prefill (`pos0 + T > V.T`), missing `vis_inject()` in `Engine::forward()`, `vis_inject_rows` `gridDim.y` cap |
| **H13** | High | PLE Staging | `csrc/engine_q4m/spec.cpp:1233-1246`, `spec_batch.cpp:984-1005`, `ple_q4m_kernels.cu:51-71` | Late-staging throw doesn't set `S.fatal = true` after graph launch; kernel timeout multiplies up to 16× (11–16 min GPU hang) |
| **H14** | High | PLE Staging | `csrc/engine_q4m/ple_q4m_stage.cpp:64-73, 105-171` | `~PleStage()` UAF on `stop_worker()` timeout; `submit_gather` thread-creation failure deadlock; `stop_worker` abandons `wait_job` waiters |
| **H15** | High | PLE Sidecar | `csrc/engine_q4m/ngram_q4m/ple_sidecar.cpp:88-192, 549-566`, `row_store.cpp:221-376` | `verify_sidecar` ignores `--layer`; `PleSource::open` overflows/div-by-zero/uncaught JSON; `RowStore` `errno`/`strerror` race & OOM `std::terminate` |
| **H16** | High | CUDA / MoE | `csrc/engine_q4m/ops_moe.cu:16-44, 137-144`, `fast_moe.cu:22-70` | NaN/Inf router logits select expert 0 eight times, causing non-atomic scatter-add data race in `moe_accum_kernel` |
| **H17** | High | Server | `server/engine_q4m.py:186-249, 332-335` | `Q4mEngineHost.shutdown()` never cancels `_exit_timer` (inverted `self._fatal is None` check) and races with `_latch()`/`_load()` |
| **H18** | High | Server | `server/toolparse.py:158-165` | Unhandled `ValueError` in `int(raw)` on >4300-digit integer/number tool arguments crashes with HTTP 500 / broken SSE |
| **H19** | High | Server / DoS | `server/fetch_q4m.py`, `anthropic_api.py:68-79`, `openai_api.py:100-129`, `vision_q4m.py` | Slowloris fetch deadline bypass inside `Admission._sem`; `count_tokens` `adm.exempt()` starves inference/unbounded RAM; Slow-POST; image RAM amplification |
| **H20** | High | Build | `CMakeLists.txt:12-15`, `tools/q4m_ref/build.sh:17-19` | Cached `DGXI_CUDART_SHARED` stays `OFF` when reconfiguring `DGXI_PYTHON=OFF -> ON`, silently linking static `cudart` into `_dgxi_q4m.so` |

---

## CRITICAL

### C1. `Engine::slot_move` copies KV pages using stale `A.pos` (prompt length) instead of active decode position, silently dropping generated KV rows beyond `T + 64`
- **Files:** `csrc/engine_q4m/slots.cpp:235-238`, `csrc/engine_q4m/session_conc.cpp:801-812`
- **Root cause:**
  - `Engine::pos_` (swapped into `Slot::pos` by `slot_park()`) is only updated at prefill (`pf_step_end`, `spec.cpp:976`) and when speculation ends (`spec_end`, `spec.cpp:1342`). It is never updated during `spec_cycle()`, `df_cycle()`, or `spec_cycle_batch()`, which advance `S.devB[src].pos` and `xa.last.pos`.
  - `Engine::slot_move` explicitly requires an actively decoding sequence (`if (!xa.active) throw`, line 233), yet checks capacity and copies KV pages using stale `A.pos`:
    ```cpp
    if (A.pos + 64 > cap_d) throw std::runtime_error("slot_move: the destination slot is too small");
    const int rows = std::min(std::min(cap_s, cap_d), (A.pos + 64 + kPageRows - 1) / kPageRows * kPageRows);
    pages_copy(src, dst, 0, rows / kPageRows);
    ```
  - In addition, if `cap_s` is not a multiple of `kPageRows` (64), `rows / kPageRows` truncates and drops up to 63 valid tail KV rows at the end of `src`.
- **Failure scenario:** Any sequence admitted to a smaller slot (e.g., `slot_ctx = 131072`) that generates > 64 tokens before `Runner::try_move` migrates it into slot 0 copies only KV rows `[0, T + 64)`. All generated K/V/raw-indexer rows `[T + 64, xa.last.pos)` across all 10 QSA layers and MTP remain stale/uninitialized memory in `dst`, while `S.devB[dst].pos` resumes at `T + emitted - 1` and `Runner::try_move` (`session_conc.cpp:810`) stamps `pvers_[dst]` valid for all `T + emitted + 64` rows (poisoning the prefix cache too). Line 235 can also fail to reject an undersized `dst`.
- **Fix:**
  1. Read `SpecDev h` from `S.devB + src` *before* copying KV caches, compute `const int cur_pos = std::max({A.pos, xa.last.pos, h.pos});`, and check `if (cur_pos + 64 > cap_d) throw ...;`.
  2. Copy all `std::min(std::min(cap_s, cap_d), cur_pos + 64)` rows (enforce `cap % kPageRows == 0` in `slots_init`/`serve_load` or explicitly copy the trailing `< 64` rows).
  3. Set `B.pos = cur_pos;` and `B.kv.at(L).len = cur_pos;` for each attention layer.

### C2. Chain-skip (`*act == 0`) executes `attn_prep`, `qsa_select*`, `attn_decode`, and `rmoe_*` unconditionally on stale/shared `S.mctl1`
- **Files:** `csrc/engine_q4m/spec_misc.cu:286-301`, `csrc/engine_q4m/spec.cpp:87, 329-400, 442-534, 679-685`, `csrc/engine_q4m/fast_attn.cu:96-143`
- **Root cause:**
  - When confidence gating (`SpecOpts::tau > 0`) stops a chain step, `mtp_chain_ctl_kernel` sets `s->act = 0` and does **not** update `m1` (`S.mctl1`):
    ```cpp
    const bool go = s->act != 0 && k >= 1 && k < 8 && (s->conf_tau <= 0.f || P >= s->conf_tau);
    s->act = go ? 1 : 0;
    if (go) { m1->tok = ...; m1->pos = s->mpos; ... }
    ```
  - `spec_launch_chain` then runs `spec_launch_mtp_rows(1, S.mx2, S.mctl1, S.mx2, &S.dev->act)`. Only `rgemv` and `draft_pick`/`draft_sample` check `act`; **`attn_prep`, `qsa_select`/`qsa_select_onepass`, `attn_decode`, `mtp_pre_norm`, `mtp_merge_rows`, `rhc_*`, and `rmoe_*` all run unconditionally** with stale scratch inputs and stale `S.mctl1->pos`.
- **Failure scenarios:**
  1. **Single-slot MTP KV corruption:** On the first gated step, `S.mctl1->pos == 0`; on later cycles, `S.mctl1->pos` holds an older committed position. `attn_prep_kernel` unconditionally overwrites `kc[pos]`, `vc[pos]`, `raw[pos]`, and (when `(pos + 1) % 4 == 0`) `ck[(pos + 1)/4 - 1]` with stale scratch values, corrupting committed MTP KV rows and `S.mx2`.
  2. **Multi-slot OOB GPU write:** `S.mctl1` is a single `FastCtl` in `SpecCtx` shared across all slots. If Slot 0 (524K) runs a chain step at `pos = 200,000` and Slot 1 (smaller `cap`) runs a solo cycle with `tau > 0` whose first chain step is gated, `attn_prep_kernel` writes out-of-bounds at row `200,000` into Slot 1's smaller MTP KV buffer, and `qsa_select*` (which pass `cfg_.max_seq`, not `live_cap()`, at `spec.cpp:350, 374`) read past Slot 1's `mck`.
- **Fix:** Thread `const int32_t* active = nullptr` into `AttnPrepArgs`, `SelArgs`/`QsOnePass`, `AttnArgs`, `RHcArgs`, `RMoeArgs`, `MtpPreArgs`, and `mtp_merge_rows`, returning immediately after `pdl_wait()` when `active && *active == 0`. Store `mctl1` per-slot and pass `live_cap()` instead of `cfg_.max_seq`.

### C3. `rgemv` chunking for `T > 8` with `EPI_ARGMAX` returns only the last chunk's block count, corrupting rows `0..7` in `argmax_rows`
- **Files:** `csrc/engine_q4m/spec_gemv.cu:113, 396-404, 445-463`, `csrc/engine_q4m/screen_head_q4m.cpp:100-104`
- **Root cause:**
  - When `p.T > 8` and `tc_rows_on()` is false (or weights are unregistered), `rgemv` splits the launch into 8-row chunks and returns only the last chunk's block count `nb`.
  - `rgemv_kernel<KK, T>` declares `__launch_bounds__(256, (KK > 4096 || T > 4) ? 1 : 2)` (`spec_gemv.cu:113`), and `launch()` sizes `blocks` from `occupancy<KK, T>` (`spec_gemv.cu:396-399`).
  - For `T in [9, 12]`, chunk 0 (`T = 8`) runs with occupancy 1 (`nb0` blocks, e.g. 48) while chunk 1 (`T = 1..4`) runs with occupancy 2 (`nb1 = 2 * nb0` blocks, e.g. 96). `rgemv` returns `nb1`.
- **Failure scenario:** `argmax_rows(..., nblk = nb1, ...)` reduces `[0, nb1)` for **all** rows including `0..7`, reading unwritten/stale partials `[nb0, nb1)` (or zeros, which beat negative logits) and emitting wrong argmax tokens. The same defect hits `scr_lm_head` (`screen_head_q4m.cpp:100-104`) when `fb == 0` (reproducible via `screen_probe`/`screen_bench` with `R = 9..12` and `DGXI_TC_ROWS=0`).
- **Fix:** When `p.T > 8 && p.am_val != nullptr`, force a single uniform block count across all chunks (using the minimum / `T = 8` occupancy).

### C4. PDL data race / stale state read in `gdn_rec_seq` (`fast_gdn.cu`)
- **Files:** `csrc/engine_q4m/fast_gdn.cu:24-30, 61, 83, 94-102`
- **Root cause:**
  - `gdn_step_kernel` loads persistent recurrent state `a.S` into `st[32]` **before** `pdl_wait()` (lines 24–27 vs line 30), and issues `pdl_trigger()` at line 61 **before** storing the updated `st[32]` back to `a.S` at line 83.
  - `gdn_step` (line 94) launches via `launch_pdl(...)`, attaching `cudaLaunchAttributeProgrammaticStreamSerialization` whenever global `g_pdl` is `true`.
  - `gdn_rec_seq` (lines 96–102) loops `for (int t = 0; t < T; ++t) gdn_step(a, s);` passing the **same** `S` pointer to back-to-back launches on stream `s`.
- **Failure scenario:** Any call to `gdn_rec_seq` with `T >= 2` (e.g., `set_gdn_fast_rec(true)` with `forward`/`layer`) after `fast_set_pdl(true)` or `spec_begin()` has set `g_pdl = true`: step `t`'s `pdl_trigger()` allows step `t + 1` to start early on sm_90+/sm_121a and load `a.S` at lines 24–27 before step `t` writes updated `a.S` at line 83, silently corrupting GDN recurrent state.
- **Fix:** Launch `gdn_step_kernel<<<dim3(2 * GDN_NV), dim3(256), 0, s>>>(a)` directly without the PDL attribute in `gdn_rec_seq` (with `CUDA_CHECK(cudaGetLastError())`).

### C5. `Engine::vis_seq_set` leaves `VisSeq` active (`on() == true`) with null device pointers on allocation/copy failure
- **Files:** `csrc/engine_q4m/vis_q4m_seq.cpp:61-72`
- **Root cause:** Lines 63–65 set `V.T = T; V.off = st_idx - T; V.imgs = imgs;` *before* allocating `V.p3` (line 66), allocating `V.cs` (line 67), copying `p3`, and running `vis_rope_table3`.
- **Failure scenario:** If `DeviceBuffer::alloc` throws OOM or any CUDA call fails, `V.on()` (`T > 0`) evaluates to `true` while `V.p3.ptr == nullptr` and/or `V.cs.ptr == nullptr`. Subsequent `vis_rope_cs()`, `vis_ck_build()`, or `vis_rope()` calls pass null GPU pointers to CUDA kernels, triggering a sticky illegal memory access.
- **Fix:** Build into a local `VisSeq nv`, synchronize stream 0, and assign `V = std::move(nv);` only after all allocations and kernels succeed.

---

## HIGH

### H1. Heap OOB read of `pvers_[old]` and premature page-version mutation in `Runner::try_move`
- **Files:** `csrc/engine_q4m/session_conc.cpp:801, 810-812`
- **Root cause:** `pvers_[old]` has `(slot_cap(old) + 63) / 64` entries while `pvers_[dst]` is larger. Line 801 clamps `np` only to `pvers_[dst].size()`, not `pvers_[old].size()`. When a sequence decodes into the final 64 rows of `old` (legal up to `cap_old - 16`) and `dst` frees up, `np == pvers_[old].size() + 1` and line 810 reads out-of-bounds past `pvers_[old]`. Furthermore, line 810 assigns `pvers_[dst][p] = pvers_[old][p]` *before* `e_.slot_move()` (line 812); if `slot_move` throws, `pvers_[dst]` falsely claims `dst` holds `old`'s page versions, breaking prefix-cache `entry_valid()`/`rehome()`.
- **Fix:** Clamp `np` with `std::min({(a.T + a.emitted + 64 + kPR - 1) / kPR, (int)pvers_[old].size(), (int)pvers_[dst].size()})`. Stamp a fresh version onto `pvers_[dst][0..np-1]` before `slot_move`, and copy `pvers_[old]` into `pvers_[dst]` only after `slot_move` succeeds.

### H2. `Engine::slot_move` corrupts destination CUDA graph cache key (`xb.gnd`), leaves stale `xb.fatal` and `pst.sk_slot`, and is not exception-safe
- **Files:** `csrc/engine_q4m/slots.cpp:255-306`
- **Root cause:**
  1. Line 283 sets `xb.gnd = xa.gnd;` even though `xb.graphs` belong to `dst` and were captured with `dst`'s prior `draft_vocab`. If `src` and `dst` had different `draft_vocab`, `xb.gnd == xb.nd` bypasses `S.gnd != S.nd` invalidation in `spec_run_graph` (`spec.cpp:725`), launching graphs captured for the wrong `dv_rows`/`dv_map`.
  2. `xb.fatal` is never reset (a prior fault on `dst` kills the migrated healthy request) and `xa.fatal` is not rejected; `xb.pst.sk_slot` and `ev_slot` keep `src`, causing `spec.cpp:1197` (`S.pst.sk_slot == cur_`) to miss a pending PLD2 deferred chain flush on `dst`.
  3. `vis_slot_move`, `xb.active`, `df_owner_slot_`, `xb.pld`, and `xa.pst` are mutated *before* the `cudaMemcpy` calls at lines 287–300; if any copy throws, `dst` is stuck with `xb.active = true` while `src` has lost its state.
- **Fix:** Reject `xa.fatal`; remove `xb.gnd = xa.gnd;`; perform all device copies and `cudaDeviceSynchronize()` before mutating host slot state; clear `xb.fatal` / `xa.fatal`; rewrite `sk_slot`/`ev_slot` from `src` to `dst`.

### H3. Stale non-zero `q` entries outside `draft_vocab` break lossless rejection sampling after a sampled DFlash → MTP handoff
- **Files:** `csrc/engine_q4m/spec_sample.cu:1247`, `csrc/engine_q4m/spec.cpp:1088-1092`, `csrc/engine_q4m/dflash_q4m.cpp:635-636`, `csrc/engine_q4m/spec_batch.cpp:834`
- **Root cause:** `draft_sample_kernel` zeroes `qrow` only at the `nv` (`draft_vocab`) indices it writes, assuming all other entries are already 0. When a slot is reused after a request with a larger `draft_vocab` (e.g. `VOCAB`) by a sampled DFlash request (`DGXI_DF_SAMPLED=1`, default `o.q_draft = false`, `df_k = 3`, `draft_vocab = 65536`), `pf_finish` skips zeroing `S.qtok` (`spec_m1_on(S)` is false) and `df_query(3)` zeroes only rows `0..2`. If `spec_cycle_batch` flips `o.q_draft = true` (`spec_batch.cpp:834`) without zeroing `S.qtokB[sl]`, subsequent solo MTP cycles with `K_next >= 4` leave stale non-zero `q[i]` from the prior request in rows `3..7` outside `draft_vocab`, reducing or zeroing residual mass `max(p[i] - q[i], 0)` and biasing the output distribution.
- **Fix:** Always zero the full `8 * VOCAB * sizeof(float)` of `S.qtok` in `pf_finish` whenever `S.sampling` is true, and/or zero all `a.qstride` floats in `draft_sample_kernel`.

### H4. `spec_cycle_batch` DFlash → MTP handoff mutates slot state before `BatchSlotError` validation, leaves MTP KV uninitialized, and leaves `pld_noq` active
- **Files:** `csrc/engine_q4m/spec_batch.cpp:829-869, 883`, `csrc/engine_q4m/dflash_q4m.cpp:651-759, 880`
- **Root cause:**
  1. Lines 830–837 clear `df = false`, clear `df_owner_slot_`, and flip `o.q_draft = true` *before* the validation loop (`848-869`) that can throw `BatchSlotError`, permanently stripping DFlash from healthy surviving slots even when no batched cycle runs.
  2. Solo `df_cycle()` never populates MTP KV (`kv_[c_.n_layers]`) or `S.mck`, which are uninitialized `cudaMalloc` (or stale from prior requests). Handing off to MTP in `spec_cycle_batch` makes MTP attention attend over `[0 .. P + N]`, reading uninitialized/stale KV rows for all DFlash-generated positions `[P, P + N)`.
  3. If a greedy DFlash sequence had `S.pld_noq == true`, `spec_cycle_batch` leaves `pld_noq` and `last.n_prod` untouched; under `DGXI_BATCH_ROWS=1`, `b.n_prod = std::max(1, x.last.n_prod)` treats stale PLD drafts as MTP drafts.
- **Fix:** Move the DFlash handoff block after validation (`848-869`); clear `pld_noq` and clamp `b.n_prod = 1` when `pld_noq` was set; catch up or zero/reset the missing MTP KV rows on handoff.

### H5. Active MTP chain steps can write out-of-bounds past `live_cap()` into `kv_[c_.n_layers]`
- **Files:** `csrc/engine_q4m/spec.cpp:1168`, `csrc/engine_q4m/spec_misc.cu:286-301`, `csrc/engine_q4m/fast_attn.cu:123-143`
- **Root cause:** `spec_cycle()` only checks `S.last.pos + 10 > live_cap()`. At `pos = live_cap() - 10` with `T = 8` and `Kt = 7`, accepting all 7 drafts advances `mpos` to `live_cap() - 2`, and 6 chain steps advance `mpos` through `live_cap() + 3`. Neither `mtp_chain_ctl_kernel` nor `attn_prep_kernel` checks `s->mpos < s->max_seq` or `!s->done`, writing up to 4 rows past the end of `kv_[c_.n_layers]`.
- **Fix:** Gate `mtp_chain_ctl_kernel` on `!s->done && s->mpos < s->max_seq` and raise `spec.cpp:1168` from `+ 10` to `+ 16`.

### H6. Host stack/heap buffer overflows in `screen_probe` and `spec_sampler_test`, plus shared-memory OOB read in `sample_rows_kernel` for `R = 9..16`
- **Files:** `csrc/engine_q4m/screen_head_q4m.cpp:178, 201-203, 218-235`, `csrc/engine_q4m/screen_head_k.inc:160, 178, 190, 198`, `csrc/engine_q4m/spec.cpp:1732, 1740-1742, 1754-1767`, `csrc/engine_q4m/spec_sample.cu:170, 175, 190, 236, 374, 1006`
- **Root cause:** When `TMAX` grew from 8 to 16, `screen_probe` and `spec_sampler_test` widened their upper bound to `R <= TMAX` (16) while leaving 8-element buffers in place:
  1. Both declare `int32_t vt[8]` and loop `for (int i = 0; i < R; ++i) vt[i] = vtok[i];` (stack buffer overflow for `R = 9..16`) while copying only 32 bytes to `S.vtok`.
  2. `screen_probe` sizes `tfull`/`tscr` to 8 (`assign(8, 0)`) and copies `R * 4` bytes into them (heap buffer overflow for `R = 9..16`).
  3. `spec_sampler_test` passes `S.sout`, `S.sout + 8`, `S.sout + 16` as `pacc`/`res`/`full`, overlapping rows `8..15`.
  4. `sample_rows_kernel` (the fallback for `T > 8` at `spec_sample.cu:1006`) declares `__shared__ int dtok[8]`, initializes only `tid < 8`, and reads `dtok[j]`/`dtok[t + 1]` out of bounds for `t >= 8`. Similarly, `ScrPol::dtok[8]` in `screen_head_k.inc` only loads `j < 8`, omitting drafts `8..` from penalty counts if a single group has `g.T > 8`.
- **Fix:** Resize `vt`, `dtok`, `tfull`/`tscr`, and `S.sout` offsets to `TMAX` (or cap single-group `spec_sampler_test`, `sample_rows_kernel`, and sampled `screen_probe` at `R <= 8`).

### H7. `scr_recompute_kernel` exceeds 48 KB dynamic shared memory for `T >= 10` without `cudaFuncSetAttribute`, and `scr_warm()` only warms `T = 1..8`
- **Files:** `csrc/engine_q4m/screen_head_api.inc:28, 64-68, 72-83`, `csrc/engine_q4m/screen_head_q4m.cpp:55, 255, 279-284`
- **Root cause:**
  1. `scr_recompute` launches `scr_recompute_kernel` with `a.T * 5120` bytes of dynamic shared memory (51.2–81.9 KB for `T = 10..16`), exceeding the 48 KB default without ever calling `cudaFuncSetAttribute(scr_recompute_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, ...)`.
  2. `scr_warm()` only primes `scr_nb<1..8>()`, omitting `scr_nb<9..16>()` (warmed only via `tc_rows_warm()` when `DGXI_TC_ROWS=1`). Calling `screen_bench` with `R >= 9` and `DGXI_TC_ROWS=0` triggers `cudaFuncSetAttribute` / occupancy queries inside `cudaStreamBeginCapture`.
- **Fix:** Set `cudaFuncAttributeMaxDynamicSharedMemorySize` on `scr_recompute_kernel` in `scr_warm()` and have `scr_warm()` call `scr_warm_rows()`.

### H8. `Engine::Engine` constructor leaks `cudaStream_t`, 3–19 GiB of global TC repacks (permanent process lockout), and PLE host resources on exception
- **Files:** `csrc/engine_q4m/engine.cpp:49-176`, `csrc/engine_q4m/tc_rows.cu:110-166`, `csrc/engine_q4m/bindings.cpp:69-77`, `csrc/apps/q4m_load_check.cpp:40-69`
- **Root cause:**
  1. Raw `cudaStream_t s` leaks if `load_engine_weights` throws (same pattern in `bindings.cpp` and `q4m_load_check.cpp`).
  2. `tc_register()` / `tc_repack()` store 3–19 GiB of `DeviceBuffer`s in process-global statics (`rmap()`, `reg()` in `tc_rows.cu`) freed only in `~Engine()`. If anything throws after line 75 (OOM in `arena_`/KV/`VisionTower`, `ple_open_store`, `tc_repack_verify`), `~Engine()` does not run: the GPU memory leaks permanently, `tc_repack_any()` (`engine.cpp:56`) blocks all future `Engine` construction in the process, and `Engine::PleHost` (no destructor) leaks `plh_->early` and `plh_->ev[8]`.
- **Fix:** Wrap `cudaStream_t` and `Engine::PleHost` in RAII; wrap constructor work after line 55 in a `try/catch` that calls `tc_repack_free_all()` and `ple_close_store()` before rethrowing.

### H9. Active `run_logprobs` session is untracked in `running_s_`, `running_`, and `slot_state_`, causing `Runner::shutdown()` to hang without cancelling it
- **Files:** `csrc/engine_q4m/session_conc.cpp:169-206`, `csrc/engine_q4m/session.cpp:294-303`
- **Root cause:** In `Runner::admit_one`, `r.logprobs >= 0` calls `unqueue(sp)` and runs `run_logprobs(s, cs)` synchronously without inserting `sp` into `running_s_`, incrementing `running_`, or setting `slot_state_[slot].busy = true`. When `ServeEngine.shutdown()` / `~Runner()` cancels `running_s_` and `q_`, the logprobs session's `cancel_` flag is never set, so `th_.join()` blocks until full generation finishes. `depth()`, `active()`, `slot_info()`, and `check_memory()` also report the engine/slot as idle during active logprobs execution.
- **Fix:** Add `sp` to `running_s_`, increment `running_`, and mark `slot_state_[slot].busy = true` under `mu_` with an RAII guard removing them on exit/exception.

### H10. `Runner::run_logprobs` ignores `e_.vocab_valid()`, allowing `HostSampler` to emit untrained reserved token IDs `[248077, 248320)`
- **Files:** `csrc/engine_q4m/session.cpp:72-80, 892-895, 928-941`
- **Root cause:** `serve_load` sets `vocab_valid = 248077` so the 243 untrained padding IDs are masked out of sampling (`spec_sample.cu:184`, `screen_head_q4m.cpp:194`), but `run_logprobs` hardcodes `const int V = VOCAB` (`248320`). `HostSampler` (including `argmax_of`), softmax denominator `se`, and top-`N` logprobs all include `[248077, 248320)`, diverging from the device sampler and allowing invalid token output.
- **Fix:** Set `const int V = e_.vocab_valid();`, bound `argmax_of` in `HostSampler::pick` to `V`, and compute `mx`, `se`, and `ord` over `[0, V)`.

### H11. Cancelling an image request during `Runner::encode_images()` is misclassified as `finish_reason = "error"`
- **Files:** `csrc/engine_q4m/session_conc.cpp:434, 571-606, 642-645`
- **Root cause:** `encode_images()` throws `Engine::SpecCancelled` on cancel (line 434) inside `start_act(a)` at line 576—*outside* the inner `try { ... } catch (const Engine::SpecCancelled&)` block (lines 580–606). Because `SpecCancelled` derives from `std::runtime_error`, it hits the outer `catch (const std::exception&)` at line 642, finishing the session with `"error"` and calling `note_fault("cancelled")` / `drop_request_entries()`.
- **Fix:** Add `catch (const Engine::SpecCancelled&)` directly before line 642 to call `leave(a); if (a.ph != Act::END) finish_act(a, "cancelled");`.

### H12. Vision path defects: OOB read past `V.cs` in fast/MTP prefill, missing `vis_inject()` in `Engine::forward()`, and `vis_inject_rows` `gridDim.y` cap
- **Files:** `csrc/engine_q4m/vis_q4m_seq.cpp:66-70`, `csrc/engine_q4m/engine.hpp:587`, `csrc/engine_q4m/pf_q4m_driver.cpp:354, 401, 423`, `csrc/engine_q4m/pf_q4m_mtp.cpp:117, 210`, `csrc/engine_q4m/engine.cpp:617-633`, `csrc/engine_q4m/vis_q4m.cu:352-358, 425-429`
- **Root cause:**
  1. `V.cs` has only `V.T` rows, yet `pf_qsa` and `mtp_pf_chunk` pass `vis_rope_cs()` into `qsa_prepare_kernel` / `qsa_compress_kernel` / `mtp_kv_prepare_kernel` without verifying `pos0 + T <= V.T` or falling back to `pos + V.off` for rows `>= V.T`. Continuation `prefill()` beyond `V.T` reads past `V.cs` on GPU.
  2. `Engine::forward()` (Q2 reference path) applies 3D mRoPE via `vis_rope()` in `qsa()`, but never calls `vis_inject(X.as<bf16>(), sp, T, 0)` after `embed_streams()`, silently feeding `<|image_pad|>` text embeddings instead of vision features.
  3. `vis_inject_rows` launches `dim3(2048 / 256, (unsigned)rows)`, hitting CUDA's 65,535 `gridDim.y` limit on large images/chunks (`cudaErrorInvalidConfiguration`).
- **Fix:** Pass `(rope_cs_vis, V.T, V.off, P.rope)` (or enforce `pos0 + T <= V.T`) in `pf_qsa`/`mtp_pf_chunk`; call `vis_inject(...)` in `Engine::forward()`; swap X and Y grid dims in `vis_inject_rows` to `dim3((unsigned)rows, 2048 / 256)`.

### H13. PLE late-staging host failure leaves GPU state desynchronized without `S.fatal = true`, and kernel timeout multiplies up to 16×
- **Files:** `csrc/engine_q4m/ple_q4m_stage.cpp:651-669`, `csrc/engine_q4m/spec.cpp:1233-1246`, `csrc/engine_q4m/dflash_q4m.cpp:839-853`, `csrc/engine_q4m/spec_batch.cpp:984-1005`, `csrc/engine_q4m/ple_q4m_kernels.cu:51-71`
- **Root cause:**
  1. In disk mode (`w_.ple.staged`), the verify graph launches *before* `ple_spec_stage()` / `ple_stage_batch()` fetches from disk. If disk fetch throws, the catch block calls `ready_set(2)`, syncs, clears the decode error, and rethrows—without setting `S.fatal = true` (or `slots_[sl].x->fatal = true` for batch slots), even though the released graph mutated GPU `SpecDev`, GDN, KV, and `ple_hist_` with stale PLE rows.
  2. `spec_launch_ple_rows*` launches `T` (up to 16) sequential `ple_lookup_dev_staged_kernel` calls. If `*sd.ready` stays 0, kernel 0 spins for `120e9` SM cycles (~40–60 s, P-state dependent via `clock64()`) and sets bit 8 in `*sd.err`, but kernels `1..T-1` never check `*sd.err` and each spin another ~40–60 s (up to **11–16 minutes**). After timeout or abort (`r != 1`), lines 67–69 still read raced `sd.tag`/`sd.rec`.
- **Fix:** Set `S.fatal = true` (and all batch slots' `x->fatal = true`) on any exception after verify graph launch in staged mode. In `ple_lookup_dev_staged_kernel`, check `*sd.err & (8 | 16)` to bail immediately on subsequent `t` launches, use PTX `%%globaltimer` (wall-clock ns), and zero outputs + `return` when `r != 1`.

### H14. `PleStage::~PleStage()` use-after-free on `stop_worker()` timeout; `submit_gather` thread failure deadlock; `stop_worker` abandons `wait_job` waiters
- **Files:** `csrc/engine_q4m/ple_q4m_stage.cpp:64-73, 105-143, 157-171, 218-228`
- **Root cause:**
  1. In `~PleStage()`, returning early at line 72 after `abandon_worker()` still executes member destructors (`pf[0]`, `pf[1]`, etc.) and frees `this` while the detached worker thread is inside `gather(*t.b, ...)` writing `b.htag` and `b.n` inside freed `this->pf[0|1]`. (Mitigated on the normal `Engine::ple_close_store()` shutdown path, which intentionally leaks `ple_` before `~PleStage()` runs, but exposed on direct `PleStage` destruction or constructor failure.)
  2. `submit_gather` assigns `wk_ = std::make_unique<Worker>()` before `w->th = std::thread(...)`. If `std::thread` throws (e.g. `EAGAIN`), `wk_` remains non-null with no running thread, causing every subsequent `wait_job()` to deadlock forever.
  3. `stop_worker()` clears `wk_->q` without completing and notifying dropped `Task::job`s, hanging any active `wait_job()` caller.
- **Fix:** Hold shared worker state (`store_`, `pf[2]` metadata, `wk_`) in a `std::shared_ptr` captured by the worker thread; construct `Worker` and start `th` in a local `unique_ptr` before assigning `wk_`; fail and notify all dropped `Job`s in `stop_worker()`.

### H15. PLE sidecar & `RowStore` bugs: ignored `--layer`, integer overflows / div-by-zero, non-thread-safe `strerror`, and OOM `std::terminate()`
- **Files:** `csrc/engine_q4m/ngram_q4m/ple_sidecar.cpp:88-91, 102-192, 244-260, 549-566`, `csrc/engine_q4m/ngram_q4m/row_store.cpp:221-242, 260-266, 320-349, 371-376, 443-446`
- **Root cause:**
  1. `verify_sidecar()` opens `PleSource::open(o.model_dir, hd.ple_layer)` and never checks `o.layer`, so `--layer` mismatches silently pass.
  2. `PleSource::open` / `pread_all` / `read_rows`: `fh->data_start + e > fh->size` and `off + n > t.nbytes` wrap `uint64_t`; `r0 + n > rows` overflows signed `int64_t`; `w.shape[0] == 0` causes `SIGFPE` div-by-zero in `read_rows`/`drop_cache`; only hash head 15 (not `0..14`) is range-checked; `json::at()`/`get()` are outside `try/catch`, letting `nlohmann::json::exception` escape `verify_sidecar`.
  3. `RowStore::read_item` evaluates string temporaries and `std::strerror(errno)` (not thread-safe across up to 256 reader threads) without saving `errno` first.
  4. `RowStore::worker()`, `submit()`, and `fetch()` allocate `std::string`/`std::vector`/`std::make_shared` inside OOM `catch` handlers, which can throw `bad_alloc` again -> `std::terminate()` or permanently orphaned `inflight_` entries. `lru_put()` pops/unlinks slot `s` before `map_.emplace(id, s)`, leaking `s` on `bad_alloc`.
- **Fix:** Check `o.layer` in `verify_sidecar`; use subtraction bounds checks, require `shape[0] > 0`, validate all 16 hash heads, and catch `json::exception` in `PleSource::open`; capture `const int e = errno;` and use `strerror_r`; pre-allocate a static `oom_err_` and make `fail_items` non-allocating; restore `s` to `free_` on `map_.emplace` throw.

### H16. MoE router NaN/Inf logits emit 8 duplicate copies of expert 0, causing a non-atomic scatter-add data race
- **Files:** `csrc/engine_q4m/ops_moe.cu:16-44, 137-144`, `csrc/engine_q4m/fast_moe.cu:22-70`
- **Root cause:** If router softmax produces all `NaN` (e.g. any `+Inf` or all `-Inf`/`NaN` logits), `router_kernel` leaves `bi = 0, best = -1.f` across all 8 iterations, emitting `ids = {0, 0, ..., 0}` and valid-looking weights `0.125`. Downstream `moe_accum_kernel` (`ops_moe.cu:143`) then has 8 threads non-atomically reading/writing `acc[t * H + c]`. `moe_topk_kernel` (`fast_moe.cu:36-67`) has the same NaN tie-break bug, emitting expert `0` eight times.
- **Fix:** Track an explicit `bool picked` flag per expert so no expert ID can be chosen twice, handle `!isfinite(sum) || sum == 0.f`, and use `atomicAdd` in `moe_accum_kernel` if unique `rows[r]` is not enforced.

### H17. `Q4mEngineHost.shutdown()` never cancels `_exit_timer` (inverted condition) and races with `_latch()` / `_load()`
- **Files:** `server/engine_q4m.py:186-225, 239-249, 332-335`
- **Root cause:** `_exit_timer` is only created in `_latch()` *after* `self._fatal = msg` is set. `shutdown()` checks:
  ```python
  t = self._exit_timer
  if t is not None and self._fatal is None:
      t.cancel()
  ```
  Because `t is not None` implies `self._fatal is not None`, `t.cancel()` is dead code: a graceful shutdown after a fatal latch can be killed mid-drain by `os._exit(70)`. In addition, `_latch()` creates and starts `_exit_timer` outside `_fatal_lock` without checking `_stop`, and `_load()` line 335 sets `self.ready = True` without checking `self._fatal is None` (while `ready` skips `_check_fatal` once `_fatal` is set), leaving `/health` returning 200 while every request fails `NotReady`.
- **Fix:** Guard timer creation and cancellation under `self._fatal_lock`; skip creating the timer if `self._stop.is_set()`; cancel unconditionally in `shutdown()`; check `self._fatal is None` in `_load()` line 333 and in `@property def ready`.

### H18. Unhandled `ValueError` in `toolparse.py` `int(raw)` on >4300-digit integers causes HTTP 500 and severs SSE streams
- **Files:** `server/toolparse.py:158-165` (called from `server/toolparse_q4m.py:48, 92`)
- **Root cause:** `_INT.fullmatch(raw)` matches arbitrarily long digit runs, then calls `int(raw)` without catching Python 3.11+'s `ValueError` (`sys.get_int_max_str_digits() == 4300`). Model output with >4300 digits inside an `integer`/`number` tool parameter triggers an unhandled HTTP 500 or aborts an SSE stream mid-response without `[DONE]`/`message_stop`.
- **Fix:** Wrap `int(raw)` at lines 159 and 165 in `try ... except ValueError: return (False, None)`.

### H19. HTTP server DoS and memory-exhaustion vectors (Slowloris fetch, `count_tokens` admission bypass, Slow-POST, image RAM amplification)
- **Files:** `server/fetch_q4m.py:55-138`, `server/vision_api_q4m.py:81-107`, `server/anthropic_api.py:68-79`, `server/openai_api.py:100-129`, `server/engine_q4m.py:42-99`, `server/vision_q4m.py:194-195, 279-295`, `csrc/engine_q4m/bindings.cpp:176`
- **Root cause:**
  1. **Slowloris image fetch (`fetch_q4m.py`):** `resp.read(65536)` (line 131) loops `recv()` until 64 KiB arrives, so trickling 1 byte per `< remaining` seconds resets the per-`recv` timeout and bypasses `deadline` indefinitely; `getresponse()` headers and `socket.getaddrinfo()` also ignore `deadline`. `VisionJob.build_prompt` fetches up to 16 un-deduplicated URLs sequentially *inside* `Admission._sem` (`DGXI_TOK_CONCURRENCY=2`) with `asyncio.shield`: 2 slow-URL requests lock out prompt tokenization server-wide when `--image-fetch` is enabled.
  2. **`/v1/messages/count_tokens` starvation & unbounded RAM (`anthropic_api.py:74-76`):** `adm.exempt()` skips `adm.check()`, yet `read_json_body()` and `Admission.run()` still increment `adm.reading` and `adm.inflight`. Concurrent `count_tokens` requests can both buffer unbounded 64 MiB bodies (and fully decode 64 MP images just for `.size`) and drive `reading + inflight >= max_queue`, rejecting all inference routes with 503/529.
  3. **Slow-POST DoS (`openai_api.py:100-129`):** `request.stream()` has no body-read timeout, so 16 stalled uploads hold `adm.reading == 16` indefinitely (503/529 for everyone else). Large `json.loads` (> 1 MiB) also runs outside `adm._sem` and decrements `adm.reading` immediately on client disconnect while the background thread continues parsing.
  4. **Image-pixel RAM amplification (`vision_q4m.py`, `bindings.cpp:176`):** `image.split()[3]` and `torch.stack([t])` multiply transient decode peaks (~1.5 GB per 70 KB 64 MP RGBA PNG). Processed `float32` pixel tensors sit in `Runner::q_` for up to 16 queued requests: ~15.1 GB at `--image-max-pixels 2457600` (or up to ~103 GB at default `0`).
- **Fix:** Use `read1()` + strict wall-clock deadlines across DNS/connect/headers/body, deduplicate URLs and fetch asynchronously *before* acquiring `Admission._sem`; track `count_tokens` with separate bounded counters and a header-only image-size path; add a body-read timeout to `read_json_body()` and account for large `json.loads` until completion; use `image.getchannel("A")` / `t.unsqueeze(0)` and enforce a queued image-pixel byte budget.

### H20. Cached `DGXI_CUDART_SHARED` silently links static `cudart` into `_dgxi_q4m.so` on reconfigure
- **Files:** `CMakeLists.txt:12-15`, `tools/q4m_ref/build.sh:17-19`
- **Root cause:** `option(DGXI_CUDART_SHARED ... ${DGXI_PYTHON})` only sets the initial cache value. Reconfiguring an existing build directory from `DGXI_PYTHON=OFF` to `ON` (as `build.sh` does without passing `-DDGXI_CUDART_SHARED=ON`) leaves `DGXI_CUDART_SHARED=OFF` in `CMakeCache.txt`, silently linking `CUDA::cudart_static` into `_dgxi_q4m.so` alongside PyTorch/vLLM's CUDA runtime.
- **Fix:** Error out (`message(FATAL_ERROR ...)`) when `DGXI_PYTHON AND NOT DGXI_CUDART_SHARED` (or force `CUDA::cudart` whenever `DGXI_PYTHON` is `ON`), and pass `-DDGXI_CUDART_SHARED=ON` in `build.sh`.

---

## MEDIUM

### M1. `--image-max-count 0` fails to skip loading the 0.83 GiB GPU vision tower
- **Files:** `server/launch_q4m.py:76-82`, `server/engine_q4m.py:279-280`
- **Detail:** `launch_q4m.py` writes `max_count` into `vision_q4m.LIMITS` without setting `cfg.image_max_count`, so `engine_q4m.py:279` always defaults to `16` and sets `opts["vision"] = 1` (and `launch_q4m.py:79` still validates `preprocessor_config.json`).
- **Fix:** Check `vision_q4m.LIMITS.max_count != 0` in `engine_q4m.py:279` and skip `load_proc_config` in `launch_q4m.py` when `max_count == 0`.

### M2. `reasoning_effort` / `reasoning.effort` conflicts with `--default-thinking on|off` (and `forced_prefix`)
- **Files:** `server/openai_api.py:163-171`, `server/responses_api.py:105-115`, `server/template_q4m.py:38-63`
- **Detail:** `thinking_kwargs(cfg.default_thinking)` leaves `enable_thinking` in `kw` when the request sets `reasoning_effort`/`reasoning.effort`, causing HTTP 400 `"chat template: conflict thinking settings"` (e.g. `--default-thinking off` + `reasoning_effort: "high"`, or `--default-thinking on` + `reasoning_effort: "none"`). Likewise, `openai_api.py:170-171` sets `kw["enable_thinking"] = False` for `forced_prefix` without clearing `kw["reasoning_effort"]`.
- **Fix:** Only apply `thinking_kwargs(cfg.default_thinking)` when the request supplies neither `reasoning_effort` nor `chat_template_kwargs` thinking keys, and drop `reasoning_effort` when `forced_prefix` forces thinking off.

### M3. `g.events()` async generators are never closed with `contextlib.aclosing()`
- **Files:** `server/openai_api.py:229, 332`, `server/anthropic_api.py:149, 154-158, 191`, `server/responses_api.py:220`, `server/gen.py:116-155`
- **Detail:** On client disconnect or early `break`, `g.events()` remains suspended at `yield`, deferring its `finally:` cleanup until GC—skipping `Gen._log()` on aborted streams and retaining references to `Session`, prompt, and token buffers.
- **Fix:** Wrap every `g.events()` consumption (including `Gen.collect()`) in `async with contextlib.aclosing(g.events()) as ...:`.

### M4. Cheap request validation runs *after* expensive tokenization, remote image fetch, and image decoding
- **Files:** `server/openai_api.py:173-189`, `server/anthropic_api.py:88-100`, `server/responses_api.py:118-127`
- **Detail:** Invalid `max_tokens`, `temperature`, `stop`, or `logprobs` still acquire `Admission._sem`, tokenize 64 MiB prompts, and fetch/decode up to 16 images before returning 400.
- **Fix:** Validate sampling, `max_tokens` presence/type, `stop`, and `logprobs` before `await run_cpu(...)`, leaving only `check_prompt` and `min(max_tokens, room)` clamping afterward.

### M5. Uncaught `ValueError` / `UnicodeEncodeError` in `fetch_q4m.py` (and `openai_api.py:107`) on malformed `Content-Length` or non-ASCII URLs
- **Files:** `server/fetch_q4m.py:110-123, 139-144`, `server/openai_api.py:106-108`
- **Detail:** `cl.isdigit() and int(cl)` raises `ValueError` on unicode superscripts (`'²'`) or >4300 digits; non-ASCII URL paths raise `UnicodeEncodeError` in `conn.request`. Both escape `Fetcher` and get misreported by route handlers as `"chat template:"` errors.
- **Fix:** Check `cl.isascii() and cl.isdigit() and len(cl) <= 20` and catch `(ValueError, UnicodeError)` in `Fetcher._hop()`.

### M6. `draft_sample_kernel` writes `NaN` into `qrow` before the `own < 0` fallback when `Z` is `NaN`
- **Files:** `csrc/engine_q4m/spec_sample.cu:1342-1357`, `spec_sample.cu:64`
- **Detail:** When `Z` is `NaN`, lines 1343–1346 write `e / NaN = NaN` into `qrow` before `own < 0` triggers the fallback. In `sample_rows`, `fmaxf(p - NaN, 0.f)` evaluates to `0.f`, dropping those tokens from the residual distribution instead of keeping `qrow == 0`.
- **Fix:** Guard the `qrow` write on `if (Z > 0.f && isfinite(Z))` (or `if (own >= 0)`).

### M7. `Runner::submit` does not validate `SamplingParams`
- **Files:** `csrc/engine_q4m/session.cpp:308-343`, `csrc/engine_q4m/session_conc.cpp:381`, `csrc/engine_q4m/bindings.cpp:182-196`
- **Detail:** `NaN` or negative `temperature` causes `r.sp.temperature > 0.f` to evaluate `false` and silently fall back to greedy decoding; invalid `top_p <= 0` / `min_p < 0` / `repetition_penalty <= 0` is accepted and fails only after a full GPU prefill.
- **Fix:** Validate `r.sp` synchronously in `Runner::submit()` and `mk_spec_opts()`.

### M8. `Runner::decode_round` keeps calling `claim()` on remaining slots after `fatal_` latches
- **Files:** `csrc/engine_q4m/session_conc.cpp:691-701`
- **Detail:** When `claim()` throws a sticky CUDA error on one slot and `finish_act()` latches `fatal_ = true`, the loop continues entering and claiming subsequent slots on the poisoned CUDA context.
- **Fix:** Add `if (fatal_.load()) break;` at the top of the loop at line 691.

### M9. Missing parked-slot (`cur_ < 0`) guards, silent slot-0 fallback in `vslot()`, self-move bug in `vis_slot_move`, and signed overflow in page-range checks
- **Files:** `csrc/engine_q4m/state_snap_q4m.cpp:41-136`, `csrc/engine_q4m/slots.cpp:205`, `csrc/engine_q4m/engine.hpp:586`, `csrc/engine_q4m/vis_q4m_seq.cpp:14-19, 61, 97-101`, `csrc/engine_q4m/vis_q4m.cu:162-166`
- **Detail:** `snap_save_light`, `snap_load_light`, `pages_xfer`, and `state_digest` do not reject `cur_ < 0` (touching empty maps / null `ple_hist_`); `p0 + n` and `off + n` add in signed 32-bit `int` before widening to `size_t`. `vslot()` silently returns `0` when `cur_ < 0`; `vis_slot_move(src, dst)` wipes `vseq_[src]` if `src == dst`; `vg_gemm` uses non-atomic `static bool attr` for `cudaFuncSetAttribute`.
- **Fix:** Throw when `cur_ < 0`, widen before adding, guard `src == dst` in `vis_slot_move`, and use `std::call_once` in `vg_gemm`.

### M10. Unchecked sizes, div-by-zero, and stale `FastCtx::ov` in `Engine` / `bindings.cpp` / `decode_fast.cpp`
- **Files:** `csrc/engine_q4m/engine.cpp:493, 595-615, 693-694, 723-724`, `csrc/engine_q4m/decode_fast.cpp:421-426, 536-715, 925-1036`, `csrc/engine_q4m/bindings.cpp:153, 287-290, 492-546, 667, 864-998, 1339, 1457-1493`
- **Detail:**
  - `Engine::mtp_forward` / `quant_probe` copy `X4h.size()`/`xh.size()` without matching `(size_t)T * H4`/`R * K` (arena overflow); `Engine::ple` doesn't check `ids.size() >= T`; `Engine::linear` doesn't check `lw.loaded`/`w.ptr != nullptr`; `Engine::fast_layer` leaves stale `f.ov` on exception; `fast_synth` and `restore` don't invalidate `f.ck_pos`/`vseq_` (and `restore` doesn't check `snap_ple.ptr`); `fast_capture` leaks `cudaGraph_t g` on throw; `fast_time`/`fast_kbench` leak `cudaEvent_t`s and miss `steps >= 0` / `iters >= 1` / `pos` bounds.
  - `bindings.cpp`: `SIGFPE` div-by-zero in `linear`/`quant_probe` when `K <= 0`; missing `ndim() == 2` / `pbits.size()` / `cand_val.shape(1) == 16` / `0 <= K < 16` checks; `size_t` overflow in `(size_t)gh * gw * VIS_PIX`; UB float-to-`size_t` in `check_memory`.
- **Fix:** Add explicit bounds/ndim/overflow guards, scope-guard `f.ov`, RAII-wrap `cudaGraph_t`/`cudaEvent_t`, and invalidate `ck_pos`/`vseq_` in `fast_synth` and `restore`.

### M11. Unwarmed `DIR = true` occupancy, unsynchronized fixed-8 `g_scr`, and K2 sampler lane leak in `~SpecCtx`
- **Files:** `csrc/engine_q4m/tc_rows.cu:187-218, 248`, `csrc/engine_q4m/spec_ctx.hpp:89-94`, `csrc/engine_q4m/spec_sample.cu:979-1003, 1472-1476`
- **Detail:** `tc_rows_warm()` omits `DIR = true` instantiations (`tc_gemv_kernel<2048, 1, 3, 1|2, true>`), deferring occupancy queries into graph capture under `DGXI_TC_REPACK=1|2`; `g_scr[8]` has no mutex or release; `~SpecCtx()` never calls `sample_rows_release(scr)`, leaking one of 16 `g_ks_lanes` slots per `Engine` lifetime.
- **Fix:** Warm `DIR = true` kernels in `tc_rows_warm()`, synchronize & release `g_scr` on stream destroy, and call `sample_rows_release(scr)` in `~SpecCtx()`.

### M12. `fp4_gemm_mma` silently drops tail columns and reads/writes OOB for non-multiple `N` or `K`
- **Files:** `csrc/engine_q4m/ops_moe.cu:67-99, 156-160`
- **Detail:** Grid X uses floor division `N / 32`, weight/scale pointers don't clamp `n0 + g < N`, output stores omit `cn < N`, and `K / 64` doesn't validate `K % 64 == 0`.
- **Fix:** Use `(N + 31) / 32`, clamp row indices, guard stores on `cn < N`, and validate `K % 64 == 0`.

### M13. `pg_gemm` validation gaps: `PGE_SWIGLU_BF` ignores non-BF16 weights and `PGE_SILU4` is a silent no-op
- **Files:** `csrc/engine_q4m/pf_q4m_gemm.cu:417-442, 573, 590-609`, `csrc/engine_q4m/pf_q4m_ops.hpp:16`
- **Detail:** Line 604 dispatches `WM_DIRECT` for `PGE_SWIGLU_BF` without checking `all_bf16` (OOB reads on MXFP8/NVFP4 weights); `PGE_SILU4` is accepted but never checked in kernels unless `seg[i].silu4` is also set; `PGE_COMBINE` doesn't check non-null `Xres`/`Xout`/`inj` or `ldy % 4 == 0`.
- **Fix:** Dispatch `all_bf16 ? WM_DIRECT : WM_CONV` (or reject `!all_bf16`), handle or remove `PGE_SILU4`, and validate `PGE_COMBINE` args.

### M14. Unconditional dereference of `f.inj` in `moe_finalize_kernel` when `f.Xout == nullptr`
- **Files:** `csrc/engine_q4m/pf_q4m_moe.cu:344, 372`
- **Detail:** Line 344 reads `f.inj` before the `if (!f.Xout) return;` guard at line 372; `mm` is unused before line 372.
- **Fix:** Guard line 344 with `if (f.Xout)`.

### M15. `gridDim.y` 65,535 overflow, zero-grid launches, and mid-prefill KV-length mutation
- **Files:** `csrc/engine_q4m/ops_ple.cu:69`, `csrc/engine_q4m/ops_seq.cu:288`, `csrc/engine_q4m/ops_moe.cu:163`, `csrc/engine_q4m/pf_q4m_driver.cpp:353, 674-698, 739-765`
- **Detail:** `ple_conv`, `gdn_conv`, and `fp4_gemm_emu` put `T`/`R` in `gridDim.y` (max 65,535); `layer_fast`/`moe_fast` omit `T > 0` and vector-size checks (0-block launch); `Engine::prefill` checks `kv_[L].len == sp` only at the first QSA layer after earlier GDN/PLE layers already mutated state.
- **Fix:** Move `T`/`R` to `gridDim.x` (or grid-stride), add `T <= 0` guards, and validate all attention layers' `kv_[L].len == sp` before mutating state in `Engine::prefill`.

### M16. CUDA event leaks and unchecked kernel launches in prefill drivers and utilities
- **Files:** `csrc/engine_q4m/pf_q4m_driver.cpp:48-77, 188-222`, `csrc/engine_q4m/pf_q4m_mtp.cpp:118-121, 223-256`, `csrc/engine_q4m/fast_attn.cu:483`, `fast_misc.cu:193, 198`, `checksum.cu:68`, `lx_check.cu:128, 245, 256, 375, 386`
- **Detail:** `PfImpl` lacks a destructor to destroy `evs`; `mtp_pf_chunk` leaks events on throw and `mtp_pf_info()` never drains `M.evs`; several utility launchers omit `CUDA_CHECK(cudaGetLastError())`.
- **Fix:** Add `~PfImpl()`, RAII-wrap event pairs with `CUDA_CHECK`, and check `cudaGetLastError()` after all launches.

### M17. Missing per-lane `max_seq` / `ld` validation in `qsa_select_lanes` and `qsa_select_onepass_b`
- **Files:** `csrc/engine_q4m/fast_attn.cu:469-473`, `csrc/engine_q4m/fast_attn_onepass.cu:144-175`
- **Detail:** `qsa_select_lanes` checks `max_seq` only for lane 0; `qsa_select_onepass_b` passes lane 0's `ld` and `max_seq` to `long_select_kernel` for all lanes without asserting uniform `ld` and `max_seq`.
- **Fix:** Validate `max_seq` across all lanes `0..l.n-1` and assert `a.ld == a0.ld && a.max_seq == a0.max_seq`.

### M18. PLE sidecar `O_DIRECT` short-read handling, free-space overflow, missing cache eviction before `verify_after`, and `PleStage` constructor leaks
- **Files:** `csrc/engine_q4m/ngram_q4m/row_store.cpp:58-99, 257-271`, `csrc/engine_q4m/ngram_q4m/ple_sidecar.cpp:435-436, 491-504`, `csrc/engine_q4m/ple_q4m_stage.cpp:43-62, 551-556, 651-655`
- **Detail:** `open_checked`/`read_item` loop on short `O_DIRECT` reads with unaligned offsets (fails with `EINVAL` on truncated files or 4Kn NVMe); `need + o.min_free_bytes` can wrap `uint64_t`; `build_sidecar` omits `advise_dontneed` after final `fsync(fd)` so `verify_after` reads the tail from page cache; `PleStage::PleStage` leaks `h_flags_`/`h_ready_` on partial throw; `Engine::ple_clear_err()` wipes both prefill and decode error words and runs `cudaDeviceSynchronize()`; `ple_spec_stage` lacks `T <= 9` bounds check on `SpecDev::draft[8]`.
- **Fix:** Break immediately on short `O_DIRECT` reads; check `avail < min_free || avail - min_free < need`; call `advise_dontneed` after `fsync`; RAII-wrap pinned buffers; split `ple_clear_pf_err()`; validate `1 <= T <= 9` in `ple_spec_stage`.

### M19. `VisionTower::job_bytes` div-by-zero / peak undercount and `vis_rope3` negative-`T` wrap
- **Files:** `csrc/engine_q4m/vis_q4m.cpp:82, 98-109`, `csrc/engine_q4m/vis_q4m.cu:419-423`
- **Detail:** `job_bytes(gh, gw)` divides by zero if `gh <= 0 || gw <= 0`, omits temporary `f` (`N * VIS_PIX * 4` B) from peak bytes, and `wbytes_` adds unpadded `v.nbytes` instead of `B.fc2_w.bytes`; `vis_rope3` checks `T == 0` instead of `T <= 0`.
- **Fix:** Validate `gh, gw` in `job_bytes`, account for `f` and `fc2_w.bytes`, and guard `if (T <= 0) return;` in `vis_rope3`.

### M20. Build/container issues: ARMv8.0 downgrade stripping LSE atomics, `.pytools` race, and container hardening
- **Files:** `csrc/engine_q4m/ngram_q4m/CMakeLists.txt:13-29`, `tools/q4m_ref/build.sh:10-21`, `tools/server/run_cpu.sh:9-21`, `docker/Dockerfile.server.q4m:4, 18-27`, `docker/compose.q4m.yml:34-38`
- **Detail:**
  1. `ngram_q4m/CMakeLists.txt:25` appends `-march=armv8-a+crc` on Linux aarch64, overriding `-mcpu=native` / ARMv9 and disabling ARMv8.1 LSE single-instruction atomics heavily used by `RowStore` across 48–128 threads on GB10 Grace; also uses `CMAKE_SOURCE_DIR` (breaks `add_subdirectory`).
  2. `build.sh` and `run_cpu.sh` run unpinned `pip install --target /src/build/.pytools` without `flock`, insert empty CWD into `PYTHONPATH` (`:$TOOLS`), leave `$BUILD`/`$J` unquoted, and `run_cpu.sh` fails if `$MODEL` does not exist even for live-server tests.
  3. `Dockerfile.server.q4m` runs as UID 0 (`root`) and uses a mutable image tag; `compose.q4m.yml` sets `ipc: host` without `cap_drop`/`no-new-privileges`/`read_only`; `x-dgxi-debug: 1` is open to all callers regardless of opt-in.
- **Fix:** Only add `-march=armv8-a+crc` if `__ARM_FEATURE_CRC32` isn't already enabled (and use `CMAKE_CURRENT_SOURCE_DIR`); lock `.pytools` with `flock` and quote vars; add a non-root `USER`, drop `ipc: host` if unneeded, and gate `x-dgxi-debug: 1` behind an opt-in flag.

---

## LOW

- **L1. Missing `"memory"` clobber on PTX `cp_async*` and `ldmatrix_*` wrappers** — `csrc/engine_q4m/mma_sm121.cuh:29-63`. Add `::: "memory"` to prevent compiler reordering with plain shared-memory accesses if used without an intervening `__syncthreads()`.
- **L2. `-Inf`/`NaN` edge cases in decode argmax & attention softmax, and `K % 16 != 0` in reference `gemm_kernel`** — `csrc/engine_q4m/fast_gemv.cu:229-232`, `fast_attn.cu:437`, `ops_seq.cu:261`, `ops_dense.cu:29-39`.
- **L3. Spec/DFlash/TC minor edge cases & error-path leaks** — `dflash_q4m.cpp:1043-1087` (`df_test_draft` doesn't reset `S.df`/`S.sampling`), `dflash_q4m.cpp:58-59` (`8 + n` overflow), `dflash_policy.hpp:29, 45` (`P < tau` misses `NaN`), `spec_moe.cu:763-767` (missing `1 <= T <= 8` check on bf16-only down kernel), `spec.cpp:738-741` / `spec_batch.cpp:967-970, 1152-1155` / `screen_head_q4m.cpp:285-288` (leaked `cudaGraph_t` on capture throw), `spec_batch.cpp:96-101, 943` (`br_pat_id << 17` signed overflow), `tc_rows.hpp:100` vs `tc_rows.cu:133` (`tc_repack` documented idempotent but throws).
- **L4. `DeviceUploader` infinite loop on `chunk == 0` and pinned-buffer UAF if `cudaEventRecord` throws** — `csrc/loader/uploader.cpp:9-56`.
- **L5. Safetensors & `quant_config.cpp` malformed-input gaps** — `csrc/loader/safetensors.cpp:89-154, 199-204` (`S_ISREG`/signed `st_size`, `EINTR` retry in `pread_full`, JSON type checks, `read_scalar_f32` `nbytes == 4`), `csrc/loader/quant_config.cpp:15-22` (`null` values throw `type_error`).
- **L6. Signed `int64_t` overflow in PLE head range check and minor RAII/cache edge cases** — `csrc/engine_q4m/weights.cpp:290-292`, `config.hpp:40` (`attn_layer` negative `L`), `fast_ctx.hpp:16-39` (Rule of Five copy ops, `bytes + 255` wrap), `engine.cpp:27-33` (`Arena::get` wrap), `session.cpp:787-803` (`gc_store` before `pv()` update; `has_hash` flag for `set_cache_verify`), `session.cpp:821-877` (`make_room` can evict `cp` during DFlash ring upgrade and omits `host_bytes()`), `q4m_load_check.cpp:24, 67`.
- **L7. PLE sidecar CLI/I/O minor gaps** — `ple_sidecar.cpp:53-63` (`pwrite_exact` `r == 0` loop), `ple_sidecar.cpp:349-350` (`read_progress` ignores parse errors), `ngram_sidecar_q4m.cpp:143-170` (`--seconds 0` div-by-zero; `--check-model` hardcodes layer 1), `row_store.cpp:117-122` (`cap_` `uint32_t` truncation).
- **L8. `max_new_of()` off-by-one (`max_seq - P + 1`) and wrong error `param`** — `server/convert.py:462-484`, `server/openai_api.py:184`, `server/responses_api.py:125`.
- **L9. `vision_api_q4m.py` sentinel check omits `{nonce}` and `count_tokens` rejects image prompts `>= max_seq`** — `server/vision_api_q4m.py:94-95, 228-231, 298`.
- **L10. OpenAI/Anthropic/Responses minor type-validation & streaming edge cases** — `bool` accepted as `int` for `n`/`best_of`/`logprobs`; truthy `"stream": "false"` enables streaming; falsy non-dicts bypass `response_format`/`text`/`reasoning` checks; `logprobs: true` + `include_reasoning: false` emits reasoning tokens in `logprobs.content`; non-string `model` echoed in Anthropic responses; `app.py:56` returns `"overloaded_error"` on 500; unsynchronized `_torch_threads()` init (`vision_q4m.py:249-264`); `IncrementalDetokenizer` $O(N^2)$ stall on literal `U+FFFD` (`tokenizer.py:14-23`).
- **L11. `scripts/sync.sh` syncs `.claude/`, caches, and `.env`, and lacks `--`; compose healthcheck honors proxy env vars** — `scripts/sync.sh:4-5`, `docker/compose.q4m.yml:61`.
- **L12. Defensive / hardcoded-device minor items** — `pf_q4m_driver.cpp:781-784` (`pf_slot_swap` assumes `pf_ != nullptr`), `fast_gemv.cu:260` & `fast_moe.cu:317` (hardcode device `0` in `cudaDeviceGetAttribute`), `pf_q4m_ops.hpp:160` (undefined `pf_hc_norm`).
- **L13. Dead / legacy code & stale defaults** — `server/config.py:55-148` (defaults `--kv-fmt auto`, `MAX_SEQ_LIMIT = 262144`, references `ngram_sidecar` instead of `ngram_sidecar_q4m`), `server/engine.py:13-28, 257` (unused `EngineError` and obsolete `STAT_KEYS`), duplicated `parse_call` in `toolparse_q4m.py`, unused `csrc/engine_q4m/skeleton.cu` compiled into `dgxi_engine_q4m`, empty `csrc/{kernels,model,runtime,spec}` dirs, missing `-Wall -Wextra` / CTest wiring in `CMakeLists.txt`.
