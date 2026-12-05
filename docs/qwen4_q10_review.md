# Codebase Review: Qwen4 Q10 / Q9 Concurrency / Q8c PLE Offload / LX Long-Context & Server

**Date:** 2026-12-05
**Base:** `main` at `1e6273e` (*Qwen4 Q10: faster multi-row MoE down, fused top-k/union, hoisted GEMV decode*)
**Scope:** Full repository audit with emphasis on everything added or changed since `docs/qwen4_review.md` (`fcf07bf`, ~13K LOC across 108 files):
- `csrc/engine_q4m/*` (Q9/Q9b multi-slot concurrency, Q10 kernels, batched verify, LX 1M long-context, prefix cache & COW, Runner/Session, bindings)
- `csrc/engine_q4m/ngram_q4m/*`, `csrc/engine_q4m/ple_q4m_{stage,kernels}.*` (PLE n-gram NVMe offload)
- `csrc/loader/*`
- `server/*`, `docker/*`, `CMakeLists.txt`, `tests/*`

**Method:** Static adversarial code reading across all files listed above, plus local pure-Python repros on `server/toolparse.py` and `server/engine_q4m.py` AST inspection. No GPU kernels were executed. Every finding below was directly verified against the quoted source lines (one CUDA-13 runtime propagation detail in M4 is noted as needing on-box confirmation).

**Counts:** **6 CRITICAL, 12 HIGH, 8 MEDIUM, 4 LOW** (grouped).

The core CUDA/numerical engineering (Q10 multi-row MoE down, hoisted MXFP8 GEMV, fused top-k/union, LX 1M decode select & union bitmap, slot pointer swaps, `RowStore` lock hierarchy, auth/control-token defenses) is solid. Most severe defects sit at the **integration boundaries** between Q8c (PLE offload), Q9/Q9b (4-slot concurrency), LX (512K/1M context), and the prior review fixes.

---

## CRITICAL

### C1. `ServeEngine.shutdown()` Use-After-Free and Dual-`Runner` Resurrection
- **Files:** `csrc/engine_q4m/bindings.cpp:261-270, 877-911, 1005-1008`; `server/engine_q4m.py:100-108, 136-140, 201-202, 286-291`; `server/app.py:38-47`
- **Root cause:**
  - `ServeEngine.shutdown()` releases the GIL **before** calling `w.runner.reset()` with no mutex protecting `w.runner`:
    ```cpp
    .def("shutdown", [](ServeEngine& w) {
      nb::gil_scoped_release rel;
      w.runner.reset();
    });
    ```
  - Meanwhile, `dgxi-fatal-watch` (`Q4mEngineHost._watch_fatal`, spawned at `server/engine_q4m.py:202` and never joined in `shutdown()`) polls `eng.fatal()` every 1.0 s without `self._lock`; `/dgxi/cache` and `/dgxi/slots` are not gated by `host.ready` (`app.py:47` gates only `/v1/`); and `Admission.check()` calls `host.depth()`.
- **Failure scenarios:**
  1. **Use-after-free:** Thread A releases the GIL and starts `w.runner.reset()` (`~Runner()` joins the worker thread and deletes `Runner`). Thread B acquires the GIL and calls `fatal()` / `depth()` / `active()` / `slot_info()`, dereferencing `w.runner` concurrently with destruction.
  2. **Dual `Runner` on one GPU `Engine`:** After `reset()` nulls `w.runner` while `~Runner()` is still joining the old worker thread, Thread B calls `cache_stats()` / `start()` -> `w.run()`, sees `!runner`, and constructs a **second `q4m::Runner(*e)`** concurrently touching the same `Engine`.
- **Fix:** Under the GIL, set a `bool closed = true;` flag on `ServeEngine` and move `auto old = std::move(w.runner);`, then release the GIL to destroy `old`. Make `w.run()` throw `EngineUnavailable` once `closed` is true. Join `_watch_fatal` in `Q4mEngineHost.shutdown()`.

### C2. Multi-Slot Persistent `Act::pin` Causes Persistent `std::logic_error` Crashes (and Dangling Pointers on `cache_clear`)
- **Files:** `csrc/engine_q4m/session.cpp:393-400, 421, 588-589, 622-633`; `csrc/engine_q4m/session_conc.cpp:35, 40, 42-47, 93-99, 211, 255-278, 384`
- **Root cause:** `Act::pin` stays pointed at the restored `CacheEntry*` for the entire lifetime of `Act` (`PREFILL` + `DECODE`), even though `Act` never accesses the `CacheEntry` again once `restore()` finishes. This causes two bugs:
  1. **Invalid + pinned cache poisoning (persistent 500s):** Entry `E1` is homed in Slot 0 (`E1.slot == 0`). Request B restores `E1` into Slot 1 (`act_B.pin = E1`, so `is_pinned(E1) == true`) and enters a long decode. Meanwhile Slot 0 runs another request and overwrites `E1`'s pages. If `E1` is not in `protected_set()` (e.g., a child `E2` was saved on top so `E1` is no longer a leaf, or `protect_n_` / budget is full), `cow_pages()` does not save `E1`'s pages and **refuses to drop `E1`** because `session.cpp:625` guards `if (c != pin && !is_pinned(c) && c->slot == cslot_)`. `E1` stays in `cache_` with `entry_valid(*E1) == false` AND `is_pinned(E1) == true`. Any subsequent Request Z matching `E1` enters `start_act()`, sees `!entry_valid(*E1)`, calls `drop(E1, kInvalid)` (`session_conc.cpp:257`), and throws `std::logic_error("prefix cache: dropping the pinned entry")` (`session.cpp:421`) — leaving `E1` in `cache_` so **every** matching request fails until Request B finishes. (Same crash at `session_conc.cpp:272` on `verify_` failure of a concurrently pinned entry.)
  2. **Dangling `a->pin` after `cache_clear` (`ctl == 1`):** `Runner::admit()` explicitly admits control jobs while slots are active (`session_conc.cpp:211`). `clear_now()` (`session.cpp:393-400`) calls `cache_.clear()` and clears only `pin_ = nullptr`, leaving `a->pin` dangling on every active `Act` in `acts_`. Allocator address reuse makes `is_pinned()` spuriously true for a new entry and triggers `session.cpp:421`.
- **Fix:** Clear `pin_ = nullptr` immediately after `restore()` returns (the pin is only needed *inside* `restore()` / `cow_pages()`) and drop `Act::pin` entirely; also clear any remaining pins in `clear_now()`.

### C3. `cudaStreamCaptureModeGlobal` Collides with `PleStage::Worker` (`cudaEventSynchronize`) and `mem_info()` (`cudaMemGetInfo`)
- **Files:** `csrc/engine_q4m/spec.cpp:604, 738`; `csrc/engine_q4m/spec_batch.cpp:547, 620-635, 643`; `csrc/engine_q4m/decode_fast.cpp:459, 516, 559`; `csrc/engine_q4m/ple_q4m_stage.cpp:101-125, 195-198`; `csrc/engine_q4m/bindings.cpp:985-986`
- **Root cause:**
  - Every CUDA graph capture in `engine_q4m` passes `cudaStreamCaptureModeGlobal`, which forbids non-capturable CUDA API calls on **all threads in the process** while capture is active (`cudaErrorStreamCaptureUnsupported` / `cudaErrorStreamCaptureInvalidated`).
  - In the deployed `docker/compose.q4m.yml` (`--ngram-table disk`, 4 slots), `pf_step_begin()` queues prefill read-ahead onto `PleStage::Worker`. On every reuse of `pf[0]`/`pf[1]` (`b.ev_pending == true`), `PleStage::Worker` calls `CUDA_CHECK(cudaEventSynchronize(b.ev))` (`ple_q4m_stage.cpp:196`) concurrently while the Runner worker runs `decode_round()` or `run_logprobs()`.
  - Lazy graph captures still happen during live serving for: (a) **any mixed greedy+sampled batch** (`batch_warm` only warms all-greedy `smp=0` and all-sampled `smp=1`), (b) solo `K = 1, 2, 4, 5, 6, 7` (because of H1 below), (c) first crossing of 64K (`shortp` flipping `vb`), and (d) `fast_step` on `logprobs`.
  - Concurrently, HTTP threads calling `ServeEngine.mem_info()` call `cudaMemGetInfo()` directly with no lock.
  - Additionally, `decode_fast.cpp:459-461, 515-520, 558-563` have **no `try/catch`** around `fast_launch_step()`, so any capture error leaves stream `f.s` permanently stuck in capture mode.
- **Failure scenario:** Slot 0 runs a multi-chunk prefill (chunk 2+ read-ahead on `PleStage::Worker`) while Slots 1 (greedy) + 2 (sampled) enter their first batched decode cycle -> `PleStage::Worker` fails on `cudaEventSynchronize`, killing Slot 0's next chunk, and the batch capture fails with `cudaErrorStreamCaptureInvalidated`.
- **Fix:** Use `cudaStreamCaptureModeThreadLocal` for all captures, add `try/catch` + `cudaStreamEndCapture` in `decode_fast.cpp`, and optionally warm mixed `smask` combinations or rely on thread-local capture.

### C4. Shared `PleStage::flags_` (`err_dev()`) Corruption: Late-Staging Dirty Latch (F5 Regression) + Q9b Overlap Race
- **Files:** `csrc/engine_q4m/ple_q4m_stage.cpp:224-238, 483-487, 497-506, 581-589, 720-728`; `csrc/engine_q4m/spec.cpp:747, 935-956`; `csrc/engine_q4m/spec_batch.cpp:563-578`; `csrc/engine_q4m/ple_q4m_kernels.cu:64-67`; `csrc/engine_q4m/session_conc.cpp:432-447`; `csrc/engine_q4m/pf_q4m_driver.cpp:693`
- **Root cause:** `PleStage` uses a **single** shared device error word `flags_.ptr` (`err_dev()`):
  1. **Late-staging dirty latch (live in `compose.q4m.yml` disk mode):** In disk mode, `spec_cycle()` and `spec_cycle_batch()` launch the verify graph first (spinning on `d_ready_`), then call `ple_spec_stage()` / `ple_stage_batch()`. When `RowStore::fetch()` throws (timeout / I/O / CRC), the `catch` sets `ple_->ready_set(2)`, synchronizes `f.s`, and rethrows. `ple_lookup_dev_staged_kernel` sees `r == 2` and sets `atomicOr(sd.err, 16)` (plus `1` on stale tag). Because neither `catch` clears `flags_.ptr`, and `ple_clear_err()` is never called in `spec_cycle`, `spec_cycle_batch`, `fast_step`, or `finish_act`, `flags_.ptr` stays `17`. The next innocent decoding slot calls `ple_consume_check()`, reads `17`, and fails.
  2. **Q9b `pf_overlap` cross-stream race:** With `pf_overlap > 0` and `n_dec > 0`, `pf_step_layers()` launches `pf_ple` asynchronously on legacy stream `0` while `decode_round()` runs on non-blocking `f.s`. Both write to `flags_.ptr`, and `decode_round()` calls `ple_consume_check()` -> `cudaMemsetAsync(flags_.ptr, 0, 4, f.s)`. A prefill staging error on stream `0` gets read and **cleared** by `decode_round()`, killing innocent decode slots while `pf_step_end() -> ple_check_now()` sees `0` and saves corrupted state into the prefix cache (violating Review Fix F1).
- **Fix:** Split `flags_` into separate error words for prefill (stream `0`) and decode (`f.s`), and clear the decode error word after `ready_set(2)` + `cudaStreamSynchronize(f.s)` in both late-staging `catch` blocks.

### C5. Q9 `Runner::admit()` Resurrects `SESS_DONE` Sessions & Touches Poisoned GPU After Sticky CUDA Error (M1 Regression)
- **Files:** `csrc/engine_q4m/session_conc.cpp:131-162, 203-237, 355-360, 378-383, 611-626`; `csrc/engine_q4m/session.cpp:244-278`
- **Root cause:**
  1. `admit()` snapshots `q_` into a local `snapshot` vector (`:206`) and leaves each `s` in `q_` until *after* `admit_one(s)` returns (`:228-236`), with **no `if (fatal_.load()) break;` check** in the loop (`:208`).
  2. When `ctl == 2` (`fault_inject`) or `run_logprobs` throws a sticky CUDA error, `note_fault()` sets `fatal_ = true` and calls `fail_queued()`, marking **both `s` (still in `q_`) and every session behind it** as `SESS_DONE`.
  3. For `run_logprobs` (`:144-160`), lines 151-160 mutate `s.stats_` after `s` is already `SESS_DONE` (data race with caller) and call `s.done()` twice. Then `admit()` continues to the next `s` in `snapshot`, calling `begin()` to overwrite `SESS_DONE` back to `SESS_RUNNING`, pushing it into `acts_`, or executing `run_logprobs` (`e_.reset()`, `e_.prefill()`) on the dead CUDA context.
  4. Additionally, `Runner::loop()` checks `fatal_` only at the top (`:573`), not after `prefill_chunk` (`:611`), mid-round `admit` (`:620`), or `decode_round` (`:625`); and `finish_act()` swallows exceptions from `e_.spec_end()` (`:358`) and its outer `catch` (`:378-383`) without calling `note_fault()`.
- **Fix:** Check `if (fatal_.load()) break;` at the top of `admit()`'s loop and after every GPU phase in `Runner::loop()`; remove `s` from `q_` before executing `ctl`/`logprobs`; call `note_fault()` on exceptions in `finish_act()`.

### C6. `PleStage::alloc()` Sets `b.cap` Before Allocations Succeed -> Permanent Crash After Non-Sticky OOM
- **Files:** `csrc/engine_q4m/ple_q4m_stage.cpp:159-179, 215-222, 654-662`
- **Root cause:** `PleStage::alloc(Buf& b, int64_t entries)` sets `b.cap = entries;` at line 162 **before** `pinned_alloc`, `DeviceBuffer::alloc`, and `cudaEventCreateWithFlags` (lines 163-176). If `DeviceBuffer::alloc` throws `cudaErrorMemoryAllocation` (which `Runner::note_fault` treats as non-sticky and recoverable, `session.cpp:235`), `b.cap` stays `entries` while `b.drec.ptr`, `b.dtag.ptr`, and `b.ev` remain `nullptr`. On every subsequent prefill of `<= entries/16` rows, `ple_pf_ensure()` sees `cap >= need`, skips reallocation, and `upload()` invokes `cudaMemcpyAsync(nullptr, ...)` and `cudaEventRecord(nullptr, 0)`, permanently breaking prefill until restart.
- **Fix:** Allocate into a temporary `Buf tmp`, free on exception, and assign `b = std::move(tmp)` (setting `cap` last) only once all allocations succeed.

---

## HIGH

### H1. Duplicate `Q4mEngineHost._warmup` Shadows L8 Fix, Breaks `test_warmup_captures_every_k`, and Crashes `--max-seq <= 4200`
- **Files:** `server/engine_q4m.py:155-182` (shadowed/dead) vs `server/engine_q4m.py:248-284` (active); `tests/server/test_q4m_review_fixes.py:353-359`
- **Root cause:** `Q4mEngineHost` defines `def _warmup(self, eng):` **twice** in the same class body (AST-verified at lines 155 and 248). The Q9/Q9b definition overwrites the review-fix L8 definition:
  1. `spec_k = 1, 2, 4, 5, 6, 7` are never warmed (regressing L8 and causing `test_warmup_captures_every_k` to fail on `HEAD`).
  2. Line 254 hardcodes a 4,200-token warmup prompt (and lines 264/270/278 hardcode 300 + 64/48) without clamping to `cfg.max_seq` / `slot_ctx`, crashing engine load for any `--max-seq <= 4200` (regressing H1/D8).
  3. Batched warmup (`:278-283`) cancels only the current session `s` when `_stop` fires (leaving the other `n - 1` sessions running) and never checks `s.finish_reason == "error"`.
- **Fix:** Merge both `_warmup` definitions into one, clamp warmup lengths to `min(cfg.max_seq, slot_ctx)`, cancel every session in `ss` on `_stop`, and raise on `finish_reason == "error"`.

### H2. Omitted `max_tokens` Collapses Q9 4-Slot Concurrency to 1 Slot on Deployed `docker/compose.q4m.yml`
- **Files:** `server/convert.py:488-494`; `server/openai_api.py:166-169`; `server/responses_api.py:120`; `docker/compose.q4m.yml:47`; `csrc/engine_q4m/bindings.cpp:296, 304, 1012-1013`; `csrc/engine_q4m/session.cpp:310`; `csrc/engine_q4m/session_conc.cpp:65-67, 127`
- **Root cause:** `compose.q4m.yml` deploys `--max-seq 524288` with default `RECOMMENDED_OPTS` (`slots=4, slot_ctx=131072`), giving Slot 0 `524,352` rows and Slots 1–3 `131,136` rows. When OpenAI `/v1/chat/completions` or `/v1/responses` clients omit `max_tokens` (standard SDK default), `max_new_of(cfg, P, None)` returns `524288 - P + 1`. `Runner::pick_slot()` computes `want = P + r.max_new + 16 ≈ 524,305`, which **only fits Slot 0**. Every standard request serializes on Slot 0 (and sets `reserve_big_ = true`), leaving Slots 1–3 completely idle.
- **Fix:** Pass a flag (or `max_new = 0` / explicit vs default) so requests without an explicit `max_tokens` require only `P + 1 + 16 <= slot_cap(i)` for slot eligibility and clamp `a->max_new` to `slot_cap(slot) - P - 16` after picking a slot (or cap omitted `max_tokens` to `slot_ctx` when `P < slot_ctx`).

### H3. FP8 KV Page-Stride Corruption (Prior H1) Still Unfixed, Replicated into `slots.cpp`, and Reachable
- **Files:** `csrc/engine_q4m/state_snap_q4m.cpp:19, 39, 95-96, 111-112`; `csrc/engine_q4m/slots.cpp:142-143, 190-191`; `csrc/engine_q4m/engine.cpp:68-69, 79-80`; `server/config.py:107, 132-134`; `server/model_select.py:78-95`; `server/launch_q4m.py:14-33`; `docker/Dockerfile.server.q4m:26`
- **Root cause:** All FP8 KV kernels pack K and V at `512 B/row`, while `state_snap_q4m.cpp` (`page_bytes`, `pages_xfer`, `state_digest`) and Q9's `slots.cpp` (`pages_copy`) hardcode `1024 B/row`, copying logical FP8 pages `[2p, 2p+2)` instead of page `p` and silently corrupting KV caches on COW or cross-slot restore. `engine.cpp` and `slots.cpp` also still allocate BF16-sized buffers for FP8 KV. The `launch_q4m.py` workaround is bypassed in three ways:
  1. `docker/Dockerfile.server.q4m:26` still sets `ENTRYPOINT ["python3", "-m", "server"]` instead of `server.launch_q4m`.
  2. `python3 -m server.launch_q4m --max-seq 262144` (relying on default `--model /model`) gets `_model_arg(argv) == None`, skipping both `MAX_SEQ_LIMIT = 1048576` and `--kv-fmt bf16`. (Also `launch_q4m.main(argv=[...])` ignores explicit `argv` when `--kv-fmt` is present.)
  3. Explicit `--kv-fmt fp8` is still accepted by `adapt_config` and `serve_load`.
- **Fix:** Compute `rowK = NKV * HD * (kv_fp8_ ? 1 : 2)` in allocation, `page_bytes`, `pages_xfer`, `pages_copy`, and `state_digest` (or explicitly reject `kv_fmt != 0` in `serve_load` and `adapt_config`), default `_model_arg` to `"/model"`, and update `Dockerfile.server.q4m` entrypoint.

### H4. `RowStore` FIFO Head-of-Line Blocking Stalls GPU SM Spin-Wait Behind 65K Prefill Reads
- **Files:** `csrc/engine_q4m/ngram_q4m/row_store.cpp:256-262, 287-303`; `csrc/engine_q4m/spec.cpp:736-739`; `csrc/engine_q4m/ple_q4m_stage.cpp:683-697`; `csrc/engine_q4m/ple_q4m_kernels.cu:51-65`
- **Root cause:** `RowStore` has a single FIFO `q_` shared by `ple_pf_ahead` (up to `4096 * 16 = 65,536` rows = 2,048 32-read jobs, where each worker finishes all 32 `pread`s before publishing any row) and latency-critical decode fetches (32–128 rows). Under Q9 concurrency in disk mode, `decode_round()` launches the verify graph **first** (spinning GPU SMs on `d_ready_`), then pushes decode reads onto the tail of `q_` behind 2,048 prefill jobs, spiking ITL and risking fetch or GPU spin timeouts.
- **Fix:** Add a high-priority queue (or `push_front`) for synchronous `fetch()` requests ahead of background `prefetch()` / read-ahead jobs.

### H5. `RowStore` & `PleStage` Shutdown / Exception Hazards (`std::terminate`, Deadlocked `inflight_`, Hung `docker stop`)
- **Files:** `csrc/engine_q4m/ngram_q4m/row_store.cpp:111-141, 250-258, 287-303, 312-361, 417-431`; `csrc/engine_q4m/ple_q4m_stage.cpp:63-75, 137-141, 443-457, 664-670`
- **Root cause:**
  1. **Defeated F9 bounded shutdown:** `Engine::ple_close_store()` calls unbounded `ple_pf_reset()` (`wait_job` blocking up to `2 * ngram_timeout_ms` = 60–1,200 s on a stalled disk) *before* `stop_worker(5000)`. Separately, `~PleStage()` ignores `stop_worker()` returning `false`, destroying a joinable `std::thread` -> `std::terminate()`.
  2. **Constructor `fd_` leak & `std::terminate()`:** In `RowStore::RowStore()`, if `th_.emplace_back` throws `std::system_error` (e.g., `EAGAIN` against `pids.max` at default 128 threads), unwinding destroys already-created joinable `std::thread`s -> `std::terminate()` (and `bad_alloc` leaks `fd_`).
  3. **Mid-slice exception deadlocks `inflight_`:** An exception inside `fetch()` / `prefetch()`'s 2048-row slicing loop leaves already-emplaced `Pending` entries in `inflight_` without calling `submit()`, permanently hanging any future `fetch()` touching those row IDs until timeout.
  4. **`shutdown()` drops waiters & races:** Workers exit on `quit_` without failing/waking queued `fetch()` waiters (`RowStoreError::Closed`); `submit()` does not recheck `quit_`; `joined_` and `fd_` are mutated outside `qm_`.
- **Fix:** Drop `ple_pf_reset()` before `stop_worker(5000)` in `ple_close_store()` and detach/leak stuck worker in `~PleStage()`; wrap `RowStore` ctor in cleanup; roll back unsubmitted `inflight_` entries on exception in `fetch()`/`prefetch()`; drain `q_` and wake all waiters with `Closed` in `shutdown()` under lock.

### H6. Unsynchronized Data Races on Live `ServeEngine` Inspection Endpoints (`/dgxi/slots`, `/dgxi/ngram`, `mem_info`)
- **Files:** `csrc/engine_q4m/bindings.cpp:894, 896, 985-1001`; `csrc/engine_q4m/spec_batch.cpp:532-558, 661-676`; `csrc/engine_q4m/ple_q4m_stage.cpp:159-191, 258-267, 289-337`; `csrc/engine_q4m/engine.hpp:162, 361-368`
- **Root cause:**
  - `GET /dgxi/slots` calls `ServeEngine.batch_stats()`, reading non-atomic `bstats_` **and `bgraphs_.size()`** on a `std::map` concurrently modified (`emplace` / `clear`) by `spec_cycle_batch()` on the worker thread (C++ UB / crash).
  - `GET /dgxi/ngram` (`ple_stats()`) and `mem_info()` call `PleStage::pinned_bytes()` / `device_bytes()`, reading `pf[0]`/`pf[1]` `.cap` and `.drec.bytes` unsynchronized while the worker thread can reallocate them in `ple_pf_ensure()`.
  - `set_sel_short()` writes non-atomic `bool sel_short_` concurrently read by the worker thread (`spec.cpp:937`, `spec_batch.cpp:527`).
- **Fix:** Snapshot `batch_stats` under `Runner::mu_` (matching `cache_stats`), store `pf` byte totals in atomics updated after alloc/free, and make `sel_short_` `std::atomic<bool>`.

### H7. HTTP 500s on Valid / Edge-Case Inputs in Python Front-End (Reproduced Locally)
- **Files:** `server/toolparse.py:128-142, 160-163, 193-203, 297-301`; `server/convert.py:279-293, 459-470`; `server/openai_api.py:40, 128-137`; `server/anthropic_api.py:121, 130, 187`
- **Root cause (all three verified):**
  1. **`1e999` (`float('inf')`) bypasses H1/C11 `allow_nan=False`:** `_container("[1e999]", list)` returns `None`, but `scalar_value()` (`:201-202`) immediately falls through to `_loads(raw)` (which lacks an `allow_nan=False` check) and returns `[inf]`; `_convert("1e999", "number")` (`:161-163`) returns `inf`. Non-streaming Anthropic `JSONResponse` fails with `ValueError: Out of range float values are not JSON compliant` (**HTTP 500**), and OpenAI / streaming Anthropic emit illegal JSON `Infinity`.
  2. **Named `tool_choice` with whitespace / `<` / `>`:** `_tool_spec()` allows arbitrary non-empty tool names, but `ToolCallParser.prime()` (`:301`) hits `assert not ev, ev` -> unhandled `AssertionError` (**HTTP 500**).
  3. **`stop_token_ids` outside `int32`:** `stop_ids_of()` does not range-check integers; nanobind raises `TypeError` (uncaught by `_start()`'s `except RuntimeError`) -> **HTTP 500**.
- **Fix:** Reject non-finite values inside `_loads()` (`json.dumps(v, allow_nan=False)` or `math.isfinite`), validate tool names against whitespace/`<`/`>` in `_tool_spec()` (or when constructing `forced_prefix`), and range-check `0 <= x < vocab` in `stop_ids_of()`.

### H8. 11+ Engine / Prefill / Snapshot Bounds Checks Use `cfg_.max_seq` Instead of `live_cap()`
- **Files:** `csrc/engine_q4m/state_snap_q4m.cpp:64, 82, 102`; `csrc/engine_q4m/pf_q4m_driver.cpp:330, 646`; `csrc/engine_q4m/pf_q4m_mtp.cpp:117`; `csrc/engine_q4m/spec.cpp:305, 742, 1071`; `csrc/engine_q4m/spec_batch.cpp:193`; `csrc/engine_q4m/decode_fast.cpp:310, 443, 491, 544, 598`; `csrc/engine_q4m/engine.cpp:216`
- **Root cause:** Secondary slots (`1..3`) allocate KV/raw/`ck` for `cap_other < cfg_.max_seq`, but `snap_load_light`, `pages_xfer`, `state_digest`, `pf_qsa`, `prefill`, `mtp_pf_chunk`, `pf_step_begin`, `spec_test_verify`, `fast_step`, `fast_generate`, `fast_time`, `fast_synth`, and `qsa` check `cfg_.max_seq` (and `SelArgs.max_seq` passes `cfg_.max_seq`) instead of `live_cap()`. Shielded in normal `Runner` serving by `pick_slot`, but any direct `Engine`/`PyEngine` call on a bound secondary slot overflows device KV buffers.
- **Fix:** Replace `cfg_.max_seq` with `live_cap()` (or `slot_cap(sl)` in `spec_batch.cpp`) across all sequence-state bounds checks and `SelArgs`.

### H9. GPU OOB on NaN / Extreme-Temp Logits and Uninitialized `S.mctl1` on Chain-Skip
- **Files:** `csrc/engine_q4m/spec_sample.cu:188-192, 403-426, 440-442`; `csrc/engine_q4m/spec_misc.cu:75, 203-209, 279-294`; `csrc/engine_q4m/fast_misc.cu:142`; `csrc/engine_q4m/spec_moe.cu:78-175`; `csrc/engine_q4m/fast_moe.cu:29-92`; `csrc/engine_q4m/spec.cpp:52, 57, 304, 571-572, 1139-1148`
- **Root cause:**
  1. **`sample_rows_kernel` (`spec_sample.cu:403-426`):** If logits overflow to `+Inf`/`NaN` (e.g., direct engine `temperature = 1e-38f` — HTTP is guarded by `_strict_sampling`), `own = -1`. For `is_full == true`, there is no fallback (unlike `!is_full` at `:425`), leaving `a.full[t]` unwritten (uninitialized `S.pool` memory), so `samp_count_kernel` executes `counts[garbage] += 1` OOB.
  2. **`argmax_rows_kernel` & `step_end_kernel`:** Neither clamps `INT_MAX` on all-`NaN`/`-Inf` logits (unlike `draft_pick_kernel:254`), causing `embed_rows` / `embed_tok` to read `E[(size_t)INT_MAX * H]` OOB. `rmoe_topk_kernel` selects duplicate expert `0` 8× on `NaN` router logits, leaving `u_slot` slots `0..6` unwritten.
  3. **Chain-skip uninitialized `S.mctl1` (upgrades prior L1):** `S.pool` is unzeroed, `mtp_chain_ctl_kernel` does not write `S.mctl1` when `!go`, and `mtp_pre_norm` + `attn_prep` ignore `act`. Unreachable via HTTP (`tau == 0`), but causes immediate GPU OOB on cycle 1 with `tau > 0` and overwrites committed MTP KV rows on `tau > 0` or `spec_profile(iters >= 8)`.
- **Fix:** Add `if (tid == 0 && is_full && own < 0) a.full[t] = 0;` in `sample_rows_kernel`; clamp `si[0] >= V ? 0 : si[0]` in argmax kernels; handle `NaN` in router top-k; pass `act` into `mtp_pre_norm`/`attn_prep` (or write safe scratch indices to `m1` when `!go`) and zero `S.mctl1`.

### H10. Collateral Batch Failures in `decode_round()` and Multi-Slot Starvation by `run_logprobs()`
- **Files:** `csrc/engine_q4m/session_conc.cpp:131-162, 537-553`; `csrc/engine_q4m/spec_batch.cpp:514-515`; `csrc/engine_q4m/session.cpp:40-113, 771-836`
- **Root cause:**
  1. In `decode_round()`, per-slot `claim()` and `spec_cycle_batch()` share one `try/catch` (`:526-553`). Any non-sticky single-slot error (e.g., OOM in `claim()` for one slot, mismatched `draft_vocab`, or one slot's PLE error) aborts **all 2–4 active decoding slots** and runs `drop_request_entries()` on all of them, wiping innocent slots' cache snapshots.
  2. `run_logprobs()` runs synchronously to completion inside `admit_one()`, freezing all other active slots for the entire request, skipping `pf_drop_staged()` (colliding with an interrupted prefill's `PleStage::Worker` -> C3), and skipping `HostSampler` validation (`repetition_penalty == 0` divides by zero).
- **Fix:** Catch per-slot `claim()` errors per slot and remove only the failed slot from the batch; group batched slots by `draft_vocab`; call `e_.pf_drop_staged()` before `run_logprobs()` (or make logprobs step-scheduled / drained cleanly); validate `HostSampler` params.

### H11. Integer Overflows & Missing Bounds Checks in Sidecar Header and `PleSource::open()`
- **Files:** `csrc/engine_q4m/ngram_q4m/ngram_format.hpp:71`; `csrc/engine_q4m/ngram_q4m/ngram_format.cpp:254`; `csrc/engine_q4m/ngram_q4m/ple_sidecar.cpp:89, 148, 160-171, 191, 247, 260`
- **Root cause:**
  - `pages_for_rows(rows)` overflows `uint64_t` for `rows > UINT64_MAX - 30`, and `h.data_offset + h.pages * kPage` wraps `uint64_t` for `h.pages >= 2^52` (an 8 KiB file with `h.pages = (1ULL << 52) + 1` passes `header_decode()` and `open_checked()`). `header_decode()` also does not validate `h.scale > 0 && isfinite`, `h.sizes[i] > 0`, or `h.offsets[i]`.
  - In `PleSource::open()`: `fh->data_start + e > fh->size` (`:148`) and `off + n > t.nbytes` (`:89`) can overflow `uint64_t`; `w.shape[0] <= 0` is not rejected (`0` causes division by zero at `:247,260`); and line 191 checks only head 15 (`offsets[15] + sizes[15] <= rows`), ignoring heads `0..14`, negative offsets, and `sizes[h] <= 0` (SIGFPE in `hash_ids`).
- **Fix:** Use overflow-safe subtraction (`e > fh->size - fh->data_start`, `__builtin_mul_overflow` / max-page cap), validate `w.shape[0] > 0`, and validate every head `0..15` (`sizes[h] > 0`, `offsets[h] >= 0`, `offsets[h] <= rows - sizes[h]`).

### H12. Pervasive CUDA Resource Leaks & Unclosed Stream Captures in `engine_q4m`
- **Files:** `csrc/engine_q4m/engine.cpp:47-51, 87-90`; `csrc/engine_q4m/fast_ctx.hpp:16-68`; `csrc/engine_q4m/spec_ctx.hpp:76-160`; `csrc/engine_q4m/spec.cpp:138-140, 603-615, 1139-1161`; `csrc/engine_q4m/spec_batch.cpp:546-558, 642-654`; `csrc/engine_q4m/decode_fast.cpp:458-463, 515-520, 558-563, 567-582, 965-1004`; `csrc/engine_q4m/pf_q4m_driver.cpp:39-68`; `csrc/engine_q4m/pf_q4m_mtp.cpp:118-121, 223-224`; `csrc/engine_q4m/ple_q4m_stage.cpp:341-353`
- **Root cause:** `Engine::~Engine()`, `FastCtx`, `SpecCtx`, `SlotX`, `PfImpl`, and `PleHost` lack cleanup destructors, leaking `FastCtx::s`, all solo/parked/batched `cudaGraphExec_t` handles, `cudaHostAlloc` pinned memory (`host`, `hostB`, `pcfg`, `plh_->early`), and `cudaEvent_t`s. `spec_profile()` leaks ~200+ events per call and leaves `g_prof = true` / `g_pdl = false` permanently on throw (breaking subsequent graph captures). `cudaGraph_t g` leaks if `cudaGraphInstantiate` throws.
- **Fix:** Add RAII destructors to `FastCtx`, `SpecCtx`, `SlotX`, `PfImpl`, `PleHost`, and destroy `bgraphs_` in `~Engine()`; guard `g_prof`/`g_pdl` and temporary `cudaGraph_t`/`cudaEvent_t` handles with RAII.

---

## MEDIUM

### M1. PLE Prefill Read-Ahead Inverted Order, Checkpoint Miss & `prompt[-1]` Underflow
- **Files:** `csrc/engine_q4m/spec.cpp:698, 736-748`; `csrc/engine_q4m/ple_q4m_stage.cpp:735-744`; `csrc/engine_q4m/session_conc.cpp:306-315`
- **Root cause:**
  1. `pf_step_begin()` calls `ple_pf_ahead()` for Chunk 1 (`:738`) *before* `pf_chunk_begin()` for Chunk 0 (`:748`). `ple_pf_chunk_begin()` sees `plh_->q` already non-empty and skips prefetching Chunk 0, queuing Chunk 0's synchronous reads behind Chunk 1's 65K rows.
  2. `ple_pf_ahead` evaluates `o.next_stop(c0 + n)` *before* `on_boundary(c0 + n)` updates `ap->last_snap`, staging 1024 rows instead of 4096 after every periodic checkpoint -> guaranteed ahead-stage miss.
  3. Direct `Engine::spec_begin` callers passing `o.snap_at == 1` (`T >= 2`) read `prompt[-1]` at `spec.cpp:737`.
- **Fix:** Call `pf_chunk_begin()` before `ple_pf_ahead()`, account for the pending checkpoint at `c0 + n` in `next_stop`, and guard `c0 + n >= 2 ? prompt[c0 + n - 2] : ple_ctx_[1]`.

### M2. Additional PLE Offload Guards (`spec_fatal_`, Eager Spin Hang, Spin Timeout Mismatch, Shadow OOB)
- **Files:** `csrc/engine_q4m/spec.cpp:935-958`; `csrc/engine_q4m/spec_batch.cpp:540-585`; `csrc/engine_q4m/ple_q4m_kernels.cu:58, 79-85`; `csrc/engine_q4m/ple_q4m_stage.cpp:363`
- **Root cause:**
  - `engine_q4m` has no `spec_fatal_` flag after `ple_consume_check()` fails, leaving GPU `S.dev` desynced from host `S.last` for direct `Engine` callers.
  - In eager mode (`graph == false`) + disk mode, an exception inside `spec_launch_verify*` after Layer 1 launches `ple_lookup_dev_staged` skips `ready_set(2)`, hanging the GPU for ~60 s.
  - Hardcoded GPU spin timeout (`120e9` cycles ≈ 48–60 s) is shorter than allowed `ngram_timeout_ms` (up to 600 s) and multiplies across `T` sequential launches.
  - `ple_shadow_cmp_kernel` indexes `table[(size_t)id * 128 + i]` without checking `0 <= id < R` (stale `-1` or odd-`R` fault injection causes sticky `cudaErrorIllegalAddress`).

### M3. `serve_load()`, `slots_init()`, `set_pdl()`, and `slot_park()` State / Validation Bugs
- **Files:** `csrc/engine_q4m/bindings.cpp:237-240, 273-315, 858`; `csrc/engine_q4m/slots.cpp:96-100, 122-174`; `csrc/engine_q4m/spec_batch.cpp:608`; `csrc/engine_q4m/decode_fast.cpp:47-50`
- **Root cause:**
  - `serve_load()` accepts `slot_ctx` / `max_seq` in `128..191` with `slots > 1`, loads all 35B weights, then throws in `slots_init` (`>= 256`); negative `arena_mib` wraps to `size_t`.
  - `draft_vocab = 0` ("full vocab") passes `0` to `batch_warm(0)`, which clamps to `nd = 1` (`spec_batch.cpp:608`), warming useless `nd = 1` graphs that get destroyed and recaptured on the first live batched cycle.
  - `ServeEngine.start(..., spec=False)` silently ignores `spec`; `Runner::submit()` skips `SamplingParams` and `r.ctl` validation.
  - `slots_init()` mutates `slots_` / `n_slots_` before allocations finish (no strong exception safety on OOM).
  - `set_pdl()` called before `fast_alloc()` desyncs `g_pdl` from `FastCtx::pdl`, poisoning CUDA graph cache keys.
  - `slot_park()` leaves `cur_ == -1` with empty live maps, crashing subsequent unbound `PyEngine` calls.

### M4. Kernel & Loader Edge Cases (`spec_gemv.cu`, `spec_moe.cu`, `csrc/loader/`)
- **Files:** `csrc/engine_q4m/spec_gemv.cu:358-374, 408-422`; `csrc/engine_q4m/spec_moe.cu:484-525`; `csrc/loader/nvfp4_kernels.cu:26, 98, 128-143`; `csrc/loader/model_weights.cpp:106`
- **Root cause:**
  - `rgemv_warm()` requests up to `163,840 B` dynamic smem (> 99 KiB sm_121 limit) for `KK = 4096/4097, m = 3, T >= 5` without clearing `cudaGetLastError()` (*exact CUDA 13 error-state propagation after `cudaFuncSetAttribute` needs on-box confirmation*), and `occupancy()` overwrites `MaxDynamicSharedMemorySize` instead of tracking the maximum.
  - `rmoe_down_nv_kernel` reads mutable `RowBufs` (`n_u`, `u_exp`, `u_mask`, `u_slot`, `wts`, `ids`, `rlog`, `inj`) before `pdl_wait()` (safe on 48-SM GB10 behind `>= 160`-CTA `rmoe_gate_up`, fragile on >160-SM GPUs or standalone tests).
  - `csf_base_code_kernel` casts `uint8_t* out` to `uint16_t*` without verifying 2-byte alignment; `csf_decode` multiplies `rows * cols` in signed `int64_t`; `swizzle_blockscale` and `nvfp4_dequant_f32` don't reject negative dimensions; `ModelWeights::load_core` `row_begin + row_count` can overflow `int64_t`.

### M5. Sidecar Durability, `EINTR`, and Error-Handling Gaps
- **Files:** `csrc/engine_q4m/ngram_q4m/ple_sidecar.cpp:144-147, 474-504, 552-677`; `csrc/engine_q4m/ngram_q4m/row_store.cpp:90-96, 206-219, 244-285`; `csrc/loader/safetensors.cpp:105-112`
- **Root cause:**
  - `build_sidecar()` does not call `advise_dontneed` on the final `<= 256 MiB` and header before `verify_after` (verifying from RAM page cache rather than storage).
  - `stamp_sidecar()` overwrites header offset 0 in-place without reader exclusion or power-loss atomicity (a torn 4 KiB write bricks the 20 GiB sidecar).
  - `open_checked()` (first data page) and `SafetensorsModel::pread_full()` lack `EINTR` retry; `RowStore::worker()` has no `try/catch` (`std::terminate()` on `bad_alloc`); `O_DIRECT` partial non-block-aligned read retries unaligned (`EINVAL`).
  - `PleSource::open()` leaks `nlohmann::json::exception` past `SidecarError` handlers; `verify_sidecar()` crashes when `hd.rows > src->rows` (`src` not reset); `VerifyOptions::layer` is ignored.

### M6. `Q4mEngineHost` Fatal-Latch Races & Uncancelled `os._exit(70)` Timer
- **Files:** `server/engine_q4m.py:90-94, 112-135`; `server/app.py:47-56, 67-71`; `README.md:200`
- **Root cause:**
  - `_latch()` sets `self._fatal` under `_fatal_lock`, then sets `self._ready = False` and `self.error` outside the lock — creating transient windows where `host.ready` returns `True` or `/health` returns `503 {"status": "loading"}`.
  - The `threading.Timer` calling `os._exit(70)` is never saved or cancelled in `shutdown()` (can kill graceful shutdown mid-drain); `DGXI_FATAL_EXIT_S=inf` raises uncaught `OverflowError` (`nan` logs `"exits in nan s"`).
  - Post-fatal `/v1/*` requests hit `Auth` and get HTTP **500** `"the engine failed to load; see the server log"` instead of the documented 503/529.

### M7. `Admission` Control Bypass & Event-Loop Stall on 64 MiB Bodies
- **Files:** `server/engine_q4m.py:29-65`; `server/openai_api.py:97-122`; `docker/compose.q4m.yml:47`
- **Root cause:** `read_json_body()` checks `adm.check()` before reading without incrementing `adm.inflight`, allowing `N` concurrent clients to buffer `N × 64 MiB` simultaneously in unified memory. `json.loads()` runs synchronously on the asyncio event loop (stalling `/health` and SSE pings on 64 MiB bodies). Cancelled coroutines release `Admission._sem` and decrement `inflight` immediately even while the underlying `to_thread` worker keeps running.

### M8. Server Protocol, Parser, Scheduler & Tokenizer LRU Edge Cases
- **Files:** `server/openai_api.py:148-154, 214, 317`; `server/responses_api.py:100-111, 215`; `server/template_q4m.py:34-59`; `server/textstream.py:32-38, 70-84`; `server/toolparse.py:27, 43-53, 348-349`; `server/anthropic_api.py:137-176`; `server/tokenizer_q4m.py:132-139, 166-173`; `csrc/engine_q4m/session_conc.cpp:598-612`; `csrc/engine_q4m/pf_q4m_mtp.cpp:229-236`
- **Root cause:**
  - `reasoning_effort` conflicts with `--default-thinking on/off` on `qwen4_moe` (400 conflict instead of overriding the server default), and falsy values (`""`, `0`, `False`) are silently ignored.
  - `ReasoningSplitter.force_content()` unconditionally sets `pending_close = True` even when already in `"content"` mode, deleting a later literal `</think>` when a tool call + `</think>` arrive in the same speculative batch (`if self.mode != "reasoning": return` fixes it). `_PSTART` / `_possible_param_start` still buffer indefinitely on prose containing `<parameter=`.
  - Early SSE disconnect doesn't `aclose()` `g.events()` synchronously (skipping `--log-requests` logging), and held `message_start` calls `g.sess.stats()` without `try/except` and accumulates empty `[]` poll ticks in `pending`.
  - One >8 MiB segment wipes the entire `Tok4._seg` LRU cache.
  - `pf_jump_` has no jump cap/aging, allowing a stream of short prompts (`<= 4096` tokens) to starve a started long prefill indefinitely while repeatedly dropping PLE read-ahead; `MtpPf` stats are engine-global across concurrent prefills.

---

## LOW

### L1. Test Suite Defects & Coverage Gaps
- `tests/server/test_q4m_review_fixes.py:353-359` (`test_warmup_captures_every_k`) fails on `HEAD` (H1).
- `tests/server/test_q4m_tokenizer.py:133-216` clears `_seg` and resets `_seg_tokens = 0` without resetting `_seg_chars = 0`.
- `tests/server/conftest.py:84-86` and `tests/conformance/conftest.py:53-55` instantiate `FakeHost` without `adapt_config` / `q4m_front_end_hooks`, skipping `strict_sampling`, `Admission`, and held `message_start` in fake suites.
- `tests/conformance/test_anthropic_sdk.py:134` asserts `n == m.usage.input_tokens` without adding `cache_read_input_tokens` (fails on live prefix-cache hits).
- Missing tests for `server/launch_q4m.py`, `GET /dgxi/slots`, `Q4mEngineHost._warmup` (`n_slots > 1`, small `max_seq`), `parameter_value("[1e999]", ...)`, named `tool_choice` with whitespace, and `stop_token_ids` > int32.

### L2. Documentation Contradictions
- `README.md:161` says `reasoning_effort` `medium`/`minimal` are 400s, contradicting `README.md:190` and `server/template_q4m.py:395` (`EFFORT_ALIASES`).
- `README.md:69` claims unknown `chat_template_kwargs` keys give 400, whereas `server/convert.py:514-516` drops them with a warning (only reserved keys give 400).
- `README.md:143-146, 178, 181, 213` and `docker/compose.q4m.yml:10-13, 23-29, 42` still document 131072/1M context and resident PLE default while `compose.q4m.yml:40, 46-48` deploys `--max-seq 524288` with `--ngram-table disk --ngram-sidecar /ngram/ple_q4m.sidecar`.

### L3. Docker, CMake & Logging Hygiene
- `CMakeLists.txt:15`: `option(DGXI_CUDART_SHARED ... ${DGXI_PYTHON})` won't flip a cached `OFF` when reconfiguring an existing build dir with `-DDGXI_PYTHON=ON`.
- `docker/Dockerfile.server:6-7` and `Dockerfile.server.q4m:8-9` install unpinned `nanobind`/`cmake`/`ninja` from PyPI; `.dockerignore` excludes `third_party/ref` but not `third_party/ref_qwen4` (7.1 MiB).
- `server/__main__.py:10-11` calls `parse_args()` (emitting the no-API-key warning in `model_select.py:93`) before `logging.basicConfig()`.

### L4. Minor C++ Nits
- `pwrite_exact()` (`ple_sidecar.cpp:53-63`) loops infinitely if `::pwrite` returns `0`; negative CLI args in `ngram_sidecar_q4m.cpp:62, 125, 131, 135` wrap to huge `size_t`.
- `PyEngine` test-seam bindings (`csrc/engine_q4m/bindings.cpp:380-681`) omit shape / zero-division guards (`linear`, `quant_probe`, `sampler_test`, `fast_layer`, `spec_test_mtp`, `mtp_forward`); `Engine::spec_begin` does not reject `max_new < 1` (negative wraps `out.resize` in `spec_generate`); `spec_end()` (`spec.cpp:1012-1013`) updates main `kv_[L].len` but not MTP `kv_[n_layers].len`.
- Unchecked CUDA calls in test/profile helpers (`fast_attn.cu:430`, `fast_misc.cu:193, 198`, `spec_sample.cu:508, 521`, `checksum.cu:68`, `spec.cpp:34-35, 1153, 1157`, `pf_q4m_driver.cpp:201-208`).

---

## Verified as Sound

- **Q10 kernels (`spec_moe.cu`, `spec_gemv.cu`, `spec_hc.cu`, `spec_gdn.cu`):** `rmoe_down_nv_kernel` shared-memory layout (`97,952 B <= 101,376 B` at `T=8`), warp-uniform `rem` dispatch, half-warp butterfly shuffles, `__syncwarp` fences; `rmoe_topk_kernel` `__threadfence` + `__ldcg` union; `rgemv_kernel` padded `KPB` hoisted MXFP8 decode and `rquant_rows`/`rgnorm_rows`; `rgdn_conv_b`/`rgdn_rec_b` batching (all for finite inputs).
- **LX 1M context (`fast_attn.cu`, `pf_q4m_select.cu`, `pf_q4m_attn.cu`):** C1 decode select partition (`<= 16384` vs `>= 16385` blocks), 24-row `shortp` graph switch margin + RAII `SelLongGuard`, `UW_MAX = 8256` union bitmap (`ATTN_SMEM = 94,816 B`), and 64-bit KV indexing up to 1M.
- **Prefill Q9b `compute_chunk = 4096` & MTP prefill (`pf_q4m_moe.cu`, `pf_q4m_gdn.cu`, `pf_q4m_gemm.cu`, `pf_q4m_mtp.cpp`):** `MoeCfg<96>` smem and tile sizing, `gdn_chunk_kernel` partial sub-chunks and `named_bar192()`, `pg_gemm` double-buffered `sc_smem`, and `mtp_pf_chunk` `kSub = 2048` handoff.
- **Q9 slot swaps & EOS hash parity (`slots.cpp`, `spec_batch.cpp`, `ngram_format.cpp`, `state_snap_q4m.cpp`):** Complete per-slot pointer-swap coverage across `Engine`, `FastCtx`, `PfImpl`, and `SpecCtx` preserving captured graph pointers; EOS segment-reset hash parity across host, prefill, decode, and verify; `RowStore` timeout/error handling never writes into freed caller `dst`, and lock ordering (`mu_ -> req->m`, `qm_` disjoint) is deadlock-free.
- **Security, auth & loader fundamentals (`server/app.py`, `server/tokenizer_q4m.py`, `server/gen.py`, `csrc/loader/safetensors.cpp`):** Constant-time auth before readiness on `/v1/*` and `/dgxi/*`, streaming body-size cap, `Tok4.tk_data` control-token injection defense, `GenStreamingResponse` session abort on disconnect, and `SafetensorsModel` header/overflow checks.

---

## Suggested Fix Order

1. **Production stability in `compose.q4m.yml`:** **C1** (`shutdown` UAF), **C2** (`Act::pin`), **C3** (`cudaStreamCaptureModeThreadLocal`), **C4** (`ple_->err_dev()` split/clear), **H1** (duplicate `_warmup`), **H2** (omitted `max_tokens` collapsing 4 slots to 1), and **H6** (`batch_stats` / `ple_stats` data races).
2. **Fault & DoS hardening:** **C5** (`admit()`/`loop()` fatal latch), **C6** (`PleStage::alloc()` OOM), **H4** (`RowStore` decode priority), **H5** (`ple_close_store` F9 shutdown + `RowStore` lifecycle/exception safety), and **H7** (`1e999` / named `tool_choice` / `stop_token_ids` HTTP 500s).
3. **Correctness & cleanup:** **H3** (fix FP8 KV stride or reject FP8 on q4m), **H8–H12**, and **M1–M8**.
