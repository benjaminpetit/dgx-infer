# Qwen4-35B-A3B (qwen4_moe) Code Review 2: LX, review fixes, PLE offload, Q9 / Q9b concurrency, Q10 kernels

**Date:** 2026-12-05
**Base:** `main` at `1e6273e` (Q10), diff against `fcf07bf` (the first review, `docs/qwen4_review.md`). Read-only review in a worktree: nothing was run on the box, no GPU, no kernel executed.
**Scope:** `git diff fcf07bf..HEAD`: `csrc/engine_q4m/*` (slots, spec_batch, session_conc, session, spec, pf_q4m_*, fast_attn, spec_moe / gemv / hc / gdn, ple_q4m_stage, ple_q4m_kernels, state_snap, bindings), `server/{engine_q4m,launch_q4m,model_select,convert,anthropic_api,openai_api,gen,app}.py`, `docker/compose.q4m.yml`, the gate scripts under `tools/q4m_cuda`, `tools/bench`, `tests/server`, and the claims of `docs/qwen4_results.md` (LX, PLE, Q9, Q9b, Q10), `docs/qwen4_review_fixes.md`, `README.md`.
**Method:** code reading. Every finding was re-checked against the lines quoted. What I could not fully confirm from the source is marked **unconfirmed**. The only things executed were two local CPU scripts (an AST scan for duplicate definitions; an attempt to run the warm-up unit test, which could not run here: no `pytest` / `jinja2` on this machine).
**Not reviewed in depth:** `csrc/engine_q4m/ngram_q4m/*` (sidecar format, builder, RowStore) beyond `fetch` / `prefetch`; `lx_check.cu`.

Counts: **0 CRITICAL, 3 HIGH, 6 MEDIUM, 10 LOW**, plus the status of the first review's findings and a list of doc-versus-script gaps.

No silent-wrong-output bug was confirmed. The two places where one could hide are the ones no gate reaches: the cross-slot restore (H1, H3) and FP8 KV (M4).

---

## CRITICAL

None confirmed.

---

## HIGH

### H1. A cache entry pinned from another slot can lose its home pages; the next sibling request then fails with `prefix cache: dropping the pinned entry`
- **Files:** `csrc/engine_q4m/session.cpp:622-633` (`cow_pages`, the "lost" loop skips entries for which `is_pinned(c)`), `:515-519` (`entry_valid` looks only at the entry's home slot and the store), `:418-421` (`drop` throws `std::logic_error` for a pinned entry), `csrc/engine_q4m/session_conc.cpp:255-259` (`start_act` drops an invalid candidate without checking the pin), `:42-47` (`is_pinned` covers the pins of every active request).
- **Problem:** before Q9 the pinned entry was always the one restored into the only slot by the only running request, so "never drop the pinned entry" was safe. Now request D in slot S can pin entry `c` whose home is slot H (cross-slot restore, `pages_copy`). When a later request overwrites H's pages, `cow_pages` saves them only for the *protected* leaves; for every other entry it drops the entry, except a pinned one, which it leaves in the cache with neither live home pages nor saved copies. `entry_valid(c)` is now false (slot S holds the same page versions, but only the home slot is consulted). The next request whose longest matching prefix is `c` reaches `drop(cand, kInvalid)`, which throws; `prefill_chunk` turns it into `finish("error")`.
- **Failure scenario:** Claude Code with sub-agents on the deployed 4 slots. Turn A prefills in slot 1 and saves `c1` at the system / tools boundary (12K rows) and `c2` at the end of the prompt. Sub-agent B arrives while A decodes, shares only the system prefix, goes to slot 2, restores `c1` by D2D copy and pins it for minutes. A ends. Five or more conversations exist (more leaves than `protect_n` = 4), or the budget is tight, so `c2` is not protected. An unrelated request lands in slot 1 (best fit prefers the small slots over slot 0) and overwrites the pages: `c2` is dropped, `c1` stays, invalid. Every later request that shares the system prompt and is not a continuation of B (the next sub-agent, the title call, a new session) fails with an engine error until B ends. After B ends the entry is dropped and those requests prefill cold although slot 2 still holds the rows.
- **Why the gates did not catch it:** no gate has two concurrent requests that share a cached prefix (H3).
- **Fix:** (a) in `start_act`, skip (do not drop) an invalid candidate that is pinned, and look for the next shorter one; (b) in `cow_pages`, treat a pinned entry like a protected one (save its pages), or re-home it: an entry is valid if *any* slot's `pvers_` holds its versions, so store a slot per page run, or set `c.slot = cslot_` when the home loses the pages and the pinning slot still has them; (c) gate: two requests with a shared 12K prefix running concurrently, then an unrelated request into the home slot, then a third sibling.
- **Status:** confirmed by reading; not executed.

### H2. Admission needs `prompt + max_new + 16` rows, and the server's default `max_new` is the whole remaining context: requests without `max_tokens` (or with a large one) only fit slot 0 and run one at a time
- **Files:** `csrc/engine_q4m/session_conc.cpp:65-68` (`want = prompt + max_new + 16`, `fits(i)`), `:127` (`reserve_big_`), `:168` (the clamp of `max_new` to the slot, unreachable because of `fits`), `server/convert.py:488-494` (`max_new_of`: `max_tokens` absent -> `max_seq - P + 1`), `csrc/engine_q4m/session.cpp:310`, `csrc/engine_q4m/bindings.cpp:304` (slots 1..3 = `slot_ctx + 64` = 131,136 rows), `docker/compose.q4m.yml` (`--max-seq 524288`).
- **Problem:** in the deployed layout (slot 0 = 524,352 rows, slots 1-3 = 131,136) an OpenAI request without `max_tokens` has `want = 524,305`, so only slot 0 fits, whatever the prompt length. The same holds for any request with `P + max_tokens + 16 > 131,136`, e.g. Claude Code with `max_tokens` 32,000 once the conversation passes 99K tokens. Such requests queue behind each other for slot 0 while slots 1-3 sit idle, and while one waits `reserve_big_` keeps slot 0 away from everything else.
- **Failure scenario:** four users of an OpenAI client that does not send `max_tokens` (the SDK default, Open WebUI, most curl examples): the server serves them strictly one after the other at single-stream throughput; `/dgxi/slots` shows one busy slot. `conc_bench.py` always sends `max_tokens` 512, so the benchmark (129.6 tok/s at N = 4) never sees this.
- **Fix:** admit on what the request can actually need now: `P + min(max_new, R)` with a reserve R (say 8K-32K rows), prefer the smallest slot that holds the whole `P + max_new`, fall back to a slot that holds `P + R`, and let the existing clamp at `session_conc.cpp:168` end the request with `length` at the slot's capacity (or pass "max_tokens was defaulted" from the server so that only defaulted limits are clamped). Log when a request is clamped. Add a G4 case: a 2K prompt with `max_new = max_seq - P` must run beside three others.
- **Status:** confirmed by reading.

### H3. No correctness gate covers the deployed configuration: cross-slot restore, different slot capacities with a cache, and any context above 98K on the new Runner
- **Files:** `tools/q4m_cuda/q4m_conc_serve.py:278-280` (defaults `--max-seq 32768 --slot-ctx 32768`: every slot the same size, no long-select kernels), `:154-173` (G2), `:176-196` (G3), `:250-270` (G6 at 98,304 / 98,304), `tools/q4m_cuda/q4m_conc_engine.py:322-324` (9,728 / 9,728), `tools/q4m_cuda/c9b_bench_window.sh` (524,288 server, prompts of at most 16K), `docs/qwen4_results.md` Q9.3, Q9b.3, Q10.3, LX.2 (rows B3 at 1M and H "NOT RUN").
- **Problem:**
  1. **`Engine::pages_copy` / the "home slot busy" restore is never executed by a gate.** In G2 the three neighbours take the slots with no homed entries (`pick_slot`, fewest homed first), so the follow-up finds its home slot free and restores from the saved copies; in G3 (a) the turn restores in place, in (b) from the saved copies. The 3.7 ms "restore with 3 live neighbours" is the store path. The bench prompts share less than 1,024 rows, so no entry is shared there either. This is the most common multi-slot cache path in real use (a main conversation plus requests that share its system prompt), and H1 lives in it.
  2. **Different slot capacities are covered only by `stage0`** (tokens against solo at 128 context, `--max-seq 524352 --slot-cap 9728`). No run with the cache, the scheduler or the digest has slot 0 larger than the others.
  3. **Nothing above 98,304 rows has run since the Runner was rewritten (Q9), the prefill was re-stepped (Q9b) and the verify kernels were replaced (Q10).** The LX gates (restore == cold at 256K / 512K, needles, spec == fast) ran on the single-slot Runner and the old kernels; LX's own HTTP window (400 at the limit, a long request end to end, the cached follow-up) never ran, and the 1M restore gate did not pass. The deployment serves 524,288.
- **Failure scenario:** any defect in the slot-0-only long path of the new scheduler (the cache at more than 131K rows with per-slot page versions, a 2.7 GB cross-slot copy when a conversation outgrows a 131K slot, long-select graphs in a batch with three short sequences) would ship unseen. Not a known bug: an unverified surface on the live server.
- **Fix:** one window on the box: `q4m_conc_serve.py` with `--max-seq 524288 --slot-ctx 131072`, plus (a) a shared-prefix pair run concurrently (forces `pages_copy`), tokens and digest against cold; (b) a conversation that grows past 131,072 rows across turns (slot 1 -> slot 0); (c) a 200K conversation in slot 0 with three short decodes live, restore == cold; (d) LX's `q4m_lx_http.py` at 524,288.
- **Status:** confirmed from the scripts; the logs on the box were not read, so "never executed by chance" is **unconfirmed**.

---

## MEDIUM

### M1. `Q4mEngineHost._warmup` is defined twice; the review-fix warm-up (L8) is dead code and its test must fail
- **Files:** `server/engine_q4m.py:155-181` (review fixes: K = 1..7, greedy and sampled) and `:248-283` (Q9: slots); `tests/server/test_q4m_review_fixes.py:353-359` (`test_warmup_captures_every_k`).
- **Problem:** a hand-merge artefact. The second definition replaces the first in the class body (confirmed with an AST scan: `Q4mEngineHost` defines `_warmup` twice). The running warm-up is the base one (`spec_k`, -1, 3 on whichever slot `pick_slot` returns, i.e. slot 1), a 4,200-row junk prompt, then auto-K for 64 tokens per slot. So (a) the L8 fix of `docs/qwen4_review_fixes.md` is not in effect; (b) solo graphs are per slot and per (T, sampled, short / long select): up to 4 x 7 x 2 x 2 verify graphs plus chain graphs, of which the warm-up captures a handful; the rest are captured inside user requests, and every long-select variant is captured when a request first crosses 65,512 rows; (c) the test asserts that K = 1..7 are started, which the active method does not do, so the test fails on `main` (**unconfirmed**: not run here) and the "454 passed" of the fixes doc no longer describes the tree.
- **Fix:** merge the two bodies into one method (per slot: K = 1..7, greedy and sampled; for `max_seq` above 65,536 also one capture with the long variant, e.g. a seam that captures without running), run `tests/server` after every merge.

### M2. Decoding sequences get a fixed two rounds per prefill step, and a step takes over a second at long context: other users drop to about 3 tok/s for the whole prefill
- **Files:** `csrc/engine_q4m/session_conc.cpp:613` (`rounds = decode_per_chunk` when a prefill is pending), `:584-603` (prefill choice), `csrc/engine_q4m/spec.cpp:694-702` (`pf_step_rows`, 4,096 rows).
- **Problem:** the share of GPU time that decode gets is `2 x cycle / (step + 2 x cycle)`. At 16K context a step is 0.25-0.8 s; at 512K it is 4,096 / 3,748 = 1.1 s (LX.3), at 1M 1.5 s, against about 37-44 ms per batched cycle. Q9b tuned the knob on prompts of at most 16K.
- **Failure scenario:** one user sends a 500K-token prompt cold (140 s of prefill, LX.3). The three users who are decoding receive about 2 cycles x 1.85 tokens per 1.2 s = 3 tok/s each for more than two minutes, with no error and nothing in the log but a lower tok/s.
- **Fix:** make the budget time based: after a prefill step of t seconds run decode rounds for at least `f x t` (f around 0.5-1), or shrink the step when sequences decode (1,024 rows at more than 262K context) so that the stall stays below about 0.3 s. Report the prefill share in `/dgxi/slots`.

### M3. A `logprobs` request runs to completion on the worker thread, inside `admit()`: every other slot stops for its whole duration
- **Files:** `csrc/engine_q4m/session_conc.cpp:131-162`, `csrc/engine_q4m/session.cpp:771-836` (`run_logprobs`: cold prefill in 1,024-row chunks with host copies of every chunk, no cache, T = 1 decode at about 50 tok/s).
- **Problem:** documented as an open item (Q9.6 item 4), but it is reachable by any client (`logprobs: true` on `/v1/chat/completions`, `logprobs` on `/v1/completions`) and its cost is no longer one queue position: all active sequences stall, they are not even cancelled promptly (a cancel is seen only at their next round).
- **Failure scenario:** an eval harness sends 100K-token prompts with `logprobs` and `max_tokens` 2,000: about 25 s of prefill plus 40 s of decode per request during which three other users get no token. With the unauthenticated default bind this is a one-request denial of service.
- **Fix:** run the logprobs path as an `Act` with its own phases (prefill through `pf_start / pf_step`, then one `fast_step` per decode round), or at least run decode rounds for the other slots between its chunks and every N steps; cap `max_new` for logprobs requests meanwhile.

### M4. FP8 KV still corrupts the prefix cache (first review H1 is open), now also through the slots
- **Files:** `csrc/engine_q4m/state_snap_q4m.cpp:19,95-96` (`kRowK` bf16-sized in both formats), `csrc/engine_q4m/slots.cpp:185-193` (`pages_copy`, the same stride), `:140-144` (slot KV allocated bf16-sized), `server/engine_q4m.py:187-188` (passes `kv_fmt`), `server/config.py:107,132-134` (`auto` -> FP8 above 131,072), `server/launch_q4m.py:30-31` (the mitigation: appends `--kv-fmt bf16` only when the flag is absent), `server/model_select.py:78-95` (`adapt_config` does not reject FP8).
- **Problem:** the mitigation is a default, not a guard. `--kv-fmt fp8` given explicitly, or the server started through `python3 -m server` instead of `server.launch_q4m` with `--max-seq` above 131,072, selects FP8 and gets page copies at the wrong stride in `pages_xfer` and in the new `pages_copy`: restored entries hold rows of other pages. `verify` is off by default.
- **Fix:** as the first review said (row size from `kv_fp8_` in `page_bytes`, `pages_xfer`, `pages_copy`, `state_digest`, and the allocations); until then make `adapt_config` exit for qwen4_moe with `kv_fmt == 1`.

### M5. One failing sequence fails every decoding sequence of the round
- **Files:** `csrc/engine_q4m/session_conc.cpp:537-553` (`claim` of each request and the batched cycle in one `try`; the `catch` finishes every live request with the same error), `csrc/engine_q4m/spec_batch.cpp:563-578` (one PLE check flag for the batch), `csrc/engine_q4m/ple_q4m_stage.cpp:226-238`.
- **Problem:** a per-request condition takes down its neighbours: a sidecar CRC error or a 30 s read timeout on one row of one sequence (`ple_stage_batch`), a failed `cudaMalloc` in the copy-on-write of one request's `claim` (the copy protects *other* conversations and is optional), or any `runtime_error` of the plan. All of them are recoverable for the other sequences up to the point where the graph is launched.
- **Failure scenario:** with the table on disk, one corrupted 4 KiB page of the sidecar is hit by one user's token: four streams end with `PLE sidecar CRC mismatch` and four clients retry.
- **Fix:** run `claim` per request in its own `try` and drop only that request from the round; in `ple_stage_batch` gather per sequence and, on a failure before `ready_set(1)`, release the graph with flag 2, fail only the sequence whose rows failed and re-run the cycle for the others from their unchanged host state (the device state of the others must then be restored: simpler is to stage *before* the launch when a previous cycle of that slot reported an error, or to accept the batch failure only for check-flag errors, which cannot be attributed).

### M6. The concurrency gates pass without concurrency, and "state digest" means the state right after the prefill
- **Files:** `tools/q4m_cuda/q4m_conc_serve.py:115-126` (G1: `peak_active` and `batch_cycles` are printed, not asserted), `:48` (`cache=False` by default: G1 runs with the prefix cache off), `:100-113` (`same`: no digest when `exp_len` is given, i.e. in all six staggered trials; a cancelled request with zero tokens passes), `:154-173` (G2 does not assert that the neighbours were active during the restore), `:199-207` (G4: `peak <= 4` and "three requests waited more than 100 ms" also hold for serial execution), `csrc/engine_q4m/session_conc.cpp:463-469` (the digest is `state_digest(a.T)` at `pf_finish`).
- **Problem:** a scheduler regression that served requests one after the other (or a slot-hint bug that put them in one slot) would leave G1, G2 and G4 green. The digest that Q9.3 / Q9b.3 describe as "KV rows, drafter rows, GDN state, PLE history" of every request covers the prefill only; the decode state under batching (drafter rows, conv history after commits, GDN parity buffers, the KV rows written by verify) is compared through the tokens alone. Tokens are a strong check for greedy output, so this is a statement about what the gate proves, not a bug.
- **Fix:** assert `peak_active == k` and `batch_cycles > 0` for every request of G1 (and `batch_cycles > 0` for the neighbours in G2), assert `peak_active == 4` in G4, run one G1 variant with `cache=True`, add an end-of-request digest (`state_digest(pos)` in `finish_act` under the test seam) and compare it with the solo run for requests that were not cancelled.

---

## LOW

### L1. `pf_overlap` (off by default): the PLE check flag is shared between the prefill stream and the decode stream (**unconfirmed**)
- **Files:** `csrc/engine_q4m/session_conc.cpp:432-447`, `csrc/engine_q4m/ple_q4m_stage.cpp:226-246` (`consume` clears the one flag word), `csrc/engine_q4m/pf_q4m_driver.cpp:690-693` (`pf_chunk_tail` checks it).
- **Problem:** with the overlap on and the table on disk, a tag mismatch raised by the prefill's staged lookup on stream 0 can be read and cleared by the decode round that runs between two slices: the decoding requests fail, the prefill's own check then sees a clean flag and its state (and the next snapshot) is kept. The snapshot check of review fix F1 is bypassed. Only reachable with `--opts {"pf_overlap":N}`.
- **Fix:** one flag word per reader kind (prefill / verify / T = 1), or refuse `pf_overlap` with `ngram_mode != 0`. Since the measurement says the overlap does not pay, deleting it removes the surface.

### L2. `clear_now` (control job 1) frees entries that active requests have pinned
- **Files:** `csrc/engine_q4m/session.cpp:393-400`, `csrc/engine_q4m/session_conc.cpp:93-99,211` (control jobs are served while requests are active).
- **Problem:** `cache_.clear()` resets only `pin_`; every `Act::pin` dangles. The pointer is never dereferenced, but `is_pinned` compares addresses, so a new entry allocated at the same address is treated as pinned (not evictable, and `drop` throws for it, see H1). Reachable only through `ServeEngine.cache_clear()` during traffic (the server calls it at load only; the gate scripts call it between runs).
- **Fix:** null the pins of all acts in `clear_now`, or refuse the job while `acts_` is not empty.

### L3. `restore` records the new page versions after the copies and before the verification
- **Files:** `csrc/engine_q4m/session.cpp:676-715`.
- **Problem:** if `pages_copy` / `pages_xfer` throws half way, the slot's rows are partly overwritten while `pvers_` still names the old versions, so entries homed in that slot whose pages were saved by `cow_pages` are still considered live there. If `verify` fails, the versions were already set to the entry's, so other entries that share those versions count the slot's (mismatching) rows as live. Both need a CUDA error or a real corruption first.
- **Fix:** give the pages a fresh version before the first copy and set the entry's versions only after the copies (and the verification) succeeded.

### L4. A failed checkpoint save turns the 4,096-row compute step back into 1,024-row steps for the rest of the prefill
- **Files:** `csrc/engine_q4m/session_conc.cpp:306-315` (`next_stop`: `max(c0 + kChunk, last_snap + span)`), `:324-338` (`last_snap` moves only when `cache_add` succeeds).
- **Problem:** when `cache_add` returns false at a checkpoint (budget smaller than what is pinned, or MemAvailable under the 4 GiB reserve, which is likely during a long prefill at long context), every later step stops after 1,024 rows and retries the save (with its eviction loop) at each: the Q9b gain (about -18 % prefill time) is lost exactly on the long prompts.
- **Fix:** after a failed checkpoint set `last_snap = c0` (try again one span later).

### L5. `/dgxi/slots` reads engine state that the worker thread writes
- **Files:** `csrc/engine_q4m/bindings.cpp` (`ServeEngine.batch_stats` -> `Engine::batch_stats`), `csrc/engine_q4m/spec_batch.cpp:661-676` (`bgraphs_.size()`, `bstats_` without a lock), `server/engine_q4m.py:286-291`.
- **Problem:** a data race on plain counters and on a `std::map` that the worker may be inserting into (lazy graph capture). Wrong numbers at worst in practice; undefined behaviour formally.
- **Fix:** publish a copy under `Runner::mu_` like `slot_state_`.

### L6. Host memory of the cache entries is outside the budget, and the bookkeeping scans grow with the context
- **Files:** `csrc/engine_q4m/session.cpp:740-761` (`toks`: `n + 1` int32 per entry, `ver`, `ph`), `:522-541` (`gc_store`: runs x pages x entries, called at every `pre_write`), `csrc/engine_q4m/session_conc.cpp:114-117` (`admit_one`: a full `std::equal` over every entry for every queued request at every round in which a slot is free).
- **Problem:** the budget counts 64 MB per snapshot; an entry of a 500K-row conversation also holds 2 MB of ids plus 64 KB of versions. With the 32 GiB budget (about 500 entries) that is up to 1-2 GB of untracked host memory on a unified-memory box, and the per-round scans reach milliseconds. Bounded, not a leak.
- **Fix:** count `toks` in `ent_bytes_`, or store one id array per conversation (entries are prefixes of each other); cache the admission candidate per queued session until the cache changes.

### L7. `count_tokens` is refused when the generation queue is full
- **Files:** `server/openai_api.py:97-102` (`read_json_body` calls `adm.check()`), `server/anthropic_api.py:60-67`, `server/engine_q4m.py:49-53`.
- **Problem:** `/v1/messages/count_tokens` needs no engine, but it gets 529 when running + queued + being-prepared requests reach `--max-queue` (16). Claude Code calls it while its own requests are queued.
- **Fix:** let `count_tokens` pass the queue check and keep only the tokenisation semaphore for it.

### L8. An optional cache allocation that fails ends the request
- **Files:** `csrc/engine_q4m/state_snap_q4m.cpp:42-49` (`snap_save_light` allocates 64 MB), `csrc/engine_q4m/session.cpp:596-609` (`cow_pages` allocates the page copies), called from the prefill hooks (`spec.cpp:731-733`).
- **Problem:** `room_ok` checks MemAvailable first, but a `cudaMalloc` that still fails throws out of `pf_step_begin` and the request ends with an error instead of running without the snapshot. The latch classifies the error as non-sticky, so the server stays up.
- **Fix:** catch allocation failures inside `cache_add` / `cow_pages`, count them as `skipped`, and (for `cow_pages`) drop the entries that lose pages.

### L9. After a latch inside a prefill step the same loop iteration still runs decode rounds on the device
- **Files:** `csrc/engine_q4m/session_conc.cpp:608-626` (no `fatal_` test between `prefill_chunk` and the decode rounds; the test at `:573` is at the top of the next iteration).
- **Problem:** "the device is not touched again" does not hold for one round: `spec_cycle` / `spec_cycle_batch` run on the poisoned context, throw, and the requests end with that second error instead of "the engine failed (...)". No hang was found. The fault-injection gate was not re-run with several slots live (Q9.6 item 8).
- **Fix:** `if (fatal_.load()) continue;` after `prefill_chunk` and inside the rounds loop; re-run gate F with four active requests (two decoding, one prefilling, one queued).

### L10. Every request rebuilds all compressed keys of its slot, including cached follow-ups (**unconfirmed** cost)
- **Files:** `csrc/engine_q4m/spec.cpp:861-866` (`pf_finish`: `fast_begin` rebuilds the decode keys of 10 layers and the drafter's from row 0), `csrc/engine_q4m/session.cpp:697` (`pf_ck_reset` after every restore: the prefill's copy is rebuilt from row 0 as well), `csrc/engine_q4m/decode_fast.cpp:146-150`.
- **Problem:** a follow-up that restores in place prefills a few hundred rows but recomputes 21 key sets over the whole context. LX.2 reports 1.1-1.2 s TTFT for a cached follow-up at 256K-512K against 0.5-0.6 s up to 126K; how much of the difference is this rebuild was not measured.
- **Fix:** keep a per-slot "valid up to block" mark for the decode and drafter keys (as `pf_ck_have` does for the prefill's), invalidate from the first page a restore or a prefill rewrites, and rebuild only above it.

---

## First review: are the findings fixed?

| # | Finding | State at `1e6273e` |
|---|---|---|
| C1 | decode / verify select ignored blocks above 16,384 | **Fixed** (`fast_attn.cu:164,414-423`, `pf_q4m_select.cu:427-486`). The on-chip kernel returns for more than 16,384 blocks, the long pair returns below 16,385: complementary. The short-select graphs switch at `pos + 24 < 65536`, which is safe for 8 verify rows plus 7 chain steps. Gate S1 was not re-run on the final tree (LX.7 item 10); G6 covers the switch at 65,536 with equal slot sizes. |
| H1 | FP8 KV page stride | **Open**, mitigated by a default only; now also in `pages_copy` (M4). |
| M1 | no fatal latch | **Fixed** (`session.cpp:218-278`, `engine_q4m.py:100-140`), kept on the scheduler's error paths; see L9. Multi-slot gate not run. |
| M2 | admission before tokenisation | **Fixed** (`engine_q4m.py:29-65`); see L7. |
| M3 | Anthropic `message_start` usage | **Fixed** (`anthropic_api.py:132-162`): held until the first engine event, keep-alive comments while waiting. |
| M4 | sampling parameters | **Fixed** (`convert.py:375-399`). No effect on ordinary clients was found: `top_k < 0` is still mapped to 0, `top_p = 0` was already a 400, penalties are limited to the OpenAI range. |
| M5 | every engine error was a 400 | **Fixed** (`EngineUnavailable` -> `NotReady`). |
| M6 | `leaves_update` cost | **Fixed** (`session.cpp:446-470`); the hash lookup is consistent with how `ph` is filled. |
| L1 | skipped drafter step writes KV rows | open by owner decision (unreachable from the server). |
| L2 | weak digest | **Fixed** (`checksum.cu`). |
| L3 | `submit` checks the engine's `max_seq` | unchanged; with slots, `pf_start` checks the slot's capacity (`spec.cpp:646`). |
| L4 | reserved ids sampleable | **Fixed** (`bindings.cpp:307`). |
| L6 | tokenizer cache bound | **Fixed**. |
| L7 | 262,144 attention limit | superseded by LX (`pf_q4m_attn.cu:37-41`); the shared-memory layout and the uint16 pair offsets were checked. |
| L8 | graphs captured inside requests | **Regressed by the merge** (M1). |

---

## Gaps between `docs/qwen4_results.md` / `README.md` and the code or scripts

1. **Q9.3 / Q9b.3 "restore == cold with several slots live" and Q9.1 "a restore into another slot copies the home slot's live pages"**: the gates run the store path and the in-place path; the D2D path has no gate (H3 item 1). Q9.6 item 6 quotes the 3.7 ms of G2 for the D2D copy; by the gate script it is the copy back from the saved pages.
2. **"tokens and state digest of every request == its solo run"**: the digest is taken at the end of the prefill and is absent from the staggered trials (M6).
3. **LX result "256K and 512K pass every gate that was run"** is about the pre-Q9 Runner and kernels; the HTTP window never ran and nothing above 98K was re-run after Q9 / Q9b / Q10 (H3 item 3). The main-session decision "the switch to 1,048,576 waits for cacheB and http2" should list the same two windows for 524,288 on the current tree.
4. **`docs/qwen4_review_fixes.md` "L8 fixed, 454 passed"**: not true of the merged tree (M1).
5. **Q9.1 "max active 4, the rest queue"**: true only for requests whose `prompt + max_new` fits a 131K slot (H2); the README's "up to 4 requests at a time" needs the same qualifier.
6. **README.md:141-143** still says the compose file serves 131,072 tokens; `docker/compose.q4m.yml` serves 524,288 with the table on disk, and its own comment block says "LX: 1,048,576 tokens of context" above a command line with 524,288.
7. **Q10.3**: the batched sampling gate (`q4m_conc_engine.py e2e`) is not in the list of gates re-run on the Q10 kernels; the solo sampling gate `samp_e2e` ran on the build before the Q9b merge (stated). The row gates pin the kernels bitwise, so the risk is small.
8. **PLE P.2 "plain on the box passes except the fixture test"**: `ngram_tests.cpp:326` reads the fixture through the compile-time `DGXI_SOURCE_DIR`, so the C++ suite fails wherever the tree is mounted at another path than it was configured with; a relative path or an environment override would make it portable.

---

## Items checked and not found faulty

Listed to bound the review.
- **Slots:** `slot_swap` covers every per-sequence member I could find (position, PLE context and history, KV, GDN state and second buffer, decode / prefill / drafter compressed keys, solo graphs and their keys, T = 1 graph, SpecDev host copy, sampler flags, resumable prefill state); the per-slot device blocks (`devB`, `mx2B`, `sampB`, `countsB`, `pbitsB`) are selected in `slot_bind` and by slot index in the batch; device buffers never move, so captured pointers stay valid; the engine calls made with no slot bound (`page_bytes`, `snap_light_bytes`, `slot_cap`, `slot_done`) do not touch the swapped maps. The shared scratch (`ctl`, `XA / XB / XF`, `logits`, `scr`, `sout`, `sel`, `sel_ws`, `hrow`, `mlogits`) carries nothing across cycles.
- **Batched verify:** row layout by ascending slot and the graph key (mask, sampled mask, short bit); per-sequence launches of PLE gate / conv, accept, replay, commit, drafter control; all replays before the commits; `sample_rows` is a plain (serialised) launch, so the shared `scr` / `sout` are safe under PDL; the solo <-> batch transitions (K and T reset, drafter state in `mx2B`, drafts beyond the first ignored).
- **Scheduler:** enter / leave of the cache context per request; lock order (`Session::mu_`, `Runner::mu_` never nested the wrong way); no erase of `acts_` during iteration; cancel in every phase; `pf_abort` on every failed or cancelled prefill; destructor path; the pf_jump interleave of two prefills (all prefill state that survives a step is per slot; the PLE read-ahead is dropped on a switch and is matched by exact ids anyway).
- **Snapshot grid:** every non-final step is a multiple of 1,024 rows and stops at the request's points and checkpoints; `on_boundary` runs before `pre_write` of the step; the mispredicted read-ahead size at a checkpoint costs one miss.
- **Page versions:** a write is always preceded by a version bump (prefill steps, decode claims with a 24-row margin, the logprobs path); entries reference only pages below their boundary; equal version means equal content across slots because only `restore` propagates a version.
- **PLE staging:** every staged kernel compares tags with the ids it hashed, so a row staged for the wrong sequence or chunk is an error, not a wrong embedding; the late-staging flag is released on every exception path after a launch and the wait is bounded; the batch buffer and the shadow id buffer hold 8 rows.
- **Q10 kernels:** the pre-wait reads of `rmoe_down_nv_kernel` are complete by the time it can start (every CTA of gate / up triggers only after its own wait); the `__syncthreads` before `build_hs`; the union built by the last top-k block (fence, arrival counter, `__ldcg` reads, reset); half-warp shuffles are warp-uniform; smem sizes against the layout; `rquant_rows` / `rgnorm_rows` group membership equals the old prologue's; the `xq` copy is after `pdl_wait`.
- **LX:** index arithmetic at 1M (`size_t` on every byte offset checked; block and token ids fit `int`; the decode score grid and workspace), the union-bitmap layout and the uint16 pair offsets, the long select reading only `nb` scores (no stale scores from a previous row or slot).
- **Server:** usage split per request, Anthropic hold with keep-alives, error mapping, the automatic cache budget rule above 131,072.
