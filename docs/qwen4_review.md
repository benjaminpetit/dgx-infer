# Qwen4-35B-A3B (qwen4_moe) Code Review: engine_q4m, Runner/Session, prefix cache, q4m server path

**Date:** 2026-12-04
**Base:** `main` at `9a41b4d` (Q0-Q8b merged), worktree read-only review, nothing run on the box, no GPU.
**Scope:** `csrc/engine_q4m/*` (decode, verify, drafter, sampler, prefill, snapshot/prefix cache, Runner/Session, bindings), `server/{model_select,engine_q4m,template_q4m,tokenizer_q4m,toolparse_q4m}.py` and the shared front-end files as they apply to qwen4_moe (`app.py`, `gen.py`, `convert.py`, `openai_api.py`, `anthropic_api.py`, `config.py`), `docker/compose.q4m.yml`, `docker/Dockerfile.server.q4m`, and the claims of `docs/qwen4_results.md`.
**Method:** code reading against `docs/qwen4_plan.md`, `docs/qwen4_results.md`, and `README.md`. Every finding below was re-checked against the source lines quoted. Items I could not fully confirm from the source alone are marked **unconfirmed**. No kernel was executed.

Counts: **1 CRITICAL, 1 HIGH, 6 MEDIUM, 8 LOW** (plus a list of 1M-context blockers and a list of doc-vs-code gaps).

---

## CRITICAL

### C1. Decode and verify top-512 block select silently ignores every compressed block after the first 16,384 (contexts above 65,535 tokens)
- **Files:** `csrc/engine_q4m/fast_attn.cu:21` (`NPT = 16`, comment "<= 16384 blocks = 65535 tokens"), `:173-181` (`NJ`, `valid[j] = j < NJ && b < nb`), `:222-267` (every pass loops `j < NPT`); callers `csrc/engine_q4m/decode_fast.cpp:300,913,920` (T = 1 step), `csrc/engine_q4m/spec.cpp:379` (verify rows and the drafter layer, `S.mck`).
- **Problem:** `qsa_select_kernel` is one block of 1024 threads; thread `tid` scores blocks `j * 1024 + tid` for `j < NPT = 16`. `nb = (p + 1) / 4` is the number of completed 4-token blocks. For `nb > 16384` (position `p >= 65,536`) `NJ = (nb + 1023) >> 10 > 16`, but the register arrays are `[NPT]`, so blocks `b >= 16384` are never scored, never enter the radix select and can never be chosen. The result is the top-512 of the first 16,384 blocks plus the open tail (at most 3 tokens). There is no guard anywhere: `grep` finds no `65535`/`16384` check in `engine.cpp`, `spec.cpp`, `session.cpp`, `bindings.cpp` or `server/config.py`, and the deployment is `--max-seq 131072` (`docker/compose.q4m.yml:27`). The prefill select (`pf_q4m_select.cu`, long-context tiled kernels) has no such limit, so prefill and decode disagree beyond 64K.
- **Failure scenario:** a Claude Code session at 100K tokens: all ten QSA layers (and the MTP drafter layer) decode as if tokens 65,536 .. 99,996 did not exist; only the GDN layers' recurrent state carries information about that span. The model answers from the first 64K and the last 3 tokens, with no error, and speculative acceptance is unaffected so nothing in the logs changes. The Q4 prefill and the cache at 128K are fine, which hides it.
- **Why the gates did not catch it:** decode/verify was gated on real text only up to 4,500 tokens (p4) and on synthetic random-KV contexts of 2,100 / 8,192 / 32,768 (Q3.2); the 16K / 64K teacher-forced numbers (Q4-8, Q4-9, Q4-LC) are computed with the fast **prefill** on `prompt + 64 tokens`, i.e. the prefill select, not the decode kernel; "restore == cold" (Q8b gate A) compares the engine with itself and both runs share the broken kernel; the Q7 long requests (64K / 130,409 tokens) were checked for completion and speed, not for output quality (Q7.5 item 4, 7: "the 64K / 128K requests are generated source text"). The Q3 doc itself lists "contexts above 64K tokens" under "Not done in Q3" and no later phase re-opened it.
- **Fix:** (a) immediately: refuse to serve above 65,535 tokens (`--max-seq 65536`) or throw in `Engine::spec_begin` / `fast_begin` when `max_seq / 4 > 16384`; (b) properly: for `nb > 16384` run the tiled long select of `pf_q4m_select.cu` (`qsa_long_rows` with `T = 1`) in the decode and verify graphs, or make `qsa_select_kernel` loop its rounds in chunks of 16 with the key array spilled to a global scratch (`rows x nb` u32, 512 KB at 128K). (c) add a gate: synthetic context of 98,304 and 131,000 rows, decode select vs the reference `idx_select` and vs `pf_qsa_select_rows` on the same row, set equality 100 %.

---

## HIGH

### H1. FP8 KV: the prefix cache copies the wrong bytes (page stride is bf16-sized, the cache rows are 512 B), and `--kv-fmt auto` selects FP8 above 131072
- **Files:** `csrc/engine_q4m/state_snap_q4m.cpp:19,33,79-90` (`kRowK = NKV * HD * 2 = 1024 B`, `pages_xfer` moves `kPageRows * 1024` bytes per page at offset `p0 * 64 * 1024`); `csrc/engine_q4m/fast_attn.cu:280-284`, `csrc/engine_q4m/pf_q4m_misc.cu:32,82` (fp8 rows are addressed `idx * 512`); `csrc/engine_q4m/engine.cpp:62-75` (allocation is always `max_seq * 1024` per tensor); `server/config.py:106,131-133` (`--kv-fmt auto` resolves to fp8 when `max_seq > 131072`).
- **Problem:** with `kv_fp8_` the K/V of row `r` live at bytes `[r * 512, r * 512 + 512)`, so a "page" of 64 rows is 32 KiB at `p * 32 KiB`. `pages_xfer` copies 64 KiB at `p * 64 KiB`: the window of page `p` holds the rows of pages `2p` and `2p + 1` (and pages above `n/2` hold nothing). Page versions (`pver_`, `CacheEntry::ver`, `SavedRun::ver`) assume page `p` = rows `[64p, 64p + 64)`. Save and restore therefore move data that belongs to other pages, at other versions: copy-on-write saves the bytes of two foreign pages, and a restore overwrites them back with whatever was live when the "version" was saved. The unit-consistent case (a single conversation, no overwritten page) still works, which is why the single-entry paths pass.
- **Failure scenario:** `--max-seq 262144` (the documented opt-in) selects fp8 through `auto`; two conversations alternate; the second request restores conversation A's entry and gets K/V rows that are a mix of A and B: silent wrong output, `verify` off by default. Q8b.6 item 6 records "FP8 KV ... was not exercised" and describes the layout as "the same size", which is true for the allocation, not for the addressing.
- **Related:** `engine.cpp:62-75` also allocates the bf16 size for fp8, so fp8 saves no memory; the comment at `server/config.py:131` ("bf16 leaves 2.6 GiB free at 262144") and the 1M plan assume it does.
- **Fix:** make the page row size depend on `kv_fp8_` (`rowK = NKV * HD * (fp8 ? 1 : 2)`) in `page_bytes`, `pages_xfer` and `state_digest`, allocate `kc`/`vc` at that size, and add gate A (restore == cold, two conversations) at `kv_fmt = 1`. Until then make `adapt_config` reject `--kv-fmt fp8` / `auto -> fp8` for qwen4_moe (the FP8 band also FAILs, Q3/Q4 doc).

---

## MEDIUM

### M1. No fatal-error latch: after a sticky CUDA error the server stays `ready`, `/health` stays 200, every request returns 500 forever
- **Files:** `csrc/loader/common.hpp:10-18` (`CUDA_CHECK` throws), `csrc/engine_q4m/session.cpp:855-863` (`Runner::loop` catches everything and continues), `server/app.py:62-71` (`/health` reports `ready`), `docker/compose.q4m.yml:29-34` (healthcheck = `/health`, `restart: unless-stopped`).
- **Problem / scenario:** an illegal address, an ECC/Xid reset or a failed `cudaMalloc` under the memory pressure the auto cache budget creates (32 GiB of snapshots on a box that also builds images) leaves the context unusable. `run_gen`'s `catch` calls `spec_end()` which throws again; the Runner turns it into `finish("error")` and carries on. Docker never restarts the container because the health check is green.
- **Fix:** on a `cudaError` other than OOM-of-an-optional-allocation set a `fatal` flag in the Runner, fail the session, make `depth()`/`start()` raise, and have `Q4mEngineHost` set `error` so `/health` returns 500 and Docker restarts.

### M2. Default deployment is unauthenticated and bound to all interfaces; no admission control before tokenisation
- **Files:** `docker/compose.q4m.yml:21,24` (`DGXI_BIND` default `0.0.0.0`, `DGXI_API_KEY` default empty), `server/config.py:62` (`--api-key` default empty), `server/app.py:12-20` (`authorized` returns True without a key), `server/openai_api.py:171,283` and `server/anthropic_api.py:88` (`x-dgxi-debug: 1` returns generated token ids and engine stats to any caller).
- **Problem:** without `DGXI_API_KEY` anyone on the LAN can submit 32 MiB bodies. `build_prompt` / `encode_segments` run in `asyncio.to_thread` with no concurrency limit and before the `max_queue` check (`EngineHost.start`, `server/engine.py` `depth() >= max_queue`), so N parallel 32 MiB requests saturate the CPU and the default thread pool and starve `/health` and streaming polls (`iterate` uses `asyncio.to_thread` too). `/v1/messages/count_tokens` has the same path with no engine involvement.
- **Fix:** bind to `127.0.0.1` unless a key is set (or refuse to start with `0.0.0.0` and no key), add a semaphore around the tokenisation thread (size 2-4), and count queued tokenisations against `max_queue`.

### M3. Anthropic streaming `message_start` reports the full prompt as `input_tokens` and `cache_read_input_tokens: 0`; the non-stream response and `message_delta` report the split (**unconfirmed**, depends on the client)
- **Files:** `server/anthropic_api.py:131` (message_start: `input_tokens = g.P`, cache read 0), `:121` (non-stream: `prompt - cached`, cache read = cached), `:192-195` (message_delta: split).
- **Problem:** `cached_tokens` is only known after the prefill. A client that accounts context from `message_start` (and ignores the `input_tokens` override in `message_delta`) sees the whole prompt as uncached input, a client that sums both sees the prompt counted twice. `cache_creation_input_tokens` is also missing from `message_delta`. Whether Claude Code uses the final or the initial value was not checked.
- **Fix:** hold `message_start` until the first engine event (the session knows `cached_tokens` right after `spec_begin`) and send the final split there; keep the same split in `message_delta`.

### M4. Sampling parameters the server does not bound reach the engine and fail late as HTTP 500 / error frames, or produce NaN
- **Files:** `server/convert.py:381-405` (`resolve_sampling` only range-checks temperature `< 0`, top_p, min_p, rep), `csrc/engine_q4m/spec.cpp:1078-1098` (`make_sampdev` throws inside the worker, from `samp_setup` in `spec_begin`), `csrc/engine_q4m/spec_sample.cu:188` (`x / sp.temperature`).
- **Problem:** `presence_penalty` / `frequency_penalty` of 1e300 are "finite" in Python, become `inf` as C++ `float` (nanobind does not range-check; **unconfirmed**) and are rejected only in the worker as `sampling: penalties must be finite`: the client gets a 500 / stream error instead of a 400, after the request has queued behind others. A temperature in the float subnormal range (1e-40) is accepted, `x / T` overflows to `inf`, `l[i] - mx = NaN`, and every sampled row is garbage while the request returns 200.
- **Fix:** validate in `resolve_sampling`: penalties in [-2, 2], temperature either 0 or >= 1e-4 (clamp to greedy below), and run `make_sampdev`'s checks on the Python side before `start`.

### M5. The server maps every engine `RuntimeError` from `start` to HTTP 400
- **Files:** `server/openai_api.py:130-131`, `server/anthropic_api.py:97-98`.
- **Problem:** `Runner::submit` throws `std::runtime_error` for validation (400 is right) and for `"the engine is shutting down"` (should be 503/529) and anything a future check adds; clients retry 4xx never, 5xx always. During `docker stop` a client with a queued request gets a permanent 400.
- **Fix:** use a distinct exception class for validation (or match the message), map the rest to 503 / 529.

### M6. O(entries^2 x prompt) work on the worker thread inside prefill (`leaves_update`)
- **Files:** `csrc/engine_q4m/session.cpp:368-375` (all pairs, `is_prefix` = `std::equal` over up to 131K ids), called from `publish()` (`:296`) after every snapshot, from `protected_set()` in `cow_pages` and `pick_victim`.
- **Problem:** entries of one conversation are prefixes of each other, so each pair compares up to the shorter length (about 40 us at 100K ids). With the default 32 GiB budget (about 500 snapshots, Q8b.5) a dirty flag costs up to 250,000 comparisons, i.e. seconds, inside the prefill loop and inside `claim()` during decode, which stalls token streaming. The soak (Q8b.3 E) ran at a 3 GiB budget with 49 entries and could not see it.
- **Fix:** maintain `leaf` incrementally (compare a new entry only against entries of equal-or-greater length via a rolling prefix hash per entry: store `hash` of `toks[0..n]` and compare hashes of the shorter length), or cap the entry count.

---

## LOW

### L1. A skipped drafter chain step still writes drafter KV rows (only with `tau > 0`; unreachable from the server)
- **Files:** `csrc/engine_q4m/spec.cpp:356-392` (the attention loop of `spec_launch_layer_rows` takes no `act`), `csrc/engine_q4m/spec_misc.cu:279-293` (`mtp_chain_ctl_kernel` leaves `m1` stale when `go == false`), `csrc/engine_q4m/spec.cpp:639-657`.
- **Problem:** `act` only gates the GEMVs. When step 1 of a cycle is skipped by the confidence gate, `attn_prep` runs with the previous cycle's `m1->pos` and the K/V of verify row 0 (`B.kk` row 0), overwriting a drafter row that may already be a committed one. Acceptance drops; output stays exact because every draft is verified.
- **Reachability:** `Runner` never sets `SpecOpts.tau` (default 0 -> `conf_tau <= 0` -> always `go`); only the Python test bindings pass `tau`. Fix by passing `act` to `attn_prep` or by making `m1` point at a scratch position when `!go`.

### L2. The prefix-cache "bitwise" digest is a weak checksum
- **Files:** `csrc/engine_q4m/checksum.cu:11-17` (`sum w_i * ((i mod 1000003) + 1)`), `csrc/engine_q4m/state_snap_q4m.cpp:93-134`, `session.cpp:579-586` (`rows_hash`), gate A of Q8b.
- **Problem:** words whose indices differ by a multiple of 1,000,003 (8 MB) have the same weight, so swapping them, or any change that preserves the weighted sum, is invisible; it is a corruption detector for the loader, not an equality proof. "restore == cold bitwise (tokens AND digest)" is therefore weaker than documented. Tokens are compared too, which is the stronger half. Use a 64-bit multiply-xorshift per word (position mixed in) or compare with `cudaMemcmp`-style kernels for the debug gate.

### L3. `Runner::submit` and `spec_begin` enforce the engine's `max_seq` (served + 64), not the served context
- **Files:** `csrc/engine_q4m/session.cpp:241-242`, `csrc/engine_q4m/bindings.cpp:218-223` (`kServeMargin = 64`).
- **Problem:** direct users of `ServeEngine.start` can run 48 tokens beyond the served window (`P + 16 + 1 <= served + 64`); the HTTP layer clamps correctly (`server/convert.py:max_new_of`, `check_prompt`). No impact through the server; the contract is just not where the docs put it.

### L4. Reserved token ids 248077..248319 are sampleable
- **Files:** `csrc/engine_q4m/engine.hpp:277` (`vocab_valid_ = 248320`), `server/tokenizer_q4m.py:47-50` (names them `<|reserved_token_N|>`).
- **Problem:** at temperature > 0 the 243 reserved slots (untrained embeddings in all likelihood) have non-zero probability and decode as literal `<|reserved_token_N|>` text. `set_vocab_valid` exists but the server never calls it. Set it to 248077 (first reserved slot) or mask the slots in the sampler.

### L5. `HostSampler` / logprobs path: per-token O(V) host work
- **Files:** `csrc/engine_q4m/session.cpp:60-110,910-938`: `partial_sort` over 248K ids plus two V-length passes per token, a copy of the bf16 logits (`bf16_to_f32`), about 10-20 ms/token on top of the 18 ms step. Documented as "about 50 tok/s"; noted as a trap for `logprobs` clients (`top_logprobs` up to 20), no correctness impact.

### L6. `Tok4._seg` cache bounds tokens, not the text bytes it keys on
- **Files:** `server/tokenizer_q4m.py:37,129-135`: eviction is by `SEG_CACHE_TOKENS = 1 << 20` but the keys are the full segment strings. A segment with a very high chars-per-token ratio (long runs of one character) can hold well above the "about 4 MB" in the comment. Bounded by 32 MiB per request and by eviction, so this is a memory-accounting nit, not a leak.

### L7. `pf_attn_prefill` position limit is a compile-time 262,144
- **Files:** `csrc/engine_q4m/pf_q4m_attn.cu:33-34,422` (throws `positions beyond 262144`). With `--max-seq 262144` the engine max_seq is 262,208; a prompt of 262,143 fits (`pos0 + T <= 262144`), so it is consistent today; listed under the 1M blockers below.

### L8. `Q4mEngineHost` does not warm the long-context decode path
- **Files:** `server/engine_q4m.py` / `server/engine.py:_warmup`: the warm-up is a 1-2K-token prompt for the K / sampling variants. Graphs for T = 2..8 + sampling variants are captured on first use (`spec_run_graph`, `spec.cpp:659-690`), inside a user request; with `spec_k = -1` auto-K walks all T over time, so the first requests with a new T pay a capture (tens of ms each, about 14 graphs). Perf only.

---

## Blockers for the planned 1M context (not bugs at 131072 / 262144)
1. `fast_attn.cu:21` select kernel limit (C1) grows from 64K to a hard wall; the tiled prefill select needs a decode entry point.
2. `pf_q4m_attn.cu:33-34,422`: union bitmap `UW_MAX = 2048` words = 262,144 positions, hard `throw` above.
3. `engine.cpp:62-75`: KV allocated at bf16 size even for fp8 (26.5 GB of K/V/raw for 11 attention caches at 1M); with H1 fixed the fp8 allocation is 18 GB.
4. `Runner::auto_budget` / `room_ok` use MemAvailable only; the doc already notes the 32 GiB default must be re-derived.
5. `server/config.py:7` `MAX_SEQ_LIMIT = 262144`, `compose` `--max-seq 131072`; `rope_table_kernel` (`pf_q4m_misc.cu:13-21`) is `int` indexed (`max_seq * 32` fits to 67M).

---

## Gaps between `docs/qwen4_results.md` and the code / scripts
1. **Long-context decode is claimed served and never measured (see C1).** Q7 deploys 131072; the only decode checks above 32K are completion/latency (Q7.4, Q7.5 item 4, Q8b gates). No script compares decode or verify outputs against any independent reference above 32,768 positions (`q4m_fast_gates.py:162` covers 2100 / 8192 / 32768).
2. **Q4-LC "no position dependence 2K..64K"** uses the fast prefill on `prompt + 64 tokens` as the test of "our decode"; the prefill select has no limit, so it cannot see C1, and the doc's statement "ours at 64K is next to vLLM cutlass prefill" is about prefill numerics.
3. **Gate A (restore == cold, bitwise) and gate E (soak)** are self-consistency gates: both sides run the same kernels and the same select. They would pass with C1 and with the weak digest (L2). They do exercise the page versioning, which is their value, but only at bf16 KV (H1 is outside every gate; Q8b.6 item 6 says so).
4. **G3 / G1 of Q5** (spec == `generate_fast`, verify row == T = 1 step, bitwise) hold by construction at any context because both paths use the same `qsa_select`; they say nothing about the select's correctness at long context.
5. **`tests/server/test_q4m_parsers.py`**: `expected()` replaces the vLLM-derived expectation with the server's own value for the six `KNOWN_DIFF` cases (`:56-80`), so those six assertions cannot fail. The doc states "22 of 28" honestly; the test file reports 28 passes.
6. **FP8 KV is documented as "off in serving"** (Q7, Q8b.6 item 6) but `server/config.py:106,131-133` still resolves `--kv-fmt auto` to fp8 above `--max-seq 131072`, for this model too, so the documented state is not what the flag combination gives (H1).
7. **Q6.9 "left for live testing"** (stop ids 248046 / 248044 from `generation_config.json`, `eos_ids`): `server/config.py` (`load_model_defaults`, last lines) takes the stop ids only from `generation_config.json`; if that file lacks `eos_token_id` the engine gets an empty stop list and never stops on `<|im_end|>`. The Q7 smoke ran and passed, but there is no startup assertion that `248046 in cfg.eos_ids`.
8. **Q5.4 acceptance and the auto-K constants** (`spec.cpp:24`, `kPrior`) were measured on prompts of at most 8K; nothing is recorded for the cycle cost or acceptance at 64K-128K, where the select cost differs (and, with C1, the model sees different keys).

---

## Items checked and not found faulty (so they need no action)
Listed only to bound the review: Runner FIFO/cancel/destructor paths and the `done()` ordering; page-version/COW logic including `claim_hi_`, pinned entries and failure paths (`pre_write`, `cow_pages`, `restore`, `cache_add`); chunk-boundary snapshot timing against the drafter chunk; `pf_ck_reset` after restore; `spec_commit` conv/PLE history shift and parity flip; GDN replay after partial accept (early state read before `pdl_wait` is ordered by the graph-launch boundary); greedy and sampled accept (`accept_finish` max_new/stop truncation, Philox indices unique per position and purpose); PLE EOS segment parity between host and device hash; Auth middleware coverage (`/v1/*`, `/dgxi/*`, constant-time compare); body cap; jinja sandbox and the three-key `chat_template_kwargs` whitelist; control-token injection (all user text is a data segment); `devmem_live` thread safety; argmax partial bounds (`rgemv` throws above 4096).
