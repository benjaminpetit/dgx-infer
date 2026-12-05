# Fixes of docs/qwen4_review.md (Qwen4 engine and server)

Base: `main` at `fcf07bf` (the review). Excluded by the owner, being fixed by the long-context agent: **C1** (decode select NPT limit) and **H1** (FP8 KV page stride).
Every finding was checked against the code before it was touched. Edits in `session.cpp`, `session.hpp`, `bindings.cpp` are marked `review fixes (Mx)`; `spec.cpp`, `engine.hpp` and every kernel file except
`checksum.cu` are untouched.

## Per-finding table

| # | Finding | Verdict | What was done |
|---|---------|---------|---------------|
| C1 | decode / verify select ignores blocks above 16384 | skipped (owner) | long-context agent |
| H1 | FP8 KV page stride | skipped (owner) | long-context agent |
| M1 | no fatal latch after a sticky CUDA error | **confirmed, fixed** | see below. One correction to the review: Docker does **not** restart an unhealthy container (only Swarm / an autoheal sidecar does), so "/health unhealthy" alone would not have restarted it. The server therefore also exits (status 70, after a 10 s grace, `DGXI_FATAL_EXIT_S`); `restart: unless-stopped` restarts an exited container. |
| M2 | LAN bind + no key; tokenisation unbounded; `max_queue` checked after the work | **confirmed, fixed** (bind / key kept as the owner decided, documented) | `Admission` (`server/engine_q4m.py`): at most `DGXI_TOK_CONCURRENCY` (default 2) tokenisations at a time; `max_queue` is checked against engine depth + tokenisations in flight before the body is read and again before each tokenisation; refusal is 503 (OpenAI) / 529 (Anthropic), also for `count_tokens`. Startup warning when serving a non-loopback host without a key. README + compose comments document `DGXI_BIND`, `DGXI_API_KEY`, `x-dgxi-debug` exposure, `DGXI_TOK_CONCURRENCY`. |
| M3 | Anthropic `message_start` vs `message_delta` usage differ for cached turns | **confirmed, fixed** | `message_start` is held until the first engine event (the prefill has then reported `cached_tokens`; SSE comment lines `: ping` keep the connection alive, every client ignores them) and carries `input_tokens = P - cached`, `cache_read_input_tokens = cached`; `message_delta` carries the same numbers plus `cache_creation_input_tokens: 0`. Non-stream was already right. Hosts without the hook: `message_start` still goes out at once (hook `host.usage_at_start`, q4m only). |
| M4 | unbounded sampling parameters: late 500 / NaN | **confirmed, fixed** (nanobind overflow: not executed, validated regardless) | `convert._strict_sampling` behind `cfg.strict_sampling` (set by `adapt_config` for qwen4_moe only): penalties in [-2, 2]; temperature non-finite or above float max, or subnormal (0 < T < 1.1754944e-38): 400; 0 < T < 1e-4 (normal but so small that logit / T overflows float32 near 1e-36) is clamped to greedy; `top_p` subnormal, `top_k` non-integer, `repetition_penalty` outside [1e-3, 1e3]: 400; everything is checked against the float32 range because nanobind casts a Python float to `float` without a range check (read from nanobind's `load_f32`, not run). The logprobs counts were **already** validated before the engine (chat `top_logprobs` 0..20 integer, completions `logprobs` 0..20 integer, no bool): pinned by a test, nothing to change. |
| M5 | every engine `RuntimeError` from `start` is HTTP 400 | **confirmed, fixed** | `Runner::submit` throws `q4m::EngineUnavailable` for "shutting down" and "engine failed"; bindings register it as `_dgxi_q4m.EngineUnavailable` (a `RuntimeError` subclass); `Q4mEngineHost.start` turns it into `NotReady`, which the front ends already map to 503 (OpenAI) / 529 (Anthropic). Validation errors stay 400. |
| M6 | `leaves_update` is O(entries^2 x prompt) on the worker | **confirmed, fixed** | each entry stores a prefix hash every 1024 ids and the hash of all its ids; a pair is compared with `std::equal` only when the sizes allow a prefix and the hash of the longer entry's first `size` ids equals the shorter entry's hash (O(1) for snapshots on the chunk grid, O(1024) worst case, the exact `is_prefix` test still decides, so decisions are identical by construction). `DGXI_Q4M_LEAVES_CHECK=1` recomputes the original all-pairs algorithm after every change and counts mismatches (GPU gate L). |
| L1 | skipped drafter step still writes KV rows | skipped (owner: only reachable with tau > 0) | |
| L2 | weak cache digest | **fixed** | `checksum.cu`: word weight `((i + 1) * 0x9E3779B97F4A7C15) \| 1` instead of `(i mod 1000003) + 1` (host and device identical, one extra multiply). Used by the weight loader (self-consistency only) and `state_digest` (restore == cold gate A). The stored/compared tokens were already the stronger half. |
| L3 | `submit` enforces engine max_seq (served + 64) | skipped | no server impact (the HTTP layer clamps correctly); tightening it would reject direct-engine prompts that gate scripts run today. Contract documented here. |
| L4 | reserved ids 248077..248319 sampleable | **fixed** | `ServeEngine.load` calls `set_vocab_valid(248077)` (option `vocab_valid`); the device sampler masks the 243 reserved ids. The host logprobs sampler is unchanged (slow path). |
| L5 | host sampler / logprobs O(V) per token | skipped | performance only, documented as ~50 tok/s. |
| L6 | `Tok4._seg` bounds tokens, not key bytes | **fixed** | the LRU is also bounded in characters (`SEG_CACHE_CHARS = 8 Mi`), both insertion sites. |
| L7 | `pf_attn_prefill` position limit | no change | consistent today (review says so); belongs to the 1M blockers. |
| L8 | decode graphs for T = 2..8 captured inside a user request | **fixed** | `Q4mEngineHost._warmup` also runs K = 1..7 (greedy and sampled) with 24 new tokens after the base warm-up. |

### M1 in detail
- C++: `Runner::loop` calls `note_fault` after every request that threw. It probes with `cudaDeviceSynchronize` / `cudaPeekAtLastError`; a **sticky** error (illegal address, launch failure / timeout, assert, hardware stack, illegal instruction, misaligned address, invalid PC, uncorrectable ECC, unknown, devices unavailable, context destroyed, invalid device) latches. Non-sticky errors (cudaMalloc OOM of an optional allocation, invalid argument, capture state) are cleared and do not latch. After the latch: queued sessions fail with "the engine failed (...)", `submit` throws `EngineUnavailable`, the device is not touched again, a `[dgxi FATAL]` banner goes to stderr.
- Python: `Q4mEngineHost` polls `ServeEngine.fatal()` (a watcher thread once a second and on every readiness check): `ready` becomes False, `error` is set, so `/health` returns 500 and every `/v1` request fails at once (Auth middleware); `log.critical`; after `DGXI_FATAL_EXIT_S` the process exits with status 70.
- Test seam: control job 2 (`ServeEngine.fault_inject()`, refused unless `DGXI_Q4M_FAULT_INJECT=1`) launches a kernel that writes through address 0x10 (`checksum.cu: fault_inject_illegal_address`).

## Doc-versus-code gaps of the review ("Gaps between docs/qwen4_results.md and the code")

| # | Gap | Action |
|---|-----|--------|
| 1 | long-context decode claimed served, never measured | C1; not touched (long-context agent). Doc correction: the Q7 statement "served at 131072" is true for completion / speed only, quality above 64K tokens is unverified until C1 is fixed and its gate (decode select vs `pf_qsa_select_rows` on 98,304 and 131,000 rows) runs. |
| 2 | Q4-LC "no position dependence" is prefill-only | doc correction, as 1: that table measures the prefill select; it cannot see C1. |
| 3 | gate A / E are self-consistency gates | **kept, corrected in the doc**: they compare the engine with itself (same kernels, same select) and so cannot see C1 or an FP8 stride error (H1); they do check the page versioning. What was weak in them (the digest, L2) is fixed. |
| 4 | G3 / G1 of Q5 hold by construction at any context | doc correction: they prove verify == T = 1 step with the same `qsa_select`, not that the select is right. |
| 5 | `test_q4m_parsers.py` KNOWN_DIFF cases "cannot fail" | **partly wrong, strengthened**: the six pinned values are literal strings, so they do fail if the server's output changes; what they cannot do is detect that the server now agrees with (or still differs from) vLLM. `test_known_diffs_are_real_and_counted` asserts every KNOWN_DIFF entry still differs from vLLM in exactly its declared fields (a stale entry fails and must be dropped) and pins the count 22 of 28. |
| 6 | `--kv-fmt auto` still resolves to FP8 above 131072 | skipped: tied to H1 (long-context agent); once the FP8 page stride is fixed the doc statement "FP8 off in serving" is again about `--max-seq 131072` only. |
| 7 | no startup assertion that `248046 in cfg.eos_ids` | **fixed**: `adapt_config` refuses to start (`SystemExit`) a qwen4_moe model whose `generation_config.json` does not list 248046 (`--fake` is exempt). |
| 8 | Q5.4 acceptance / auto-K measured at <= 8K only | skipped: a measurement, not a fix; depends on C1. |

## Tests

New: `tests/server/test_q4m_review_fixes.py` (53 tests: strict sampling reject / clamp / HTTP 400, logprobs counts, admission concurrency and max_queue-before-work (unit and HTTP, OpenAI and Anthropic, count_tokens), host without hooks, Anthropic stream usage for a cached turn (consistency, held `message_start`, unchanged default, error before the first token), warm-up covers K = 1..7, fatal latch (watcher, on-demand readiness, exit hook, disabled exit, `/health` 500 and request 500 over HTTP), `EngineUnavailable` -> 503 / 529 vs `RuntimeError` -> 400, `adapt_config`, fake host hooks, tokenizer char bound, sticky classification (needs the `_dgxi_q4m` build)); `tests/server/test_q4m_parsers.py::test_known_diffs_are_real_and_counted`.
GPU gates: `tools/q4m_cuda/q4m_review_gates.py` (leaves equivalence on a real cache, non-sticky failure does not latch, sticky-error injection end to end through `Q4mEngineHost`).

## Results

Merged with `main` at `776d67c` (LX: C1 / long context, concurrency benchmark) before the final runs below; two textual conflicts (`bindings.cpp` module tail, `compose.q4m.yml` environment line) were resolved keeping both sides. After the merge: C++ rebuilt (32 targets), qwen4_moe 454 passed / 2 skipped. The GPU windows ran on the pre-merge tree (the merge touched none of the fixed code).

CPU (box, `tools/eval/layer_diff/run.sh pycpu -m pytest -q tests/server tests/conformance`, `MODEL` = the model directory):
- qwen4_moe (`~/models/qwen4-35b-a3b-nvfp4-lil`): **454 passed, 2 skipped** (baseline of the same tree before the new test file: 401 passed, 1 skipped; the skip is the C++ classification test, which needs the `_dgxi_q4m` build on the path: run with `PYTHONPATH=build/q4m_build`, passes).
- C++: `tools/q4m_ref/build.sh` (J=8) builds `q4m_load_check` and `_dgxi_q4m` (59 targets, no warnings added).

GPU (box, `build/gpu_fix_window.sh`: `flock /tmp/q4m-gpu.lock`, MemAvailable >= 60 GiB, watchdog; the container is named `q4mfix-*`; the live `dgxi` service was not running when the window began, so nothing was taken down by this window). `tools/q4m_cuda/q4m_review_gates.py`, engine loaded through `Q4mEngineHost` (max_seq 32768, ready after 20 s with the extended warm-up), log `build/q4m_review_gates.log`: **all 15 gates PASS**.

| gate | result |
|------|--------|
| L (M6) 36 requests over 4 families x 3 conversations x 3 turns, `DGXI_Q4M_LEAVES_CHECK=1` | 30 checks, **0 mismatches** against the original all-pairs `std::equal` algorithm, 28 entries, 12 leaves and up to 16 non-leaf entries at once |
| L cost | 0.010 ms per `leaves_update` for both the new path and the reference at this size (28 entries, <= 4K ids) |
| N a worker-side failure without a sticky error (`presence_penalty = inf`, only the engine checks it) | finishes `error` ("sampling: penalties must be finite"), `fatal()` stays empty, the next request is served |
| F (M1) injected illegal-address kernel behind a running request, with a request queued behind the injection | the running request finishes (`length`, 64 tokens); the injected job fails; the queued request is **failed** ("the engine failed (...)"), not hung; `fatal()` = "sticky CUDA error: an illegal memory access was encountered (...)"; `start()` raises `EngineUnavailable`; `depth()` 0; `host.ready` False with `fatal engine error: ...` (so `/health` 500); `host.start` raises `NotReady` (503 / 529); the exit hook fired exactly once after the 1.5 s grace |

M6 at scale (`leaves_bench.cpp`-style standalone copy of the old and new loop, run on the Mac, not on the engine): 768 entries, eight conversations of 96 snapshots up to 98K ids sharing a 12K or 61K system prefix: **old 92 to 96 ms, new 3.5 to 4.0 ms per recomputation, identical leaf flags**. The review's "seconds" is an overestimate: `std::equal` on int32 is a memcmp and the all-pairs loop short-circuits, so the measured cost is about 0.1 s at 768 entries (about 0.03 s at 496 with a 12K shared prefix, 3 ms without sharing), still a worker-thread stall on every `publish()`.

Q8b `tools/q4m_cuda/q4m_cache_check.py` (sections A to F, `--max-seq 131072`, automatic budget, `DGXI_Q4M_LEAVES_CHECK=1`, one window of 17 minutes, log `build/q4m_cache_check_fix.log`) on the fixed build: **25 PASS, 0 FAIL, `FAILS: []`**. A: restore == cold (tokens and the strengthened digest) at 8K / 32K / 64K / 126K and from sibling checkpoints; B side requests; C Claude-Code-shaped replay; D cancel during a long prefill; E the 300-request soak under a small budget (tracked allocations, MemAvailable floor, snapshot-sourced outputs == cold); F cached follow-up TTFT (0.49 to 0.64 s at 8K to 126K against 1.8 to 32 s cold). Over the whole run `leaves_update` ran 648 times, each compared with the all-pairs reference: **0 mismatches**, 29 ms in total for the new path (57 ms for the reference, at this small entry count). The digest change (L2) did not break the gate: the digests of the cache and the cold run are equal with the new weights.

Not done: `dgxi` (the live server) was not running when this agent's windows began (another agent's concurrency series had taken it down) and the lock was held by another agent when they ended, so it was not brought back by this agent.
