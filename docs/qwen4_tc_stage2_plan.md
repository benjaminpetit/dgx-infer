# TC2: tensor-core rows, stage 2 (low-row penalty, TMAX 16 with the BR allocator)

Base: main 4745120 (TC1 merged, `DGXI_TC_ROWS` default OFF). Branch `worktree-agent-a1f89738a461b7337`. Box work dir `~/src/dgx-infer-q4m-tc2`; the pre-TC reference build is main 72d6eb7 (`build/q4m_pre`). Results go to the "TC2" section of `docs/qwen4_results.md`.

Rules (owner): one kernel family for all T (no per-T kernel choice between TC and old kernels); every summation-order change must keep all T bitwise identical; no lossy change to the main model; new switches default OFF; noise band, recipe gate and tool-eval-bench must hold if the numerics move.

## 0. Open items from TC1 (run first, report to main)
1. Greedy and sampled dumps (`m1_w.sh greedy / sampdump`) of the current main with `DGXI_TC_ROWS` unset against the pre-TC build 72d6eb7: bitwise identical.
2. BR + TC: `br_w.sh` g3, pexact, e2e with `DGXI_BATCH_ROWS=1` and `=2`, `DGXI_TC_ROWS=1`.

## 1. Part (b): the low-row penalty
Numerics-neutral first (same fragments, same MMA order, so bitwise the TC1 results): fuse the MXFP8 code pre-pass into the consumer GEMV, more CTAs for HC down at small T, better small-T MoE gate/up scheduling. Anything that changes a summation order (split-K of HC down) is applied to every T and re-gated (rows G1/G2/G3, noise band).

## 2. Part (a): TMAX 16
Kernel side: two n8 column tiles in the dense, lm_head, MoE gate/up/down kernels (A fragments loaded once, one MMA per tile, per-column result unchanged); HC runs rows 9..16 as a second launch of 8 rows on offset pointers (no grid z). Engine side: TMAX 16 for the row buffers, rmoe_topk union of 128 entries, attention lanes, PLE rows, screening head rows. BR allocator row budget 16 when TC is on (8 when off, since the old kernels stop at 8), K up to 3 per sequence.

## 3. Gates (as TC1): row invariance T = 1..16, G3, DFlash/PLD, conc greedy/sampled, SH2, BR gates, noise band (short + 24K-128K), recipe gate, tool-eval-bench; speed per T, T = 1 decode, bench_quick, c4 agent.

## Outcome (2026-12-10; `docs/qwen4_results.md` TC2)
Exact everywhere (T <= 8 numerics unchanged against stage 1). TMAX 16 kernels bitwise; load-time repack (`DGXI_TC_REPACK=1` dense / HC / lm_head, `=2` plus routed experts, 17.9 GiB, 250 ms load) approved and built mid-stage. Result: T = 1 decode -6.3 % tok/s (stage 1: -12.5 %), cycle level at 3 rows and 1.0 - 3.9 ms faster at 4 - 8 rows, c4 +13.5 % (+16.6 % with the 16-row BR budget), `bench_quick` -0.6 .. -4.8 %. Recommendation: not default for single-user traffic; use TC + repack 2 (+ BR) for 3+ concurrent agents. Stage-2 aim of +33 % at c4 K = 2 not reached (+16.6 %).
