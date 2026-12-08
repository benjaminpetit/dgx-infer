# Plan PLD2: prompt-lookup drafting for SAMPLED requests drafted by the MTP (Qwen4 engine, `csrc/engine_q4m`)

Date 2026-12-08. Author: Claude Opus 5.5 (planning agent). CPU only: no GPU window, no box access, no code changed. Repo `main` at 678ef8d; PLD1 read from branch `worktree-agent-ae25f049aaeffe79c` (committed d879670 plus the uncommitted finishing edits in its worktree: `pld_release`, table sized `8 * (n + 4096)`, compose `DGXI_PLD=1`).

Owner decisions this plan builds on (2026-12-08):
* no per-request drafter switching;
* sampled requests run on the updated 1207 MTP (compose `DGXI_DF_SAMPLED=0`), temperature-0 requests run on DFlash (+ PLD1);
* the workload is Claude Code: tools, sampled T = 1 with top_k 20, contexts of 20 - 80K tokens, edit-heavy.

Background: `docs/qwen4_pld_study.md` (rule, exactness section 5), `docs/qwen4_pld_shadow.md` (step 0, measured on DFlash cycles), `docs/qwen4_results.md` "PLD1" (on the PLD1 branch), Q5 / M1 / K2 / SH2 / A3, `docs/qwen4_adaptive_plan.md` section 4, `docs/qwen4_mtp_k.md`.

## 0. Summary

1. **Mechanism.** At the top of `spec_cycle` (MTP solo cycle), run the PLD1 lookup (`PldLive::plan`, L >= 12, m <= 7, fp2 valve). On a hit:
   * copy the m PLD tokens into `SpecDev::draft` (one pinned H2D copy, stream-ordered);
   * run the **existing** MTP verify graph at T = 1 + m.
   
   Nothing new is needed after the verify. The MTP catch-up over the T rows, the first draft from row c - 1 and the chain arm are already inside the verify graph, so the next MTP draft is valid after any PLD cycle. The catch-up rows are part of the measured 2.3 ms per row.
2. **No new verify code for the default case (M1 off).** MTP drafts with M1 off are argmax, i.e. deterministic, and the sampled verify already applies the one-hot rule to them (`sample_rows` with `q == nullptr`: accept with p(d), residual p without d). PLD rows are just different deterministic drafts. The graph keys are the MTP keys `T + 32 sampled + 256 vb + 1024 M1 + 32768 screened` at T = 4..8. These keys exist but auto-K never uses them in practice, so the warm-up has to capture them per slot.
3. **Cost.** A PLD cycle on the MTP costs 17.8 + 0.57 + 7 × 2.3 + 1.4 ≈ **35.9 ms at m = 7** (128 context; 38.0 at 15K, 42.9 at 50K). It emits **a + 1 ≈ 6.6 tokens** on the edit class (sampled shadow: mean a = 5.61 at L >= 12), about **174 tok/s inside copy spans**. The MTP K = 2 cycle (2.25 tok in 25.8 - 29 ms) gives about 84 tok/s.
   * Skipping the chain step in PLD cycles saves only about 0.4 ms net per PLD cycle, because the next MTP cycle then has a single draft. **Keep the chain** (no new graph variant). Section 1.3.
4. **Exactness.** Section 2.
   * With M1 off, all drafts (MTP and PLD) are functions of the committed history. Any choice rule that uses the history, the request parameters, C2 state and MTP's own (deterministic) drafts keeps C1 - C3.
   * No draft uniforms exist, so Lemma 2 is trivially satisfied.
   * With M1 on, PLD needs a one-hot verify bit and a history-only choice. Stage 1 does not build this: PLD stays off for M1-on sequences (this covers the `DGXI_DF_SAMPLED=1` hand-off case).
5. **Expected gain (re-computed from the shadow's sampled aggregates with the MTP cost model, section 3).** Midpoints, with the full range in brackets:

   | traffic | gain |
   |---|---|
   | edit-heavy sampled agent set | **about +9 % (+5 .. +11 %)**: edit / write arguments about +14 %, other tool arguments about +20 %, prose about +1 %, thinking about +0.3 % |
   | thinking on | about +4.5 % (+2.5 .. +7 %) |
   | thinking off | about +13 % |
   | `bench_realistic` | about +0.5 % |

   That is the same order as the DFlash shadow estimate (+8.3 %). The MTP baseline is slower, but a PLD cycle on the MTP is also dearer (2.3 ms per row against 1.6). Concurrency dilutes all of these figures, because batched cycles run without PLD.
6. **Threshold.** Keep **L >= 12** for the first build. The break-even against the MTP is lower than against DFlash: E[tokens per PLD cycle] > 3.2 at m = 7, against 3.7. L 8 - 10, an m(L) width table and class-conditional thresholds (all history functions, so exact) are chosen from the MTP shadow data of stage P2.0.
7. **Greedy PLD on the MTP** covers greedy-with-penalties, sequences handed off from DFlash, and `--drafter mtp` deployments. It costs nothing extra (same code path; exact by Q5 G1) but is **low priority**: temperature-0 traffic runs on DFlash + PLD1.
8. **Stages:**
   * P2.0: MTP shadow + cost microbench, 0.5 - 1 d, 2 windows;
   * P2.1: engine, 1.5 d;
   * P2.2: synthetic seam with negative controls, 1 d;
   * P2.3: exactness gates, e2e N >= 3000, 1 d, about 3 windows;
   * P2.4: speed gates, 1 d, about 3 - 4 windows;
   * optional P2.5: M1-on support, agreement rule, m(L), 1 - 2 d.
   
   **Total about 5 days, 8 - 10 GPU windows.** Kill criteria are in section 6.

## 1. How a PLD cycle works for an MTP request

### 1.1 Today's MTP cycle (Q5, `spec.cpp` `spec_cycle` / `spec_launch_verify` / `spec_launch_chain`)

Host: one verify graph (key `T + 32 sampled + vb + 1024 M1`, SH2 bit 15), then Kt - 1 chain graphs (key `100 + vb + 1024 M1`), one `SpecDev` D2H copy, **one sync**, auto-K for K_next, `T_next = 1 + gate_n(...)`.

Inside the verify graph, in order:
1. T rows [pending, d_1 .. d_{T-1}] through 40 layers, final mixer, lm_head (screened);
2. accept: greedy `spec_accept`, or sampled `sample_rows` + `spec_accept_samp`;
3. GDN replay of the committed rows;
4. commit;
5. **MTP catch-up over the T rows** (`mtp_catch_ctl` + `spec_launch_mtp_rows(T, ...)`; rows at or beyond the committed count c are harmless, their MTP KV is rewritten by the next catch-up);
6. `select_row` of row c - 1, then the drafter lm_head over the draft vocabulary and `draft_pick` (M1 off) or `draft_sample` (M1 on) → d'_1, `n_prod = 1`;
7. `mtp_chain_arm`.

The chain graphs then add d'_2 .. d'_K (`n_prod = K`).

**The chain steps of cycle j produce the drafts of cycle j + 1.** They are launched before cycle j's outcome is known, because the host sees the emitted tokens only after the sync.

### 1.2 PLD cycle (new, host only)

After the previous cycle's sync (the history is known) and before the launch:

```
pm = S.pld ? S.pld->plan(cfg, pd) : 0              // L >= minlen (12), m <= maxm (7), fp2 valve; PLD1's PldLive unchanged
if (pm > 0 && pld2_allowed(S)) {                   // allowed: !spec_m1_on(S) (section 2.4), solo cycle
  memcpy(hpld, pd, 4 * pm); cudaMemcpyAsync(&S.dev->draft[0], hpld, 4 * pm, H2D, f.s);   // stream-ordered after the previous graph
  T = 1 + pm;                                      // instead of S.T_next
}
spec_run_graph(T + 32 sampled + vb + 1024 m1 [+ 512 if M1 on, P2.5 only], ...)   // the existing key family
// chain: unchanged (Kt - 1 steps from S.K_next): they extend the first draft d'_1 that the verify graph produced from row c - 1
... sync ...
S.pld->commit(out, n, pm);                          // history + fp2 streak + counters
if (pm > 0) subtract this cycle's acc_pos / try_pos increments from the auto-K estimate (1.4)
```

* **The catch-up is free in the sense asked.** The verify graph already runs the MTP layer on all T rows and drafts from row c - 1 = the last committed row, whatever drafts were verified. So after a PLD cycle the next MTP draft is exactly what it would be after an MTP cycle that committed the same c tokens. Bitwise: the MTP KV of rows < c is computed from the main model's pre-mixer states of those rows, which are bitwise the T = 1 values (Q5 G1).
  * The cost is the catch-up of T = 8 rows instead of 3. It is included in the fitted "row" constant (2.3 ms = one verify row + one catch-up row; `docs/qwen4_mtp_k.md` 1). It must be confirmed at T = 5..8 in P2.0, because the fit used K <= 5, i.e. T <= 6.
* **`SpecDev::n_prod` / `draft`:** `spec_prep` builds the rows from `draft[0..T-2]`. `n_prod` is only read by the host (`navail`) and by the chain control. Overwriting `draft[0..m)` is therefore all the device needs, exactly as in PLD1 (`df_cycle`).
* **PLE late staging (deployment layout, n-gram table on disk):** stage this cycle's rows from the drafts it really consumes, i.e. PLD1's `lastp` copy with `pd` patched into `draft`, passed to `ple_spec_stage`. The early-issued rows for d'_1 .. are for tokens the PLD cycle does not consume. PLD1 shows that the staging path tolerates this for DFlash; P2.3 checks `ple_consume_check` and `S.fatal` = 0 in the deployment-layout HTTP runs.
* **First cycle after the prefill.** `pf_finish` builds the index from the prompt tokens (PLD1 code, condition widened, 5.4). The first cycle can be PLD at T = 8, whereas MTP's first cycle is T = 2 (only d'_1 exists). This helps continuation-style requests.

### 1.3 Cost of a PLD cycle on the MTP, and the chain question

Constants from `docs/qwen4_mtp_k.md` (1207 MTP, after K1 / K2 / SH2), all in ms:
* base 17.6, sampled +0.2;
* lm = 4.35 × 32768 / 248320 = 0.574;
* row 2.3, chain 0.83;
* context terms +0.035 ms per 1K tokens on the base and +0.015 per 1K per row.

| cycle | 128 context | 15K | 50K |
|---|---:|---:|---:|
| MTP K = 2: 17.8 + lm + 2 (2.3 + 0.83 + lm) | **25.8** (measured 24.8 sampled) | 26.7 | 29.0 (80 tok/s measured at 23 - 77K agent turns, 2.24 tok / cycle) |
| PLD m = 7 (T = 8), chain kept (K_next - 1 = 1 step): 17.8 + lm + 7 × 2.3 + 1 × 1.40 | **35.9** | 38.0 | 42.9 |
| the same, chain skipped | 34.5 | 36.6 | 41.5 |
| PLD m = 3 (T = 4), chain kept | 26.7 | 27.9 | 30.5 |

* The brief's "about 34 ms" leaves out the drafter lm_head of the first draft (0.57 ms), the chain step (1.4 ms) and the sampled term (0.2 ms).
* Extrapolating the fixed-K fit to K = 7 (T = 8 with 6 chain steps: 43.5 ms sampled at 128 context) and taking away 5 chain steps gives 36.5 ms. That is consistent with the table.
* **P2.0 measures T = 2..8 directly** (`q4m_mtpk_bench.py` with fixed K = 1..7 at 128 / 16K / 48K / 80K context, chain cost from the `spec_profile` per-stage split). QSA attention runs row by row; Q5 measured 5 ms at T = 8 and 8K before the later kernel work, so the long-context per-row cost is the main unknown.

**Skipping the chain steps in PLD cycles.** Which chain steps does this concern?
* The chain of cycle j - 1, which produced the drafts that a PLD cycle j discards, is sunk. Avoiding it would need to know before launching j - 1 that j will be PLD.
* What can be skipped is the chain at the end of the PLD cycle j. It produces drafts for j + 1, and they are wasted if j + 1 is PLD again (the analogue of PLD1's query skip).

Net effect, with K = 2 (auto-K's choice almost everywhere), so one chain step of 1.40 ms:
* **Skip, then the next MTP cycle runs at K = 1** (only d'_1 exists, `navail = min(n_prod, K_next)` already handles this). The K = 1 cycle emits 1.74 tokens in 22.1 ms against 2.25 in 25.8 ms, a loss of about 2.1 ms.
  * With PLD → non-PLD transitions after about 40 % of PLD cycles (PLD1 greedy measured 38 % flushes; sampled will be somewhat higher), the net saving is about 1.40 - 0.45 × 2.1 ≈ **0.45 ms per PLD cycle**. That is +0.3 % overall in the model (section 3: +11.4 % instead of +10.9 %).
* **Skip, then flush the chain as its own graph + one sync** when the next cycle is MTP: about 1.40 - 0.45 × 1.8 ≈ 0.6 ms per PLD cycle.

**Decision: keep the chain** (no new graph kind, no flush, no extra sync). Revisit the skip variant only if P2.0 shows PLD runs longer than PLD1's (fewer transitions), or the chain step is dearer at long context than the fit says.

### 1.4 Auto-K must not learn from PLD cycles

* `accept_finish` adds to `acc_pos[i] / try_pos[i]` for every reached row. A T = 8 PLD cycle accepted at 0.69 - 0.78 would push positions 1..7 far above MTP's 0.74 / 0.69 / 0.64. Auto-K would then pick K = 4 - 5 for the MTP cycles, which costs 3 - 5 % (`docs/qwen4_mtp_k.md` 2).
* Fix (host only): for a PLD cycle, add `d.acc_pos - before.acc_pos` and `d.try_pos - before.try_pos` to per-sequence offsets (`SpecCtx` / `SlotX`, swapped and moved like `pld`), and use `acc_pos - off` and `try_pos - off` in the auto-K loop. PLD cycles also leave `K_next` unchanged (the hysteresis sees only MTP cycles).
* Exactness: the offsets are counts of reached rows, so they are C2 state (allowed).
* Gate: the auto-K K distribution of the MTP cycles of a PLD-on run equals that of the PLD-off run within noise (P2.4).

### 1.5 PLD width

* m = min(7, available continuation), as in PLD1. 70 % of the L >= 12 hits reach the cap (TMAX = 8 rows; T > 8 is out of scope: every row buffer is `TMAX`).
* A per-L width table m(L), for example m = 3 for L 8 - 11, is a function of the history, so it is exact-safe. It is chosen in P2.0 from the dumps: the lookup's a is the LCP with the emitted text, so E[min(a, m')] for every m' <= 7 comes out of the same data.

## 2. Sampled exactness

### 2.1 The rule that verifies PLD rows is the one that already verifies MTP drafts

* With M1 off (`DGXI_SPEC_Q` unset, the default since M1.R), `spec_launch_verify` calls `sample_rows` with `sa.q = nullptr`. For each draft row t it computes `pacc[t] = p_t(d_t)` and `res[t]` = an inverse-CDF draw of p_t without d_t (uniform `Philox(seed, pos + t + 1, PH_RES)`), and `full` for the last row (`PH_FULL`). `spec_decide` accepts row t iff `Philox(seed, pos + t + 1, PH_ACC) < pacc[t]`.
* This is the deterministic-draft rule: q = δ(d), accept with p(d), residual norm(max(p - δ_d, 0)) = p without d. The PLD study (section 5) requires exactly this rule for PLD rows. **The MTP sampled path already runs it for every row, so a PLD cycle on the MTP uses the same kernels, the same graph and the same uniforms. Only the tokens in `draft[]` and the width T differ.**
* Greedy-with-penalties rows (temperature 0 + penalties, also on the MTP) use `pacc = (argmax == d)`. That is deterministic, so PLD is trivially exact there.
* Penalties: row i's counts include d_<i (`sample_rows` counts the drafts of the earlier rows). For PLD rows the d_<i are the copied tokens: the same code, gated end to end with the all-parameters prompt (P2.3).

### 2.2 Why choosing PLD or MTP per cycle keeps C1 - C3 (M1 off)

Setting (plan 4.2 with q_i = δ(d_i)):
* x = committed prefix through position P.
* S = C2 state: the fp2 streak, PLD counters, auto-K counts of reached MTP rows (with the PLD offsets of 1.4), and K_next.
* A cycle's proposal is (source, width n, drafts d_1..d_n) = Φ(x, S, a), where a is the request's parameters and the (exogenous) solo / batched scheduling.
* With M1 off:
  * MTP's drafts are `draft_pick` = argmax of the drafter's logits, which are a deterministic function of x (the MTP state is the catch-up over committed rows; prefill and restore are bitwise to cold by Q8b / S4);
  * PLD's drafts are a function of x (the lookup);
  * L, m and the fp2 streak are functions of x and of earlier PLD proposals, and those proposals are themselves functions of x.
  
  So Φ is σ(x, S, a)-measurable, and **no proposal involves any random draw**.
* **C1** (for every i, {n ≥ i} is a function of (x, S, d_<i) only):
  * In a PLD cycle n = m, fixed before any uniform is read.
  * In an MTP cycle n = `gate_n(conf, K)` as today; conf_k = max q_k of the drafter, a function of x.
  * The selection PLD / MTP is a function of x and S. The study's "at most q_1 as a whole" is satisfied trivially: with M1 off, q_1 = δ(d'_1) is itself a function of x.
  * **Consequence: with M1 off even a rule that uses MTP's drafts** (for example "PLD iff pld_1 == d'_1, or L >= 12") is exact, because d'_1 carries no randomness. The study's negative control "choose PLD iff pld_1 == d_1" applies only to drafts drawn from q (DFlash sampled, M1 on). In the seam (2.5) the same rule is a positive control with M1 off and a negative control with M1 on.
* **C2:** the state S at the start of a cycle is a function of the emitted tokens and of reached rows only.
  * The fp2 streak and the PLD counters are history functions (the PLD accepted count is the LCP of a history-determined proposal with the emitted tokens).
  * The auto-K counts are reached-row counts.
  * Not allowed, and not used: measured cycle times, n or T beyond the stop row, verifier uniforms.
* **C3** (the verifier is told the proposal's law): q = δ for every row of every cycle (M1 off), and the verifier does not read `qtok`.
* **Lemma 1** (one cycle, q = δ(d)): on the event that d_<i were accepted and n ≥ i (which is in F_{i-1} by C1), the token at step i has law p_i(d)·δ_d + (1 - p_i(d))·p_i(v)/(1 - p_i(d)) on v ≠ d, which equals p_i. On n = i - 1 the bonus is drawn from p_i. By induction, the cycle is autoregressive sampling from p.
* **Lemma 2** (fresh uniforms across cycles):
  * With M1 off there are no draft uniforms at all (purpose 3 is unused).
  * Every uniform is a verifier uniform keyed by (position, purpose 0/1/2). The emitted tokens and the next start P' depend only on uniforms at positions ≤ P'. `sample_rows` computes `res` / `full` for unreached rows too, but nothing reads them.
  * So P' is a stopping time, and the uniforms at positions > P' are independent of the history: fresh for the next cycle, whatever its source and width.
* **Theorem:** a sampled MTP request with PLD cycles (M1 off) emits a sequence with the law of non-speculative sampling, for any choice rule Φ(x, S, a).
  * Same seed + same configuration gives the same stream.
  * PLD on / off, or a different minlen / maxm, gives a different, equally distributed stream (as a different K does today; the solo / batched schedule already does this).

### 2.3 What the rule must still not do (even with M1 off)

* **Read a verifier uniform or anything computed from one** before the cycle that uses it. Example: "PLD next cycle iff `pacc`/uniform of an unreached row looked good"; the next cycle's V_1 is exactly that uniform.
* **Read p_i(d_i) of a row it is still deciding to include.** p is only known after the verify, so this is impossible in the engine, but the seam can express it (negative control N4).
* **Read the measured cycle ms.** It depends on T, which is harmless for exactness with deterministic drafts but is not a history function; keep it out by C2 hygiene, as in A3.

### 2.4 Interaction with M1 (q-drawn MTP drafts) if it is ever turned on

M1 is default off and stays off in the deployment. It becomes on per sequence when a sampled **DFlash** sequence is handed to the MTP in a batched cycle (`spec_cycle_batch`: `o.q_draft = true`), which can only happen with `DGXI_DF_SAMPLED=1`.

**Stage 1 rule: PLD is off for any sequence with `spec_m1_on(S)`** (one condition in `pld2_allowed`). A gate checks that hand-off sequences never run a PLD cycle (counter `pld_cyc` = 0).

If M1-on support is wanted later (optional P2.5):
* **C3:** the PLD cycle's verify must run with `sa.q = nullptr` (one-hot) while the draft production of the same graph stays M1 (`draft_sample` writes `qtok[0]` for d'_1 and the chain keeps writing its rows). Otherwise the next MTP cycle would verify a q-drawn draft against a stale q row.
  * That is a new verify key bit: **+512** (unused by every MTP solo key: verify keys ≤ 8 + 32 + 256 + 1024 = 1320 and chain keys 100 / 356 / 1124 / 1380 never set bit 9; DFlash keys are ≥ 4096).
  * Plus a `pld` argument to `spec_launch_verify` that nulls `sa.q`.
* **C1:** the choice may use conf[0] = max q_1 (a function of x) but **not d'_1, d'_2 or q_1(d'_1)**. The agreement rule of 2.2 becomes the study's counterexample.
* **Lemma 2:** the discarded d'_1, d'_2 of a cycle that turns out to be PLD used `Philox(seed, P' + 1 / P' + 2, PH_DRAFT)`. A later MTP draft at one of those positions reuses that uniform against a different q. This is fresh in the A3 sense, because the discarded draws influenced nothing in the history (the choice is history-only and the PLD rows never read them). This is the A3 argument unchanged.
* Gates: N1 and N2 of 2.5 must fail, and P3 must pass.

### 2.5 Synthetic distribution seam (A3-style), production decision kernels

Extend `spec_accept_test_kernel` (`spec_sample.cu`, production `spec_decide` + `cdf_pick` + Philox; 2-cycle trials, the second cycle starting at the first's commit position so that position-keyed uniforms are reused) into `pld_mtp_test_kernel`:
* Inputs:
  * fixed target rows p[pos][V] (synthetic, L positions, V = 50 .. 1000; peaked, flat, sparse, top_k-masked rows);
  * an "MTP" proposal table `dM[last emitted token][pos]` (deterministic, history-dependent through the last emitted token);
  * a "PLD" proposal table `dP[last emitted token][pos]` with a history-dependent width `mP[last emitted token]`;
  * a rule id.
* **3 cycles per trial and outputs h1, h2, h3:** the first token, the token pair, and the third token on trials where cycle 2 started at position 1 or 2 (the statistic that sees cycle 2's choice). Also the accepted-count histogram of cycle 1, and the per-cycle source histogram (which proves that the rule actually switched).
* The M1-on variants reuse `m1_test` (production `draft_sample_kernel` + `sample_rows_kernel` + `spec_accept_samp`, 8 lanes) with q-drawn MTP drafts.
* Exact reference: the target rows do not depend on the prefix in the synthetic setup, so the exact law is the product of the p rows. Limits as in M1 / A3: chi-square p > 1e-3 with Holm at α = 0.01 per family, TV ≤ 4/√N, N = 400,000 trials per case.

| family | rule | expected |
|---|---|---|
| **P1** | history-only choice (PLD iff the last emitted token is in a set H; width mP from the history), M1 off | pass |
| **P2** | agreement rule "PLD iff dP_1 == dM_1" with deterministic dM (M1 off) | **pass** (2.2: deterministic drafts) |
| P3 (P2.5 only) | history-only choice, M1 on, PLD rows one-hot | pass |
| **N1** | agreement rule with dM_1 ~ q (M1 on) | **must FAIL** (C1, counterexample (i)) |
| **N2** | PLD rows verified with the stale q row of the discarded MTP draft (min(1, p/q), residual max(p - q, 0)) | **must FAIL** (C3) |
| **N3** | cycle 2 is PLD iff the verifier uniform `Philox(P' + 1, PH_ACC)` < 0.5 (an unreached-row uniform of cycle 1 = cycle 2's V_1) | **must FAIL** (C2 / Lemma 2 leak) |
| **N4** | include PLD row i iff its own V_i < p_i(dP_i) (peeking at acceptance) | **must FAIL** (C1) |

* If a negative control passes at N = 400,000, raise N (`negscan`, as in A3) and record its measured power. A negative control that cannot be detected means the test lacks power for that failure mode. It does not license the rule.
* N2 and N4 are the controls for the two ways an implementation could actually go wrong: a stale q, and a width that peeks at acceptance. N1 and N3 police the choice rule.
* **The seam tests the rule class and the production decision kernel.** The host selection code in `spec_cycle` is tested end to end (2.6) with an aggressive configuration that makes it switch constantly.

### 2.6 End-to-end distribution gate (engine, `q4m_m1_gates.py`-style)

PLD2 on vs non-speculative `samp_token` on the T = 1 fast logits:
* **N = 3000 per arm, disjoint seed ranges per arm**;
* the first 6 tokens, plus pairs (t, t + 1) for t = 0..5, so that pairs straddle cycle boundaries, including PLD → MTP and MTP → PLD transitions;
* Holm α = 0.01 per family, TV ≤ 4/√N.

Prompts and settings:
1. **copy_t1:** a file in the prompt + "repeat it with X renamed", ending on a 15-token suffix of the file, so that the first cycle hits L ≥ 12 and PLD runs at T = 8 from token 0. T 1.0, top_k 20, top_p 0.95 (the Claude Code setting; screened head).
2. **copy_t1, minlen 3, fp2 off** (PLD fires on almost every 3-gram: many false positives, all widths T = 2..8, frequent transitions).
3. **chat1, minlen 3** (PLD on ordinary text).
4. **all-parameters prompt** with copy content: T 1.3, top_p 0.95, min_p 0.01, presence / frequency 0.8, repetition 1.1; minlen 3 (penalties over copied d_<i).
5. code2, T 0.7, top_p 0.9, minlen 12.

Plus:
* **greedy-with-penalties** (temperature 0 + repetition 1.1, minlen 3): bitwise equal to non-speculative, as Q5 G5 does.
* **Seeds:** same seed twice identical, graph == eager, PLD2 on identical to itself across runs, different seeds differ.
* **Count check:** the number of PLD cycles and transitions per arm is logged and must be > 0 in every arm. An arm where PLD never fired proves nothing.

## 3. Expected gain for Claude-Code-like traffic

### 3.1 Method (CPU, from the shadow's published aggregates; the box dumps were not read)

The shadow measured DFlash cycle starts. Per class it gives the token count, the L >= 12 hit cycles, DFlash tokens per cycle at hit / no hit, and the mean accepted run a and P(a = m) at L >= 12. For sampled requests these are the real one-hot acceptance distribution: the emitted sample matches a copied draft with probability p(d), so no beta is needed.

Model per class:
* PLD token share s = 0.93 × hit cycles × DFlash tokens at hit / class tokens. The factor 0.93 calibrates to the shadow walk's 19.7 % overall.
* A PLD cycle emits E_P = mean a + 1 at cost C_P(m = 7).
* Every other token runs at the MTP rate τ_M / C_M, with τ_M = 2.25 tokens per K = 2 cycle from the measured conditional acceptance 0.74 / 0.69 (`docs/qwen4_mtp_k.md` 1).
* Gain = (s / r_M + (1 - s) / r_M) / (s / r_P + (1 - s) / r_M) - 1.
* Context 15K for the edit set (2 - 29K prompts, multi-turn) and 2K for `bench_realistic`.

**Check of the model.** The same formula with the DFlash cost model of the study/shadow reproduces the shadow's DFlash numbers to within 1 - 3 points, but higher:

| | model | shadow |
|---|---:|---:|
| all | +10.2 % | +8.3 % |
| thinking on | +7.8 % | +4.9 % |
| thinking off | +12.2 % | +11.4 % |
| edit | +17.0 % | +13.8 % |
| other tool | +31.8 % | +32.5 % |

The model is optimistic by a factor of about 0.81 overall (0.63 with thinking on, 0.93 with thinking off): truncation of a at turn ends, and local DFlash variation that the walk captures. The MTP numbers below are given raw and **calibrated with the same per-mix factor**. Script: `/private/tmp/claude-501/s/635195049867/scratchpad/est/est.py` (scratchpad, not in the repo; formula and inputs as above).

### 3.2 Results (sampled; gain of MTP + PLD (L >= 12, m <= 7, chain kept) over MTP alone)

| class (edit-heavy set, sampled, think on + off) | PLD token share | E_P | PLD tok/s in span | MTP tok/s | gain, model | gain, calibrated | DFlash + PLD (shadow) for comparison |
|---|---:|---:|---:|---:|---:|---:|---:|
| Edit / Write arguments | 28.8 % | 6.61 | 174 | 84 | +17.5 % | **about +14 %** | +13.8 % |
| other tool calls | 33.5 % | 6.54 | 172 | 84 | +20.7 % | about +20 % | +32.5 % |
| prose | 5.0 % | 4.66 | 123 | 84 | +1.6 % | about +1 % | +0.1 % |
| thinking | 1.9 % | 3.89 | 102 | 84 | +0.3 % | about +0.3 % | -0.1 % |
| **all (token-weighted)** | | | | 84.1 → 93.3 | +10.9 % | **about +9 %** | +8.3 % |
| thinking on only | | | | | +7.0 % | **about +4.5 %** | +4.9 % |
| thinking off only | | | | | +14.1 % | **about +13 %** | +11.4 % |
| `bench_realistic` (thinking on, short tool calls; other tools 7.5 % share) | | | | 86.8 → 87.3 | +0.6 % | **about +0.5 %** | +0.7 % |

Sensitivity (all classes, model, edit set):

| parameter | values tested | gain |
|---|---|---|
| row cost | 2.0 / 2.8 ms | +11.3 / +10.3 % |
| MTP tok / cycle | 2.45 (code-like) | +9.9 % |
| **corr scenario: MTP copies well inside copy spans** (2.8 tok / cycle there) | | **+6.6 %** (thinking on +4.1 %) |
| chain skipped | | +11.4 % |
| context | 50K | +10.4 % (row 2.8 at 50K: +9.9 %) |

The midpoint of the calibrated indep and corr estimates is about +7 - 9 %, with a range of **+5 .. +11 % on edit-heavy sampled work**.

What this means:
* **Per class, the MTP gain is about the same as DFlash's.** Inside a copy span PLD doubles the MTP rate (174 against 84 tok/s), against 1.4 - 1.7x for DFlash. But the PLD cycle on the MTP is dearer: 36 - 43 ms, because an MTP verify row costs 2.3 ms including its catch-up row, against DFlash's 1.6.
* **The owner's drafter decision is unaffected.** Both drafters gain about the same share, so MTP's +9 - 13 % lead on agent turns (`docs/qwen4_mtp_k.md` 5) carries over to MTP + PLD against DFlash + PLD.
* **Claude Code specifics that lower the number:**
  * Thinking: Qwen's thinking tokens get 0.
  * Short tool calls (Read / Grep / Bash) give about +3 - 4 % within their class, but the class is small.
  * **Concurrent subagents run batched cycles (K = 1), where PLD is off.** The gain applies to solo periods only. The server's batched-cycle counters give the solo fraction of the owner's traffic: measure it in P2.4 and scale the expectation by it.
* **Realistic expectation for the owner's mix: +3 .. +8 % on sampled agent turns, about +9 - 13 % on edit-dominated turns, about 0 on chat / thinking.**

### 3.3 Threshold L for sampled MTP requests

* **Break-even against the MTP:** a PLD cycle of width m pays if E[min(a, m)] + 1 > τ_M × C_P(m) / C_M. At m = 7 that is 2.25 × 38.0 / 26.7 = **3.2 tokens**; against sampled DFlash it was about 3.7. At m = 3 (T = 4) it is 2.35 tokens. At m = 2 (T = 3: the same rows and chain step as an MTP K = 2 cycle, so the same cost) PLD wins iff E[min(a, 2)] > MTP's 1.25 accepted drafts.
* **What the data say.**
  * Study, Claude streams, greedy: mean a is 3.05 at L 6 - 7 and 3.83 at L 8 - 11, so E_P = 4.05 / 4.83.
  * Shadow, sampled, DFlash: L8 adds +1.5 points overall over L12 (edit +16.5 against +13.8 %) but costs prose -0.5 % and thinking -0.7 %. Against the weaker MTP baseline those two classes should be closer to 0.
  * So **L 8 - 10 with a narrower m for 8 <= L < 12 is likely to add +1 - 2 points.**
* **Decision procedure (P2.0):** from the MTP shadow dumps, for L ∈ {6, 8, 10, 12, 16} and m ∈ {2..7} per L bucket, compute per-class gains with the measured MTP cycle costs. Pick the rule that maximises the edit-set gain subject to no class below -1 % in either thinking mode. Only then may it differ from 12 / 7.
* Allowed refinements, all functions of the history:
  * a class-conditional threshold (inside `<tool_call>` vs inside `<think>`; the shadow's marker classifier);
  * an m(L) table;
  * the fp2 valve.
  
  With M1 off, the MTP agreement rule (2.2) is also allowed: "PLD at L >= 6 when pld_1 == d'_1". It needs one more shadow field (MTP's d'_1 at the cycle start, a host value) to evaluate. Optional, and forbidden with M1 on.

## 4. Greedy PLD on the MTP

* Greedy (temperature 0) requests run on DFlash, and PLD1 covers them. Greedy MTP cycles occur only in three cases:
  1. temperature 0 **with penalties**: S3 keeps it on MTP, and its rows are sampled-path rows with a deterministic pacc;
  2. greedy DFlash sequences after a **batched hand-off** (PLD1: "simply stops using it");
  3. deployments with `--drafter mtp`.
* The PLD2 hook in `spec_cycle` serves all three with no extra code: one condition, `S.pld` exists. Exactness is Q5 G1 / G3: the verify rows are bitwise T = 1 for any drafts.
* **Low priority:** no speed target, and it is enabled with the same switch. One gate (Q5 G3 with PLD2 on, `generate_spec` MTP == `generate_fast`, 105 runs) covers it, plus greedy-with-penalties bitwise in 2.6.
* For case 2 the PldLive of the greedy DFlash request simply continues: it is already built by PLD1 and is updated by every cycle type (5.3).

## 5. Engine integration details

### 5.1 Graph keys and warm-up

* **MTP solo verify key:** `T + 32 sampled + 256 vb (short sequence < 64K) + 1024 M1 + 32768 screened (SH2)`. **Chain key:** `100 + vb + 1024 M1`.
  * PLD2 with M1 off **adds no key family**. It uses T = 4..8 keys that exist in principle (K up to 7) but are not captured per slot today: the server warm-up runs K = 1..7 only on the default slot, and per slot only auto-K (T = 2, 3).
  * P2.5 (M1 on) would add bit 512.
* **Warm-up (`server/engine_q4m.py` `_warmup`)**, when PLD2 is on:
  * add a seam `spec_pld_force(m)`, the MTP analogue of PLD1's `df_pld_force`: the next solo MTP cycle uses m junk drafts (= the pending token; the target verifies, so the output stays exact);
  * capture, per slot, T = 2..8 sampled with top_k 20 (screened) and top_k 0 (unscreened); greedy-with-penalties shares the sampled screened keys;
  * optionally greedy MTP T = 2..8 per slot (section 4).
  
  That is about 10 - 15 more graphs per slot. Expect **+10 - 15 s of server start** (PLD1 measured +17 s for its DFlash keys), to be measured.
* **Long-sequence variants (vb = 0, positions >= 64K)** are captured lazily today for every key. With PLD, about 10 more keys per slot can be captured mid-request at 64K+, each a one-time capture stall. Claude Code contexts reach 80K, so measure the stall in P2.4 (`DGXI_GRAPH_LOG`). If it is above about 100 ms per key, add a long warm-up (a 64K+ junk prompt per slot is expensive, so only if needed).

### 5.2 Batched cycles

* **PLD is off in batched cycles** (`spec_cycle_batch`: K = 1, T = 2 per sequence, 8 rows in total). A sequence that drops into a batched cycle runs MTP K = 1 there.
* **Its PldLive must still see the tokens:** add `x.pld->commit(o, size, 0)` per slot in `spec_cycle_batch`. Otherwise the history and the index desynchronise, and the next solo cycle would propose from a stale suffix. That is still exact (the target verifies), but useless.
* `x.K_next = 2, x.T_next = 2` after a batched cycle is unchanged. The auto-K offsets of 1.4 are not touched there.
* Scheduling (solo or batched) is exogenous to the request's uniforms, so it may influence the choice (C1 allows functions of x, S and independent exogenous state).
* Follow-up, not in scope: a batched verify where one sequence takes 1 + m rows. TMAX = 8 limits this to 2 sequences (T = 6 + 2).

### 5.3 One PldLive per request, updated by every cycle type

* Build condition in `pf_finish`:
  * (DFlash greedy and `DGXI_PLD`), as in PLD1; or
  * (not DFlash, i.e. an MTP sequence, and `DGXI_PLD2`), for sampled, greedy-with-penalties, or (optional) greedy MTP.
* It is updated in `df_cycle` (PLD1), `spec_cycle` and `spec_cycle_batch`, and is swapped or moved with the slot (`slot_swap` / `slot_move` already carry `pld`).
* `pld2_allowed(S)`: `S.pld && !spec_m1_on(S) && solo cycle && !S.done`.
* Env: `DGXI_PLD2=1` (default 0 in the build stage), with `DGXI_PLD2_MINLEN` / `_MAXM` / `_FP2` defaulting to PLD1's values. PLD1 and PLD2 thresholds are separate, because the break-evens differ (3.3).
* Counters: PLD1's `pld_cyc / acc / full / zero` in `spec_stats` and the request log line, plus `pld_trans` (PLD → MTP transitions).

### 5.4 Prefix cache

* The index is host data derived from tokens, rebuilt from the request's prompt tokens in `pf_finish` (PLD1 code), so a restored request gets the same index and makes the same decisions.
* The MTP state restored from a snapshot is bitwise the cold one (Q8b). So "restored == cold" holds for seeded sampled requests too: **gate: seeded sampled requests with PLD2, restored == cold token for token** (S4 serve-gate style, plus the HTTP q7 reuse case).
* **Index build cost** (CPU microbench of PLD1's `pld_live.hpp` on the Mac, -O2; the box's Grace cores are similar):

  | prompt tokens | build time |
  |---:|---:|
  | 8K | 0.25 ms |
  | 20K | 0.27 ms |
  | 50K | 0.7 ms |
  | 80K | **1.8 ms** |
  | 200K | 6.1 ms |

  plan + commit take 0.1 - 0.25 µs per cycle. That is negligible against a turn's prefill of new tokens. If the box shows more than 5 ms at 80K, build it on a helper thread from `pf_start`, overlapping the prefill.
* The table grows once after about 4,096 emitted tokens (load factor 0.5): a single few-ms rehash on the Runner thread. Acceptable; to avoid it, reserve for `max_new` instead of 4096.

### 5.5 Memory

* About 100 - 110 B per context token per request: the table of 8 × (n + 4096) entries × 12 B, plus 4 B of history and 8 B of prefix hash.
  * 80K context: about 9 MB;
  * 524K: about 60 MB;
  * 4 slots, worst case: about 240 MB of host memory.
* **Reuse PLD1's release-at-end** (`Engine::pld_release()` called from `Runner::finish_act`, uncommitted in the PLD1 worktree): the state lives only as long as its request, on every path including cancel and error (`pf_abort` resets it too).
* No device memory: one 8 × int32 pinned buffer (PLD1's `hpld`, or its MTP twin in `SpecCtx`).

## 6. Stages, gates, kill criteria, effort

Every GPU window goes through `tools/q4m_cuda/run_gpu_conc.sh` (flock, under 45 min), with `dgxi` :8000 untouched and HTTP on :8001. Limits are written at the top of the gate scripts before the first measurement and never changed afterwards.

### P2.0: MTP shadow + cost microbench (0.5 - 1 d, 2 windows; zero behaviour change)

* The shadow (`DGXI_PLD_SHADOW=1`, merged; it already records MTP and batched cycles, drafter 0 / 2) runs in the deployment layout with `DGXI_DF_SAMPLED=0`, i.e. sampled on the MTP, over three sets:
  1. the edit-heavy agent set (`pld_edit_tasks.py`, the sampled half, thinking on / off);
  2. `bench_realistic --reps 8`;
  3. **`q4m_agent_long.py`** (10 prompts of 23 - 77K tokens with tools, the closest proxy for Claude Code).
  
  Optional: one shadow field, MTP's d'_1 at the cycle start, for the agreement rule.
* Microbench: fixed-K MTP T = 2..8 (K = 1..7) sampled and greedy at 128 / 16K / 48K / 80K context, with the per-stage split (`spec_profile`), which gives the row, catch-up and chain costs.
* `pld_analyze.py`: add the MTP cost model and per-class gains for L ∈ {6, 8, 10, 12, 16} × m(L), using measured MTP tokens per cycle at the hit positions. This replaces the indep / corr assumption of section 3.
* **Gate to continue:**
  * edit-heavy sampled estimate >= +5 %, with no class below -1 % for the chosen rule;
  * long-agent set estimate >= +2 %.
* **Kill:** edit-heavy estimate < +3 %, or MTP's in-span tokens per cycle >= PLD's E_P - 1.5.

### P2.1: engine (1.5 d)

* `spec_cycle` hook (1.2), H2D drafts, PLE staging of the consumed drafts, auto-K offsets (1.4), `pld2_allowed` with the M1 guard, batched commit (5.2), build condition (5.3), counters, the `spec_pld_force` seam, warm-up (5.1), env switches.
* CPU: extend `pld_live_test.cpp` with the batched-commit sequence.

### P2.2: synthetic seam (1 d, part of a window)

The `pld_mtp_test_kernel` families P1, P2 and N1 - N4 (2.5). M1 variants N1 / N2 run through `m1_test`.

**Gate:** P1 and P2 pass, and **all four negative controls fail.** If one passes, report its power from `negscan` and keep the rule history-only by construction.

### P2.3: exactness gates (1 d, about 3 windows)

1. e2e N = 3000 per arm (2.6: 5 prompt / setting arms + greedy-penalties bitwise + seeds). About 460 s per arm, so 2 windows.
2. **Greedy unchanged**, with `DGXI_PLD2=1` in the environment:
   * Q5 G3 105 / 105 (MTP greedy, which also covers section 4);
   * `s2_gates exact` and `a2_gates exact` (the DFlash path, untouched by PLD2);
   * PLD1's `pld1_gates.py exact`;
   * SH2 greedy dumps against PLD2 off: 16 / 16.
3. Sampled paths without PLD cycles are bitwise unchanged:
   * `q4m_m1_gates --mode sampdump` with PLD2 on, but on prompts without any L >= 12 hit and `pld_cyc` = 0: 90 / 90 identical to off;
   * batched `q4m_conc_engine.py sampbatch` (always batched, so no PLD) 32 / 32;
   * M1-on hand-off sequences have `pld_cyc` = 0.
4. Prefix cache: seeded sampled restored == cold with PLD2; S4 serve gate.
5. 4-slot concurrency: joins, cancels, solo ↔ batched with PLD2 on (`q4m_conc_engine.py greedy` + a sampled smoke); history commit checked by the counters.
6. HTTP in the deployment layout (PLE on disk, 524K, 4 slots, `DGXI_DF_SAMPLED=0`, `DGXI_PLD2=1`): the edit-heavy sampled agent loop completes, tool calls parse, **0 staged-row check failures, 0 fatal**; recipe `gate_quality.py` >= the PLD2-off result (36 / 38 class); tool-eval-bench (temperature 0) identical to PLD2 off.

**Kill:** any distribution failure without a found and fixed cause keeps PLD2 off. PLD1 is unaffected either way.

### P2.4: speed gates (1 d, 3 - 4 windows, ABBA)

Sampled streams differ between the arms, so compare pooled decode tok/s over many requests, not trajectory wall times.

1. **Edit-heavy sampled set** (`pld_edit_tasks.py`, sampled, think on / off), PLD2 on against off, two ABBA window pairs:
   * pooled decode tok/s **>= +5 %** (expected about +9 %);
   * **per class no class below -1 %**: per-cycle engine ms + class at the cycle start, from the live dump (`DGXI_PLD_DUMP` with one new field, cycle ms).
2. **`q4m_agent_long.py`** (23 - 77K, tools, thinking, T 1.0 top_k 20): >= 0 %, expected +2 - 5 %. Also record the solo / batched cycle fraction.
3. **`bench_realistic --reps 8`**: >= -1 % (expected +0.5 %).
4. **`bench_quick` t1 rows** (prose / code / image, sampled on the MTP): within ±1 %, and the t0 rows unchanged.
5. Engine bench, sampled, 10 seeds:
   * the copy prompts of PLD1 >= +15 %;
   * the 13 strata / A1 prompts: pooled >= -0.5 % and none below -1 % (per-prompt noise of sampled MTP is ±6 %, so judge the pooled number).
6. Auto-K K distribution of the MTP cycles: PLD on against off within noise (1.4); server start time; lazy long-key capture stalls (5.1).

**Kill / rollback:**
* if gate 1 is below +3 %, do not enable by default;
* if a class or a recipe row is below -1 % beyond noise and raising L to 16 does not fix it, stop.

### Optional P2.5 (1 - 2 d)

Pick by P2.0 / P2.4 data:
* the m(L) table and a class-conditional threshold;
* the agreement rule (M1 off only, with an explicit guard);
* the chain-skip variant;
* M1-on support (key bit 512, controls N1 / N2, P3).

### Effort

| stage | effort |
|---|---|
| P2.0 | 0.5 - 1 d |
| P2.1 | 1.5 d |
| P2.2 | 1 d |
| P2.3 | 1 d |
| P2.4 | 1 d |
| **total** | **about 5 d, 8 - 10 GPU windows** (+1 - 2 d optional) |

The largest schedule risk is the shared GPU queue, not the code: PLD2 with M1 off touches no kernel and no graph family.

## 7. Risks and open points

* **T = 8 MTP verify at 50 - 80K context.** The context slope was fitted at T <= 6. Row-by-row QSA attention could make a T = 8 row dearer than 2.3 + 0.015 × ctx ms. P2.0 measures it, and the m(L) table absorbs it.
* **MTP inside copy spans.** If the MTP already copies well there (the corr scenario, 2.8 tokens per cycle), the gain drops to about +5 - 6 % on the edit set. P2.0 measures it directly.
* **Concurrency.** Claude Code's parallel subagents put sequences into batched cycles, where PLD does not run. The deployed gain scales with the solo fraction.
* **Auto-K pollution** if 1.4 is forgotten. It is not an exactness issue, but it would cost 3 - 5 % on MTP cycles. Gate 6 of P2.4 checks it.
* **PLE early staging** with drafts that the cycle does not consume (1.2): PLD1 shows that the mechanism copes. Verify with the staged-row counters in the deployment layout.
* **The study's T > 8 opportunity** (70 % of hits reach the cap) remains out of scope: TMAX = 8 is baked into every row buffer.
