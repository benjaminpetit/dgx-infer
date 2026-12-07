# Plan: adaptive speculation for the Qwen4 engine (`csrc/engine_q4m`, `server/`)

Date 2026-12-07. Author: Claude Opus 5.5 (planning agent). CPU only: no code changed, no GPU, no box container. Repo `main` at 79ec798.
Two questions: (a) choose the DFlash2 verify width T = n + 1 per cycle from the drafter's own confidence (today k is fixed per request, default 3);
(b) choose MTP or DFlash per request or per phase. Section 5 has a first offline measurement on the S1 dumps that was made for this plan.

**Owner rules applied throughout.**
* Greedy output stays bitwise equal to non-speculative decode. Any verify width keeps that, because the target verifies every row (Q5 G1 / G3).
* Sampled output stays distribution-exact. Section 4 proves which width rules keep standard per-token rejection exact and which do not.
* **Block verification is NOT used together with an adaptive width.** It is not implemented today (S3.6.1). If it is added, sampled requests that use it keep a fixed width per request until a proof for a data-dependent width exists (plan 3.4).
* No lossy change to the main model. The new code goes into `dflash_q4m.cpp` (the DFlash cycle) and a new host-side policy function. No verify, accept, commit or sampler kernel is edited.
* Concurrency above 4 slots is out of scope. DFlash runs only while a single request is alive (S2 / S4), so nothing here touches the batched path.

Sources (tags used below):
* **[S1]** `docs/qwen4_results.md` S1.2. [S2] S2.3 / S2.4. [S3] S3.3. [S4] S4.4 / S4.8. [K1] K1.4. [K2] K2.
* **[SH]** the speed-hunt sections SH.4 / SH.6. [Q5] Q5.3.
* **[P2]** `docs/qwen4_profile2.md`. [X] `docs/qwen4_exact_speedups.md` idea 1. [DP] `docs/qwen4_dflash_plan.md`. [CB] `docs/combined_bench.md`.

## 0. Summary

1. **A dropped DFlash row is free; an MTP row was not.** DFlash makes all its drafts in one parallel query pass, so verifying fewer of them saves a whole verify row (about 2.0 ms) and costs nothing. MTP's confidence gate only tied [SH.4 / SH.6] because a skipped chain step still cost 0.5 - 0.8 ms. Making more DFlash drafts costs 0.24 ms per extra query row [K1], plus 2.0 ms per extra verified row.
2. **The confidence signal is good.** On the S1 dumps (vLLM, greedy, 775 rounds at k = 3 and 631 at k = 7), take the prefix product of the walk's max-softmax over its 16 candidate scores. It predicts P(accepted ≥ i) well: buckets 0.2 - 0.3 / 0.3 - 0.4 / 0.5 - 0.7 / 0.9 - 1.0 accept 0.14 / 0.23 / 0.54 / 0.97. The break-even of a row at today's operating point is about 0.20, so a threshold τ ≈ 0.3 on the prefix product is the calibrated rule, and the simulator's optimum is also 0.3 - 0.35.
3. **Simulated greedy gain** (first-order replay of the S1 rounds, K1 cost model, section 5):
   * drop-only (query width kq = 3, T ∈ {2, 3, 4}): **+2.2 %**;
   * kq = 5, n ≤ 5: about +5.6 %;
   * **kq = 7, n ≤ 7, τ 0.3: +8.8 - 9.0 %** against fixed k = 3. Strata +10.3 %, p-set +7.4 %; τ tuned on one set and tested on the other: +7.1 / +10.3 %.
   * Discounted for simulator bias and the unknown cost of a 7-row query block on early positions: **+5 - 9 % greedy** (Strata 87.3 → about 92 - 95 tok/s; recipe code t0 101 → about 106 - 110).
4. **Sampled exactness holds under three conditions, proved in section 4.**
   * C1: whether draft i is verified may depend only on the context and on drafts 1..i-1. It may use q_i as a distribution, such as max q_i, but not the draft d_i itself, not q_i(d_i), and not later drafts.
   * C2: any state carried into the next cycle is a function of the emitted history and of the rows that were reached. This matters because the draft uniforms are keyed by position and reused across cycles.
   * C3: the verifier uses the q the draft was drawn from (true today).
   * A rule that uses the drawn draft's own q_i(d_i) is **not** exact. With p = q it over-weights high-q tokens by (2 - Z) (section 4.3). In greedy mode q_i(d_i) = max q_i, so the distinction does not matter there.
5. **Sampled gain** cannot be calibrated from greedy dumps. Estimate +2 - 7 % (central +4 %), to be replaced by the stage A1 sampled simulator. That simulator uses the dumped per-row acceptance probabilities min(1, p/q), so it is low-variance.
6. **CUDA graphs.**
   * The query pass runs inside the verify graph after the commit, so the next cycle's drafts and walk scores are in device memory before the one host sync the cycle already has. The host picks T for cycle n + 1 from them: no new sync and no kernel edit (one extra 0.5 KB D2H copy of the scores in the same sync).
   * The only structural change: the query width kq is decoupled from T (today `df_query(T - 1)`). The graph key becomes (T, kq): at most 7 graphs per mode. They should be warmed at start-up.
   * This conflicts with the host launch-ahead (P2 fix 4, +0.9 %). If launch-ahead is added later, the width choice moves to a device-side conditional switch node.
7. **(b) MTP or DFlash.**
   * Greedy is already decided: DFlash wins every class [CB].
   * Sampled: DFlash k = 3 leads on long context (+14 - 22 %) and code (+11 %), is level on prose / image, and is 2 - 5 % behind on agent turns (single runs). The adaptive width is expected to remove that gap.
   * So the plan is: do (a) first, then plug the repeated A-vs-C numbers (`docs/combined_bench_sampled.md`) into the decision table of section 9. Build per-request switching only for a class where MTP still leads by ≥ 3 % beyond 2 SE.
   * Per-phase switching in both directions (thinking prose ↔ code) needs both drafters' state kept warm. Bound: +3 - 5 % greedy. Effort L. Shelved unless the dumps show the gap.
8. **Stages:**
   * A0 offline calibration: done here, 0.25 d.
   * A1 dumps + exact greedy replay + sampled simulator: 1.5 d, 1 GPU window.
   * A2 greedy engine: 2 d.
   * A3 sampled with exactness gates and negative controls: 2 - 3 d.
   * B drafter choice: 1 d (+1 - 3 d contingent).
   * About 7 - 8 days in total. Kill points in section 10.

## 1. What exists today

**MTP (spec.cpp `spec_cycle`):**
* **auto-K** (`o.k <= 0`): maximises `E[tokens](K) / cycle(K)`, where `cycle(K) = 18.2 + lm + K (2.6 + 0.8 + lm)` [SH.4]. E is built from live per-position acceptance (`acc_pos` / `try_pos`, priors 0.82 / 0.55 / 0.45 / 0.40, weight 6), with 2 % hysteresis.
* **Verify gating:** `T_next = 1 + gate_n(conf, min(n_prod, K_next), tau)` keeps the leading drafts whose prefix product of `conf` is ≥ tau. `tau` defaults to 0 (off) and the server does not set it.
* **Chain skip:** the device flag `act` skips the GEMVs of a gated chain step. Measured in SH.6: a skipped step still costs about 0.5 ms, so the gate only tied with auto-K (79.8 vs 79.8) and was not kept.
* `conf` is the max softmax probability: `1/sum` greedy (`spec_misc.cu:268`) and max q in M1 sampled (`spec_sample.cu:1277`, `spec.hpp` comment "conf[k] (= max q)").

**DFlash (`dflash_q4m.cpp`):**
* `S.df_k = o.k > 0 ? min(o.k, 7) : 3`, fixed for the request. `T = k + 1`, and `df_launch_verify(T)` ends with `df_query(T - 1)`, so the query width equals the verify width minus 1.
* The walk kernels (`df_walk_kernel`, `df_walk_samp_kernel`) write `conf[s] = 1.0`, so no confidence reaches the host today.
* They do write the 16 realised scores per step (`D.scores`), the chosen candidate index (`D.widx`), the candidates (`D.cand_tok`, `D.cand_val`) and the draft tokens. Sampled mode also writes the q rows (`S.qtok`).
* One graph per key `4096 + T + vb + 2048·sampled + 65536·skip`. One host sync per cycle. The `SpecDev` copy lands on the host before the next launch.
* Server: `spec_k` is passed through, and `-1` (the MTP auto setting) maps to k = 3 for DFlash.

**Measured anchors:**

| item | value | source |
|---|---|---|
| DFlash greedy cycle, k = 3 (T = 4) / k = 7 (T = 8), 128 ctx | 29.16 / 37.73 ms | [K1] |
| verify per extra row | 2.04 ms (T 2 → 4), 1.96 (T 4 → 8); 1.88 in P2 | [Q10], [P2] |
| drafter query pass, kq = 3 / 7 | 2.97 / 3.92 ms (0.24 ms per extra query row) | [K1] |
| accept + replay + commit | 0.07 ms on a full accept, 0.65 on a partial accept | [P2] |
| host gap | 0.32 ms | [P2] |
| sampler (`sample_rows`) T = 4 / 8 | 0.21 / 0.28 ms (+0.02 ms per row) | [K2] |
| greedy acceptance, ours, k = 3 Strata | 0.771 / 0.535 / 0.344, 2.586 tok/round | [S2] |
| sampled acceptance, conversations, k = 3 | 0.785 / 0.578 / 0.424 | [S4.8] |
| DFlash greedy tok/s strata128 / 8k (k = 3) | 89.3 / 85.3 | [K1] |

## 2. Economics: tokens per row against cost per row

Cost model (greedy, 128 context, graph + PDL; calibrated on K1):

`C(T, kq) = 28.71 + r·(T - 4) + 0.24·(kq - 3) + A`

* r = 2.0 ms per row for T ≤ 4 and 1.9 above. At 8K / 32K a row costs the same within ±0.3 ms [P2 1].
* A = 0.07 ms when all verified drafts are accepted, 0.65 ms on a partial accept.
* Check: C(4, 3) = 29.16 at the k = 3 accept mix (K1: 29.16); C(8, 7) = 37.7 - 38.3 (K1: 37.73).
* Sampled adds about +0.8 ms per cycle (sampler after K2, q memset) and about +0.02 ms per row.

**Break-even of one row.** Verifying draft i adds π_i = P(d_1..d_i all accepted | features) tokens and costs r ms. The cycle's rate is R = E[tok] / C. Keep row i while π_i ≥ r·R*, where R* is the rate at the optimum.
* At R* ≈ 3.09 tok / 30.5 ms (the adaptive optimum of section 5), the threshold is π_i ≥ **0.20**.
* At today's fixed-k rate (2.6 tok / 29.2 ms) it is 0.18.
* The threshold rises when kernels get faster (smaller C, and so larger R*) and falls when r falls. Recalibrate after every verify-kernel change.

| width choice | expected tokens | ms | tok/s |
|---|---|---|---|
| fixed k = 3 (S1 k3 rounds, all 11 prompts) | 2.708 | 29.14 | 92.9 |
| fixed n = 1 / 2, kq = 3 | 1.775 / 2.332 | 24.9 / 27.0 | 71.3 / 86.2 |
| fixed n = 4 / 5 / 7, kq = 7 (k7 rounds) | 2.868 / 3.036 / 3.266 | 32.1 / 34.0 / 37.9 | 89.4 / 89.2 / 86.3 |
| adaptive τ 0.3, kq = 7, n ≤ 7 | 3.092 | 30.53 (4.27 rows) | **101.3** |

Absolute tok/s here use vLLM's acceptance with our cost model. Only the ratios carry over (section 8).

## 3. Policy options

### 3.1 Features available for free (all already in device memory after the query pass)

Per draft step s = 1..kq:
* **f1** max softmax of the 16 realised walk scores, `1 / Σ exp(sc - max)` at temperature 1 (greedy). In sampled mode the analogue is max q_s after the request's temperature / min_p / top_k / top_p inside the 16 candidates.
* **f2** the prefix product `P_s = Π_{j≤s} f1_j`.
* **f3** margin top1 - top2 of the realised scores.
* **f4** max softmax of the 16 unary candidate values `cand_val[s]`. They come from the head over the query row's hidden state, which does not depend on the drafts because the query block is computed in parallel. So f4 is a function of the context only.
* **f5** the realised q of the draft, q_s(d_s) (sampled only; in greedy f5 = f1).
* **f6** the chosen candidate index (0 = the unary top-1).

The S1 dumps show f2 alone is well calibrated (section 5). f3 / f4 are candidates for a second feature in A1.

### 3.2 Width rules

* **P0 drop-only.** kq = 3 (unchanged drafter), n = max{s ≤ 3 : P_s ≥ τ}, n ≥ 1. It needs two new graphs, T = 2 and T = 3 with kq = 3. Today's T = 2 / 3 graphs draft only 1 / 2 rows (`df_query(T - 1)`), so they cannot be reused (7.1). Gain +2.2 %, the lowest-risk first step.
* **P1 extend.** kq = kmax (5 or 7) fixed per request, n = max{s ≤ kmax : P_s ≥ τ}. Gain +5.6 % (kmax 5) / +8.8 - 9.0 % (kmax 7).
* **P2 rate-optimal.** n = argmax_n (1 + Σ_{s≤n} π̂_s) / C(n + 1, kq), where π̂ is a calibrated map of P_s (isotonic table per position from A1). With uncalibrated π̂ = P_s it lost to P1 (98.9 vs 101.3), because P_s is over-confident in the 0.5 - 0.7 bucket. Kept as the A1 option once the map exists.
* **P3 kq per cycle** (greedy first): choose next cycle's query width from the state before launch, for example kq = 3 after a cycle whose n was 1. Saves up to 0.96 ms on the 23 % of cycles that pick n = 1, which is about +0.7 %. Costs more graph keys. Optional, after A2.
* **Not proposed:** n = 0 (a T = 1 cycle). Position 1 is almost always worth keeping: P_1 < 0.2 in under 1 % of rounds and < 0.3 in about 5 %.

τ: 0.30 greedy (the calibrated break-even; simulator optimum 0.30 - 0.35, flat within ±0.5 % between 0.25 and 0.4). Sampled τ comes from A1. `SpecOpts.tau > 0` overrides; `tau < 0` means auto, `τ = r·R*` from the table, as MTP's 6e auto tau.

API: the existing `SpecOpts.k <= 0` (today "3" for DFlash) becomes "adaptive" for DFlash, the same meaning it has for MTP. It is behind an env switch `DGXI_DF_ADAPT` (0 off = today, 1 = P0, 2 = P1), default off until the gates pass. `kmax` comes from `DGXI_DF_KMAX` (default 7).

## 4. Exactness

### 4.1 Greedy

The emitted tokens are the argmax prefix of verify rows that are bitwise the T = 1 step (Q5 G1). They do not depend on which drafts are verified or how many. Any width rule is exact, including rules that use timings, hysteresis or later drafts. The existing gates (Q5 G3, `s2_gates.py exact`) already cover k = 1..7, which includes every T the adaptive rule can choose. A2 adds runs with the policy on.

### 4.2 Sampled: setting

One cycle starts with the committed prefix x through position P and the pending token. These are the engine's current rules, from S3.1 and M1:
* The walk draws d_i = G(q_i, U_i) for i = 1..kq.
  * q_i = q_i(· | x, d_<i) is the walk's distribution: the 16 candidate scores of row i, at the edge row of d_{i-1}.
  * U_i = Philox(seed, P + i, purpose 4).
* The width is n = N(x, d_1..d_kq, S) ∈ [1, kq], where S is the policy state.
* Verify, for i = 1..n in order: accept d_i iff V_i < min(1, p_i(d_i)/q_i(d_i)), with V_i = Philox(seed, P + i, 0).
  * p_i is the target's processed distribution given x, d_<i, with penalties that count d_<i.
* At the first rejection j, emit a draw from norm(max(p_j - q_j, 0)) with W_j = Philox(seed, P + j, 1).
* If all n drafts are accepted, emit the bonus from p_{n+1} with B = Philox(seed, P + n + 1, 2).
* The cycle commits c tokens, and the next cycle starts at P' = P + c.

### 4.3 The conditions and the proof

* **C1 (predictable width):** for every i, the event {n ≥ i} is a function of (x, S, d_1..d_{i-1}) only. It may use the distribution q_i as a whole (max q_i, its entropy, its scores), the realised q_j(d_j) for j < i, f4 of any row, and the scores.
  * It may not use d_i, q_i(d_i), any d_{>i}, any feature of a later row that depends on d_i, or any verifier uniform.
  * The proposed rule "P_s = Π_{j≤s} max q_j ≥ τ" satisfies C1: max q_s depends on d_{<s} only. MTP's existing `gate_n` on `conf` = max q satisfies it too, which is why [6e 36.5] passed.
* **C2 (state):** the policy state S at the start of a cycle is a function of the emitted tokens and of per-row data of the rows that were reached: accepted rows plus the first rejected row.
  * Allowed: `acc_pos` / `try_pos` (`accept_finish` counts `try` only for reached rows), static cost tables, and the request's parameters.
  * Not allowed: n or T of an earlier cycle where it exceeds the stop row, hysteresis on the chosen width, measured cycle times (they depend on T), and features of unverified drafts.
* **C3:** the verifier's q is the draw distribution of the draft. This is S3's condition, unchanged, because the verifier reads `qtok` rows 0..T-2 written by the walk.

**Lemma 1 (one cycle).** Let F_{i-1} = σ(x, S, U_1..U_{i-1}, V_1..V_{i-1}, W_{<i}). Take the event that d_1..d_{i-1} were accepted and {n ≥ i}; this event is in F_{i-1} by C1.
* On that event, d_i is still distributed as q_i, because U_i is independent of F_{i-1}. V_i and W_i are fresh.
* So the emitted token at step i has law q(v) min(1, p/q) + (1 - Σ min(p, q)) · max(p - q, 0) / Σ max(p - q, 0) = min(p, q) + max(p - q, 0) = p_i(v).
* On {n = i - 1} the bonus is drawn from p_i directly.
* By induction over i, every emitted token of the cycle has law p(· | x, y_<t) given the past. The cycle is autoregressive sampling from p with an adapted stopping rule.

**Lemma 2 (fresh randomness across cycles; this is where the position keying matters).**
* Let G_r be the σ-field of every Philox output at positions ≤ r, all purposes. Model Philox at distinct counters as iid uniforms; every existing sampling gate makes the same idealisation.
* By C1, the emitted tokens and P' depend only on U, V, W, B at positions ≤ P'. Drafts after the stop row, and n beyond it, influence neither the output nor, by C2, the state.
* So P' is a stopping time of (G_r), and the history up to P' is in G_{P'}.
* For an iid sequence, the variables after a stopping time are independent of the past. The uniforms at positions > P' are therefore fresh for the next cycle.
* This holds although the walk has already used U at those positions for drafts that were drawn and then discarded. Those draws had no influence on anything in G_{P'}.

**Theorem.** Under C1 - C3 the emitted sequence has the law of non-speculative sampling, whatever the width rule. Lemma 1 applied per cycle, Lemma 2 between cycles. This is the argument of Leviathan et al. and Chen et al. for a fixed γ. Their proofs only use that γ is fixed before the drafts it truncates are examined, and C1 is the per-position form of that condition.

**Why each condition is needed (counterexamples):**
* **(i) The width uses the draft's own q_i(d_i)**, for example "verify d_i only if q_i(d_i) ≥ c". Let A = {v : q(v) ≥ c} and Z = q(A).
  * The emitted mass is min(p, q)(v)·[v ∈ A] + (Σ_A max(q - p, 0)) · resid(v) + (1 - Z) p(v).
  * With p = q: tokens in A get (2 - Z) q(v) and tokens outside A get (1 - Z) q(v). That is a gross bias, and the synthetic gate would catch it.
  * The brief's "cumulative product of q of each draft" is exact only in the form Π_{j<i} q_j(d_j) · (a function of q_i). In greedy mode q_i(d_i) = max q_i and the issue disappears.
* **(ii) The width uses later drafts**, for example "drop trailing rows when the last draft is weak". d_{i+1} is drawn from q_{i+1}(· | d_i), so conditioning on it tilts the law of d_i. Not exact.
* **(iii) State leak through reused uniforms.**
  * Example: the next cycle's width depends on this cycle's n (hysteresis) or on its measured ms. Suppose this cycle rejected at row j < n. Then n depended on d_{j+1}.., which were drawn with U at positions P' + 1.. .
  * The next cycle draws its first drafts with the same U values at those positions (against a different q).
  * So the next inclusion decision is correlated with the next draft, the same failure as (i), only weaker.
  * Remedy: C2. Alternatively, key the draft draws by (position, cycle), using Philox word c2 = `dev->cycle`. That makes every draft uniform fresh and relaxes C2 to "S may be anything not depending on the verifier's uniforms", at the price of a one-line edit in both walk kernels and a different (equally distributed) stream per seed. Not proposed for A3; kept as the fallback if a stateful policy is ever wanted.
* **(iv) Target probabilities.** p_i of a row is only known after its verify, so no width rule can use it. A rule that used p_i(d_i) would fail like (i).

**Other details checked in the code.**
* **The drafter ring cannot leak rejected rows.** `df_attn_part_kernel` reads key positions ≤ `pos0 + rows - 1`. The query block writes its own rows `pos0 .. pos0 + kq` before attending. Context-step rows of rejected drafts beyond that are never read, whatever T was (7.1 keeps kq ≥ T_prev - 1 anyway).
* **The S3 re-draw safety net** (`S.last.n_prod != k`) becomes `n_prod < T - 1` (the walk always makes kq drafts). It stays unreachable.
* **Penalties:** row i's penalty counts include d_<i (M1 `sample_rows`). This is independent of n.
* **Seeds:** the same seed with the same policy gives the same output (deterministic policy, no timings: C2). A different τ or kq gives a different, equally distributed stream, as a different k does today.

### 4.4 Block verification

It is not implemented today, and it is **not combined with an adaptive width**. The Sun et al. proof is a backward induction over a fixed block length. With block verification the residual at the stop row depends on the whole block, so C1 does not obviously transfer. If M2 (block verification) is built:
* sampled requests that use it run a fixed width per request (plan 3.4);
* adaptive width stays on standard rejection only, until (1) a written proof for a predictable length exists and (2) `accept_dist_block` passes with the production width rule plus the negative controls of 10.3.

## 5. First offline measurement (done for this plan, CPU only)

**Data.**
* The S1 vLLM dumps on the Mac, `/private/tmp/claude-501/s/635195049867/scratchpad/s1/dumps/tap_block_input_k{3,7}`: block_input tap, full head, greedy, 6 Strata prompts + p0..p4.
* Every verified round has the walk's realised scores (`realised`, kq × 16), the drafts and the next call's `num_sampled`, which gives the accepted length.
* 775 rounds at k = 3 and 631 at k = 7. These match S1.2's 431 + 344 and 354 + 277, and per-position acceptance matches S1.2: 0.775 / 0.556 / 0.377 and 0.740 / 0.526 / 0.358 / 0.244 / 0.168 / 0.127 / 0.103.

**Scripts** (scratchpad, not in the repo; A1 moves them to `tools/q4m_dflash/adapt_sim.py`), all in `/private/tmp/claude-501/s/635195049867/scratchpad/adapt/`:
* `ptload.py`: a torch-free `.pt` reader.
* `extract.py` → `tap_block_input_k{3,7}.npz`.
* `analyze.py`: calibration.
* `sim.py`, `sens.py`: policies and sensitivity.

**Calibration** (k7 rounds, all positions pooled). P(acc ≥ i | P_i in bucket):

| P_i bucket | [0, .1) | [.1, .2) | [.2, .3) | [.3, .4) | [.4, .5) | [.5, .7) | [.7, .9) | [.9, 1] |
|---|---|---|---|---|---|---|---|---|
| P(acc ≥ i) | 0.01 | 0.08 | 0.14 | 0.23 | 0.31 | 0.54 | 0.79 | 0.97 |
| n | 1350 | 597 | 445 | 303 | 283 | 408 | 381 | 650 |

Per position, the conditional acceptance by quintile of P_i spans 0.25 - 0.37 (lowest quintile) to 0.98 - 1.00 (highest) at positions 1 - 3. f2 separates well.

**Simulated tok/s** (first order: every dumped round is a sample of contexts, `tokens = 1 + min(acc, n)`, cost `C(n + 1, kq)` of section 2; vLLM acceptance, so read the ratios):

| policy | Strata 6 | p0..p4 | all | vs fixed k = 3 |
|---|---|---|---|---|
| fixed k = 3 (k3 rounds) | 91.7 | 94.5 | 92.9 | - |
| P0 drop-only, kq 3, τ 0.25 (3.46 rows) | 93.8 | 96.3 | 94.9 | **+2.2 %** |
| P1, kmax 5 (kq 5 cost), τ 0.3 | | | 98.1 | +5.6 % |
| P1, kmax 7, kq 7, τ 0.3 (4.27 rows, 3.09 tok) | 101.1 | 101.5 | 101.3 | **+9.0 %** |
| P2 rate-optimal, uncalibrated π̂ = P | 97.3 | 100.8 | 98.9 | +6.5 % |
| τ chosen on Strata (0.35), tested on p-set / the reverse | | | | +10.3 % / +7.1 % |

**Sensitivity to the row cost r** (kmax 7): r = 1.5 / 2.0 / 2.5 ms gives +9.1 / +8.8 / +8.8 %, with the best τ moving 0.3 → 0.4. Drop-only gives +1.3 / +2.2 / +3.2 %. Within the k7 rounds, adaptive beats fixed n = 3 and n = 4 on every prompt: +1 % (p4) to +29 % (l8k); code and long-context prompts gain most.

Chosen widths at τ 0.3, kmax 7: n = 1..7 in 23 / 22 / 18 / 13 / 7 / 3 / 14 % of cycles, giving 1.40 / 2.09 / 2.80 / 3.52 / 4.13 / 4.50 / 6.46 tokens. The policy finds the easy runs (14 % of cycles take all 7 drafts and average 6.5 tokens) and cuts the hard ones.

**Known biases.**
* **(1) kq effect.** The 7-row query block changes the drafts at positions 1 - 3, because the block attention is not causal. The k7 rounds have 2.624 tokens per round at n = 3 against 2.708 for the k3 rounds (-3.1 %, about 1.4 SE across two different runs).
  * The +9 % compares across runs, so it already contains that loss if it is real. If the loss is noise, the gain would be about +12 %.
  * A1's paired replay settles it.
* **(2) First-order replay.** It ignores that a different n changes where the next cycle starts. The 6e simulator of the same kind over-predicted measured tok/s by +0.8 % on average.
* **(3) Acceptance source.** vLLM's taps and greedy continuations, not ours. Ours is within 2 pp at k = 3 [S2.3]. At k = 7 our engine may be lower: P2 saw 2.93 tok / cycle on strata128 over 14 cycles, and K1's tok/s implies 2.91, against vLLM's Strata mean of 3.15.
* **(4) Sample size.** Positions 5 - 7 have 80 - 150 reached rounds.

Hence the planning range **+5 - 9 % for P1 and +1.5 - 2.5 % for P0** (greedy).

## 6. Offline simulator design (stage A1)

**Level 1 (exists, section 5).** Round-level replay of dumped blocks. Use it for policy shape and τ ranges.

**Level 2, exact greedy trajectory replay (new, CPU).**
* For greedy, the drafter's input at any committed position P is a function of the committed sequence alone. The ring holds context-step K / V of committed rows only (4.3). The taps of committed rows are bitwise fixed by the target.
* So from a dump of the tap rows of every committed position plus the greedy output, the CPU reference drafter (`ref_dflash2.py`, fp32; S2.5: 97 % draft agreement with our CUDA drafter) can produce the kq-block of drafts, the walk scores and the matched length L(P, kq) at every position P, for kq ∈ {3, 5, 7}.
* Any width policy is then simulated as a real trajectory: P → P + 1 + min(L, n(features)).
* It gives the paired kq-effect (bias 1) on the same positions, and it removes bias 2.
* Cost: 11 + 6 prompts × about 256 positions × 3 kq ≈ 13K drafter blocks on CPU (5 layers + a head of 65,536 ordered rows + top-16 + walk). That is about 1 - 2 h on the box's CPU or the Mac with a torch-CPU venv.
* Validation gate: replaying fixed k = 3 must reproduce our engine's measured per-position acceptance (S2.3, 0.771 / 0.535 / 0.344) within 2 pp and its tokens per round within 0.05.

**Level 3, sampled first-order simulator (new).** It needs a sampled dump at fixed kq = 7, T = 8 (`DGXI_DF_SAMPLED=1`). Per cycle the dump holds:
* the walk scores (k × 16) and chosen indices;
* the request's sampling parameters, from which max q_s and q_s(d_s) can be recomputed on the host;
* **pacc_s = min(1, p_s(d_s)/q_s(d_s)) for every row s = 1..7**, which `sample_rows` already writes to `S.sout`. These are computed for every row, also beyond a rejection, and each is conditional on the drafted prefix, which is what is needed;
* the realised n_acc.

Then E[tokens | drafts, n] = 1 + Σ_{i≤n} Π_{j≤i} pacc_j for any C1 rule n. This is the exact conditional expectation given the drafts, so it carries no Bernoulli noise. Only rules that satisfy C1 / C2 are simulated. The same dump with MTP (K = 3 fixed, M1 on, conf = max q) gives the MTP side of section 9 on the same prompts.

**New dump data needed** (one GPU window of about 1 h; seams exist: `df_set_dump` / `df_dump_take`, `s2_gates.py dump`):
* **Greedy:** taps of every committed row, the commit count per cycle, drafts, scores and cand_val at **kq = 7** for the full 256 tokens. Prompts: the 11 S1 prompts + the recipe `quick` prose / code / image-caption prompts + one 32K document; head 65,536 ordered. Add a `kq` field to `DfRound`, which today records only `k`.
* **Sampled:** the same prompts plus 3 agent-turn conversations (`s4_http.py seq` texts), recipe settings (T 1.0, top_p 0.95, top_k 20) and 3 seeds. Fields: the above plus pacc[7] and the sampling parameters. Mark the `</think>` position for the phase split of 9.3.
* **MTP sampled:** K = 3 fixed, conf / pacc per row, same prompts (for (b)).

**Plug-in from `docs/combined_bench_sampled.md`** (the parallel agent's A-vs-C × 3 runs). Per class (agent turns, prose / code / image T = 1, 4K / 32K / 100K), take:
* tok/s mean ± sd over the 3 runs;
* tokens per cycle;
* DFlash per-position P(acc ≥ i), i = 1..3;
* MTP α_1..α_K and its K mix;
* ms per cycle.

They are used three ways:
1. Validate Level 3 per class: simulated fixed-k = 3 acceptance within 2 pp of the measured one.
2. Set the per-class cost C(T) from the measured ms per cycle, with r = 2.0 ms per row on top.
3. Fill the decision table of section 9.2.

If the doc reports cycle time at k = 3 only, use `C_class(T) = C_measured + 2.0 (T - 4)`.

## 7. CUDA graph and engine implications

### 7.1 What changes (all in `dflash_q4m.cpp`, plus a new host function)

* **Decouple query width from verify width.** `df_launch_verify(T)` ends with `df_query(T - 1)`. Pass kq separately. With P0, kq = 3; with P1, kq = kmax.
  * Graph key: `4096 + T + (kq != T - 1 ? 16·kq : 0) + vb + 2048·sampled + 65536·skip`. Today's keys stay identical when adaptive is off. 16·kq ≤ 112 < 256 = vb, so keys do not collide.
  * Graphs per request mode: T ∈ [2, kq + 1], i.e. 7 for kq = 7, × (short / long select) × (greedy / sampled). Capture plus instantiate of a 706-node graph is a few ms each.
  * Warm them at start-up. `server/engine_q4m.py`'s warm-up today loops k = 1..7, which captures the kq = T - 1 keys only. Add an adaptive warm-up that forces each T once with kq = kmax, using a test seam that pins n.
* **Width choice on the host, no extra sync.** The query pass runs inside the graph after the commit, so the drafts and `D.scores` / `D.widx` of the next cycle exist before the cycle's single `cudaStreamSynchronize`.
  * Enqueue one more `cudaMemcpyAsync` of `D.scores` (kq × 16 f32) (A2 review: `D.widx` is not needed, the policy reads the scores only), about 0.3 KB, to pinned memory right after the `SpecDev` copy. Cost about 5 µs.
  * After the sync the host computes n = policy(scores, widx, cand_val, sp, stats) and sets `S.T_next = n + 1`.
  * The walk kernels are not edited.
  * The alternative (write conf = max softmax / max q into `SpecDev.conf` in the walk, two lines per kernel) also works, but it ties every feature change to a rebuild.
* **The policy** is a function in the new file `dflash_policy.hpp`. A2 built it as host-only code (std::exp in double); A3's synthetic seam needs a `__host__ __device__` port or a device copy of the same rule (10.3).
* **PLE disk staging.** `ple_spec_stage(S.last, T)` must get the chosen T. `ple_early_poll(k)` prefetches rows 0..kq of the next cycle; with kq = 7 that is 8 rows per cycle instead of 4, host reads only, and the staging recomputes ids from the synced state. Check host time in the A2 PLE-on-disk window.
* **Sampled memset of `qtok`:** kq rows × 1 MB, so 7 MB at kq = 7, about 30 µs. The verifier reads rows 0..T - 2. Unchanged code.
* **Statistics:** `accept_finish` counts `try_pos` for reached rows k < T. Under adaptive width the per-position figures in `x-dgxi-debug` become "conditional on being verified". Also report rows per cycle and the n histogram.
* **Dumps:** `DfRound` gets `kq` and `T` separately.

### 7.2 What is not touched

Verify, accept, replay, commit and sampler kernels; the drafter kernels; the MTP path and the batched path. A DFlash sequence that joins a batch already drops DFlash and continues with MTP K = 1 (S3.5 handoff, unchanged). Prefix-cache ring snapshots: the ring holds committed rows only, independent of T. Prefill: the first block is drafted at kq, and the first cycle's T is chosen from it like any other.

### 7.3 Interaction with other planned work

* **Host launch-ahead** (P2 fix 4, about +0.9 %): it enqueues cycle n + 1 before reading cycle n, so the host could no longer pick T. If it is built later, move the choice to the device with a conditional SWITCH node selecting among the per-T verify bodies. SWITCH needs CUDA ≥ 12.8, and the box has 13.0. Alternatively, launch ahead only when the previous width was not data-dependent. Adaptive width is worth more, so it goes first.
* **Verify kernel speed-ups** (P2 fixes 2, 3, 7; X ideas 2, 3, 7) lower r. They raise the value of longer blocks and move τ (break-even r·R*). Recalibrate τ from the static table after each one. In greedy mode an online auto-τ is allowed; in sampled mode only a static one (C2).

## 8. Expected gain

**Greedy (DFlash, solo).** From section 5 with the biases discounted:
* P0: +1.5 - 2.5 %.
* P1 (kmax 7): +5 - 9 %.

Applied to measured speeds:

| test | today | P0 | P1 (kmax 7) |
|---|---|---|---|
| Strata mean, strata128 / strata8k [K1] | 87.3 (89.3 / 85.3) | about 89 | about 92 - 95 |
| recipe code t0 [CB] | 99.8 - 101.2 | about 102 - 103 | about 106 - 110 (per-prompt code gains are the largest) |
| recipe prose t0 | 72.9 - 73.3 | about 74.5 | about 76 - 79 |
| tool-eval wall (think, p1) | 691 s | | about 650 - 670 s |

**Arithmetic check of P1 against the cost of a row.** It verifies 4.27 rows (+0.27 over k = 3) for 3.09 tokens (+0.38), and pays 30.53 ms (+1.39 ms, of which the kq = 7 query pass is +0.96).
* Without the kq cost the gain would be +12 %.
* So P3 (kq per cycle) and a cheaper drafter at kq = 7 are worth up to about 3 points more.

**Sampled (DFlash, `DGXI_DF_SAMPLED=1`).**
* Base: k = 3 at about 30 ms (S3's 33.5 minus K2's 3.2 minus K1's 0.8). Acceptance about [0.785, 0.578, 0.424] on conversations [S4.8], 0.64 - 0.67 at position 1 on chat [S3].
* The conditional acceptances (0.785 / 0.74 / 0.73) are as high as greedy's, so the room is similar. But a sampled draft's acceptance is min(1, p/q) of a random draw, and max q separates less sharply than max softmax does for an argmax draft.
* S3's per-request k sweep shows the room: an oracle k per prompt gives +2.8 % (code2 k = 4 +7.5 %, chat1 k = 2 +3.2 %).
* Within the k7 rounds, per-cycle adaptivity beat the best per-prompt fixed n (3 or 4) by about 13 % pooled (1 - 23 % per prompt) in greedy (section 5). Assuming it keeps 30 - 70 % of that discrimination sampled gives **+2 - 7 % (central +4 %)**.
* This is an assumption. A1's Level 3 replaces it, and A3 is killed if Level 3 predicts < +2 %.

**What (a) does to (b).** With +4 % on sampled DFlash:
* agent turns: 80.1 / 80.8 (C median / mean) → about 83.3 / 84.0, against MTP's 84.4 / 82.5. Parity within noise.
* prose T = 1: 65.9 → about 68.5 (MTP 65.0).
* code T = 1: 82.6 → about 86 (MTP 74.1).
* long context: 102 / 96 / 81 → about 106 / 100 / 84 (MTP 89.5 / 78.9 / 67.3).

## 9. (b) MTP or DFlash per request or per phase

### 9.1 What the numbers say now [CB], [S3], [S4]

* **Greedy:** DFlash in every class. Prose +4 %, code +19 %, image +6 %, tool-eval wall -7 %. Same tokens as MTP on 109 scenarios. Nothing to choose.
* **Sampled, single runs:**
  * DFlash ahead: 4K +14 %, 32K +22 %, 100K +20 %, code +11 %.
  * Level: prose / image ±1 %.
  * Behind: agent turns 80.1 vs 84.4 median, 80.8 vs 82.5 mean, sd 5 - 6.
* **Where MTP is structurally better.** Hard prose: DFlash position-1 acceptance 0.64 - 0.67 against MTP's 0.73 - 0.75 [S3]. MTP's cheapest cycle (K = 1, about 23.7 - 24.3 ms) is below DFlash's cheapest (T = 2: 25.2 ms at kq = 3, 25.9 at kq = 7).
* In the k7 rounds, the 23 % of cycles where the adaptive rule picks n = 1 produce 1.40 tokens in about 25.9 ms, which is about 54 tok/s. MTP K = 1 on comparable text gives about 1.7 - 1.8 tokens in 24 ms (70 - 75 tok/s).

### 9.2 Per-request choice (cheap; existing mechanism)

`pf_start` already decides the drafter per request (greedy / sampled / restored / batched). The decision rule per class t, with numbers from `docs/combined_bench_sampled.md`:

* R_M(t) = MTP tok/s of class t (mean of 3); R_D(t) = DFlash k = 3 tok/s of class t (mean of 3).
* g(t) = A1's Level-3 predicted adaptive gain for class t (prose / code / long / agent).
* Choose DFlash for class t iff R_D(t) · (1 + g(t)) ≥ 1.02 · R_M(t), or the difference is within 2 · SE, where SE = sqrt(sd_D² / 3 + sd_M² / 3). A tie goes to DFlash: one code path and better long-context behaviour.

| class | R_M (A) | R_D (C) | per-position DFlash | ms / cycle A / C | g(t) (A1) | choice |
|---|---|---|---|---|---|---|
| agent turns (sampled, thinking, tools) | _from doc_ | _from doc_ | _from doc_ | _from doc_ | | |
| prose T = 1 | | | | | | |
| code T = 1 | | | | | | |
| image T = 1 | | | | | | |
| 4K / 32K / 100K | | | | | | |

The class must be visible at request time, from features the server has before `pf_start`:
* temperature;
* prompt length: long context ⇒ DFlash;
* `tools` present;
* thinking on.

If, after (a), only "agent turns" (tools + thinking, short context) favours MTP, the rule is one line in `pf_start` / the server (`DGXI_DF_SAMPLED` policy: "sampled and tools and context < L ⇒ MTP"). Expected outcome from section 8: DFlash everywhere, and `DGXI_DF_SAMPLED=1` becomes the default after the A3 gates.

### 9.3 Per-phase choice (inside one request)

* **One-way demotion DFlash → MTP (b2, about 1 day).** If a DFlash request's running E[tok]/C over the last N = 32 cycles falls below the MTP rate predicted for its class, hand over to MTP for the rest of the request.
  * The S3.5 batched handoff path already does this exactly, keeping `q_draft` for sampled.
  * Cost: the MTP drafter's KV has no rows for the DFlash-decoded span. MTP catch-up only runs in MTP cycles, so its acceptance after the switch is unknown. Measure it in A1 (the MTP dump after a forced switch).
  * The decision state (running E/C) must satisfy C2 in sampled mode. Use only accepted counts of reached rows and static costs, never measured ms.
* **Both directions (b3, L, about 3 days + risk).** Switching thinking prose ↔ code needs both drafters warm:
  * the DFlash ring during MTP cycles: tap writes + a context step in a duplicated MTP verify, about +0.2 ms per cycle;
  * MTP's KV during DFlash cycles: the MTP catch-up rows in the DFlash verify, about 1 - 2 ms per cycle, which eats the gain.
  * Upper bound from the k7 rounds: if the n = 1 cycles (19.5 % of time, 10.4 % of tokens) ran at MTP K = 1's rate (about 1.3× faster), the request would gain about +4.5 %; net of upkeep about +2 - 3 %.
  * **Shelved** unless the A1 dumps, split at `</think>`, show a phase-level gap ≥ 5 % that P1 does not close.

## 10. Stages, gates, kill criteria, effort

Every GPU window as before: `flock /tmp/q4m-gpu.lock`, 60 GiB MemAvailable floor, watchdog, `dgxi` down only in agreed windows, no container of others touched. Limits are written into the gate scripts before the first measurement and never changed afterwards.

### A0: offline calibration on the S1 dumps (done in this plan, 0.25 d)
Result: section 5. Gate: predicted P0 ≥ +1.5 % and P1 ≥ +5 % → **passed** (+2.2 / +9.0 %).

### A1: dumps and simulators (1.5 d, one GPU window of about 1 h)
* **Work:**
  * Dump fields of section 6 (`DfRound.kq`, pacc rows, sampling parameters; seam only, no production path change).
  * Greedy / sampled / MTP-sampled dumps.
  * Level-2 replay (CPU `ref_dflash2.py`) and Level-3 simulator.
  * `tools/q4m_dflash/adapt_sim.py` from the scratchpad scripts.
* **Gates:**
  * Level-2 fixed-k = 3 reproduces S2.3 acceptance within 2 pp per position and 0.05 tok / round.
  * Level-3 fixed-k = 3 reproduces the measured sampled acceptance per class within 2 pp (S4.8 and the combined_bench_sampled numbers).
* **Decisions recorded:** kmax ∈ {5, 7} (paired kq effect), τ greedy, τ sampled, f2 alone or f2 + f4.
* **Kill:**
  * Level 2 predicts P1 < +3 % → build P0 only.
  * Level 2 predicts P0 < +1 % → stop (a) for greedy.
  * Level 3 predicts < +2 % → sampled keeps a fixed width (A3 not built).

### A2: greedy engine (2 d, 2 windows)
* **Work:** section 7.1 (kq / T decoupling, graph keys, host feature copy, `dflash_policy.hpp`, `DGXI_DF_ADAPT`, `DGXI_DF_KMAX`, warm-up, statistics). Greedy only; sampled requests keep the fixed k.
* **Exactness gates:**
  * Q5 G1 / G2 rows 336 / 336 (no verify kernel touched).
  * Q5 G3 with `DGXI_SPEC_DRAFTER=dflash` 105 / 105 plus the same with adaptive on (P0, P1, τ 0.1 / 0.3 / 0.6, kmax 5 / 7).
  * `s2_gates.py exact` 117 / 117 plus adaptive variants.
  * S4 serve set: restored == cold 72 / 72, ring hash 20 / 20.
  * 4-slot concurrent greedy 12 / 12.
  * tool-eval-bench: tokens identical to config B, 109 scenarios.
* **Speed gates** (Strata protocol, median of 3, same window, fixed k = 3 alternating):
  * P1 mean ≥ +4 % over fixed k = 3 (P0 ≥ +1.5 %);
  * no prompt below -1 %;
  * recipe `quick` t0 rows ≥ fixed k = 3;
  * cold TTFT within +2 %;
  * PLE-on-disk window: host time per cycle within +0.2 ms.
* **Kill:** after one round of τ / kmax recalibration from the measured row cost, P1 < +2 % → ship P0 if it is ≥ +1 %, else nothing.

### A3: sampled (2 - 3 d, 2 - 3 windows)
* **Work:** the policy on sampled DFlash with max-q features (C1), a static τ (C2), and a seam variant `df_sample_test` that calls the same `dflash_policy.hpp` on the device to choose n per trial.
* **Exactness gates** (Holm at α = 0.01 per family, TV ≤ 4/√N, limits of S3):
  1. **Synthetic seam, positive:** the S3 44-case family with the production width rule on (the walk's q, kq 3 / 5 / 7, τ 0.1 / 0.3 / 0.6). First token, token pair and accepted-count distribution against the exact DP; the DP must now include the rule.
     * The existing 2-cycle trial puts the second cycle at position + 1, so it already reuses the first cycle's draft uniforms (`dft_begin_kernel`). Keep that, so Lemma 2 is exercised.
  2. **Synthetic seam, negative controls (they must FAIL, otherwise the test lacks power):**
     * (i) a rule that verifies d_i iff q_i(d_i) ≥ c;
     * (ii) a rule that drops row i when draft i + 1's max q < c;
     * (iii) a stateful rule whose second-cycle width depends on the first cycle's unverified drafts.
     If (iii) cannot be made to fail at feasible N, record its measured power and keep C2 by construction: the policy is stateless apart from `acc_pos` / `try_pos`.
  3. **End to end:** N = 3000 per arm, adaptive DFlash sampled vs non-speculative `samp_token`.
     * First 6 tokens, plus pairs (t, t + 1) for t = 0..5, so that pairs straddle cycle boundaries.
     * Prompts chat1, code2 and the all-parameters prompt.
     * **Disjoint seed ranges per arm** (the S3.R open item).
  4. Seeds: same seed identical, graph == eager, adaptive on == itself across runs.
  5. Greedy and MTP dumps unchanged against A2.
  6. Batched handoff gate 6 of S3.
* **Speed gates:**
  * `s3_gates.py speed` mean ≥ +3 % over fixed k = 3, no prompt below -1 %;
  * recipe sampled rows ≥ fixed k = 3;
  * `bench_realistic` ≥ fixed-k DFlash (3 runs).
* **Kill:** any exactness failure without a fix → sampled stays at the fixed width. Greedy adaptive still ships.

### B: drafter choice (1 d, plus 1 - 3 d contingent)
* After A3 and `docs/combined_bench_sampled.md`, fill the table of 9.2. One bench window with adaptive DFlash vs MTP, 3 runs per class.
* Gate for making `DGXI_DF_SAMPLED=1` the default: every class with DFlash-adaptive ≥ MTP - 1 % (mean of 3), quality `gate_quality` ≥ 35/38 with 0 loops, tool-eval unchanged.
* Contingent:
  * b2 (one-way demotion, 1 d) only if one class keeps MTP ≥ 3 % ahead beyond 2 SE.
  * b3 only if the phase split shows ≥ 5 %.
* **Kill:** no class beyond noise → no switching code.

### Optional A4: kq per cycle (P3), 1 d
Greedy first. Sampled only with C2-compliant inputs: the previous stop row and accepted counts. Gate +0.5 % over P1.

| stage | days | GPU windows | depends on |
|---|---|---|---|
| A0 | 0.25 (done) | 0 | - |
| A1 | 1.5 | 1 (about 1 h) | - |
| A2 | 2 | 2 | A1 |
| A3 | 2 - 3 | 2 - 3 (synthetic + e2e about 2 h) | A2, A1 Level 3 |
| B | 1 (+1 - 3) | 1 | A3, combined_bench_sampled |
| A4 | 1 | 1 | A2 |

## 11. Risks and open points

* **The kq = 7 block's effect on positions 1 - 3** (section 5 bias 1). If the -3 % is real and Level 2 confirms it, kmax 5 or P3 is the compromise.
* **Our deep-position acceptance may be lower than vLLM's** (bias 3). Level 2 runs on our own taps.
* **τ drifts with every kernel change** (7.3). The table and τ live in one header with the cost constants, as MTP's do in `spec.cpp`.
* **Sampled discrimination is unknown** until A1. The +2 - 7 % is an assumption.
* **Statistics semantics change** under adaptive width (7.1). Dashboards that read per-position acceptance must use the n histogram too.
* **Block verification (M2), if built later, is incompatible** with this unless a proof appears (4.4).
