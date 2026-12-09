# More guesses per batched step: raising aggregate tok/s at 2-4 concurrent requests, exactly

Date 2026-12-09. Owner request: Claude Code with subagents runs 2-4 requests at once; how do we raise the aggregate throughput of batched cycles without lossy changes. Base: main d22a648 (engine code = caab8ff). Box build with a **measurement seam only** (not for merge): `~/src/dgx-infer-q4m-bg` (`build/main`). Raw data, scripts and the seam diff: `docs/qwen4_batched_guesses_data/`. Not committed.

## 0. Verdict

| # | option | exact? | measured / modelled aggregate gain | effort | rank |
|---|---|---|---|---|---|
| (a) | **K = 2 for 2-3 sequences inside the 8 rows** (per-sequence T in the batched graph + a batched MTP chain step) | greedy bitwise == solo (measured, 35 / 35 greedy configurations); sampled distribution-exact (same accept kernels, one-hot rule) | **measured: c2 +9 % greedy / +12 % sampled at 128 ctx, +14 % / +17 % at 8K, +13 % at 32K, +10 % at 63K; c3 +3 % / +4 % (128), +5 % / +7 % (8K); c4 0** | S-M, 3-5 d (the seam is 150 lines and already passes greedy == solo) | **1** |
| (e1) | **Batched long-context attention/select** (batched graphs do not use the QS one-pass select; 4 sequences at about 63K cost +10 ms per cycle over 8K, solo +0.3 ms) | bitwise (same select, as QS) | **c4 at about 63K: up to +20 % (135 -> about 163 tok/s) if the batched growth is brought to the solo slope; 32K +3 %; short 0** | M, 1 d nsys + 3-5 d | **2** (largest single gain for long Claude Code contexts; attribution first) |
| (d) | PLD drafts as a row source in batched cycles (rows a sequence would spend on MTP chain drafts go to a PLD match when one exists) | same as PLD2 (history-only choice, M1 off, one-hot rows) | edit-heavy c2/c3 about +5-9 % on top of (a); long agent turns about +1 %; **c4 with 8 rows about 0** (a hit can only take rows from neighbours) | S on top of (a), 1-2 d | 3 (bundle with (a)) |
| (b) | Verify wider than 8 rows (TMAX 12 / 16) | bitwise if per-row arithmetic is kept | **with today's per-row cost: c4 K = 2 (12 rows) +4-6 % greedy, +4 % sampled, about 0 at Claude-Code acceptance; 8 sequences x 2 rows (c8) +4-6 %.** With row-cheap kernels (exact_speedups / ferrite #5) c4 +28-35 % | widening alone M-L (6-10 d); with #5 L (+10-15 d, new noise-band gate) | 4: **only together with cheaper rows** |
| (c) | DFlash per slot in batched cycles | exact (S3 / block verify) | at 8 rows no room (k = 1 per sequence, DFlash pos-1 acceptance about the MTP's); MTP beats DFlash by 9-13 % on tool traffic; no cost advantage over the DQ MTP chain at k <= 3 | L (per-slot rings, batched query pass, taps in the batched verify, hand-offs) | 5: not for Claude Code |
| (e2) | other scheduling: prefill/decode overlap, sampled overhead, host gap | exact | overlap already measured 0 (Q9b); sampled +0.5 ms/cycle (1 %); server vs engine cycle within 0.5 ms; **prefill is 24 % of wall in 4-parallel edit loops** (see 6) | - | not a guesses lever; prefill batching is a separate study |

Where our c4 gap to the recipe engine (152 vs 212) comes from: not from the number of drafts. Our marginal verify row costs 2.2-2.6 ms (CUDA-core GEMV rows, bitwise equal to T = 1) and an added sequence 6-8 ms; vLLM's tensor-core GEMMs make 16 rows cost about what 4 rows cost, and the recipe's weights are lighter (lossy). Inside the 8 rows, c4 has no spare row; widening without cheaper rows buys 0-6 %. **More guesses pay at c2/c3 now (option a), and at c4 only after the per-row cost falls (option b with #5).** The long-context batched cycle (e1) is a separate, cheaper, exact c4 win.

**Recommended plan** (section 8): (1) productise (a) + (d) as a per-sequence row allocator (3-5 d + 1-2 d); (2) nsys-attribute and fix the batched long-context select (e1) (1 + 3-5 d); (3) prototype row-invariant tensor-core MoE / GEMV rows at T = 8-16 against today's kernels before committing to TMAX 16 (go/no-go at a 1.3x T = 12/T = 8 time ratio); (4) not DFlash per slot.

Correction to `docs/qwen4_mtp_k.md` section 4: with 3 sequences, **two** of them (not one) can take a third row (3 + 3 + 2 = 8).

## 1. What was measured and how

Seam (box work dir only, `docs/qwen4_batched_guesses_data/seam_*.diff`): `DGXI_BG_K = kmax` gives sequences of a batched cycle K = 2 or 3 round-robin while rows <= 8 (n = 2: 3 + 3 or 4 + 4; n = 3: 3 + 3 + 2; n = 4: 2 x 4), each sequence's rows = 1 + min(K, drafts available); after the first-draft pick the graph runs `K - 1` **batched MTP chain steps** (one row per chained sequence: `mtp_chain_ctl` per sequence, the MTP layer rows over the chained sequences with their own MTP KV, one drafter `lm_head` over those rows, `draft_pick` mode 1 per sequence); the graph key carries the per-sequence T. `DGXI_BG_IDLOG = file` copies the routed expert ids of every main-model verify row (solo and batched) to a log. Nothing else changed.

Driver `bg_measure.py` (engine level, `_dgxi_q4m`, 4 slots, deployment flags `DGXI_MTP_EXP_FP4/DENSE_FP8/HEAD_FP8 = 1`, `DGXI_QSA_ONEPASS = 1`, draft vocabulary 32,768 ordered, PLE resident, graph + PDL, M1 off as deployed). ms = host wall of the cycle call (launch to sync). Greedy tokens of every solo and batched configuration were compared with the solo auto-K reference. Sampled = T 1.0, top_p 0.95, top_k 20. One GPU window (`bg_w1`, 13 min, `run_gpu_conc.sh`, flock), dgxi stopped for it and restored.

**Exactness of the seam: greedy tokens == solo in all 35 greedy runs (26 at 128 context, 9 at 8K) (`equal_solo = True`, 128 ctx and 8K, K up to 3 in batched cycles, partial accepts included)**. This is the main risk of (a) and it holds by construction (the verify rows are the T = 1 step per row; accept / commit / replay already take a per-sequence T).

## 2. Cycle cost surface (ms per cycle, tokens per cycle, aggregate tok/s)

Prompts agent (143 tokens, thinking, tool plan), code2, chat1, strata128; 2 reps with rotated order, 100 cycles each (`cost.json`). Solo rows are one prompt per rep (the per-prompt variance is large; read them as a cost curve).

| mode | seqs | K max | rows / seq | ms / cycle | tok / cycle | agg tok/s | per seq | alpha1 | alpha2 (cond.) |
|---|---|---|---|---|---|---|---|---|---|
| greedy | 1 | 1 / 2 / 3 / 4 / 5 / 6 / 7 | 2 ... 8 | 20.24 / 23.17 / 25.86 / 28.27 / 31.07 / 33.86 / 36.77 | 1.81 / 2.31 / 2.78 / 3.02 / 3.10 / 3.19 / 3.37 | 89.7 / 99.9 / 107.5 / 107.0 / 99.8 / 94.1 / 91.5 | | .80 | .72 |
| greedy | 2 | 1 | 2 | 26.07 | 3.63 | 139.1 | 69.6 | .813 | |
| greedy | 2 | 2 | 3 | 30.93 | 4.71 | **152.1 (+9.3 %)** | 76.1 | .783 | .735 |
| greedy | 2 | 3 | 4 | 36.11 | 5.52 | 152.8 (+9.8 %) | 76.4 | .801 | .703 |
| greedy | 3 | 1 | 2 | 32.97 | 5.45 | 165.3 | 55.1 | .817 | |
| greedy | 3 | 2 | 3,3,2 | 38.53 | 6.54 | **169.7 (+2.7 %)** | 56.6 | .800 | .735 |
| greedy | 4 | 1 | 2 | 40.71 | 7.27 | 178.6 | 44.6 | .817 | |
| sampled | 1 | 1 ... 7 | 2 ... 8 | 20.46 / 23.16 / 26.00 / 28.44 / 31.20 / 34.11 / 37.08 | 1.76 ... 3.36 | 85.8 / 99.2 / 106.6 / 105.1 / 95.2 / 95.8 / 90.7 | | .74 | .78 |
| sampled | 2 | 1 | 2 | 26.46 | 3.41 | 128.9 | 64.5 | .706 | |
| sampled | 2 | 2 | 3 | 31.28 | 4.50 | **143.9 (+11.6 %)** | 71.9 | .729 | .725 |
| sampled | 2 | 3 | 4 | 36.44 | 5.45 | 149.6 (+16 %) | 74.8 | .740 | .794 |
| sampled | 3 | 1 | 2 | 33.48 | 5.18 | 154.7 | 51.6 | .729 | |
| sampled | 3 | 2 | 3,3,2 | 39.02 | 6.28 | **161.1 (+4.1 %)** | 53.7 | .759 | .712 |
| sampled | 4 | 1 | 2 | 41.22 | 6.95 | 168.5 | 42.1 | .738 | |

8K prompts (strata8k 8,040, l8k 7,930, p4 4,500, l14k 13,931; one rep, `cost8k.json`):

| mode | n=2 K1 | n=2 K2 | n=2 K3 | n=3 K1 | n=3 K2 | n=4 K1 |
|---|---|---|---|---|---|---|
| greedy ms / agg | 27.67 / 128.3 | 33.16 / **146.2 (+14.0 %)** | 38.71 / 144.6 | 34.56 / 150.8 | 41.05 / **158.7 (+5.2 %)** | 42.57 / 163.5 |
| sampled ms / agg | 28.11 / 112.1 | 34.00 / **130.9 (+16.8 %)** | 38.99 / 115.6 | 35.75 / 134.3 | 42.27 / **144.0 (+7.2 %)** | 43.29 / 150.6 |

Long contexts (4 distinct stdlib code slices per length, greedy, 60 cycles, `ctx.json`; the "70K" set came out at 69.9 / 69.9 / 63.5 / 61.7K tokens, i.e. all below 65,536 rows: the short-select variant):

| ctx | solo K2 ms | n=2 K1 ms / agg | n=2 K2 ms / agg | n=3 K2 ms / agg | n=4 K1 ms / agg |
|---|---|---|---|---|---|
| 8K | 24.30 | 27.63 / 133.9 | 33.44 / 154.5 (+15 %) | 41.18 / 168.4 | 41.93 / 174.5 |
| 32K | 24.17 | 27.93 / 135.4 | 33.65 / 153.5 (+13 %) | 41.17 / 166.4 | 43.10 / 166.7 |
| 62-70K | 24.56 | 29.65 / 118.6 | 36.44 / 130.8 (+10 %) | 47.65 / 137.1 | **51.93 / 135.4** |

Reading:
* **Cost of one more guess in a batched cycle** (one verify row + its share of the batched chain step): 2.4-2.8 ms per sequence at 128 context (n = 2: +4.86 ms for two; n = 3: +5.56 ms for two), 2.75-3.25 ms at 8K, 2.9-3.4 ms at 32-63K. Solo: +2.7-2.9 ms per K. The batched chain step itself is cheap after DQ (about 0.5 ms; row about 2.2 ms by decomposition).
* **Cost of one more sequence at K = 1** (2 rows + per-sequence GDN / attention / accept + its new experts): 5.8 / 6.9 / 7.7 ms (2nd / 3rd / 4th) at 128 context.
* Rows cost the same whichever sequence they belong to: 8 rows = 36.8 ms (1 x 8), 36.1 (2 x 4), 38.5 (3 + 3 + 2), 40.7 (4 x 2); the difference is the per-sequence work and the expert union (section 3).
* K = 3 at n = 2 is not reliably better than K = 2 (+0.5 % greedy at 128, -1 % / -12 % at 8K); K = 2 is the default, K = 3 only from a per-sequence acceptance estimate.
* Sampled costs +0.4-0.7 ms per batched cycle (1-1.5 %). The server's c4 figure of the release check (39.4 tok/s per request at 1.63 tok/cycle = 41.4 ms per cycle) is within 0.5 ms of the engine's 41.2 ms: no host-gap lever.
* **Long context**: solo cycles barely grow (24.3 -> 24.6 ms from 8K to 63K, QS one-pass), the 4-sequence batched cycle grows 41.9 -> 43.1 -> 51.9 ms (8K / 32K / 63K): **+10 ms at 63K, about 2.2 ms per sequence**, while n = 2 grows only +2 ms. The batched graphs run the per-row lane select, not the one-pass path (`spec_batch.cpp`, `set_qsa_onepass` comment). This is option (e1).

## 3. Expert unions (decode rows, measured)

`DGXI_BG_IDLOG`: routed expert ids of every verify row; offline unions combine solo K = 2 / K = 3 cycles of the four prompts at the same cycle index (validated against the batched cycles measured directly: 4 x 2 = 43.6 measured / 43.6 offline, 2 x 3 = 30.6 / 30.6). Mean distinct experts per layer (of 256, top-8), greedy (sampled within 1 %):

| rows per seq \ seqs | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| 1 | 8.0 | 15.4 | 22.5 | 29.2 |
| 2 | 12.5 | 23.8 | 34.2 | **43.6** |
| 3 | 16.4 | 30.6 | 43.5 | **54.8** |
| 4 | 19.6 | 36.1 | 50.8 | **63.3** |

Same-sequence rows share about 55 % of their experts (2 rows 12.5, not 16), unrelated sequences almost none (2 x 1 = 15.4 of 16). The prefill-row estimates of `docs/qwen4_concurrency_plan.md` (4 x 2 = 43.5, 4 x 4 = 65.5) are confirmed on decode rows. Bytes: one more distinct expert per layer = 70.4 MB = 0.30 ms at 234 GB/s. **Widening c4 to 4 x 3 rows adds 11.2 experts per layer (0.79 GB, about 3.4 ms at B, 4.5 ms at the MoE kernels' 75 % of B); 4 x 4 adds 19.7 (about 6-8 ms).** The MoE share is about a third of the marginal row cost; the rest is the dense GEMV / HC rows (per-row arithmetic on CUDA cores).

## 4. How often each concurrency level occurs (Claude-Code-like traffic)

From the request log of the DQ "par" window (`~/pld-dumps/pld2/dqC/server.log`: 4 parallel sampled edit loops with tools, 239 requests, 447 s; decode intervals reconstructed from ttft / decode tok/s / completion):

| decoding sequences | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| share of wall | 7 % | 8 % | 8 % | 14 % | 63 % |
| share of decode time | | 9 % | 9 % | 15 % | 67 % |

98 % of cycles were batched. Prefill of the turns' new tokens (527K of 5.46M prompt tokens; 2.2K per request) runs in about 24 % of the wall, during which the others decode only between steps. A mixed window (`Gon`, PLD2) had 39 / 2 / 9 / 50 % of decode time at n = 1 / 2 / 3 / 4. With one main agent plus 1-2 subagents (the owner's typical case) n = 2-3 dominates; with 4 parallel loops n = 4 dominates.

## 5. Options

### (a) K = 2 for 2-3 sequences within 8 rows

*Code (what the seam did, what production needs).* `BPlan` already carries per-sequence `T[i]`, `row0[i]`, `row_group[]`; `spec_prep`, accept (greedy and sampled), replay, commit, `mtp_catch_ctl`, the GDN batch launches and the attention lanes all take T per sequence. Missing pieces, all built in the seam: (1) the plan with T = 1 + min(K_i, n_prod); (2) **a batched chain step**: the solo chain graph is bound to one slot (`S.dev`, `S.mctl1`, `S.mx2`), so the seam gathers each chained sequence's `mx2B[slot]` row into a contiguous buffer, writes `mtp_chain_ctl` per sequence into a 4-row ctl block, runs `spec_launch_mtp_rows_b` with a temporary chain plan (rows = chained sequences, `row_group[j] = j`, so each row's attention uses its own slot's MTP KV and `mck`), one drafter `lm_head` over those rows and `draft_pick` mode 1 per sequence (sets `draft[n_prod]`, `n_prod++`), inside the same graph; (3) the graph key gets 2 bits of T per sequence + K max (the pattern is a function of (n, n_prod) so only a handful of keys exist; capture them at warm-up). Production also needs: PLE disk staging of T rows per sequence (`ple_stage_batch` hard-codes 2 rows; `kRowsPerSeq` = 8 rows for the whole batch is enough), M1-on sequences (`draft_sample` mode 1 into `qtokB[slot][k]`; the seam refuses M1 with K > 1), PLD (d), a per-sequence policy (which of 3 sequences gets K = 1: the one with the lowest learned alpha2, using the existing per-slot `acc_pos / try_pos`; rotate on ties for fairness), stats (`n_rows`, `kh`).

*Exactness.* Greedy: every verify row is the T = 1 step bitwise regardless of its neighbours (Q5 G1, Q10.2); K only decides how many rows are verified, accept is the argmax prefix: per-sequence output == solo (measured 35 / 35 in this seam). Sampled: same one-hot accept rule on the same rows (M1 off), drafts are a deterministic function of the history; distribution-exact as the Q9 e2e gate; outputs depend on neighbours through K (owner decision already accepted). Gates: Q9 G1-G5 serve gates with K = 2 in batch, `q4m_conc_engine.py greedy` random schedules with K = 2 and partial accepts at every row, e2e chi-square in a batch of 4 with K = 2 neighbours, G3 unchanged.

*Expected.* Measured above: c2 +9 % greedy / +12 % sampled (128), +14 / +17 % (8K), +13 % (32K), +10 % (63K); c3 +3 / +4 % (128), +5 / +7 % (8K); c4 0. Per user at c2: 69.6 -> 76.1 (greedy), 64.5 -> 71.9 (sampled). Weighted by the dqC concurrency mix (9 / 9 / 15 / 67 %): about +1.5-2 % overall; by a 1-2-subagent mix (n = 2-3 most of the time): +6-10 %.

*Effort / risk.* 3-5 days (the seam is 150 lines; PLE staging, M1, policy, warm-up, gates). Risk low. **Kill:** greedy batch != solo anywhere; or c2 sampled agent-style gain < +5 % at the HTTP level.

### (b) Verify wider than 8 rows

*What limits TMAX = 8* (code read):
* union MoE: `rmoe_down` keeps `T x 9 x 576` bf16 activations in smem: 10.4 KB per row, 83 KB at 8 rows, **124 KB at 12, 166 KB at 16, above the 99 KB per block of GB10**: the down kernel must split rows into groups of <= 8 (each group its own union: experts shared between groups are read twice; across unrelated sequences that duplication is small, rho_x about 0.06) or stage h through L2; `rmoe_topk` builds the union in smem arrays of 64 entries (`s_ids[64]`, `s_first[64]`, `u_exp[64]`, `u_slot[64][8]`): T x 8 <= 64, so 128 entries and `u_slot[128][16]` at 16 rows; the 32-bit row mask is fine up to 32 rows.
* `rgemv<K, T>` / HC / `rgnorm_rows` / `rquant_rows` templates are instantiated for T <= 8; `rgemv<4096, 8>` already needed the Q10 rewrite to fit registers (255 -> 128); T = 12 / 16 needs a two-pass row tiling inside the CTA. This is the bulk of the work and decides the per-row cost.
* buffers sized by TMAX (row buffers, `g_qkv / g_conv` `TMAX x 8192` per GDN layer, logits `TMAX x V`, screening head `[TMAX][V]` slabs: 16 MB at 16 rows), `ATTN_LANES = 8` (else the per-row attention loop), PLE `kRowsPerSeq = 8` and the ids array, the screening head's R <= TMAX check, `SpecDev.draft/emit[8]` (per sequence, fine), graph keys.

*Expected* (measured per-guess cost 2.6 ms, +10 % penalty for T > 8 kernels unknown): c4 K = 2 (12 rows) about 51-52 ms per cycle; tokens 7.27 + 4 x alpha1 alpha2 (.817 x .735) = 9.67 greedy -> **+4-6 %**; sampled 6.95 + 4 x .53 = 9.07 -> **+4 %**; at the release-check acceptance (1.63 tok / cycle, alpha1 .63) **about 0**. K = 3 (16 rows, 61.5 ms) is worse than K = 2. c8 with 8 slots x 2 rows (16 rows; added sequences at 8.5-10 ms each, union 8 x 2 about 70-75 experts): about 78 ms for 13.9-14.5 tokens: **+4-6 %** over today's c8 (which runs 4 and queues 4), at -40 % per user and +13.5 GiB of slots.
*With row-invariant tensor-core rows* (#5: T = 1 shares the kernels, fixed split-K, reference activation quantiser; marginal row 1.0-1.3 ms instead of 2.2-2.6, the 8-row 4-sequence cycle itself about 34 ms): c4 K = 2 at 12 rows about 40 ms: greedy 9.67 / 40 = 242 (+35 % over 178.6), sampled 225 (+33 %), at Claude-Code acceptance about 202 vs 158 (+28 %). The byte floor of a 4 x 4 cycle (3.38 GB shared + 63 x 70.4 MB + state) is about 36 ms: the ceiling at K = 3 is 245-290 tok/s, the recipe engine's 212 is reachable exactly only on this route.

*Exactness.* Widening keeps per-row arithmetic (bitwise); #5 changes the numerics of every row including T = 1 (band gate, all row gates).
*Effort.* Widening 6-10 d; #5 10-15 d + gates. Risk medium. **Kill:** a prototype MoE gate/up + down and `rgemv` at T = 12 that is not within 1.3x of T = 8 time.

### (c) DFlash per slot in batched cycles

At 8 rows c4 has k = 1 per sequence; DFlash's first-position acceptance (.77 greedy, DQ.3) is the MTP's (.80), so no gain inside 8 rows. At c2/c3 DFlash k = 2-3 would replace the MTP chain, whose batched step now costs about 0.5 ms (DQ): DFlash's query pass (3.5 ms for 4 rows, profile2) is not cheaper. MTP beats DFlash by 9-13 % on tool-calling traffic (`docs/qwen4_mtp_k.md` 5). Effort: per-slot rings (10.5 MB each), batched query pass with per-sequence attention, the 5 tap HC pairs in `spec_launch_verify_b`, solo <-> batch hand-offs (S5 of the DFlash plan). Exact (S3 block verify). **Not recommended for Claude Code**; only relevant for no-tools long documents and only after (b).

### (d) PLD in batched cycles

How often it would fire (PLD2 shadow on Qwen4's own sampled outputs, `docs/pld2/p2_shadow_*.json`, a property of the text, so the same in batched cycles): **edit-heavy agent loops: L >= 8 match at 28 % of MTP cycle starts** (edit / Write arguments 42 %, tool calls 56 %, prose 9 %, thinking 5 %), mean accepted run 4.1 of up to 7; **long agent turns (23-77K, tools + thinking): 4.6 %**, mean 2.9. Batched cycles commit their tokens to `PldLive` already (PLD2), so the lookup is host-side and free.
* c2 / c3 (spare rows): a hitting sequence spends its 2-3 spare rows on PLD drafts instead of MTP chain drafts: min(a, 3) about 2.6 accepted against 1.8 for MTP K = 3: +0.8 tokens on 28 % of sequence-cycles, **about +7-9 % at c2 on edit-heavy traffic, +1 % on long agent turns**.
* c4 (8 rows): a hit can only take rows from neighbours (each loses alpha1 = .7-.8 per row taken): break-even. Worth it only with 12-16 rows.
Exactness: PLD2's rule (choice from history only, M1 off, drafts one-hot, verified like MTP rows); the PLD2 synthetic seam and e2e gates carry over. Effort: 1-2 d on top of (a) (H2D copy of the drafts into `devB[slot].draft` before the graph, T from the plan, PLE staging of the PLD rows, auto-K offsets as PLD2). Kill: edit-set HTTP c2 < +3 % over (a).

### (e1) Batched long-context attention / select

Measured: 4 sequences at 62-70K cost 51.9 ms per cycle against 41.9 ms at 8K (+10 ms), n = 2 +2 ms, solo +0.3 ms. The batched graphs do not use QS one-pass select (`set_qsa_onepass`: "the batched graphs do not use the one-pass path"); select / split per row run as lanes. If the batched growth came down to the solo slope (about 0.3 ms per sequence): **c4 at about 63K 135 -> about 163 tok/s (+20 %)**, at 32K about +3 %, short contexts 0. Not measured: sequences beyond 65,536 rows (long-select kernels, per-row loop in the batched path: `attn_lanes_ && !sel_needs_long()`), likely worse. Exact if the select keeps QS's arithmetic (QS gates). Effort: 1 d nsys of the batched cycle at 32K / 63K / 100K (attribution: select vs split vs combine), then 3-5 d to run one-pass select per sequence (its rows share the key pass) or multi-CTA select in the lanes. **Kill:** attribution shows < 3 ms recoverable at 63K.

### (e2) Other scheduling

* Prefill/decode overlap: measured useless in Q9b (both saturate the GPU).
* Host / sampler: server cycle within 0.5 ms of the engine; sampled +1.2 %. No lever.
* Prefill in agent loops: 24 % of the wall in the dqC window (2.2K new tokens per turn, steps of up to 4,096 rows stall the others). Batching the short prefills of several sequences (each streams all experts once) is exact (prefill rows are already the GEMM path) but not a "guesses" lever; separate study.
* Fairness for (a) at n = 3: rotate the sequence that stays at K = 1, or give it to the lowest alpha2.

## 6. Exactness summary

| option | greedy per sequence == solo | sampled |
|---|---|---|
| (a) | yes, bitwise: measured 35 / 35 in the seam (rows are T = 1 steps, accept per sequence) | distribution-exact (one-hot accept, M1 off; M1 on needs q rows for the chain drafts: `draft_sample` mode 1); depends on neighbours through K (accepted) |
| (b) widening | yes if per-row arithmetic unchanged (G1 at T = 2..16) | as today |
| (b) + #5 | new numerics for every row incl. T = 1: band gate + all row gates | as today |
| (c) | yes (S2 exact) | S3 block verify |
| (d) | yes (PLD1 / PLD2 gates) | PLD2 rule (history-only choice) |
| (e1) | yes (QS-style bitwise select) | as today |

## 7. Expected aggregate tok/s (engine level, sampled agent-style prompts unless noted)

| | c2 | c3 | c4 short | c4 at about 63K (greedy) | per user c2 / c4 |
|---|---|---|---|---|---|
| today | 128.9 | 154.7 | 168.5 | 135.4 | 64.5 / 42.1 |
| + (a) | 143.9 (+12 %) | 161.1 (+4 %) | 168.5 | 135.4 | 71.9 / 42.1 |
| + (a) + (d) edit-heavy | about 155 (+20 %) | about 166 (+7 %) | 168.5 | 135.4 | |
| + (e1) | | | 168.5 | about 160 (+18-20 %) | |
| + (b) widening only, K = 2 | | | about 175 (+4 %) | | |
| + (b) with #5 rows | | | about 225 (+33 %) | | about 56 at c4 |

HTTP numbers will be lower (prefill, 24 % of wall in agent loops); the relative decode gains carry over.

## 8. Recommended plan

1. **(a) + (d) as one "row allocator" for batched cycles** (5-7 d). Per cycle: each sequence gets 2 rows; spare rows (8 - 2n) go to sequences in order of expected tokens per row (PLD hit with L >= 8 first, then MTP chain by learned alpha2), K <= 2 by default (K = 3 only above an alpha3 threshold). Batched MTP chain step as in the seam. Gates as in 5(a). Go/no-go: HTTP c2 sampled agent turns >= +7 %, c3 >= +2 %, c4 unchanged within 1 %, all Q9 gates.
2. **(e1) batched long-context select** (1 d nsys, then 3-5 d). Go if >= 3 ms of the +10 ms at 63K is attributable to select / split per sequence.
3. **Row cost before width** (decision point, 3-4 d prototype): exact row-invariant tensor-core MoE gate/up + down and one `rgemv` at T = 8 / 12 / 16 against today's kernels. Only if T = 12 costs <= 1.3x T = 8: TMAX 16 + #5 (15-25 d), then K = 2 at c4, PLD with wide rows, and 8 slots for c8.
4. Do not build DFlash per slot or a TMAX 16 build on today's kernels.

## 9. Box state

* dgxi was stopped (`docker compose -f docker/compose.q4m.yml stop`) for one GPU window (`bg_smoke` 2 min + `bg_w1` 16:11-16:24 CET, lock `/tmp/q4m-gpu.lock`) and restored with `docker compose -f docker/compose.q4m.yml up -d` (no build): container `dgxi` healthy, `/health` 200. Other containers untouched.
* Left on the box: `~/src/dgx-infer-q4m-bg` (copy of `-q4m-main` + the seam in `spec_batch.cpp` / `spec.cpp`, `build/main`, results in `build/bg/`, 317 MB + build). Nothing committed; no engine code changed in the repo.
* Reproduce: `cd ~/src/dgx-infer-q4m-bg && MODEL=$HOME/models/qwen4-35b-a3b-nvfp4-lil-mtp1207 BUILD=build/main DOCKER_OPTS="-e DGXI_MTP_EXP_FP4=1 -e DGXI_MTP_DENSE_FP8=1 -e DGXI_MTP_HEAD_FP8=1 -e DGXI_QSA_ONEPASS=1 -v $HOME/src/dgx-infer-q4m-q4/goldens:/goldens:ro" tools/q4m_cuda/run_gpu_conc.sh bg tools/q4m_cuda/bg_w.sh cost cost8k ids ctx`; analysis `cost_an.py cost.json`, `ids_an.py ids.bin ids.json`.

Caveats: engine level, one window, 4 short prompts (2 reps) plus 4 at 8K and 4 per long length (1 rep); sampled single runs carry +-5 % text noise (the c2 K = 3 sampled +16 % vs K = 2 +12 % is within it); the 63K set stayed below 65,536 rows; (b), (c), (d) and the #5 figures are models built on the measured costs, not measurements.
