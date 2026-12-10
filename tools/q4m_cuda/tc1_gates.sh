#!/usr/bin/env bash
# TC1 gate steps (docs/qwen4_tc_stage1_plan.md), each in its own GPU window via tc1_w.sh (TC=1 unless the step says otherwise). Logs / JSON: build/tc1/.
# usage (box, from the work dir): tools/q4m_cuda/tc1_gates.sh STEP...
#   e2e       fast T = 1 teacher-forced band (q4m_fast_gates e2e, p0-p4, 320 steps) bf16 KV, TC on and TC off, plus parity (graph / eager / PDL)
#   e2e8      the same with fp8 KV
#   rows      Q5 G1 / G2: verify rows T = 2..8 == T = 1 step bitwise (+ partial accept), bf16 and fp8 KV, TC on
#   greedy    Q5 G3: generate_spec == generate_fast (MTP), K 1..7 + auto, bf16; fp8 K 1,3,7,auto; TC on
#   layers    the Q3 per-stage gate of the fast path against the Q2 reference (report: which stages moved), TC on
#   df        DFlash: S2 exact (spec == generate_fast, k 0..7, two draft heads), Q5 G3 with the DFlash drafter, 4-slot concurrent greedy (a2_w.sh)
#   pld       PLD / A2 exact sets (pld2_w.sh pexact a2exact g3df)
#   conc      4-slot concurrent greedy (MTP; batched cycles == solo) and batched sampled == solo sampled (q4m_conc_engine.py)
#   conce2e   batched sampled cycles against non-speculative sampling: distribution gate (chi-square, q4m_conc_engine.py e2e)
#   m1        sampled: seed reproducibility (temperature 0 == generate_fast) and spec-vs-non-spec first tokens (q4m_m1_gates seed, e2e)
#   scr       SH2 under TC: greedy + sampled dumps with the screening head on (check mode: every launch also runs the full head and counts bound
#             violations) and off; the dumps must be identical
#   samp      Q9 sampling gates (q4m_spec_samp.py sampler, accept, e2e)
#   speed     TC on and off (same build): T = 1 decode (q4m_fast_bench, 128 / 8192 ctx), MTP cycle ms at fixed K = 1..7 (T = 2..8; greedy, strata128 / l32k),
#             4-sequence batched cycles (q4m_conc_engine stage0, 1..4 sequences, K = 1)
#   needle    needles 32K / 64K / 128K (5 depths x 2), spec_generate, TC on and off (q4m_lx_run.py needles)
#   long      24K-128K decode teacher-forced band, ours with TC on and off (tc1_long_band.py ours; needs build/tc1/long_cutlass from tc1_vllm_long.sh gold)
cd "$(dirname "$0")/../.."
O=build/tc1
mkdir -p $O
W=tools/q4m_cuda/tc1_w.sh
D=tools/q4m_cuda
G=/goldens/q4m/cutlass_a
V="cutlass=/goldens/q4m/tf_cutlass.json,auto=/goldens/q4m/tf_auto.json"
V8="cutlass=/goldens/q4m/tf8_cutlass.json,auto=/goldens/q4m/tf8_auto.json"
for step in "$@"; do
  case $step in
    e2e)    TC=1 $W e2e_on bash -c "python3 $D/q4m_fast_gates.py --model /model --golden $G --vllm $V --mode parity,e2e --out $O/e2e_on.json > $O/e2e_on.log 2>&1;
                                    DGXI_TC_ROWS=0 python3 $D/q4m_fast_gates.py --model /model --golden $G --vllm $V --mode e2e --out $O/e2e_off.json > $O/e2e_off.log 2>&1" ;;
    e2e8)   TC=1 $W e2e8 bash -c "python3 $D/q4m_fast_gates.py --model /model --golden /goldens/q4m/fp8kv_cutlass --vllm $V8 --kv-fp8 --mode e2e --out $O/e2e8_on.json > $O/e2e8_on.log 2>&1;
                                  DGXI_TC_ROWS=0 python3 $D/q4m_fast_gates.py --model /model --golden /goldens/q4m/fp8kv_cutlass --vllm $V8 --kv-fp8 --mode e2e --out $O/e2e8_off.json > $O/e2e8_off.log 2>&1" ;;
    rows)   TC=1 $W rows bash -c "python3 $D/q4m_spec_gates.py --model /model --golden $G --mode rows --out $O/rows_bf16.json > $O/rows_bf16.log 2>&1;
                                  python3 $D/q4m_spec_gates.py --model /model --golden $G --mode rows --kv-fp8 --out $O/rows_fp8.json > $O/rows_fp8.log 2>&1" ;;
    greedy) TC=1 $W greedy bash -c "python3 $D/q4m_spec_gates.py --model /model --golden $G --mode greedy --max-seq 6144 --n 160 --out $O/greedy_bf16.json > $O/greedy_bf16.log 2>&1;
                                    python3 $D/q4m_spec_gates.py --model /model --golden $G --mode greedy --kv-fp8 --k 1,3,7,0 --max-seq 6144 --n 160 --out $O/greedy_fp8.json > $O/greedy_fp8.log 2>&1" ;;
    layers) TC=1 $W layers python3 $D/q4m_fast_gates.py --model /model --golden $G --mode layers --out $O/layers_on.json > $O/layers_on.log 2>&1 ;;
    df)     EXTRA_OPTS="-v $HOME/models/qwen4-dflash2:/ckpt:ro" TC=1 MAXMIN=44 $W df tools/q4m_dflash/a2_w.sh tc1 s2exact g3 conc > $O/df.log 2>&1 ;;
    pld)    EXTRA_OPTS="-v $HOME/models/qwen4-dflash2:/ckpt:ro" TC=1 MAXMIN=44 $W pld tools/q4m_dflash/pld2_w.sh tc1 pexact a2exact g3df > $O/pld.log 2>&1 ;;
    conc)   TC=1 $W conc bash -c "python3 $D/q4m_conc_engine.py greedy --model /model --json $O/conc_greedy.json > $O/conc_greedy.log 2>&1;
                                  python3 $D/q4m_conc_engine.py sampbatch --model /model --json $O/conc_samp.json > $O/conc_samp.log 2>&1" ;;
    conce2e) TC=1 MAXMIN=100 $W conce2e python3 $D/q4m_conc_engine.py e2e --model /model --N ${NE2E:-1200} --json $O/conc_e2e.json > $O/conc_e2e.log 2>&1 ;;
    m1)     TC=1 $W m1 tools/q4m_cuda/m1_w.sh tc1 seed e2e > $O/m1.log 2>&1 ;;
    scr)    TC=1 EXTRA_OPTS="-e DGXI_SCREEN_CHECK=1" $W scr_on tools/q4m_cuda/m1_w.sh tc1scr1 greedy sampdump > $O/scr_on.log 2>&1
            TC=1 EXTRA_OPTS="-e DGXI_SCREEN_HEAD=0" $W scr_off tools/q4m_cuda/m1_w.sh tc1scr0 greedy sampdump > $O/scr_off.log 2>&1 ;;
    long)   TC=1 MAXMIN=44 $W long_on python3 $D/tc1_long_band.py ours --golden /src/build/tc1/long_cutlass --prompts ${LPROMPTS:-l24k,l32k,l48k,l64k,l96k,l128k} \
              --max-seq 131200 --out $O/long_on.json > $O/long_on.log 2>&1
            TC=0 MAXMIN=44 $W long_off python3 $D/tc1_long_band.py ours --golden /src/build/tc1/long_cutlass --prompts ${LPROMPTS:-l24k,l32k,l48k,l64k,l96k,l128k} \
              --max-seq 131200 --out $O/long_off.json > $O/long_off.log 2>&1 ;;
    speed)  for tc in 1 0; do
              TC=$tc MAXMIN=44 $W speed$tc bash -c "python3 $D/q4m_fast_bench.py --model /model --ctx 128,8192 --variants graph_pdl --out $O/fast_tc$tc.json > $O/fast_tc$tc.log 2>&1;
                python3 $D/q4m_mtpk_bench.py --model /model --prompts strata128,l32k --mode greedy --cfg k1:1,k2:2,k3:3,k4:4,k5:5,k6:6,k7:7 --reps 3 --dv 65536 \
                  --dv-order /src/server/draft_order_q4m.bin --tag tc$tc --out $O/mtpk_tc$tc.json > $O/mtpk_tc$tc.log 2>&1;
                python3 $D/q4m_conc_engine.py stage0 --model /model --json $O/stage0_tc$tc.json > $O/stage0_tc$tc.log 2>&1"
            done ;;
    needle) for tc in 1 0; do
              TC=$tc MAXMIN=44 $W needle$tc python3 $D/q4m_lx_run.py --needles /src/build/tc1/needles --lens 32k,64k,128k --do needles --max-seq 131200 \
                --out $O/needles_tc$tc.json > $O/needles_tc$tc.log 2>&1
            done ;;
    samp)   TC=1 MAXMIN=100 $W samp python3 $D/q4m_spec_samp.py --model /model --mode sampler,accept,e2e --n 4000 --out $O/samp.json > $O/samp.log 2>&1 ;;
  esac
done
