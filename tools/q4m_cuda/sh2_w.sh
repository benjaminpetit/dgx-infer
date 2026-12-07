#!/usr/bin/env bash
# SH2 gate window body (screening lm_head, docs/qwen4_screen_head_plan.md section 6): run through tools/q4m_cuda/run_gpu_conc.sh (cwd /src, model /model, drafter /ckpt,
# goldens /goldens):
#   DOCKER_OPTS="-v $HOME/models/qwen4-dflash2:/ckpt:ro -v $HOME/src/dgx-infer-q4m/goldens:/goldens:ro" BUILD=build/q4m_build \
#     tools/q4m_cuda/run_gpu_conc.sh sh2 tools/q4m_cuda/sh2_w.sh MODE STEP...
# MODE: off (DGXI_SCREEN_HEAD=0, today's head) | on (screening head) | check (screening head + the full head every launch, counts bound violations)
# Output of every step: build/q4m/sh2/<MODE>_<step>.json (token dumps where the step has them); compare off vs on with tools/q4m_cuda/sh2_cmp.py.
cd /src
MODE=$1; shift
case $MODE in
  off) export DGXI_SCREEN_HEAD=0 ;;
  on) export DGXI_SCREEN_HEAD=1 ;;
  check) export DGXI_SCREEN_HEAD=1 DGXI_SCREEN_CHECK=1 ;;
  dflt) unset DGXI_SCREEN_HEAD ;;  # the code default (on)
esac
export DGXI_DFLASH_DIR=/ckpt
D=tools/q4m_cuda
O=build/q4m/sh2
mkdir -p $O
DVO=/src/server/draft_order_q4m.bin
GM="python3 $D/q4m_m1_gates.py --model /model --max-seq 9216 --dv-order $DVO --dv 65536"
for S in "$@"; do
  echo "=== $MODE $S $(date -Is)"
  case $S in
    g12)      python3 $D/q4m_spec_gates.py --model /model --golden /goldens/q4m/cutlass_a --out $O/${MODE}_g12.json --mode rows --max-seq 8192 ;;
    g3)       python3 $D/q4m_spec_gates.py --model /model --golden /goldens/q4m/cutlass_a --out $O/${MODE}_g3.json --mode greedy --max-seq 8192 ;;
    g3df)     DGXI_SPEC_DRAFTER=dflash python3 $D/q4m_spec_gates.py --model /model --golden /goldens/q4m/cutlass_a --out $O/${MODE}_g3df.json --mode greedy --max-seq 8192 ;;
    greedy)   $GM --mode greedy --prompts chat1,code2,strata128,strata8k --k 1,3,0 --greedy-out $O/${MODE}_greedy.json --out $O/${MODE}_greedy_gate.json ;;
    greedy_df) DGXI_SPEC_DRAFTER=dflash $GM --mode greedy --prompts chat1,code2,strata128,strata8k --k 1,3,0 --greedy-out $O/${MODE}_greedy_df.json --out $O/${MODE}_greedy_df_gate.json ;;
    samp)     $GM --mode sampdump --prompts chat1,code2,strata128 --k 1,3,0 --greedy-out $O/${MODE}_samp.json --out $O/${MODE}_samp_gate.json ;;
    samp_m1)  DGXI_SPEC_Q=1 $GM --mode sampdump --prompts chat1,code2,strata128 --k 1,3,0 --greedy-out $O/${MODE}_samp_m1.json --out $O/${MODE}_samp_m1_gate.json ;;
    samp_m0)  DGXI_SPEC_Q=0 $GM --mode sampdump --prompts chat1,code2,strata128 --k 1,3,0 --greedy-out $O/${MODE}_samp_m0.json --out $O/${MODE}_samp_m0_gate.json ;;
    samp_df)  DGXI_SPEC_DRAFTER=dflash DGXI_DF_SAMPLED=1 $GM --mode sampdump --prompts chat1,code2,strata128 --k 1,3,0 --greedy-out $O/${MODE}_samp_df.json --out $O/${MODE}_samp_df_gate.json ;;
    sampbatch) python3 $D/q4m_conc_engine.py sampbatch --model /model --json $O/${MODE}_sampbatch.json ;;
    conc)     python3 $D/q4m_conc_engine.py greedy --model /model --prompts strata128,bench128,chat1,code2 --json $O/${MODE}_conc.json ;;
    s2exact)  python3 tools/q4m_dflash/s2_gates.py exact --prompts ${PROMPTS:-chat1,code2,strata128,strata8k,p0,p1,p2,p3,p4} --k ${KS:-1,2,3,4,5,7} --dv ${DVS:-32768,0} --n 160 --dv-order $DVO --out $O/${MODE}_s2exact.json ;;
    speed)    python3 tools/q4m_dflash/s2_gates.py speed --prompts ${PROMPTS:-strata128,strata8k} --k 3 --dv 32768 --n 256 --reps ${REPS:-5} --dv-order $DVO --out $O/${MODE}_speed_$(date +%H%M).json ;;
    sbench)   $GM --mode sbench --prompts strata128,chat1 --k 3 --reps 5 --out $O/${MODE}_sbench_$(date +%H%M).json ;;
    t1)       python3 $D/q4m_fast_bench.py --model /model --ctx 128,8192 --out $O/${MODE}_t1_$(date +%H%M).json ;;
    q7ref)    mkdir -p build/q4m/q7 && python3 $D/q4m_make_prompts.py --model /model --golden /goldens/q4m/cutlass_a --out build/q4m/q7/prompts.json && python3 $D/q4m_serve_check.py ref --prompts build/q4m/q7/prompts.json --out build/q4m/q7/ref.json ;;
    bench)    python3 $D/q4m_screen_bench.py --model /model --data build/screen --out $O/${MODE}_bench.json ;;
    probe)    python3 $D/q4m_screen_probe.py --mode real,adv --out $O/${MODE}_probe.json ;;
  esac
  echo "=== $MODE $S done rc=$? $(date -Is)"
done
