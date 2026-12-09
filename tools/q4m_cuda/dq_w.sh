#!/usr/bin/env bash
# DQ (drafter quantisation) window body: cwd /src, model /model, goldens /goldens, DFlash checkpoint /ckpt (mount via DOCKER_OPTS). usage (through run_gpu_conc.sh):
#   dq_w.sh TAG "ENV=1 ENV2=1" STEP...      the second argument is a space separated list of env assignments for the DQ switches ("-" = none)
# switches: DGXI_MTP_EXP_FP4 DGXI_MTP_DENSE_FP8 DGXI_MTP_HEAD_FP8 DGXI_DF_HEAD_FP8 DGXI_DF_MLP_FP4
cd /src
TAG=$1; shift
DQV=$1; shift
[ "$DQV" = "-" ] && DQV=""
O=build/q4m/dq; mkdir -p $O
DVO=/src/server/draft_order_q4m.bin
export DGXI_DV_ORDER=$DVO
for kv in $DQV; do export "$kv"; done
DRAFT=${DRAFT:-mtp}
export DGXI_SPEC_DRAFTER=$DRAFT
[ "$DRAFT" = dflash ] && export DGXI_DFLASH_DIR=/ckpt
B="python3 tools/q4m_cuda/q4m_mtpk_bench.py --model /model --dv-order $DVO"
for S in "$@"; do
  echo "=== $TAG $S [$DQV] $(date -Is)"
  case $S in
    g3)    python3 tools/q4m_cuda/q4m_spec_gates.py --model /model --golden /goldens/q4m/cutlass_a --out $O/${TAG}_g3.json --mode greedy --max-seq 8192 ;;
    seed)  python3 tools/q4m_cuda/q4m_spec_samp.py --model /model --out $O/${TAG}_seed.json --mode seed,accept ;;
    e2e)   python3 tools/q4m_cuda/q4m_spec_samp.py --model /model --out $O/${TAG}_e2e.json --mode e2e,extra --n ${N:-4000} --n-extra ${NX:-1500} ;;
    extra) python3 tools/q4m_cuda/q4m_spec_samp.py --model /model --out $O/${TAG}_extra.json --mode extra --n-extra ${NX:-1500} ;;
    conc_greedy)  python3 tools/q4m_cuda/q4m_conc_engine.py greedy --model /model --prompts strata128,bench128,chat1,code2 --json $O/${TAG}_conc_greedy.json ;;
    conc_sampled) python3 tools/q4m_cuda/q4m_conc_engine.py sampled --model /model --prompts strata128,bench128,chat1,code2 --json $O/${TAG}_conc_sampled.json ;;
    conc_e2e)     python3 tools/q4m_cuda/q4m_conc_engine.py e2e --model /model --N ${N:-1200} --json $O/${TAG}_conc_e2e.json ;;
    four)  $B --tag $TAG --prompts strata128,chat1,code2,strata8k --mode ${BM:-greedy,sampled} --reps ${REPS:-3} --cfg ${CF:-k2:2} --out $O/${TAG}_four.json ;;
    a1)    $B --tag $TAG --prompts bench128,l8k,p0,p1,p2,p3,p4,agent,l14k --mode ${BM:-greedy,sampled} --reps ${REPS:-3} --cfg ${CF:-k2:2} --out $O/${TAG}_a1.json ;;
    gm1)   python3 tools/q4m_cuda/q4m_m1_gates.py --model /model --mode sampdump --prompts chat1,code2,strata128 --k 1,3,0 --max-seq 9728 --dv-order $DVO --greedy-out $O/${TAG}_samp.json ;;
    # DFlash steps (DRAFT=dflash)
    df_speed)  python3 tools/q4m_dflash/a2_gates.py speed --prompts ${SPROMPTS:-strata128,chat1,code2,strata8k} --dv 65536 --dv-order $DVO --n 256 --reps ${REPS:-3} --out $O/${TAG}_dfspeed.json ;;
    df_acc)    python3 tools/q4m_dflash/s2_gates.py acc --prompts ${PROMPTS:-strata128,bench128,chat1,code2,strata8k,l8k,p0,p1,p2,p3,p4} --k 3 --dv 65536 --n 256 --dv-order $DVO --out $O/${TAG}_dfacc.json ;;
    df_exact)  python3 tools/q4m_dflash/s2_gates.py exact --prompts ${PROMPTS:-chat1,code2,strata128,strata8k,p0,p1,p2,p3,p4} --k ${KS:-1,3,5,7} --dv 65536 --n 160 --dv-order $DVO --out $O/${TAG}_dfexact.json ;;
    df_greedy) python3 tools/q4m_dflash/s3_gates.py greedy --df 1 --dv-order $DVO --prompts chat1,code2,strata128,strata8k --k 1,3,5,7 --greedy-out $O/${TAG}_greedy_df.json ;;
    df_seed)   python3 tools/q4m_dflash/s3_gates.py seed --dv-order $DVO --out $O/${TAG}_dfseed.json ;;
    df_e2e)    python3 tools/q4m_dflash/s3_gates.py e2e --dv-order $DVO --n ${N:-3000} --out $O/${TAG}_dfe2e.json ;;
  esac
  echo "=== $TAG $S done rc=$? $(date -Is)"
done
