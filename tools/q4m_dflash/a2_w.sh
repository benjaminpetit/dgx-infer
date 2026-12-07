#!/usr/bin/env bash
# A2 GPU window body (run through tools/q4m_cuda/run_gpu_conc.sh). cwd /src in the container, model /model, drafter /ckpt, goldens /goldens.
#   DOCKER_OPTS="-v $HOME/models/qwen4-dflash2:/ckpt:ro -v $HOME/src/dgx-infer-q4m/goldens:/goldens:ro" BUILD=build/main MAXMIN=45 \
#     tools/q4m_cuda/run_gpu_conc.sh a2 tools/q4m_dflash/a2_w.sh TAG STEP...
# STEP: exact (adaptive default P1 kq 5 tau .3) | exact_tau1 | exact_tau6 | exact_k7 | exact_p0 | speed | s2exact | g3 | serve | conc | smoke
cd /src
TAG=$1; shift
D=tools/q4m_dflash
O=build/q4m/a2
mkdir -p $O build/q4m/s4
DVO=/src/server/draft_order_q4m.bin
export DGXI_DFLASH_DIR=/ckpt
for S in "$@"; do
  echo "=== $TAG $S $(date -Is)"
  case $S in
    smoke)      python3 $D/a2_gates.py exact --prompts strata128,chat1 --n 64 --dv 65536 --dv-order $DVO --force-t 2,6 --out $O/${TAG}_smoke.json ;;
    exact)      python3 $D/a2_gates.py exact --prompts ${PROMPTS:-strata128,bench128,chat1,code2,strata8k,l8k,p0,p1,p2,p3,p4,agent} --dv 65536,0 --dv-order $DVO --out $O/${TAG}_exact.json ;;
    exact_tau1) DGXI_DF_TAU=0.1 python3 $D/a2_gates.py exact --prompts ${PROMPTS:-strata128,chat1,code2,p0,p2,agent} --dv 65536 --dv-order $DVO --out $O/${TAG}_exact_tau1.json ;;
    exact_tau6) DGXI_DF_TAU=0.6 python3 $D/a2_gates.py exact --prompts ${PROMPTS:-strata128,chat1,code2,p0,p2,agent} --dv 65536 --dv-order $DVO --out $O/${TAG}_exact_tau6.json ;;
    exact_k7)   DGXI_DF_KMAX=7 python3 $D/a2_gates.py exact --prompts ${PROMPTS:-strata128,chat1,code2,p0,p2,agent} --dv 65536 --dv-order $DVO --out $O/${TAG}_exact_k7.json ;;
    exact_p0)   DGXI_DF_ADAPT=1 python3 $D/a2_gates.py exact --prompts ${PROMPTS:-strata128,chat1,code2,p0,p2,agent} --dv 65536 --dv-order $DVO --out $O/${TAG}_exact_p0.json ;;
    speed)      python3 $D/a2_gates.py speed ${SPROMPTS:+--prompts $SPROMPTS} --dv 65536 --dv-order $DVO --n 256 --reps ${REPS:-3} --out $O/${TAG}_speed.json ;;
    speed_k7)   DGXI_DF_KMAX=7 python3 $D/a2_gates.py speed --dv 65536 --dv-order $DVO --n 256 --reps ${REPS:-3} --out $O/${TAG}_speed_k7.json ;;
    speed_p0)   DGXI_DF_ADAPT=1 python3 $D/a2_gates.py speed --dv 65536 --dv-order $DVO --n 256 --reps ${REPS:-3} --out $O/${TAG}_speed_p0.json ;;
    s2exact)    python3 $D/s2_gates.py exact --prompts ${PROMPTS:-chat1,code2,strata128,strata8k,p0,p1,p2,p3,p4} --k ${KS:-0,1,2,3,4,5,7} --dv ${DVS:-32768,0} --n 160 --dv-order $DVO --out $O/${TAG}_s2exact.json ;;
    g3)         DGXI_SPEC_DRAFTER=dflash DGXI_DV_ORDER=$DVO python3 tools/q4m_cuda/q4m_spec_gates.py --model /model --golden /goldens/q4m/cutlass_a --out $O/${TAG}_g3.json --mode greedy --max-seq 8192 ;;
    serve)      DGXI_SPEC_DRAFTER=dflash DGXI_DF_RING_HASH=1 python3 $D/s4_gates.py serve --ref build/q4m/s4/ref.json --json $O/${TAG}_serve.json ;;
    conc)       DGXI_SPEC_DRAFTER=dflash DGXI_DV_ORDER=$DVO python3 tools/q4m_cuda/q4m_conc_engine.py greedy --model /model --prompts strata128,bench128,chat1,code2 --json $O/${TAG}_conc.json ;;
  esac
  echo "=== $TAG $S done rc=$? $(date -Is)"
done
