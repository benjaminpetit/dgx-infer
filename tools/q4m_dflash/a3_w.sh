#!/usr/bin/env bash
# A3 GPU window body (run through tools/q4m_cuda/run_gpu_conc.sh). cwd /src in the container, model /model, drafter /ckpt, goldens /goldens.
#   DOCKER_OPTS="-v $HOME/models/qwen4-dflash2:/ckpt:ro -v $HOME/src/dgx-infer-q4m/goldens:/goldens:ro" BUILD=build/main MAXMIN=45 \
#     tools/q4m_cuda/run_gpu_conc.sh a3 tools/q4m_dflash/a3_w.sh TAG STEP...
# STEP: synth | neg | seed | e2e | extra | speed | speed_tau (tau sweep) | greedy (A2 gates on this build: a2 exact, s2 exact, G3) | conc_sampled | conc_e2e
cd /src
TAG=$1; shift
D=tools/q4m_dflash
O=build/q4m/a3
mkdir -p $O
DVO=/src/server/draft_order_q4m.bin
export DGXI_DFLASH_DIR=/ckpt
export DGXI_DF_SAMPLED=1   # sampled requests draft with DFlash only with it (the deployment default of docker/compose.q4m.yml); the engine gates of a3_gates.py refuse to run without it
for S in "$@"; do
  echo "=== $TAG $S $(date -Is)"
  case $S in
    synth)  python3 $D/a3_gates.py synth --n-synth ${NS:-400000} --out $O/${TAG}_synth.json ;;
    neg)    python3 $D/a3_gates.py neg --n-neg ${NN:-1600000} --out $O/${TAG}_neg.json ;;
    negscan) python3 $D/a3_gates.py negscan --n-neg ${NN:-200000} --out $O/${TAG}_negscan.json ;;
    seed)   python3 $D/a3_gates.py seed --dv-order $DVO --out $O/${TAG}_seed.json ;;
    e2e)    python3 $D/a3_gates.py e2e --dv-order $DVO --n ${N:-3000} --e2e-only "${ONLY:-}" --out $O/${TAG}_e2e${ONLY:+_$ONLY}.json ;;
    extra)  python3 $D/a3_gates.py extra --dv-order $DVO --n-extra ${N:-3000} --out $O/${TAG}_extra.json ;;
    speed)  python3 $D/a3_gates.py speed --dv-order $DVO --prompts ${SPROMPTS:-strata128,chat1,code2,strata8k} --reps ${REPS:-5} --out $O/${TAG}_speed${SUF:-}.json ;;
    speed_t2) DGXI_DF_TAU_SAMPLED=0.2 python3 $D/a3_gates.py speed --dv-order $DVO --prompts ${SPROMPTS:-strata128,chat1,code2,strata8k} --reps ${REPS:-5} --out $O/${TAG}_speed_t2.json ;;
    speed_t45) DGXI_DF_TAU_SAMPLED=0.45 python3 $D/a3_gates.py speed --dv-order $DVO --prompts ${SPROMPTS:-strata128,chat1,code2,strata8k} --reps ${REPS:-5} --out $O/${TAG}_speed_t45.json ;;
    greedy) bash $D/a2_w.sh $TAG ${GSTEPS:-exact s2exact g3 conc} ;;
    conc_sampled) python3 tools/q4m_cuda/q4m_conc_engine.py sampled --model /model --prompts strata128,bench128,chat1,code2 --json $O/${TAG}_conc_sampled.json ;;
    conc_e2e)     python3 tools/q4m_cuda/q4m_conc_engine.py e2e --model /model --N ${N:-1200} --json $O/${TAG}_conc_e2e.json ;;
  esac
  echo "=== $TAG $S done rc=$? $(date -Is)"
done
