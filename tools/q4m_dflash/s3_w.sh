#!/usr/bin/env bash
# S3 GPU window body (run through tools/q4m_cuda/run_gpu_conc.sh: lock, 60 GiB floor, watchdog). cwd /src in the container, model /model, drafter /ckpt, goldens /goldens.
#   DOCKER_OPTS="-v $HOME/models/qwen4-dflash2:/ckpt:ro -v $HOME/src/dgx-infer-q4m/goldens:/goldens:ro" BUILD=build/s3a MAXMIN=150 \
#     tools/q4m_cuda/run_gpu_conc.sh s3 tools/q4m_dflash/s3_w.sh TAG STEP...
cd /src
TAG=$1; shift
D=tools/q4m_dflash
O=build/q4m/s3
mkdir -p $O
DVO=/src/server/draft_order_q4m.bin
for S in "$@"; do
  echo "=== $TAG $S $(date -Is)"
  case $S in
    synth)  python3 $D/s3_gates.py synth --out $O/${TAG}_synth.json --n-synth ${NS:-400000} ;;
    seed)   python3 $D/s3_gates.py seed --dv-order $DVO --out $O/${TAG}_seed.json ;;
    e2e)    python3 $D/s3_gates.py e2e --dv-order $DVO --n ${N:-3000} --e2e-only "${ONLY:-}" --out $O/${TAG}_e2e${ONLY:+_$ONLY}.json ;;
    extra)  python3 $D/s3_gates.py extra --dv-order $DVO --n-extra ${N:-3000} --out $O/${TAG}_extra.json ;;
    speed)  python3 $D/s3_gates.py speed --dv-order $DVO --prompts ${PROMPTS:-strata128,chat1,code2,strata8k} --k ${KS:-2,3,4,5} --reps ${REPS:-5} --out $O/${TAG}_speed.json ;;
    greedy_df)  python3 $D/s3_gates.py greedy --df 1 --dv-order $DVO --prompts ${PROMPTS:-chat1,code2,strata128,strata8k} --k ${KS:-1,3,5,7} --greedy-out $O/${TAG}_greedy_df.json ;;
    greedy_mtp) python3 $D/s3_gates.py greedy --df 0 --dv-order $DVO --prompts ${PROMPTS:-chat1,code2,strata128,strata8k} --k ${KS:-1,3} --greedy-out $O/${TAG}_greedy_mtp.json ;;
    sampdump)   python3 tools/q4m_cuda/q4m_m1_gates.py --mode sampdump --prompts ${PROMPTS:-chat1,code2,strata128} --k ${KS:-1,3,0} --dv 65536 --dv-order $DVO --greedy-out $O/${TAG}_sampdump.json ;;
    conc_greedy)  python3 tools/q4m_cuda/q4m_conc_engine.py greedy --model /model --prompts strata128,bench128,chat1,code2 --json $O/${TAG}_conc_greedy.json ;;  # DOCKER_OPTS: -e DGXI_SPEC_DRAFTER=dflash -e DGXI_DF_SAMPLED=1 -e DGXI_DFLASH_DIR=/ckpt -e DGXI_DV_ORDER=/src/server/draft_order_q4m.bin
    conc_sampled) python3 tools/q4m_cuda/q4m_conc_engine.py sampled --model /model --prompts strata128,bench128,chat1,code2 --json $O/${TAG}_conc_sampled.json ;;
    conc_e2e)     python3 tools/q4m_cuda/q4m_conc_engine.py e2e --model /model --N ${N:-1200} --json $O/${TAG}_conc_e2e.json ;;
    g3)   python3 tools/q4m_cuda/q4m_spec_gates.py --model /model --golden /goldens/q4m/cutlass_a --out $O/${TAG}_g3.json --mode greedy --max-seq 8192 ;;
    g12)    python3 tools/q4m_cuda/q4m_spec_gates.py --model /model --golden /goldens/q4m/cutlass_a --out $O/${TAG}_g12.json --mode rows --max-seq 8192 ;;
  esac
  echo "=== $TAG $S done rc=$? $(date -Is)"
done
