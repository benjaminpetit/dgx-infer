#!/usr/bin/env bash
# S2 GPU window body (run through tools/q4m_cuda/run_gpu_conc.sh: lock, 60 GiB floor, watchdog). cwd /src in the container, model /model, drafter /ckpt, goldens /goldens.
#   DOCKER_OPTS="-v $HOME/models/qwen4-dflash2:/ckpt:ro -v $HOME/src/dgx-infer-q4m/goldens:/goldens:ro" BUILD=build/v7 \
#     tools/q4m_cuda/run_gpu_conc.sh s2 tools/q4m_dflash/s2_w.sh TAG STEP...
cd /src
TAG=$1; shift
D=tools/q4m_dflash
O=build/q4m/s2
mkdir -p $O
DVO=/src/server/draft_order_q4m.bin
for S in "$@"; do
  echo "=== $TAG $S $(date -Is)"
  case $S in
    smoke)  python3 $D/s2_gates.py smoke --prompts ${PROMPTS:-strata128,chat1} --dv 32768 --dv-order $DVO ;;
    exact)  python3 $D/s2_gates.py exact --prompts ${PROMPTS:-chat1,code2,strata128,strata8k,p0,p1,p2,p3,p4} --k ${KS:-1,2,3,4,5,7} --dv ${DVS:-32768,0} --n 160 --dv-order $DVO --out $O/${TAG}_exact.json ;;
    acc)    python3 $D/s2_gates.py acc --prompts ${PROMPTS:-strata128,bench128,chat1,code2,strata8k,l8k,p0,p1,p2,p3,p4} --k 3 --dv ${DVS:-0,32768,65536} --n 256 --dv-order $DVO --out $O/${TAG}_acc.json ;;
    speed)  python3 $D/s2_gates.py speed --prompts ${PROMPTS:-strata128,strata8k} --k ${KS:-3} --dv ${DVS:-32768} --n 256 --reps ${REPS:-3} --dv-order $DVO --out $O/${TAG}_speed.json ;;
    g3)     python3 tools/q4m_cuda/q4m_spec_gates.py --model /model --golden /goldens/q4m/cutlass_a --out $O/${TAG}_g3.json --mode greedy --max-seq 8192 ;;
    g12)    python3 tools/q4m_cuda/q4m_spec_gates.py --model /model --golden /goldens/q4m/cutlass_a --out $O/${TAG}_g12.json --mode rows --max-seq 8192 ;;
    conc)   python3 tools/q4m_cuda/q4m_conc_engine.py greedy --model /model --prompts strata128,bench128,chat1,code2 --json $O/${TAG}_conc.json ;;  # needs -e DGXI_SPEC_DRAFTER=dflash -e DGXI_DFLASH_DIR=/ckpt -e DGXI_DV_ORDER=$DVO
    profile) python3 $D/s2_gates.py profile --prompts strata128 --k 3 --dv ${DVS:-32768} --n 256 --reps 3 --dv-order $DVO --masks ${MASKS:-0,1,2,4,8,16,32,15} --out $O/${TAG}_profile.json ;;
    dump)   python3 $D/s2_gates.py dump --prompts ${PROMPTS:-strata128,chat1,code2,p0} --k 3 --n 200 --dump-dir $O/${TAG}_dump --dv-order $DVO ;;
  esac
  echo "=== $TAG $S done rc=$? $(date -Is)"
done
