#!/usr/bin/env bash
# K2 GPU window body (through tools/q4m_cuda/run_gpu_conc.sh: lock, 60 GiB floor, watchdog). cwd /src, model /model, drafter /ckpt.
#   BUILD=build/k2eng DOCKER_OPTS="-v $HOME/models/qwen4-dflash2:/ckpt:ro" tools/q4m_cuda/run_gpu_conc.sh k2 tools/q4m_cuda/k2_w.sh STEP...
# Every step runs the SAME prompts / seeds / settings on the new sampler, on the reference kernel of the same build (DGXI_SAMP_OLD=1) and on build/main.
cd /src
D=tools/q4m_cuda
O=build/q4m/k2
mkdir -p $O
DVO=/src/server/draft_order_q4m.bin
NEW=/src/build/k2eng; MAIN=/src/build/main
PP="/src/tools/q4m_ref:/src"
DF="DGXI_SPEC_DRAFTER=dflash DGXI_DF_SAMPLED=1 DGXI_DFLASH_DIR=/ckpt DGXI_DV_ORDER=$DVO"
samp() { # label build extra-env...
  L=$1; B=$2; shift 2
  env PYTHONPATH=$B:$PP "$@" python3 $D/q4m_m1_gates.py --model /model --mode sampdump --prompts chat1,code2,strata128 --k 1,3,0 --max-seq 9728 --dv-order $DVO --greedy-out $O/samp_$L.json
}
sbat() { L=$1; B=$2; shift 2; env PYTHONPATH=$B:$PP "$@" python3 $D/q4m_conc_engine.py sampbatch --model /model --n 96 --json $O/sbat_$L.json; }
cmpj() { python3 - "$@" <<'PY'
import json,sys
a=json.load(open(sys.argv[1])); b=json.load(open(sys.argv[2]))
bad=[k for k in a if a[k]!=b.get(k)]
print("COMPARE", sys.argv[1], sys.argv[2], len(a), "sequences,", len(bad), "differ", bad[:5])
PY
}
for S in "$@"; do
  echo "=== $S $(date -Is)"
  case $S in
    mtp)   samp new $NEW; samp old $NEW DGXI_SAMP_OLD=1; samp main $MAIN; cmpj $O/samp_new.json $O/samp_old.json; cmpj $O/samp_new.json $O/samp_main.json ;;
    batch) sbat new $NEW; sbat old $NEW DGXI_SAMP_OLD=1; sbat main $MAIN; cmpj $O/sbat_new.json $O/sbat_old.json; cmpj $O/sbat_new.json $O/sbat_main.json ;;
    m1)    samp m1new $NEW DGXI_SPEC_Q=1; samp m1old $NEW DGXI_SPEC_Q=1 DGXI_SAMP_OLD=1; cmpj $O/samp_m1new.json $O/samp_m1old.json ;;
    df)    samp dfnew $NEW $DF; samp dfold $NEW $DF DGXI_SAMP_OLD=1; cmpj $O/samp_dfnew.json $O/samp_dfold.json ;;
    synthm1) env PYTHONPATH=$NEW:$PP python3 $D/q4m_m1_gates.py --model /model --mode synth --n-synth ${NS:-30000} --out $O/synthm1.json ;;
    synthm1old) env PYTHONPATH=$NEW:$PP DGXI_SAMP_OLD=1 python3 $D/q4m_m1_gates.py --model /model --mode synth --n-synth ${NS:-30000} --out $O/synthm1old.json ;;
    synthdf) env PYTHONPATH=$NEW:$PP python3 tools/q4m_dflash/s3_gates.py synth --n-synth ${NS:-30000} --out $O/synthdf.json ;;
    sbench) for V in new old; do E=; [ $V = old ] && E=DGXI_SAMP_OLD=1
              env PYTHONPATH=$NEW:$PP $E python3 $D/q4m_m1_gates.py --model /model --mode sbench --prompts strata128,chat1,code2,strata8k --k 0 --reps 5 --max-seq 9728 --dv-order $DVO --out $O/sbench_$V.json; done ;;
  esac
  echo "=== $S done $(date -Is)"
done
