#!/usr/bin/env bash
# window body: cwd /src, model /model, goldens /goldens
cd /src
TAG=$1; shift
O=build/q4m/mtp1207; mkdir -p $O
DVO=/src/server/draft_order_q4m.bin
export DGXI_SPEC_DRAFTER=mtp DGXI_DV_ORDER=$DVO
for S in "$@"; do
  echo "=== $TAG $S $(date -Is)"
  case $S in
    load)   build/main/q4m_load_check --model /model --out $O/${TAG}_load.json; echo "load rc=$?"; python3 -c "
import json;r=json.load(open('$O/${TAG}_load.json'));print({k:(v if not isinstance(v,list) else len(v)) for k,v in r.items()})" ;;
    g3)     python3 tools/q4m_cuda/q4m_spec_gates.py --model /model --golden /goldens/q4m/cutlass_a --out $O/${TAG}_g3.json --mode greedy --max-seq 8192 ;;
    mtpref) python3 tools/q4m_cuda/q4m_spec_gates.py --model /model --golden /goldens/q4m/cutlass_a --out $O/${TAG}_mtpref.json --mode mtp --max-seq 8192 ;;
    seed)   python3 tools/q4m_cuda/q4m_spec_samp.py --model /model --out $O/${TAG}_seed.json --mode seed,accept ;;
    e2e)    python3 tools/q4m_cuda/q4m_spec_samp.py --model /model --out $O/${TAG}_e2e.json --mode e2e,extra --n ${N:-4000} --n-extra ${NX:-1500} ;;
    extra)  python3 tools/q4m_cuda/q4m_spec_samp.py --model /model --out $O/${TAG}_extra.json --mode extra --n-extra ${NX:-1500} ;;
    bench)  python3 tools/q4m_cuda/q4m_mtp_ab_bench.py --model /model --tag $TAG --prompts ${BP:-strata128,chat1,code2,strata8k} --mode ${BM:-greedy,sampled} --k ${BK:-0} --dv ${BDV:-32768} --reps ${REPS:-5} --dv-order $DVO --out $O/${TAG}_bench${SUF:-}.json ;;
    benchb) SUF=_b; python3 tools/q4m_cuda/q4m_mtp_ab_bench.py --model /model --tag $TAG --prompts strata128,chat1,code2,strata8k --mode greedy,sampled --k 0 --dv 32768 --reps 5 --dv-order $DVO --out $O/${TAG}_bench_b.json ;;
    dvs)    python3 tools/q4m_cuda/q4m_mtp_ab_bench.py --model /model --tag $TAG --prompts strata128,chat1,code2,strata8k --mode greedy,sampled --k 0 --dv 16384,32768,65536,0 --reps 3 --dv-order $DVO --out $O/${TAG}_dvs.json ;;
    bench13) python3 tools/q4m_cuda/q4m_mtp_ab_bench.py --model /model --tag $TAG --prompts strata128,bench128,chat1,code2,strata8k,l8k,p0,p1,p2,p3,p4,agent,l14k --mode greedy,sampled --k 0 --dv 32768 --reps ${REPS:-2} --dv-order $DVO --out $O/${TAG}_bench13.json ;;
  esac
  echo "=== $TAG $S done rc=$? $(date -Is)"
done
