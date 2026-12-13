#!/usr/bin/env bash
# Review 4 re-gate: one GPU window body for tools/q4m_cuda/run_gpu_conc.sh (cwd /src in the container, model /model, drafter /ckpt, goldens /goldens).
#   MODEL=$HOME/models/qwen4-35b-a3b-nvfp4-lil-mtp1207 BUILD=build/x MAXMIN=55 \
#   DOCKER_OPTS="-v $HOME/models/qwen4-dflash2:/ckpt:ro -v $HOME/src/dgx-infer-q4m/goldens:/goldens:ro" \
#     tools/q4m_cuda/run_gpu_conc.sh r4w1 tools/q4m_cuda/r4_w.sh TAG STEP...
# STEP: g8 (the slot-move section G8 incl. the dirty-destination check) | serve (G1-G5, 4 slots) | conc (4-slot engine greedy) | g3 (Q5 G3 greedy) | g3df | s4 (S4 serve gate, DFlash)
#       | pexact (PLD1/PLD2 exactness) | m1 (M1 sampled: synth seed e2e) | greedy | sampdump (dumps of this build; MAINBUILD=<dir> runs the same dumps on another build)
cd /src
TAG=$1; shift
O=build/q4m/r4
mkdir -p $O build/q4m/s4
DVO=/src/server/draft_order_q4m.bin
export DGXI_DFLASH_DIR=/ckpt
# the compose environment
export DGXI_PLD=1 DGXI_PLD_MTP=1 DGXI_DF_SAMPLED=0 DGXI_MTP_EXP_FP4=1 DGXI_MTP_DENSE_FP8=1 DGXI_MTP_HEAD_FP8=1 DGXI_QSA_ONEPASS=1 DGXI_QSA_ONEPASS_B=1 DGXI_PF_DEFER_AHEAD=1
for S in "$@"; do
  echo "=== $TAG $S $(date -Is)"
  case $S in
    g8)     python3 tools/q4m_cuda/q4m_conc_serve.py --model /model --out $O/${TAG}_g8.json --sections G8 --max-seq 32768 --slot-ctx 4096 --extra-opts '{"grow_reserve":512}' ;;
    serve)  python3 tools/q4m_cuda/q4m_conc_serve.py --model /model --out $O/${TAG}_serve.json --sections G1,G2,G3,G4,G5 ;;
    conc)   DGXI_SPEC_DRAFTER=dflash DGXI_DV_ORDER=$DVO python3 tools/q4m_cuda/q4m_conc_engine.py greedy --model /model --prompts strata128,bench128,chat1,code2 --trials ${TRIALS:-12} --json $O/${TAG}_conc.json ;;
    g3)     DGXI_SPEC_DRAFTER=mtp DGXI_DV_ORDER=$DVO python3 tools/q4m_cuda/q4m_spec_gates.py --model /model --golden /goldens/q4m/cutlass_a --out $O/${TAG}_g3.json --mode greedy --max-seq 8192 ;;
    g3df)   DGXI_SPEC_DRAFTER=dflash DGXI_DV_ORDER=$DVO python3 tools/q4m_cuda/q4m_spec_gates.py --model /model --golden /goldens/q4m/cutlass_a --out $O/${TAG}_g3df.json --mode greedy --max-seq 8192 ;;
    s4)     [ -f build/q4m/s4/ref.json ] || python3 tools/q4m_dflash/s4_gates.py ref --model /model --json build/q4m/s4/ref.json
            DGXI_SPEC_DRAFTER=dflash DGXI_DF_RING_HASH=1 python3 tools/q4m_dflash/s4_gates.py serve --model /model --ref build/q4m/s4/ref.json --json $O/${TAG}_s4.json ;;
    pexact) python3 tools/q4m_dflash/pld1_gates.py exact --prompts ${PROMPTS:-strata128,bench128,chat1,code2,strata8k,l8k,p0,p1,p2,p3,p4,agent,copy_textwrap,copy_heapq,copy_toolparse,copy_pldlive,copy_textwrap_think,copy_sched} --n ${N:-300} --dv 65536,0 --dv-order $DVO --out $O/${TAG}_pexact.json ;;
    m1)     python3 tools/q4m_cuda/q4m_m1_gates.py --model /model --mode synth --n-synth ${NS:-400000} --out $O/${TAG}_m1synth.json
            python3 tools/q4m_cuda/q4m_m1_gates.py --model /model --mode seed --dv-order $DVO --out $O/${TAG}_m1seed.json
            python3 tools/q4m_cuda/q4m_m1_gates.py --model /model --mode e2e --n ${N:-3000} --e2e-only "${E2E_ONLY:-}" --dv-order $DVO --out $O/${TAG}_m1e2e.json ;;
    synth)  python3 tools/q4m_cuda/q4m_m1_gates.py --model /model --mode synth --n-synth ${NS:-400000} --out $O/${TAG}_m1synth.json ;;
    greedy) python3 tools/q4m_cuda/q4m_m1_gates.py --model /model --mode greedy --prompts chat1,code2,strata128,strata8k --k 1,2,3,0 --max-seq 9728 --dv-order $DVO --greedy-out $O/${TAG}_greedy.json ;;
    sampdump) python3 tools/q4m_cuda/q4m_m1_gates.py --model /model --mode sampdump --prompts chat1,code2,strata128 --k 1,3,0 --max-seq 9728 --dv-order $DVO --greedy-out $O/${TAG}_samp.json ;;
  esac
  echo "=== $TAG $S done rc=$? $(date -Is)"
done
