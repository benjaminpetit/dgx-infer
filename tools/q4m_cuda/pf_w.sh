#!/usr/bin/env bash
# PF GPU window body (through tools/q4m_cuda/run_gpu_conc.sh). cwd /src, model /model, drafter /dflash, PLE sidecar /ngram, goldens /goldens.
#   MODEL=$HOME/models/qwen4-35b-a3b-nvfp4-lil-mtp1207 BUILD=build/q4m_build MAXMIN=38 DOCKER_OPTS="-v $HOME/models/qwen4-dflash2:/dflash:ro -v $HOME/dgxi-ngram-q4m:/ngram:ro -v $HOME/src/dgx-infer-q4m/goldens:/goldens:ro" \
#     tools/q4m_cuda/run_gpu_conc.sh pf tools/q4m_cuda/pf_w.sh TAG STEP...
# STEP: speed | digest | cached | nsys | g3 | g3df  (env PF_ENV="A=1 B=2" adds env to the run; LENS=... overrides the lengths)
cd /src
TAG=$1; shift
O=build/q4m/pf
mkdir -p $O
export DGXI_DFLASH_DIR=/dflash DGXI_SPEC_DRAFTER=dflash
export DGXI_PLD=1 DGXI_PLD_MTP=1 DGXI_DF_SAMPLED=0 DGXI_MTP_EXP_FP4=1 DGXI_MTP_DENSE_FP8=1 DGXI_MTP_HEAD_FP8=1 DGXI_QSA_ONEPASS=1 DGXI_QSA_ONEPASS_B=1 DGXI_DF_RING_HASH=1
for kv in ${PF_ENV:-}; do export "$kv"; done
DVO=/src/server/draft_order_q4m.bin
for S in "$@"; do
  echo "=== $TAG $S $(date -Is)"
  case $S in
    speed)  python3 tools/q4m_cuda/pf_prof.py --mode speed --lens ${LENS:-4096,32768,100000} --reps ${REPS:-3} --json $O/${TAG}_speed.json ;;
    digest) PF_EXACT=1 python3 tools/q4m_cuda/pf_prof.py --mode digest --lens ${LENS:-1023,1024,1025,2047,4095,4096,4097,5000,8191,8192,8193,9000,12289,32768} --json $O/${TAG}_digest.json ;;
    basedigest) env -u DGXI_PF_DEFER_AHEAD -u DGXI_PF_FUSE_RMS -u PF_OPTS PYTHONPATH=/src/build/q4m_build:/src/tools/q4m_ref:/src PF_EXACT=1 python3 tools/q4m_cuda/pf_prof.py --mode digest --lens ${LENS:-1023,1024,1025,2047,4095,4096,4097,5000,8191,8192,8193,9000,12289,32768} --json $O/${TAG}_basedigest.json ;;
    basecached) env -u DGXI_PF_DEFER_AHEAD -u DGXI_PF_FUSE_RMS -u PF_OPTS PYTHONPATH=/src/build/q4m_build:/src/tools/q4m_ref:/src python3 tools/q4m_cuda/pf_prof.py --mode cached --lens ${LENS:-30000} --reps ${REPS:-3} --json $O/${TAG}_basecached.json ;;
    cached) python3 tools/q4m_cuda/pf_prof.py --mode cached --lens ${LENS:-30000} --reps ${REPS:-3} --json $O/${TAG}_cached.json ;;
    nsys)   . /src/tools/q4m_cuda/prof_env.sh
            $NSYS profile -o $O/${TAG}_nsys $NSYS_ARGS --capture-range=cudaProfilerApi --capture-range-end=repeat python3 tools/q4m_cuda/pf_prof.py --mode nsys --lens ${LENS_NSYS:-${LENS:-4096,32768,100000,250000}} --json $O/${TAG}_nsys.json
            chown -R ${OWNER:-0} $O 2>/dev/null ;;
    ab)     i=0; IFS=';' read -ra VS <<< "$VARIANTS"
            for v in "${VS[@]}"; do
              i=$((i+1))
              echo "--- variant $i: $v"
              ( unset DGXI_PF_DEFER_AHEAD DGXI_PF_FUSE_RMS PF_OPTS; for kv in ${v//,/ }; do [ "$kv" = base ] || export "$kv"; done
                python3 tools/q4m_cuda/pf_prof.py --mode speed --lens ${LENS_AB:-4096,32768,100000} --reps ${REPS:-3} --json $O/${TAG}_ab$i.json ) 2>&1 | grep -v screen
            done ;;
    nsysm)  . /src/tools/q4m_cuda/prof_env.sh
            for m in ${MASKS:-0 1 2 4 8 16 32 63}; do
              echo "--- BM64 mask $m"
              ( unset DGXI_PF_DEFER_AHEAD DGXI_PF_HC_BLOCK PF_OPTS; export DGXI_PF_BM64=$m
                $NSYS profile -o $O/${TAG}_m$m $NSYS_ARGS --capture-range=cudaProfilerApi --capture-range-end=stop python3 tools/q4m_cuda/pf_prof.py --mode nsys --lens ${LENS_NSYS:-4096} --json $O/${TAG}_m$m.json ) 2>&1 | grep -v screen | tail -2
            done
            chown -R ${OWNER:-0} $O 2>/dev/null ;;
    ncu)    SKIP=${SKIP:-0} COUNT=${COUNT:-70} bash tools/q4m_cuda/pf_ncu.sh ${TAG} ;;
    serve)  python3 tools/q4m_dflash/s4_gates.py serve --ref build/q4m/s4/ref.json --json $O/${TAG}_serve.json ;;
    conc)   python3 tools/q4m_cuda/q4m_conc_serve.py --model /model --out $O/${TAG}_conc.json --cc ${CC:-8192} --sections ${SECTIONS:-G5,G1,G2,G3,G4} --extra-opts '{"ngram_mode":2,"ngram_sidecar":"/ngram/ple_q4m.sidecar"}' ;;
    baseconc) env -u DGXI_PF_DEFER_AHEAD -u DGXI_PF_HC_BLOCK -u DGXI_PF_BM64 -u PF_OPTS PYTHONPATH=/src/build/q4m_build:/src/tools/q4m_ref:/src python3 tools/q4m_cuda/q4m_conc_serve.py --model /model --out $O/${TAG}_baseconc.json --cc 4096 --sections ${SECTIONS:-G1} --extra-opts '{"ngram_mode":2,"ngram_sidecar":"/ngram/ple_q4m.sidecar"}' ;;
    needles) python3 tools/q4m_cuda/q4m_lx_run.py --model /model --needles /src/goldens/long --max-seq 140000 --lens 128k --do identity,needles --chunks ${NCH:-1024} --out $O/${TAG}_needles128.json ;;
    g3)   DGXI_SPEC_DRAFTER=mtp DGXI_DV_ORDER=$DVO python3 tools/q4m_cuda/q4m_spec_gates.py --model /model --golden /goldens/q4m/cutlass_a --out $O/${TAG}_g3.json --mode greedy --max-seq 8192 ;;
    g3df)   DGXI_SPEC_DRAFTER=dflash DGXI_DV_ORDER=$DVO python3 tools/q4m_cuda/q4m_spec_gates.py --model /model --golden /goldens/q4m/cutlass_a --out $O/${TAG}_g3df.json --mode greedy --max-seq 8192 ;;
  esac
  echo "=== $TAG $S done rc=$? $(date -Is)"
done
