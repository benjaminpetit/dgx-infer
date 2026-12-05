#!/usr/bin/env bash
# Q9b window 5 (via c9b_outer.sh): the final gates on build/$FB (default build/final): serve gates G1-G5 (PLE sidecar and resident), engine-level greedy schedules, stage 0,
# the sampled-distribution gate (e2e), the single-request speed gate against the Q9 build (build/base, interleaved), then the benchmark matrix
# (N = 1/2/4/8, greedy and T = 0.7) on the Q9 build and on the final build.
cd "$(dirname "$0")/../.."
export WAIT_AVAIL_MIN=${WAIT_AVAIL_MIN:-20}
export DOCKER_OPTS="-v $HOME/dgxi-ngram-q4m:/ngram:ro -v $HOME/q4m-conc:/conc"
FB=${FB:-build/final}
export BUILD=$FB
G=tools/q4m_cuda/run_gpu_conc.sh
O=build/q4m/c9b
mkdir -p $O
DISK='{"ngram_mode":2,"ngram_sidecar":"/ngram/ple_q4m.sidecar"}'
STEPS=${STEPS:-gates,bench}
if [[ $STEPS == *gates* ]]; then
  $G c9b_f_serve_disk python3 tools/q4m_cuda/q4m_conc_serve.py --model /model --out $O/final_serve_disk.json --cc 4096 --sections G1,G2,G3,G4,G5 --extra-opts "$DISK" > $O/final_serve_disk.log 2>&1
  tail -3 $O/final_serve_disk.log
  $G c9b_f_serve_g6 python3 tools/q4m_cuda/q4m_conc_serve.py --model /model --out $O/final_serve_g6.json --max-seq 98304 --slot-ctx 98304 --cc 4096 --sections G6 --extra-opts "$DISK" > $O/final_serve_g6.log 2>&1
  tail -9 $O/final_serve_g6.log
  $G c9b_f_s0_base env PYTHONPATH=/src/build/base:/src/tools/q4m_ref:/src python3 tools/q4m_cuda/q4m_conc_engine.py stage0 --model /model --max-seq 524352 --slot-cap 9728 \
    --json $O/final_s0_base_524352.json > $O/final_s0_base_524352.log 2>&1
  grep '"nseq"' $O/final_s0_base_524352.log | cut -c1-170
  for ms in 9728 524352; do
    $G c9b_f_s0_$ms python3 tools/q4m_cuda/q4m_conc_engine.py stage0 --model /model --max-seq $ms --slot-cap 9728 --json $O/final_s0_$ms.json > $O/final_s0_$ms.log 2>&1
    grep '"nseq"' $O/final_s0_$ms.log | cut -c1-170
  done
  $G c9b_f_serve_res python3 tools/q4m_cuda/q4m_conc_serve.py --model /model --out $O/final_serve_res.json --cc 4096 --sections G1,G2,G3,G4 > $O/final_serve_res.log 2>&1
  tail -3 $O/final_serve_res.log
  $G c9b_f_greedy python3 tools/q4m_cuda/q4m_conc_engine.py greedy --model /model --trials 14 --seed 5 --json $O/final_greedy.json > $O/final_greedy.log 2>&1
  tail -3 $O/final_greedy.log
  $G c9b_f_s0 python3 tools/q4m_cuda/q4m_conc_engine.py stage0 --model /model --json $O/final_stage0.json > $O/final_stage0.log 2>&1
  tail -6 $O/final_stage0.log
  $G c9b_f_s0_8k python3 tools/q4m_cuda/q4m_conc_engine.py stage0 --model /model --prompts strata8k,l8k --json $O/final_stage0_8k.json > $O/final_stage0_8k.log 2>&1
  tail -3 $O/final_stage0_8k.log
  $G c9b_f_e2e python3 tools/q4m_cuda/q4m_conc_engine.py e2e --model /model --N 1200 --json $O/final_e2e.json > $O/final_e2e.log 2>&1
  tail -16 $O/final_e2e.log
  for rep in 1 2; do
    for which in old new; do
      if [ $which = old ]; then PP=/src/build/base; else PP=/src/$FB; fi
      $G c9b_f_solo_${which}$rep env PYTHONPATH=$PP:/src/tools/q4m_ref:/src python3 tools/q4m_cuda/q4m_spec_bench.py --model /model --prompts strata128,strata8k,chat1 --k 0 --n 256 --reps 5 \
        --max-seq 9728 --out $O/final_solo_${which}_$rep.json > $O/final_solo_${which}_$rep.log 2>&1
      grep "K=auto" $O/final_solo_${which}_$rep.log
    done
  done
fi
if [[ $STEPS == *bench* ]]; then
  for cfg in "after|/src/$FB" "before|/src/build/base"; do
    IFS='|' read -r L SO <<< "$cfg"
    $G f_$L env SO=$SO OPTS='{}' LEVELS=1,2,4,8 TEMPS=0,0.7 tools/q4m_cuda/c9b_bench_window.sh f_$L > $O/f_$L.bench.log 2>&1
    grep "T=" $O/f_$L.bench.log
  done
fi
