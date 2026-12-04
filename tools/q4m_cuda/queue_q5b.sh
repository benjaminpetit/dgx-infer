#!/usr/bin/env bash
# Q5 re-run of the Q2 / Q3 gate scripts on the final binary (box, from ~/src/dgx-infer-q4m-q5): one GPU window per step under flock via run_gpu_q5.sh.
cd "$(dirname "$0")/../.."
O=build/q4m/q5/regate
mkdir -p $O
R=tools/q4m_cuda/run_gpu_q5.sh
D=tools/q4m_cuda
G=goldens/q4m
S=$D/q4m_cuda_gates.py
for step in "$@"; do
  case $step in
    q2_gates)
      $R q5_q2_gates_a python3 $S --model /model --goldens $G/cutlass_a --out $O/gates_cutlass_a.json --tf p0,p1,p2 --hybrid p3,p4 --greedy p0,p1 > $O/gates_cutlass_a.log 2>&1
      $R q5_q2_gates_p5 python3 $S --model /model --goldens $G/cutlass_p5 --out $O/gates_p5.json --tf p5 > $O/gates_p5.log 2>&1
      $R q5_q2_gates_fp8 python3 $S --model /model --goldens $G/fp8kv_cutlass --out $O/gates_fp8kv.json --tf p0,p1,p2 --hybrid p3,p4 --kv-fp8 > $O/gates_fp8kv.log 2>&1 ;;
    q2_e2e)
      $R q5_q2_tfband python3 $D/q4m_cuda_tfband.py --model /model --golden $G/cutlass_a --vllm cutlass=$G/tf_cutlass.json,auto=$G/tf_auto.json --out $O/tfband.json > $O/tfband.log 2>&1
      $R q5_q2_tfband_fp8 python3 $D/q4m_cuda_tfband.py --model /model --golden $G/fp8kv_cutlass --vllm cutlass=$G/tf8_cutlass.json,auto=$G/tf8_auto.json --kv-fp8 --out $O/tfband_fp8.json > $O/tfband_fp8.log 2>&1
      $R q5_q2_mtp python3 $D/q4m_cuda_mtp.py --model /model --mtp $G/mtp_auto --main $G/cutlass_a --out $O/mtp_gates.json > $O/mtp_gates.log 2>&1
      $R q5_q2_greedy python3 $D/q4m_cuda_greedy.py --model /model --goldens $G/cutlass_a --out $O/greedy.json > $O/greedy.log 2>&1 ;;
    q3_fast)
      $R q5_q3_fast_bf16 python3 $D/q4m_fast_gates.py --model /model --golden $G/cutlass_a --vllm cutlass=$G/tf_cutlass.json,auto=$G/tf_auto.json \
        --lprompts p0,p1,p2,p4 --max-seq 33200 --synth-pos 2100,8192,32768 --mode layers,synth,parity,e2e --out $O/fast_bf16.json > $O/fast_bf16.log 2>&1
      $R q5_q3_fast_fp8 python3 $D/q4m_fast_gates.py --model /model --golden $G/fp8kv_cutlass --vllm cutlass=$G/tf8_cutlass.json,auto=$G/tf8_auto.json \
        --lprompts p0,p1,p2,p4 --max-seq 33200 --synth-pos 2100,8192,32768 --mode layers,synth,parity,e2e --kv-fp8 --out $O/fast_fp8.json > $O/fast_fp8.log 2>&1 ;;
  esac
done
echo "$(date -Is) [q5] queue_q5b $* done" >> build/q4m_status_q5.txt
