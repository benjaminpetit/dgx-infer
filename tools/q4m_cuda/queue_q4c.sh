#!/usr/bin/env bash
# Q4 queue part 3 (box, from ~/src/dgx-infer-q4m-q4): fast vs Q2 over all layers, fp8-KV noise band, speed variants (MoE tile, select path, GDN precision).
cd "$(dirname "$0")/../.."
O=build/q4m/q4
G=goldens/q4m
D=tools/q4m_cuda
R=tools/q4m_cuda/run_q4.sh
:
$R q4_pfcheck_p2 python3 $D/q4m_pf_check.py --model /model --golden $G/cutlass_a --prompt p2 --out $O/pfcheck_p2_all.json > $O/pfcheck_p2_all.log 2>&1
$R q4_pfcheck_p4 python3 $D/q4m_pf_check.py --model /model --golden $G/cutlass_a --prompt p4 --out $O/pfcheck_p4_all.json > $O/pfcheck_p4_all.log 2>&1
$R q4_tfband_fp8 python3 $D/q4m_cuda_tfband.py --model /model --golden $G/fp8kv_cutlass --vllm cutlass=$G/tf8_cutlass.json,auto=$G/tf8_auto.json --kv-fp8 --fast --out $O/tfband_fp8.json > $O/tfband_fp8.log 2>&1
$R q4_bench_default python3 $D/q4m_pf_bench.py --model /model --lens 8192,16384 --max-seq 32768 --reps 3 --json $O/bench_default.json > $O/bench_default.log 2>&1
$R q4_bench_bm128 python3 $D/q4m_pf_bench.py --model /model --lens 8192,16384 --max-seq 32768 --reps 3 --moe-bm 128 --json $O/bench_bm128.json > $O/bench_bm128.log 2>&1
$R q4_bench_bm64 python3 $D/q4m_pf_bench.py --model /model --lens 8192,16384 --max-seq 32768 --reps 3 --moe-bm 64 --json $O/bench_bm64.json > $O/bench_bm64.log 2>&1
$R q4_bench_sel4097 python3 $D/q4m_pf_bench.py --model /model --lens 8192,16384 --max-seq 32768 --reps 3 --sel-min-nb 4097 --json $O/bench_sel4097.json > $O/bench_sel4097.log 2>&1
$R q4_bench_prec0 python3 $D/q4m_pf_bench.py --model /model --lens 8192,16384 --max-seq 32768 --reps 3 --gdn-prec 0 --json $O/bench_prec0.json > $O/bench_prec0.log 2>&1
$R q4_bench_fp8kv python3 $D/q4m_pf_bench.py --model /model --lens 8192,16384,65536 --max-seq 65536 --reps 3 --kv-fp8 --json $O/bench_fp8kv.json > $O/bench_fp8kv.log 2>&1
echo "$(date -Is) [q4] queue_q4c done" >> build/q4m_status_q4.txt
