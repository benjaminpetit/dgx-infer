#!/usr/bin/env bash
# TC2 engine-level c2..c4 batched cycles (br_bench.py), one process per arm (DGXI_TC_ROWS and DGXI_BATCH_ROWS are read once per process).
#   BUILD=build/q4m_b3 MAXMIN=70 tools/q4m_cuda/tc2_w.sh cyc tools/q4m_cuda/tc2_bench_w.sh TAG ARM...
# ARM: a = TC off, BR off | b = TC off, BR 1 (8 rows) | c = TC on, BR off | d = TC on, BR 1 with a budget of 8 | e = TC on, BR 1 (budget 16) | f = TC on, BR 1, budget 12
cd /src
TAG=$1; shift
O=build/q4m/tc2
mkdir -p $O
DVO=/src/server/draft_order_q4m.bin
export DGXI_DFLASH_DIR=/ckpt DGXI_MTP_EXP_FP4=1 DGXI_MTP_DENSE_FP8=1 DGXI_MTP_HEAD_FP8=1 DGXI_QSA_ONEPASS=1 DGXI_QSA_ONEPASS_B=1 DGXI_SPEC_DRAFTER=mtp DGXI_PLD_MTP=1
for S in "$@"; do
  echo "=== $TAG $S $(date -Is)"
  case $S in
    a) DGXI_TC_ROWS=0 DGXI_BATCH_ROWS=0 python3 tools/q4m_cuda/br_bench.py --dv-order $DVO ${BENCH_ARGS:-} --json $O/${TAG}_a.json ;;
    b) DGXI_TC_ROWS=0 DGXI_BATCH_ROWS=1 python3 tools/q4m_cuda/br_bench.py --dv-order $DVO ${BENCH_ARGS:-} --json $O/${TAG}_b.json ;;
    c) DGXI_TC_ROWS=1 DGXI_BATCH_ROWS=0 python3 tools/q4m_cuda/br_bench.py --dv-order $DVO ${BENCH_ARGS:-} --json $O/${TAG}_c.json ;;
    d) DGXI_TC_ROWS=1 DGXI_BATCH_ROWS=1 DGXI_BATCH_ROWS_BUDGET=8 python3 tools/q4m_cuda/br_bench.py --dv-order $DVO ${BENCH_ARGS:-} --json $O/${TAG}_d.json ;;
    e) DGXI_TC_ROWS=1 DGXI_BATCH_ROWS=1 python3 tools/q4m_cuda/br_bench.py --dv-order $DVO ${BENCH_ARGS:-} --json $O/${TAG}_e.json ;;
    f) DGXI_TC_ROWS=1 DGXI_BATCH_ROWS=1 DGXI_BATCH_ROWS_BUDGET=12 python3 tools/q4m_cuda/br_bench.py --dv-order $DVO ${BENCH_ARGS:-} --json $O/${TAG}_f.json ;;
  esac
  echo "=== $TAG $S done rc=$? $(date -Is)"
done
