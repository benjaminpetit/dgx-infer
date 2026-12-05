#!/usr/bin/env bash
# Review 2 fixes: one HTTP GPU window with the DEPLOYMENT layout (docker/compose.q4m.yml: PLE table on disk, 4 slots, bf16 KV, --max-seq $MS) INSIDE the
# container of tools/q4m_cuda/run_gpu_conc.sh (lock, 60 GiB MemAvailable floor, watchdog are the wrapper's):
#   DOCKER_OPTS="-v $HOME/dgxi-ngram-q4m:/ngram:ro -v $HOME/q4m-conc:/conc" MAXMIN=120 tools/q4m_cuda/run_gpu_conc.sh LABEL \
#       env SO=/src/build/q4m_build MS=524288 STEPS=bench,m2,lx tools/q4m_cuda/r2_http_window.sh LABEL
# STEPS: bench (conc_bench N = 1,2,4,8 greedy), m2 (decode rate of 3 users during one cold 512K prefill), lx (q4m_lx_http.py: the LX HTTP window at $MS with a
# long client timeout). Everything is written to /src/build/q4m/r2/.
set -u
LABEL=${1:?label}
SO=${SO:-/src/build/q4m_build}
MS=${MS:-524288}
STEPS=${STEPS:-bench,m2,lx}
OPTS=${OPTS:-"{}"}
NEEDLE=${NEEDLE:-n512k_d50}
CTO=${CTO:-1800}
OUT=/src/build/q4m/r2
mkdir -p "$OUT"
export PYTHONPATH=$SO:/src/tools/q4m_ref:/src
LOG=$OUT/$LABEL.server.log
FULL=$(python3 -c "import json,sys; d={'arena_mib':1024}; d.update(json.loads(sys.argv[1])); print(json.dumps(d))" "$OPTS")
python3 -m server.launch_q4m --model /model --host 127.0.0.1 --port 8000 --log-requests --max-seq "$MS" --kv-fmt bf16 --max-body-mib 64 \
  --opts "$FULL" --ngram-table disk --ngram-sidecar /ngram/ple_q4m.sidecar > "$LOG" 2>&1 &
SP=$!
trap 'kill -TERM $SP 2>/dev/null; wait $SP 2>/dev/null' EXIT
for i in $(seq 1 720); do
  [ "$(curl -s -o /dev/null -w '%{http_code}' -m 5 http://127.0.0.1:8000/health)" = 200 ] && break
  kill -0 $SP 2>/dev/null || { echo "server died"; tail -30 "$LOG"; exit 21; }
  sleep 5
done
echo "server ready after $((i * 5)) s opts=$FULL build=$SO max-seq=$MS"
curl -s http://127.0.0.1:8000/dgxi/slots > "$OUT/$LABEL.slots0.json" 2>/dev/null
rc=0
case ",$STEPS," in *,bench,*)
  python3 /conc/conc_bench.py run --base-url http://127.0.0.1:8000/v1 --model Qwen4-35B-A3B --prompts /conc/prompts.json --levels "${LEVELS:-1,2,4,8}" --temps "${TEMPS:-0}" \
    --per-slot 16 --label "$LABEL" --out "$OUT/bench" || rc=1;;
esac
case ",$STEPS," in *,m2,*)
  python3 /src/tools/bench/m2_prefill_share.py --base http://127.0.0.1:8000 --needle /src/goldens/q4m/needles/$NEEDLE/tokens.json --timeout "$CTO" --json "$OUT/$LABEL.m2.json" || rc=1;;
esac
case ",$STEPS," in *,lx,*)
  python3 /src/tools/q4m_cuda/q4m_lx_http.py --base http://127.0.0.1:8000 --max-seq "$MS" --needle "${NEEDLE_LX:-$NEEDLE}" --needles /src/goldens/q4m/needles --timeout "$CTO" \
    --json "$OUT/$LABEL.lx.json" || rc=1;;
esac
curl -s http://127.0.0.1:8000/dgxi/slots > "$OUT/$LABEL.slots.json" 2>/dev/null
curl -s http://127.0.0.1:8000/dgxi/cache > "$OUT/$LABEL.cache.json" 2>/dev/null
exit $rc
