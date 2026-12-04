#!/usr/bin/env bash
# Runs inside a gpu_window: executes build/q4m/queue/NNN_*.sh in name order (each as `bash file`, output to
# build/q4m/queue/NNN_*.out, rc to build/q4m_status.txt) until build/q4m/queue/stop exists or 90 min idle.
cd "$(dirname "$0")/../.."
Q=build/q4m/queue
mkdir -p $Q
idle=0
while [ ! -e $Q/stop ]; do
  next=$(ls $Q/*.sh 2>/dev/null | head -1)
  if [ -z "$next" ]; then
    sleep 5
    idle=$((idle + 5))
    [ $idle -gt 5400 ] && { echo "$(date -Is) queue idle timeout" >> build/q4m_status.txt; break; }
    continue
  fi
  idle=0
  b=$(basename "$next" .sh)
  echo "$(date -Is) [queue] start $b" >> build/q4m_status.txt
  bash "$next" > "$Q/$b.out" 2>&1
  rc=$?
  echo "$(date -Is) [queue] $b rc=$rc" >> build/q4m_status.txt
  mv "$next" "$Q/$b.done"
done
rm -f $Q/stop
