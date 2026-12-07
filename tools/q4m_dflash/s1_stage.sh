#!/usr/bin/env bash
# Mac side: copy the repo subset the S1 window needs to the box (W/src, default ~/q4m-s1/src).  Run from the repo root.
#   tools/q4m_dflash/s1_stage.sh [user@host]
set -euo pipefail
BOX=${1:-user@gx10}; W=${W:-q4m-s1}
cd "$(dirname "$0")/../.."
ssh "$BOX" "mkdir -p $W/src"
rsync -a --relative \
  tools/q4m_dflash/vllm_patch tools/q4m_dflash/s1_driver.py tools/q4m_dflash/s1_window.sh \
  tools/bench/bench.py tools/ref_dump_q4m/dump_goldens.py goldens/long/l8k/tokens.json \
  "$BOX:$W/src/"
ssh "$BOX" "chmod +x $W/src/tools/q4m_dflash/s1_window.sh"
echo "staged to $BOX:$W/src"
