#!/usr/bin/env bash
# PLD1 HTTP windows A (box, work dir): PLD on, then PLD off, same build and layout, same steps (paired): token-id dumps of every edit task (exactness + decode speed), the
# edit-heavy agent set (greedy, thinking off / on), the recipe bench_quick rows, the S4 HTTP seq / conc gates.   tools/q4m_dflash/pld1_chain_a.sh [EXTRA_ENV]
cd "$(dirname "$0")/../.."
export BUILD=build/main MAXMIN=44 BUDGET_S=${BUDGET_S:-1100}
STEPS="exact edit quick seq conc"
PLD=1 EXTRA_ENV="${1:-}" tools/q4m_dflash/pld1_http_host.sh ha1 $STEPS > build/pld1_ha1.host.log 2>&1
PLD=0 tools/q4m_dflash/pld1_http_host.sh ha0 $STEPS > build/pld1_ha0.host.log 2>&1
echo chain A done
