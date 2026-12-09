#!/usr/bin/env bash
cd ~/src/dgx-infer-q4m-qb
export BUILD=build/qb3
for Q in 0 1; do
  echo "=== http QB=$Q $(date -Is)"
  QB=$Q ONEPASS=1 CONCS="4 8" AREPS=3 MAXMIN=50 tools/q4m_dflash/qb_http_host.sh qbH$Q agent4 matrix exact seq conc
done
echo "=== http chain done $(date -Is)"
