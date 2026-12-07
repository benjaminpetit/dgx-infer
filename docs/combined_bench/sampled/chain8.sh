#!/usr/bin/env bash
for spec in "A4 mtp 0 0" "C4 dflash 1 0" "A5 mtp 0 0" "C5 dflash 1 0"; do
  set -- $spec; echo "=== $spec $(date -Is)"; ~/sampled8_host.sh "$@"
done
echo ALLDONE
