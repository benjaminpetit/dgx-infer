#!/usr/bin/env bash
for spec in "A1 mtp 0 s101" "C1 dflash 1 s102" "A2 mtp 0 s103" "C2 dflash 1 s104" "A3 mtp 0 s105" "C3 dflash 1 s106"; do
  set -- $spec
  echo "=== $spec $(date -Is)"
  ~/sampled_host.sh "$@"
done
echo ALLDONE
