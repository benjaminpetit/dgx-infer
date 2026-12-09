#!/usr/bin/env bash
# several DQ variants in one GPU window body: dq_multi.sh "TAG|ENV list or -|STEP,STEP" ...
cd /src
for spec in "$@"; do
  IFS="|" read -r T V S <<< "$spec"
  tools/q4m_cuda/dq_w.sh $T "$V" ${S//,/ }
done
