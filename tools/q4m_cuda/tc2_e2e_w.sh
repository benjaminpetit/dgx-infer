#!/usr/bin/env bash
# TC2: the BR e2e distribution gate (br_gates.py e2e) against reference samples made with DGXI_TC_ROWS=1 (br_w.sh ref, one arm per window).
#   BUILD=build/q4m_b7 TC=1 EXTRA_OPTS="-e BR=1" tools/q4m_cuda/tc2_w.sh e2e tools/q4m_cuda/tc2_e2e_w.sh TAG
# merges build/q4m/br/tc2ref_{rep,hot,allp}_refs.npz into build/q4m/br/tc2ref_all.npz first
cd /src
TAG=$1
O=build/q4m/br
python3 - <<PY
import numpy as np
out = {}
for a in ("rep", "hot", "allp"):
    z = np.load("$O/tc2ref_%s_refs.npz" % a)
    out[a] = z[a]
np.savez("$O/tc2ref_all.npz", **out)
print("merged", {k: v.shape for k, v in out.items()})
PY
REFS=$O/tc2ref_all.npz tools/q4m_cuda/br_w.sh $TAG e2e
