#!/usr/bin/env bash
# Push the repo to the GX10 build dir. Usage: scripts/sync.sh [host]
set -euo pipefail
HOST=${1:-gx10}
rsync -az --delete --exclude .git --exclude build --exclude goldens "$(dirname "$0")/../" "$HOST:src/dgx-infer/"
