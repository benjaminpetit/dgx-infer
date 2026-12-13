#!/usr/bin/env bash
# Push the repo to the GX10 build dir. Usage: scripts/sync.sh [host]
set -euo pipefail
HOST=${1:-gx10}
# review 4 (L11): no editor / agent state, caches or secrets on the box; `--` ends the options (a host or path starting with "-")
rsync -az --delete --exclude .git --exclude build --exclude goldens --exclude .claude --exclude .env --exclude '.env.*' \
  --exclude __pycache__ --exclude .pytest_cache --exclude .mypy_cache --exclude .ruff_cache --exclude .DS_Store \
  -- "$(dirname "$0")/../" "$HOST:src/dgx-infer/"
