#!/usr/bin/env bash
# dev helper: rsync the worktree to the box work dir and build (CPU only, -j 8)
set -e
cd "$(dirname "$0")/../.."
rsync -a --checksum --exclude .git --exclude build --exclude goldens ./ gx10:src/dgx-infer-q4m-q5/
ssh gx10 'cd ~/src/dgx-infer-q4m-q5 && J=8 BUILD=build/q4m_build tools/q4m_ref/build.sh test > build/build_q5.log 2>&1; echo build rc=$?; grep -n "error" build/build_q5.log | head -40; tail -2 build/build_q5.log'
