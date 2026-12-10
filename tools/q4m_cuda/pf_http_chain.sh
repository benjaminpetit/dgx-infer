#!/usr/bin/env bash
# PF: two HTTP windows under ONE lock hold: baseline build (production defaults) and the PF build with its flags, TTFT steps (cold 30K + cached follow-up, cold 100K).
#   BUILD_BASE=build/q4m_build BUILD_NEW=build/q4m_build_pf3 PFENV="-e DGXI_PF_DEFER_AHEAD=1 ..." PFOPTS='{"arena_mib":1024,"compute_chunk":8192}' tools/q4m_cuda/pf_http_chain.sh
cd "$(dirname "$0")/../.."
exec 9>/tmp/q4m-gpu.lock
flock 9
export HAVE_LOCK=1
export MODEL=${MODEL:-$HOME/models/qwen4-35b-a3b-nvfp4-lil-mtp1207}
BUILD=${BUILD_BASE:-build/q4m_build} MAXMIN=${MAXMIN:-16} tools/q4m_cuda/pf_http_host.sh pfbase ttft ttft100
SRV_OPTS=${PFOPTS:-'{"arena_mib":1024,"compute_chunk":8192}'} EXTRA_ENV="${PFENV:-}" BUILD=${BUILD_NEW:-build/q4m_build_pf3} MAXMIN=${MAXMIN:-16} tools/q4m_cuda/pf_http_host.sh pfnew ttft ttft100
