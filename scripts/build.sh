#!/usr/bin/env bash
# Configure + build (Release, CUDA on). Run from repo root or scripts/.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cmake -S "$ROOT" -B "$ROOT/build" -DCMAKE_BUILD_TYPE=Release -DLLM_CUDA=ON
cmake --build "$ROOT/build" -j
echo
echo "binary: build/bin/llm-chat"
