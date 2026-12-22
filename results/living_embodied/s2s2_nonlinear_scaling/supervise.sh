#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export HOME="$PWD/home" TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/cache" CUDA_CACHE_PATH="$PWD/cache/cuda" WARP_CACHE_PATH="$PWD/cache/warp" MPLCONFIGDIR="$PWD/cache/mpl"
export PATH="$PWD/../../../.venvs/gpu_physics/bin:$PATH" PYTHONDONTWRITEBYTECODE=1
while [ ! -s raw/panel.npz ]; do
  if grep -qE 'Traceback|AssertionError' results/train.log; then tail -15 results/train.log; exit 1; fi
  sleep 10
done
python3 -uB health.py
