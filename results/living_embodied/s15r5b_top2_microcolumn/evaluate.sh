#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 HOME="$PWD/home" TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/cache" WARP_CACHE_PATH="$PWD/cache/warp" MPLCONFIGDIR="$PWD/cache/mpl" CUDA_CACHE_PATH="$PWD/cache/cuda"
ulimit -c 0
py=../../../.venvs/gpu_physics/bin/python
sha256sum --quiet -c initial.sha256 -c training.sha256 -c native.sha256
"$py" -Bu -c 'from verify import history; h=history(); assert h["lives"]==1228800; print(h)'
"$py" -Bu pipeline.py freeze
"$py" -Bu gates.py champion
sha256sum --quiet -c frozen.sha256 -c champion.sha256
"$py" -Bu pipeline.py exam
sha256sum stage2.sha256 champion.sha256 raw/blind.json raw/blind.npz > measured.sha256
"$py" -Bu analysis.py
"$py" -Bu plot.py
