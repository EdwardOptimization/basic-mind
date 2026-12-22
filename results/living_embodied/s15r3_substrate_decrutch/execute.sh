#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 HOME=$PWD/home TMPDIR=$PWD/tmp WARP_CACHE_PATH=$PWD/cache/warp XDG_CACHE_HOME=$PWD/cache CUDA_CACHE_PATH=$PWD/cache/cuda OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p home tmp cache
py=$PWD/../../../.venvs/gpu_physics/bin/python
ulimit -c 0
test ! -e training.sha256
"$py" -u preflight.py > tmp/pre2.log 2>&1
sha256sum initial.sha256 runtime.py streams.py warp_brain.py atlas.py gpu_engine.py warm.py train.py preflight.py raw/preflight.json > training.sha256
sha256sum build.sh brain.hpp life.hpp world.hpp native.cpp pipeline.py > native.sha256
"$py" -u train.py > tmp/train.log 2>&1
"$py" -u pipeline.py freeze > tmp/selection.log 2>&1
sha256sum -c frozen.sha256
"$py" -u pipeline.py exam > tmp/blind.log 2>&1
