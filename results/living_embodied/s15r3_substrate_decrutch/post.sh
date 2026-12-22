#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 HOME=$PWD/home TMPDIR=$PWD/tmp WARP_CACHE_PATH=$PWD/cache/warp XDG_CACHE_HOME=$PWD/cache CUDA_CACHE_PATH=$PWD/cache/cuda OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=$PWD/../../../.venvs/gpu_physics/bin/python
ulimit -c 0
sha256sum --quiet -c frozen.sha256
sha256sum --quiet -c stage2.sha256
if ! test -e raw/champions.json; then
  "$py" -u -c "from preflight import *;dump('raw/champions.json',tests(loadgenes(),'champions'))" > tmp/champions.log 2>&1
fi
"$py" -u analysis.py
"$py" -u verify.py > tmp/verify.log 2>&1
"$py" -u figure.py > tmp/figure.log 2>&1
