#!/bin/bash
set -euo pipefail
export HOME="$PWD/home" TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/cache" WARP_CACHE_PATH="$PWD/cache/warp" CUDA_CACHE_PATH="$PWD/cache/cuda" MPLCONFIGDIR="$PWD/cache/mpl" PYTHONDONTWRITEBYTECODE=1 MALLOC_ARENA_MAX=2 OMP_THREAD_LIMIT=16 OPENBLAS_NUM_THREADS=1
export PATH="$PWD/../../../.venvs/gpu_physics/bin:$PATH"
sha256sum --quiet -c initial.sha256
sha256sum native.cpp pipeline.py after.py analysis.py verify.py finish.sh > native.sha256
chmod 444 native.sha256
while ! test -s raw/evolution.npz; do
    if grep -q 'Traceback' train.log; then tail train.log; exit 1; fi
    sleep 10
done
sleep 2
python -Bu after.py > after.log 2>&1
python3 -B verify.py > verify.log 2>&1
tail -1 verify.log
