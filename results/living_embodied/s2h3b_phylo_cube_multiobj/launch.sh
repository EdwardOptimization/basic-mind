#!/bin/bash
set -euo pipefail
export HOME="$PWD/home" TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/cache" WARP_CACHE_PATH="$PWD/cache/warp" CUDA_CACHE_PATH="$PWD/cache/cuda" MPLCONFIGDIR="$PWD/cache/mpl" PYTHONDONTWRITEBYTECODE=1 MALLOC_ARENA_MAX=2 OMP_THREAD_LIMIT=16
export PATH="$PWD/../../../.venvs/gpu_physics/bin:$PATH"
test ! -e initial.sha256
python -B pre.py
sha256sum LOCK.initial.md sealed_blind.sha256 launch.sh build.sh runtime.py train.py pgpe.py streams.py brain.hpp warp_brain.py gpu_engine.py gpu_gate.py tight.py gates.py tests.cpp hands.py physics.py native_gate.py neutral.py pre.py seal.py precision.py warp_reference.py anchor.py raw/H2D.bin raw/*.xml raw/*.npz results/*.json > initial.sha256
chmod 444 initial.sha256 LOCK.initial.md
timeout 6600 python -Bu train.py > train.log 2>&1
