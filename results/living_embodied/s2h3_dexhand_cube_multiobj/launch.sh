#!/bin/bash
set -euo pipefail
export HOME="$PWD/home" TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/cache" WARP_CACHE_PATH="$PWD/cache/warp" CUDA_CACHE_PATH="$PWD/cache/cuda" MPLCONFIGDIR="$PWD/cache/mpl" PYTHONDONTWRITEBYTECODE=1
export PATH="$PWD/../../../.venvs/gpu_physics/bin:$PATH"
test ! -e initial.sha256
(cd attempt1; sha256sum --quiet -c attempt1.manifest)
python pre.py
sha256sum LOCK.initial.md sealed_blind.sha256 attempt1/attempt1.manifest runtime.py train.py pgpe.py streams.py brain.hpp warp_brain.py gpu_engine.py gpu_gate.py tight.py gates.py tests.cpp hands.py physics.py native_gate.py neutral.py pre.py seal.py raw/*.xml raw/*.npz results/*.json > initial.sha256
chmod 444 initial.sha256 LOCK.initial.md
python -c "import pipeline as p;p.seal('native',['build.sh','native.cpp','pipeline.py','analysis.py','blind_axes.py','verify.py','after.py'])"
python -u train.py > train.log 2>&1
python -Bu after.py > after.log 2>&1
python3 -B verify.py > verify.log 2>&1
