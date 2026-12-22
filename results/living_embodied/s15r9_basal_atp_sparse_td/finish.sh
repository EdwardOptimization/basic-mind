#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$PWD/../../../.venvs/gpu_physics/bin:$PATH" HOME="$PWD/home" TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/cache" CUDA_CACHE_PATH="$PWD/cache/cuda" WARP_CACHE_PATH="$PWD/cache/warp" MPLCONFIGDIR="$PWD/cache/mpl"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
ulimit -c 0
python -B - <<'PY'
import runtime,verify
assert verify.history()['lives']==1228800
assert verify.read('raw/pre.json')['passed']
PY
python -B pipeline.py freeze
python -B gates.py champion
python -B pipeline.py exam
sha256sum stage2.sha256 raw/blind.{json,npz} > measured.sha256
python -B analysis.py
python -B figure.py
python3 -B verify.py
