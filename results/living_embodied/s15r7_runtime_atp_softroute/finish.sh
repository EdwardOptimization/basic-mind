#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 HOME=$PWD/home TMPDIR=$PWD/tmp XDG_CACHE_HOME=$PWD/cache CUDA_CACHE_PATH=$PWD/cache/cuda PATH=$PWD/../../../.venvs/gpu_physics/bin:$PATH
ulimit -c 0
sha256sum --quiet -c initial.sha256 sources.sha256 training.sha256 native.sha256
python -u -c 'from verify import history; print(history())'
python -u pipeline.py freeze
python -u gates.py champion
python -u pipeline.py exam
python -u analysis.py
sha256sum raw/blind.json raw/blind.npz results/*.csv results/summary.json results/micro_rnn_spectrum.json > measured.sha256
