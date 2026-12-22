#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PATH="$PWD/../../../.venvs/gpu_physics/bin:$PATH"
test -s raw/evolution.npz
test ! -e frozen.sha256
sha256sum -c --quiet initial.sha256 training.sha256 native.sha256
python -B -u pipeline.py freeze
sha256sum -c --quiet frozen.sha256
python -B -u gates.py champion
sha256sum frozen.sha256 raw/champion.json > champion.sha256
python -B -u pipeline.py exam
python -B -u analysis.py
sha256sum stage2.sha256 raw/blind.{json,npz} results/{blind*.csv,paired_holm.csv,w_dq_xray.csv,w_rec_eigenvalues.json,summary.json} > measured.sha256
