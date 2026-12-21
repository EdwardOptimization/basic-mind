#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR=$PWD/tmp MPLCONFIGDIR=$PWD/tmp XDG_CACHE_HOME=$PWD/tmp OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=32 PYTHONDONTWRITEBYTECODE=1
mkdir -p tmp
sha256sum --quiet -c frozen.sha256
sha256sum --quiet -c exam.sha256
bash build.sh exam exam
python3 -B blind.py
python3 -B figure.py
bash manifest.sh
python3 -B verify.py --record
bash manifest.sh
