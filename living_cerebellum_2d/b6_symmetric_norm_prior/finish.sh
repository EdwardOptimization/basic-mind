#!/bin/bash
set -euo pipefail
export TMPDIR=$PWD CUDA_CACHE_PATH=$PWD/.cuda MPLCONFIGDIR=$PWD/.mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B analysis.py &
stats=$!
python3 -B audit.py
wait "$stats"
python3 -B report.py
python3 -B plot.py
