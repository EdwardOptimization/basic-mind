#!/bin/bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 TMPDIR="$PWD" MPLCONFIGDIR="$PWD/.mpl" CUDA_CACHE_DISABLE=1
python3 -B finalize.py
python3 -B analysis.py
python3 -B support.py
python3 -B plot.py
python3 -B report.py
python3 -B seal.py
python3 -B verify.py
