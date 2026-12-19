#!/bin/bash
set -eu
cd "$(dirname "$0")"
export TMPDIR=$PWD MPLCONFIGDIR=$PWD/.cache XDG_CACHE_HOME=$PWD/.cache CUDA_CACHE_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
for seed in 31 32 33 34 35; do
 test ! -e raw/${seed}_SymNorm3D.pt
 python3 -B train_eval_m1.py train "$seed"
 python3 -B train_eval_m1.py deploy "$seed"
done
