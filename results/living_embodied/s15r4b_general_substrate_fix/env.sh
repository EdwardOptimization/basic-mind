set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHONDONTWRITEBYTECODE=1 HOME="$PWD/home" TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/cache" MPLCONFIGDIR="$PWD/cache/mpl" WARP_CACHE_PATH="$PWD/cache/warp" CUDA_CACHE_PATH="$PWD/cache/cuda"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
ulimit -c 0
py=../../../.venvs/gpu_physics/bin/python
