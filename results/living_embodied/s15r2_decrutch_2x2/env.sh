cd "$(dirname "${BASH_SOURCE[0]}")"
export P=$PWD/../../../.venvs/gpu_physics/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$PWD/tmp HOME=$PWD/home XDG_CACHE_HOME=$PWD/cache WARP_CACHE_PATH=$PWD/cache/warp CUDA_CACHE_PATH=$PWD/cache/cuda MPLCONFIGDIR=$PWD/cache/mpl
mkdir -p tmp home cache
