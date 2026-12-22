set -eu
cd "$(dirname "${BASH_SOURCE[0]}")"
export V="$(realpath ../../../.venvs/gpu_physics)"
export HOME="$PWD/home" TMPDIR="$PWD/tmp" WARP_CACHE_PATH="$PWD/cache/warp" XDG_CACHE_HOME="$PWD/cache" MPLCONFIGDIR="$PWD/cache/mpl" CUDA_CACHE_PATH="$PWD/cache/cuda"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$HOME" "$TMPDIR" "$WARP_CACHE_PATH" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH"
umask 077; export PATH="$V/bin:$PATH" PYTHONNOUSERSITE=1
