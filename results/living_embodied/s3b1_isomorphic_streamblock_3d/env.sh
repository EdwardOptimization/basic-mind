set -eu
cd "$(dirname "${BASH_SOURCE[0]}")"
export HOME="$PWD/cache" TMPDIR="$PWD/cache" XDG_CACHE_HOME="$PWD/cache" CUDA_CACHE_PATH="$PWD/cache/cuda" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=24 OPENBLAS_NUM_THREADS=1
mkdir -p cache
export PY="$PWD/../../../.venvs/gpu_physics/bin/python"
