set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export TMPDIR="$PWD" HOME="$PWD" XDG_CACHE_HOME="$PWD/.cache" MPLCONFIGDIR="$PWD/.mpl" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=28 OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1
P=/home/quyaonan/workspace/basic_mind/.venvs/gpu_physics/bin/python
M=$(dirname "$P")/../lib/python3.12/site-packages/mujoco
export TMPDIR="$PWD/tmp" CUDA_CACHE_PATH="$PWD/tmp/cuda" TORCHINDUCTOR_CACHE_DIR="$PWD/tmp/inductor" G=/home/quyaonan/miniforge3/bin/python
export P
