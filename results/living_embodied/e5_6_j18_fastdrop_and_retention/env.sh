set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
V=/home/quyaonan/workspace/basic_mind/.venvs/gpu_physics
export PATH="$V/bin:$PATH" TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=$PWD/.mpl XDG_CACHE_HOME=$PWD/.cache OMP_NUM_THREADS=28 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
M=$V/lib/python3.12/site-packages/mujoco
