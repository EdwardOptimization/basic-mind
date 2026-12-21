set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export TMPDIR="$PWD/tmp" HOME="$PWD/tmp" XDG_CACHE_HOME="$PWD/tmp" MPLCONFIGDIR="$PWD/tmp/mpl" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=28 OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1
P=/home/quyaonan/workspace/basic_mind/.venvs/gpu_physics/bin/python
export PATH=$(dirname "$P"):$PATH
M=$(dirname "$P")/../lib/python3.12/site-packages/mujoco
