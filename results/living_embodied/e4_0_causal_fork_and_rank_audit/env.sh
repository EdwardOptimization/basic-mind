set -eu
cd "$(dirname "${BASH_SOURCE[0]}")"
export TMPDIR="$PWD/tmp" HOME="$PWD/home" XDG_CACHE_HOME="$PWD/cache" MPLCONFIGDIR="$PWD/cache/mpl" WARP_CACHE_PATH="$PWD/cache/warp" CUDA_CACHE_PATH="$PWD/cache/cuda" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=24
mkdir -p tmp home cache raw figures results
py=/home/quyaonan/workspace/basic_mind/.venvs/gpu_physics/bin/python
M=$(dirname "$py")/../lib/python3.12/site-packages/mujoco
a=../e1c_warp_aligned
b=../e3_scale500k_multimorph
