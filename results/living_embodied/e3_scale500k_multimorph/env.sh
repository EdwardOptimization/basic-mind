set -eu
cd /home/quyaonan/workspace/basic_mind/results/living_embodied/e3_scale500k_multimorph
export TMPDIR=$PWD/tmp XDG_CACHE_HOME=$PWD/.cache WARP_CACHE_PATH=$PWD/.cache/warp CUDA_CACHE_PATH=$PWD/.cache/cuda MPLCONFIGDIR=$PWD/.cache/mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=24 PYTHONDONTWRITEBYTECODE=1
P=/home/quyaonan/workspace/basic_mind/.venvs/gpu_physics/bin/python
T=/home/quyaonan/miniforge3/bin/python3
M=/home/quyaonan/workspace/basic_mind/.venvs/gpu_physics/lib/python3.12/site-packages/mujoco
function build_native() {
g++ -O3 -march=native -fPIC -fopenmp -shared -ffp-contract=off -I"$M/include" "$@" -Wl,-rpath,"$M" "$M/libmujoco.so.4.2.0"
}
