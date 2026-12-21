set -eu
cd "$(dirname "${BASH_SOURCE[0]}")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 OMP_THREAD_LIMIT=2 PYTHONDONTWRITEBYTECODE=1
taskset -pc 30,31 "$BASHPID" >/dev/null
export TMPDIR="$PWD/tmp" HOME="$PWD/home" XDG_CACHE_HOME="$PWD/cache" MPLCONFIGDIR="$PWD/cache/mpl" WARP_CACHE_PATH="$PWD/cache/warp" CUDA_CACHE_PATH="$PWD/cache/cuda" CUDA_VISIBLE_DEVICES=0
mkdir -p tmp home cache raw figures results logs
P=/home/quyaonan/workspace/basic_mind/.venvs/gpu_physics/bin/python
M=$(dirname "$P")/../lib/python3.12/site-packages/mujoco
A=../e4_0_causal_fork_and_rank_audit
B=../e3_scale500k_multimorph
export CUDA_CACHE_DISABLE=1
