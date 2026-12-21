set -eu
export HOME="$PWD" TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/tmp" MPLCONFIGDIR="$PWD/tmp/mpl" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_DYNAMIC=false
P=/home/quyaonan/workspace/basic_mind/.venvs/gpu_physics/bin/python
M=$(dirname "$P")/../lib/python3.12/site-packages/mujoco
compile_native(){
g++ -O3 -march=native -fPIC -fopenmp -shared -ffp-contract=off -fno-tree-vectorize -I"$M/include" "$@" -Wl,-rpath,"$M" "$M/libmujoco.so.4.2.0"
}
