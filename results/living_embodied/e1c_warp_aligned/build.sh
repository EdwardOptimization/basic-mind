set -eu
export TMPDIR="$PWD/tmp"
M=/home/quyaonan/workspace/basic_mind/.venvs/gpu_physics/lib/python3.12/site-packages/mujoco
if [ "$1" = gpu ]; then
  nvcc -arch=sm_120 --shared -O3 --fmad=false -Xcompiler=-fPIC controller.cu -o kernels.so
else
  g++ -std=c++20 -O3 -march=native -ffp-contract=fast -fno-math-errno -fopenmp -I"$M/include" native.cpp "$M/libmujoco.so.4.2.0" -Wl,-rpath,"$M" -shared -fPIC -o native.so
  g++ -std=c++20 -O3 -ffp-contract=off -fno-math-errno -march=native align.cpp -fPIC -shared -o align.so
  g++ -O3 -I"$M/include" inject.cpp -fPIC -shared -ldl -o inject.so
fi
