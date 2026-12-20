#!/bin/bash
set -eu
export TMPDIR=$PWD
M=/home/quyaonan/workspace/basic_mind/.venvs/gpu_physics/lib/python3.12/site-packages/mujoco
if [ "$1" = gpu ];then
nvcc -arch=sm_120 --shared -O3 -Xcompiler=-fPIC gpu.cu -o gpu.so -lcublas -Xlinker=-rpath -Xlinker=/home/quyaonan/miniforge3/targets/x86_64-linux/lib
else
g++ -fopenmp-simd -O3 -march=native -ffp-contract=off -fno-math-errno -fPIC -shared -I"$M/include" cpu.cpp "$M/libmujoco.so.4.2.0" -Wl,-rpath,"$M" -o next.so && mv next.so liblife.so
fi
