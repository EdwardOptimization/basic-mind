#!/bin/bash
set -e
source "$(dirname "$0")/env.sh"
if [ "${1:-}" = gpu ]; then
 "$P" cuda_build.py
 nvcc -std=c++17 -O3 -arch=sm_120 --fmad=false --shared -Xcompiler=-fPIC .cache/gpu.cu -o .cache/gpu.so
else
 m="$("$PY" -c 'import mujoco,pathlib; print(pathlib.Path(mujoco.__file__).parent)')"
 g++ -std=c++17 -O3 -ffp-contract=off -fopenmp -fPIC -shared -I"$m/include" native.cpp "$m/libmujoco.so.4.2.0" -Wl,-rpath,"$m" -lcrypto -Wno-deprecated-declarations -o .cache/native.so
fi
