#!/bin/bash
set -eu
cd "$(dirname "$0")"
export TMPDIR=$PWD/.tmp
mkdir -p .tmp
mj=$(python3 -IB -c "import mujoco as m,os;print(os.path.dirname(m.__file__))")
g++ -O3 -march=native -ffp-contract=off -fno-math-errno -fvisibility=hidden -fPIC -std=c++20 -shared -fopenmp $(python3 -IB -m pybind11 --includes) -I"$mj/include" engine.cpp "$mj"/libmujoco.so.* -Wl,-rpath,"$mj" -o .tmp/built.so
cmp .tmp/built.so engine.so && rm .tmp/built.so
