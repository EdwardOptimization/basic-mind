#!/bin/bash
set -eu
cd "$(dirname "$0")"
export TMPDIR="$PWD/tmp"
M="$PWD/../../../.venvs/gpu_physics/lib/python3.12/site-packages/mujoco"
opts=(-std=c++17 -O3 -ffp-contract=off -fopenmp -fPIC -shared -Wno-deprecated-declarations -I"$M/include" -Wl,-rpath,"$M")
g++ "${opts[@]}" main.cpp "$M/libmujoco.so.4.2.0" -lcrypto -o "$1/val.so"
if test -f showdown.cpp; then
 g++ "${opts[@]}" -march=native -fno-tree-vectorize showdown.cpp "$M/libmujoco.so.4.2.0" -lcrypto -o "$1/show.so"
fi
