#!/bin/bash
set -eu
export TMPDIR="$PWD/tmp"
M="$PWD/../../../.venvs/gpu_physics/lib/python3.12/site-packages/mujoco"
g++ -std=c++17 -O3 -ffp-contract=off -fopenmp -fPIC -shared -Wno-deprecated-declarations -I"$M/include" main.cpp "$M/libmujoco.so.4.2.0" -Wl,-rpath,"$M" -lcrypto -o "$1"
