#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p tmp
export TMPDIR="$PWD/tmp"
MJ="$(realpath ../../../.venvs/gpu_physics/lib/python3.12/site-packages/mujoco)"
g++ -std=c++17 -O3 -ffp-contract=off -fopenmp -shared -fPIC -Wall -Wextra -I"$MJ/include" engine.cpp "$MJ/libmujoco.so.4.2.0" -Wl,-rpath,"$MJ" -o "${1:-engine.so}"
