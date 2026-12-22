#!/bin/bash
source "$(dirname "$0")/runtime_env.sh"
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR=$PWD/tmp
mkdir -p tmp
M="$PWD/../../../.venvs/gpu_physics/lib/python3.12/site-packages/mujoco"
g++ -std=c++17 -O3 -ffp-contract=off -fopenmp -fPIC -shared -Wno-deprecated-declarations -I"$M/include" "$1.cpp" "$M/libmujoco.so.4.2.0" -Wl,-rpath,"$M" -lcrypto -o "tmp/$2.so"
