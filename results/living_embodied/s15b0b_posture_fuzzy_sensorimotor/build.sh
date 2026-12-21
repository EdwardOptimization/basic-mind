#!/bin/bash
set -eu
cd "$(dirname "$0")"
export TMPDIR="$PWD/.work"
mkdir -p "$TMPDIR"
g++ -std=c++17 -O3 -ffp-contract=off -fopenmp -fPIC -shared -Wno-deprecated-declarations -Imujoco/include main.cpp "$PWD/mujoco/libmujoco.so.4.2.0" -Wl,-rpath,"$PWD/mujoco" -lcrypto -o "${1:-.work/main.so}"
