#!/bin/bash
set -eu
cd "$(dirname "$0")"
export TMPDIR="$PWD/tmp"
M="$PWD/../../../.venvs/gpu_physics/lib/python3.12/site-packages/mujoco"
g++ -std=c++17 -O3 -ffp-contract=off -fopenmp -fPIC -shared -Wno-deprecated-declarations -I"$M/include" exam.cpp "$M/libmujoco.so.4.2.0" -Wl,-rpath,"$M" -lcrypto -o "$1/exam.so"
g++ -std=c++17 -O3 -ffp-contract=off -fopenmp -fPIC -shared probe.cpp -o "$1/probe.so"
g++ -std=c++17 -O3 -ffp-contract=off -fopenmp -fPIC -shared reference.cpp -o "$1/reference.so"
