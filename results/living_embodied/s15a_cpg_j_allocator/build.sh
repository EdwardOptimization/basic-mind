#!/bin/bash
source "$(dirname "$0")/env.sh"
mkdir -p tmp
g++ -std=c++17 -O3 -march=native -ffp-contract=off -fno-tree-vectorize -fopenmp -fPIC -shared -I"$M/include" stage.cpp -Wl,-rpath,"$M" "$M/libmujoco.so.4.2.0" -o "${1:-stage.so}"
