#!/bin/bash
set -eu
for i in 0 1; do
g++ -std=c++17 -fopenmp -O3 -march=native -DUNTIED=$i -fPIC -shared -Wl,-Bsymbolic trial.cpp -o "$1/trial$i.so" & p[$i]=$!
done
wait ${p[0]};wait ${p[1]}
