#!/bin/bash
set -euo pipefail
out=$1
arch=$2
mkdir -p "$out"
compile(){
  nvcc -std=c++17 -O3 -arch="sm_$arch" -Xptxas=-v -Xcompiler=-fPIC,-fopenmp --shared batch.cu -DARENA_CELLS="$1" -DUNTIED="$2" -o "$out/$3.so" >"$out/$3.compile" 2>&1 || { cat "$out/$3.compile";return 1; }
  cat "$out/$3.compile"
}
compile 16 1 split & a=$!
compile 16 0 old & b=$!
compile 256 1 large & c=$!
wait "$a"; wait "$b"; wait "$c"
