source "$(dirname "$0")/env.sh"
g++ -std=c++17 -O3 -march=native -ffp-contract=off -fno-tree-vectorize -fopenmp -fPIC -shared -I"$M/include" "$1.cpp" -Wl,-rpath,"$M" "$M/libmujoco.so.4.2.0" -o "$1.so"
