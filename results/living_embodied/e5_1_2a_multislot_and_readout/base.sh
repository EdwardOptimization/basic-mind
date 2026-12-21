source "$(dirname "$0")/env.sh"
 g++ -std=c++17 -O3 -march=native -ffp-contract=off -fno-tree-vectorize -fopenmp -fPIC -shared -DMOTOR_COUNT=8 -DWIDTH=18 -I"$M/include" base.cpp -Wl,-rpath,"$M" "$M/libmujoco.so.4.2.0" -o "base.so"
