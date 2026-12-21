source env.sh
$py instrument.py
g++ -O3 -march=native -fPIC -fopenmp -shared -ffp-contract=off -fno-tree-vectorize -I"$M/include" fork.cpp -Wl,-rpath,"$M" "$M/libmujoco.so.4.2.0" -o fork.so
