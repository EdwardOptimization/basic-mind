source "$(dirname "$0")/env.sh"
pids=()
for n in 8 6; do
 g++ -std=c++17 -O3 -march=native -ffp-contract=off -fno-tree-vectorize -fopenmp -fPIC -shared -DMOTOR_COUNT=$n -I"$M/include" "$1.cpp" -Wl,-rpath,"$M" "$M/libmujoco.so.4.2.0" -o "$1$n.so" &
 pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
