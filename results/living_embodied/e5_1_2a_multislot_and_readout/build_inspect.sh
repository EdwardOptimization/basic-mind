source "$(dirname "$0")/env.sh"
pids=()
for n in 8 6; do for j in ${WIDTHS:-18 20}; do
 g++ -std=c++17 -O3 -march=native -ffp-contract=off -fno-tree-vectorize -fopenmp -fPIC -shared -DWIDTH=$j -DMOTOR_COUNT="$n" -I"$M/include" inspect.cpp -Wl,-rpath,"$M" "$M/libmujoco.so.4.2.0" -o "inspect${n}_$j.so" &
 pids+=($!)
done; done
for pid in "${pids[@]}"; do wait "$pid"; done
