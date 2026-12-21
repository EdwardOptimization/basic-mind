source env.sh
for n in 6 8; do
 g++ -O3 -march=native -fPIC -fopenmp -shared -ffp-contract=off -fno-tree-vectorize -I"$M/include" -I"$A" -DMOTOR_COUNT=$n record.cpp -Wl,-rpath,"$M" "$M/libmujoco.so.4.2.0" -o tmp/record$n.so
done
"$P" -B setup_data.py
