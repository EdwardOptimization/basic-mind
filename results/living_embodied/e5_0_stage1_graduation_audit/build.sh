source "$(dirname "$0")/env.sh"
sed -e '/^extern "C" double bench()/,/^}/d' \
 -e 's|#include "instrument.hpp"|#include "../e3_scale500k_multimorph/core.hpp"|' \
 -e '/struct World {/a\  double sublow=1;' \
 -e '/mj_step(m, d);/a\      sublow = min(sublow, d->xmat[17]);' \
 ../e4_0_causal_fork_and_rank_audit/world.hpp > world.hpp
for n in 8 6; do
 g++ -std=c++17 -O3 -march=native -ffp-contract=off -fno-tree-vectorize -fopenmp -fPIC -shared -DMOTOR_COUNT="$n" -I"$M/include" stage.cpp -Wl,-rpath,"$M" "$M/libmujoco.so.4.2.0" -o "stage$n.so"
done
