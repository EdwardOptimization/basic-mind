set -eu
source env.sh
M=$("$P" -B -c 'import mujoco;print(mujoco.__path__[0])')
g++ -std=c++20 -fopenmp -O3 -ffp-contract=off -shared -fPIC -I"$M/include" replay_native.cpp "$M/libmujoco.so.4.2.0" -Wl,-rpath,"$M" -o independent.so
