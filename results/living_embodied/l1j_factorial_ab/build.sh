set -eu
export TMPDIR="$PWD/.tmp"
M=$(python3 -IB -c 'import mujoco,os;print(os.path.dirname(mujoco.__file__))')
g++ -march=native -O3 -fno-math-errno -ffp-contract=off -fopenmp -fPIC -shared world.cpp -I"$M/include" "$M"/libmujoco.so.* -Wl,-rpath,"$M" -o raw/pool.so
