set -eu
export TMPDIR="$PWD/tmp"
M=$(python3 -B -c 'import mujoco,os;print(os.path.dirname(mujoco.__file__))')
g++ -std=c++20 -O3 -fno-math-errno -ffp-contract=off -march=native -fopenmp -shared -fPIC -I"$M/include" probe.cpp -Wl,-rpath,"$M" "$M"/libmujoco.so.* -o tmp/probe.so
mv tmp/probe.so probe.so
