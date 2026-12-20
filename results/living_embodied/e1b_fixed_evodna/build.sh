set -eu
source env.sh
mj=$(python3 -B -c 'import mujoco;print(mujoco.__path__[0])')
g++ -std=c++20 -fopenmp -O3 -march=native -fno-math-errno -ffp-contract=fast -Wall -I"$mj/include" -L"$mj" -Wl,-rpath,"$mj" "${@:2}" "$1.cpp" -l:libmujoco.so.4.0.0 -o "${OUTPUT:-$1.so}" -shared -fPIC
