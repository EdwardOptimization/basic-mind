set -eu
export TMPDIR="$PWD/tmp"
M=/home/quyaonan/workspace/basic_mind/.venvs/gpu_physics/lib/python3.12/site-packages/mujoco
compile(){
 g++ -std=c++20 -O3 -march=native -ffp-contract=fast -fno-math-errno -fopenmp -I"$M/include" "$@" "$M/libmujoco.so.4.2.0" -Wl,-rpath,"$M" -shared -fPIC
}
if [ "$1" = train ];then compile train.cpp -o train.so;exit;fi
compile ref.cpp -fno-inline -Wl,-Bsymbolic -o ref.so
compile life.cpp -fno-inline -DN_ACT=8 -DN_OBS=38 -DPRED_WIDTH=64 -Wl,-Bsymbolic -o quad.so
compile life.cpp -DN_ACT=12 -DN_OBS=50 -DPRED_WIDTH=128 -Wl,-Bsymbolic -o hex12.so
if [ -f replay.cpp ];then compile replay.cpp -o replay.so;fi
