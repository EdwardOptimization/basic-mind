source ./env.sh
sha256sum -c lock.sha256
function compile_native(){
  g++ -O3 -march=native -fPIC -fopenmp -shared -ffp-contract=off -fno-tree-vectorize -I"$M/include" "$@" -Wl,-rpath,"$M" "$M/libmujoco.so.4.2.0"
}
for n in 8 6; do
 if [ "$n" = 8 ]; then m=quad; f=net; else m=crawler; f=crawler; fi
 compile_native -DMOTOR_COUNT="$n" -DMODEL_PATH=\"raw/$m.xml\" -DNET_PATH=\"raw/$f.bin\" "$b/native.cpp" -o native$n.so
done
for variant in contract vector errno fastvec fastall; do
 case $variant in
 contract) flags="-ffp-contract=fast";;
 vector) flags="-ftree-vectorize";;
 errno) flags="-fno-math-errno";;
 fastvec) flags="-ffp-contract=fast -ftree-vectorize";;
 fastall) flags="-ffp-contract=fast -ftree-vectorize -fno-math-errno -std=c++20";;
 esac
 compile_native $flags -DMOTOR_COUNT=8 -DMODEL_PATH=\"raw/quad.xml\" -DNET_PATH=\"raw/net.bin\" "$b/native.cpp" -o $variant.so
done
