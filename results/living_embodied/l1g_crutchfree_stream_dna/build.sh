set -eu
export TMPDIR=$PWD/.tmp
lib=$(python3 -B -c 'import mujoco,os;print(os.path.dirname(mujoco.__file__))')
for stem in core core_b core_c; do
  g++ -std=c++20 -O3 -march=native -fno-math-errno -ffp-contract=off -fPIC -shared "$stem.cpp" -I"$lib/include" "$lib"/libmujoco.so.* -Wl,-rpath,"$lib" -o ".tmp/$stem.so"
  if [ "${1:-}" = --check ]; then cmp "$stem.so" ".tmp/$stem.so"; else mv ".tmp/$stem.so" "$stem.so"; fi
done
