set -eu
for old in 0 1; do
 g++ -DLEGACY=$old -std=c++17 -fopenmp -O3 -march=native -fno-math-errno -mprefer-vector-width=512 -Wl,-Bsymbolic -fPIC -shared trial.cpp openwater.cpp -o "$1/trial$old.so" &
 p[$old]=$!
done
wait "${p[0]}";wait "${p[1]}"
