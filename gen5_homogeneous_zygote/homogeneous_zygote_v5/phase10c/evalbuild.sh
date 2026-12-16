set -eu
g++ -std=c++17 -fopenmp -O3 -march=native -mprefer-vector-width=512 -fPIC -shared trial.cpp openwater.cpp -o "$1/trial.so"
