set -eu
export TMPDIR="$PWD/.tmp"
g++ -march=native -O3 -fno-math-errno -ffp-contract=off -fopenmp checks.cpp -o .tmp/check
.tmp/check
