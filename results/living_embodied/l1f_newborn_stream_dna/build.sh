set -eu
export TMPDIR="$PWD/.cache"
mkdir -p "$TMPDIR"
g++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared brain.cpp -o brain.so
