#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .work
export TMPDIR="$PWD/.work"
g++ -std=c++17 -O3 -ffp-contract=off -fopenmp -fPIC -shared -Wall -Wextra -Wno-deprecated-declarations -I native/include main.cpp -Lnative -l:libmujoco.so.4.2.0 -lcrypto -Wl,-rpath,"$PWD/native" -o ".work/${1:-b0}.so"
