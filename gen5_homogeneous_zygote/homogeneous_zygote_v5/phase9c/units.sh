#!/bin/bash
set -euo pipefail
d=$1
for i in 0 1; do
g++ -std=c++17 -O3 -DUNTIED=$i unit.cpp -o "$d/ut$i" && "$d/ut$i" > "$d/unit$i.json" & p=$!
g++ -no-pie -std=c++17 -fsanitize=address,undefined -fno-sanitize-recover=all -g -O1 -DUNTIED=$i unit.cpp -o "$d/sa$i" && "$d/sa$i" > "$d/san$i.json" & q=$!
wait $p; wait $q; cmp "$d/unit$i.json" "$d/san$i.json"
cat "$d/unit$i.json"
done
g++ -std=c++17 -O3 -march=native latency.cpp -o "$d/stress"
"$d/stress" | tee "$d/latency.json"
