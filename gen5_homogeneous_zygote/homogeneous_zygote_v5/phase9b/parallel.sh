#!/bin/bash
set -euo pipefail
set -o noclobber
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
r=$(realpath ../../results/homogeneous_zygote_v5/phase9b)
tmp=$1
python3 -B protocol.py
mkdir "$r/selection"
python3 -B remote.py launch "$tmp" > "$r/logs/cloud_start.txt" 2>&1 &
c=$!
python3 -u -B evolve.py 1,2,4 "$r/selection/local" "$tmp" evaluate > "$r/logs/rtx.log" 2>&1 &
l=$!
python3 -u -B evolve.py 4 "$r/selection/cpu" "$tmp" cpu > "$r/logs/cpu.log" 2>&1 &
s=$!
wait "$c"
python3 -B remote.py fetch "$tmp" >"$r/logs/fetch.log" 2>&1 &
f=$!
wait "$l";wait "$s";wait "$f"
echo 'All three workers verified'
