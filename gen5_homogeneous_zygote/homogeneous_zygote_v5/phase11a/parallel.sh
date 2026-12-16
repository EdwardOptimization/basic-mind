set -euo pipefail
set -o noclobber
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
r=$(realpath ../../results/homogeneous_zygote_v5/phase11a)
tmp=$1
python3 -B protocol.py
python3 -B remote.py launch "$tmp" > "$r/logs/cloud_start.txt" 2>&1 &
c=$!
python3 -u -B evolve.py 1,2,3,4,5 "$r/selection/local" "$tmp" evaluate > "$r/logs/rtx.log" 2>&1 &
l=$!
wait "$c"
python3 -B remote.py fetch "$tmp" >"$r/logs/fetch.log" 2>&1 &
f=$!
wait "$l";wait "$f"
echo 'Disjoint partitions complete'
