set -eu
source "$(dirname "$0")/runtime_env.sh"
for W in 0 1024 2048 4096 8192 16384; do
  for n in 16 20; do
    file=results/bench${n}_$W.json
    if [ "$W" = 0 ]; then file=results/warp$n.json; fi
    if [ ! -f "$file" ]; then "$V/bin/python" -Bu bench_base.py "$n" "$W" >tmp/bench${n}_$W.log 2>&1; fi
  done
done
