set -eu
source "$(dirname "$0")/runtime_env.sh"
for W in 0 16384; do
  for n in 16 20; do
    if [ "$W" = 16384 ] && [ "$n" = 20 ]; then continue; fi
    file=results/optbench${n}_$W.json
    if [ "$W" = 0 ]; then file=results/optwarp$n.json; fi
    if [ ! -f "$file" ]; then "$V/bin/python" -Bu bench_tight.py "$n" "$W" >tmp/opt${n}_$W.log 2>&1; fi
  done
done
