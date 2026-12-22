set -eu
source "$(dirname "$0")/runtime_env.sh"
for W in 0 16384 8192 4096 2048 1024; do
  for n in 16 20; do
    file=results/fusedbench${n}_$W.json
    if [ "$W" = 0 ]; then file=results/fusedwarp$n.json; fi
    if [ ! -f "$file" ]; then "$V/bin/python" -Bu gpu_engine.py "$n" "$W" >tmp/fused${n}_$W.log 2>&1; fi
  done
done
