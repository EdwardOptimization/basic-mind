source ./env.sh
ulimit -c 0
date -Is
sha256sum --quiet -c locked.sha256
"$P" -B run.py part1
"$P" -B evolve.py
"$P" -B run.py part2
date -Is
