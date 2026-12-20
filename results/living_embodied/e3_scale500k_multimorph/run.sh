source env.sh
"$P" -B baseline.py > results/baseline.log
"$P" -B -u evolve.py > results/gpu.log 2>&1
sha256sum -c raw/training.sha256
"$P" -B -u select_cpu.py > results/selection.log 2>&1
