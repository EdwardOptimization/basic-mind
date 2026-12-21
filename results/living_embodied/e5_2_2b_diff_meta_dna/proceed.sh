source "$(dirname "$0")/cuda.sh"
ulimit -c 0
date -Is
sha256sum -c --quiet inputs.sha256 initial.sha256 world.sha256 meta.sha256
sha256sum native.sh core_2b.hpp unit.hpp engine.hpp stage.cpp stage.so run.py unit.py calibrate.py raw/{Random-2B,MetaEvoDNA-2B}.npz results/bptt.csv > deploy.sha256
"$G" -B unit.py results/unit.json Random-2B MetaEvoDNA-2B
"$P" -B run.py bench
sha256sum results/unit.json results/bench*.csv > qualified.sha256
"$P" -B run.py zero
sha256sum results/zero*.csv > zero.sha256
"$P" -B calibrate.py
date -Is
"$G" -B unit.py results/cal_unit.json 2B-Calibrated Random-2B-Calibrated
"$P" -B run.py validation
date -Is
