#!/bin/bash
source "$(dirname "$0")/env.sh"
set -euo pipefail
sha256sum --quiet -c initial.sha256
sha256sum --quiet -c native.sha256
python3 -B -c 'import verify; verify.replay(); print("PGPE replay PASS")'
sha256sum raw/g*.npz raw/evolution.npz results/evolution.csv results/timing.json >training.sha256
chmod 444 training.sha256
python3 -Bu pipeline.py health
python3 -Bu pipeline.py blind
python3 -Bu analysis.py
python3 -B verify.py
