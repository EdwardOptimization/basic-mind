#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD/tmp" HOME="$PWD/home"
py=../../../.venvs/gpu_physics/bin/python
for manifest in initial sources training units native; do sha256sum --quiet -c "$manifest.sha256"; done
"$py" -Bu -c 'import verify; print(verify.history())'
"$py" -Bu pipeline.py freeze
"$py" -Bu gates.py champion
"$py" -Bu sensor_audit.py
"$py" -Bu pipeline.py exam
sha256sum raw/blind.json raw/blind.npz stage2.sha256 champion.sha256 results/unit_scaling.csv > measured.sha256
"$py" -Bu analysis.py
"$py" -Bu diagnostics.py
"$py" -Bu plot.py
