#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0
export HOME=$PWD/home TMPDIR=$PWD/tmp PYTHONDONTWRITEBYTECODE=1
p=../../../.venvs/gpu_physics/bin/python
sha256sum -c --quiet sources.sha256 initial.sha256 training.sha256 native.sha256
"$p" -B -u -c 'from verify import history; h=history(); assert h["lives"]==1228800; print(h)'
"$p" -B -u pipeline.py freeze
"$p" -B -u gates.py champion
"$p" -B -u pipeline.py exam
sha256sum raw/blind.npz raw/blind.json stage2.sha256 champion.sha256 > measured.sha256
"$p" -B -u analysis.py
"$p" -B -u plot.py
