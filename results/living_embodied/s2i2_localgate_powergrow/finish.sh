#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
py="$PWD/../../../.venvs/gpu_physics/bin/python"
while ! test -s raw/evolution.npz ; do
  if grep -Eq 'Traceback|AssertionError|failed assertion' tmp/train.log; then exit 1; fi
  sleep 10
done
sleep 2
"$py" -B -u pipeline.py freeze
"$py" -B -u gates.py champion
"$py" -B -u pipeline.py exam
"$py" -B -u analysis.py
"$py" -B -u figure.py
