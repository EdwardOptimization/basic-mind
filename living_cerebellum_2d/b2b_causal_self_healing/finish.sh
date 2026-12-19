#!/bin/bash
set -eu
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$PWD/.mpl"
test "$(find raw -name '*.npz' | wc -l)" -eq 80
python3 -B analysis.py
python3 -B plot.py
python3 -B verify.py audit
python3 -B report.py
