#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
python3 -B analysis.py
python3 -B audit.py
python3 -B report.py
python3 -B plot.py
