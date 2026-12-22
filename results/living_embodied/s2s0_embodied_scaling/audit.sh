#!/bin/bash
set -euo pipefail
ulimit -c 0
until [[ -s results/statistics.json ]]; do
 if grep -qs 'Traceback' tmp/review.log tmp/stats.log; then exit 1;fi
 sleep 3
done
python3 -B finalize.py
python3 -Bu verify.py
