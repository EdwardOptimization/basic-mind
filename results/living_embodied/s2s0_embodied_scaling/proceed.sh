#!/bin/bash
set -euo pipefail
ulimit -c 0
while [[ ! -e raw/panel.npz ]];do
    if grep -qE 'Traceback|AssertionError|Fatal error' tmp/train.log; then exit 1; fi
    sleep 5
done
sleep 2
python3 -Bu study.py
