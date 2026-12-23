#!/bin/bash
source "$(dirname "$0")/env.sh"
ulimit -c 0
timeout -k 2 5398 "$PY" -u train.py > cache/train.log 2>&1
sha256sum raw/[ABC]*.npz results/evolution_seconds.txt > training.sha256
