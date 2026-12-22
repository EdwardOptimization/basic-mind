#!/bin/bash
source ./env.sh
set -euo pipefail
while ! grep -q '^generation 75 ' tmp/train.log || ! python -c 'import numpy as np; assert np.load("raw/evolution.npz")["hist"].shape==(75,2,4,2,1024,4)' 2>/dev/null
do
  if grep -q 'Traceback' tmp/train.log; then exit 1; fi
  sleep 5
done
python -c 'import verify;verify.replay()'
sha256sum raw/g*.npz raw/evolution.npz results/{evolution.csv,timing.json} retry.sha256 >training.sha256
sha256sum -c --quiet native.sha256
python -u pipeline.py health
python -u pipeline.py blind
python -u analysis.py
python3 -B -u verify.py
