#!/bin/bash
set -euo pipefail
source ./env.sh
sha256sum -c demos.sha256
python3 -B -u gates.py pre >logs/pre.log 2>&1
python3 -B -u scale_audit.py >logs/scale.log 2>&1
python3 -B -u -c "import verify; verify.readonly_check(False)" >>logs/pre.log 2>&1
python3 -B -u train.py >logs/train.log 2>&1
python3 -B -u pipeline.py freeze >logs/selection.log 2>&1
python3 -B -u gates.py champion >logs/champion.log 2>&1
python3 -B -u -c "import verify; verify.readonly_check(True)" >>logs/champion.log 2>&1
python3 -B -u pipeline.py exam >logs/blind.log 2>&1
python3 -B -u analysis.py >logs/analysis.log 2>&1
