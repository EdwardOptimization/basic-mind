#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD/tmp" HOME="$PWD/home"
test -s REPORT.md && test -s figures/s15r6_self_estimation_eqbus.png || exit 1
../../../.venvs/gpu_physics/bin/python -Bu verify.py
if [ ! -f checksums.sha256 ]; then
  { find raw results figures -type f; find . -maxdepth 1 -type f ! -name checksums.sha256; } | LC_ALL=C sort | xargs sha256sum > checksums.sha256
fi
sha256sum -c checksums.sha256
