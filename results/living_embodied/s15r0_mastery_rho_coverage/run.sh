#!/bin/bash
# A fresh run needs a new, empty results/ raw/ figures/ tmp/ and no outcome
# manifests. Never re-run in a directory containing a frozen experiment.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p tmp results raw figures
export TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/tmp" MPLCONFIGDIR="$PWD/tmp/mpl" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=32 OMP_DYNAMIC=FALSE
case "${1:-}" in
  train)
    test ! -e frozen.sha256
    sha256sum -c --quiet initial.sha256
    sha256sum -c --quiet training.sha256
    python3 -B -u train.py ;;
  exam)
    test ! -e inputs.sha256
    sha256sum -c --quiet frozen.sha256
    sha256sum -c --quiet exam.sha256
    python3 -B -u blind.py
    python3 -B -u audit.py
    python3 -B -u figure.py ;;
  verify) python3 -B -u verify.py ;;
  *) echo "Usage: bash run.sh train|exam|verify"; exit 1 ;;
esac
