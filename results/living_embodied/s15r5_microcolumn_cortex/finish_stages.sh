#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$PWD/tmp" HOME="$PWD/home" XDG_CACHE_HOME="$PWD/cache"
py=../../../.venvs/gpu_physics/bin/python
sha256sum --quiet -c initial.sha256
sha256sum --quiet -c training.sha256
sha256sum --quiet -c native.sha256
"$py" -B -c 'from verify import history; print(history(),flush=True)'
"$py" -B -u pipeline.py freeze
"$py" -B -u gates.py champion
sha256sum --quiet -c champion.sha256
"$py" -B -u pipeline.py exam
sha256sum stage2.sha256 champion.sha256 raw/blind.{json,npz} > measured.sha256
"$py" -B -u analysis.py
"$py" -B -u plot.py
