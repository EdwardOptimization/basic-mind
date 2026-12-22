#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export HOME="$PWD/home" TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/cache" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
py=/home/quyaonan/workspace/basic_mind/.venvs/gpu_physics/bin/python
sha256sum -c native.sha256
"$py" -Bu -c 'from verify import pgpe;pgpe()'
"$py" -Bu pipeline.py freeze
sha256sum -c frozen.sha256
"$py" -Bu gates.py champion
sha256sum -c champion.sha256
"$py" -Bu pipeline.py exam
sha256sum -c stage2.sha256
"$py" -Bu analysis.py
"$py" -Bu figure.py
