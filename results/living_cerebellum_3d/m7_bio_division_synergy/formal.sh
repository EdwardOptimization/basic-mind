set -eu
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 TMPDIR="$PWD"
test ! -e frozen.json
test "$(ls dev/*.npz | wc -l)" = 12
printf '\n```\n' >> LOCK.md
cat dev.log >> LOCK.md
printf '\n```\n' >> LOCK.md
python3 -B lock.py
date -Is > start.time
python3 -B run_m7.py formal >formal.log 2>&1
date -Is > end.time
python3 -B analysis.py
