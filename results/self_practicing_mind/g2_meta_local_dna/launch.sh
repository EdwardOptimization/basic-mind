set -eu
export TMPDIR="$PWD" XDG_CACHE_HOME="$PWD/.cache" MPLCONFIGDIR="$PWD/.mpl" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3 -B freeze.py
python3 -B run_g2.py raw > formal.log 2>&1 &
main=$!
python3 -B counter.py > counter.log 2>&1 &
counter=$!
wait "$main"
python3 -B analysis.py
wait "$counter"
