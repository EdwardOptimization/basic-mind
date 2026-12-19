set -eu
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 TMPDIR="$PWD"
test -f end.time
python3 -B diagnostics.py
python3 -B plot.py
python3 -B -c 'import verify; verify.verify(build=True)'
