set -eu
export TMPDIR="$PWD" XDG_CACHE_HOME="$PWD/.cache" MPLCONFIGDIR="$PWD/.mpl" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
until test -f results/contrasts.csv; do sleep 4; done
python3 -B plot_g2.py
until test -f results/injection.json; do sleep 4; done
python3 -B verify.py
