set -eu
export OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TMPDIR=$PWD MPLCONFIGDIR=$PWD/.mpl
until grep -q '^real' formal.log; do sleep 5; done
python3 -B analysis.py
python3 -B plot.py
python3 -B latency.py
