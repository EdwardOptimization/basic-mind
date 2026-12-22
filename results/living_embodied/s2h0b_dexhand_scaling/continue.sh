set -euo pipefail
source ./runtime_env.sh
export PATH="$V/bin:$PATH"
while ! test -s raw/evolution.npz; do
    if grep -Eq 'Traceback|AssertionError|RuntimeError' tmp/training.log; then tail tmp/training.log; exit 1; fi
    sleep 3
done
sleep 1
python3 -uB pipeline.py
python3 -uB analysis.py
python3 -uB verify.py
