set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3 -B analysis.py
python3 -B plot.py
python3 -B verify.py --audit
python3 -B report.py
find . -type f ! -name checksums.sha256 ! -path './mpl/*' ! -path './torchinductor*/*' -print0 | sort -z | xargs -0 sha256sum > checksums.sha256
