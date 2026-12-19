set -eu
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=$PWD/.mpl
python3 -B plot.py
python3 -B verify.py --audit
python3 -B report.py
find raw dev figures results -type f -print0 | sort -z | xargs -0 sha256sum >checksums.sha256
sha256sum *.py *.sh *.md *.json *.time formal.log dev.log open.log >>checksums.sha256
python3 -B verify.py
