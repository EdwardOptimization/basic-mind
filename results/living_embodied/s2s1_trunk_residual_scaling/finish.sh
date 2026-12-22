set -eu
test "$(wc -l < results/blind.log)" -eq 90
python3 -B analysis.py >results/analysis.log
python3 -B verify.py >results/replay.log 2>&1
