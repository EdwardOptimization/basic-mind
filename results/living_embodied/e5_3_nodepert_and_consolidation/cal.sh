source "$(dirname "$0")/env.sh"
while kill -0 1753433 2>/dev/null; do sleep 2; done
test "$(wc -l < results/oracle.csv)" -eq 97
python -u run.py cal4
