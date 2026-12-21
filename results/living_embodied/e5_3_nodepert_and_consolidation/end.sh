source "$(dirname "$0")/env.sh"
test "$(cat exit.status)" = 0
python analyze.py
python figure.py
python report_tables.py > tmp/tables
python verify.py --create
