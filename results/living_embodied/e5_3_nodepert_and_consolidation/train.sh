source "$(dirname "$0")/env.sh"
trap 'echo $? > exit.status' EXIT
ulimit -c 0
python -u evolve.py
python -u run.py validate
