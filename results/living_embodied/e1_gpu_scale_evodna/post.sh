set -eu
source env.sh
python3 -B assemble.py
python3 -B counterfactual.py
python3 -B audit_data.py
python3 -B figure.py
