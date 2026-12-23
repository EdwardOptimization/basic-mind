source env.sh
bash build.sh >cache/build 2>&1
bash build.sh gpu
"$PY" crosscheck.py
"$PY" -u gates.py
