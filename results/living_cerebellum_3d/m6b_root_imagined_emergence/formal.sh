set -eu
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
python3 -B -c 'from soup_3d_m6b import *;assert all(sha(f)==v for f,v in json.loads(Path("frozen.json").read_text()).items())'
date +%s >start.time
for i in 31 32 33 34 35; do
 python3 -B train_m6b.py "$i"
 python3 -B openloop.py "$i"
 python3 -B run_m6b.py formal "$i"
done
date +%s >end.time
python3 -B analysis.py
