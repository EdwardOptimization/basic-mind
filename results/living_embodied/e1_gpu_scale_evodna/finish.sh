set -eu
source env.sh
sha256sum -c raw/pretrain.sha256
sha256sum ADDENDUM.md feasibility.py screen.py refine.py initial.py extend.py replay.py raw/initial.npz raw/tournament.npz >raw/extension.sha256
python3 -Bu extend.py >raw/extra.log 2>&1
sha256sum -c raw/extension.sha256
python3 -Bu development.py >raw/development.log
for lib in native.so dense.so stateless.so
do E1_NATIVE=$lib python3 -B ablate.py
done
python3 -B replay.py
bash post.sh
