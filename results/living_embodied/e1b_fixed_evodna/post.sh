set -eu
source env.sh
sha256sum --quiet -c raw/pretrain.sha256
test -s raw/candidate.npz
test ! -e raw/predev.sha256
sha256sum validate.py development.py handref.py lineage.py audit_data.py inject.cpp counterfactual.py replay.py verify.py post.sh checksums.sh raw/candidate.npz raw/tournament.npz raw/generations/*.npz raw/prefix.npy results/evolution.csv >raw/predev.sha256
python3 -B validate.py
python3 -B development.py
OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 python3 -B handref.py
OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 python3 -B replay.py
python3 -B counterfactual.py
python3 -B audit_data.py
