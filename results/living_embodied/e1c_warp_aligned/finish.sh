set -eu
source env.sh
sha256sum -c raw/pretrain.sha256
"$P" -B -u select_cpu.py
"$P" -B -u validate.py
sha256sum raw/{tournament.npz,validation.npz,evo_dna_warp_aligned.npz,pretrain.sha256} raw/generations/*.npz results/evolution.csv development.py handref.py replay.py audit_data.py physical_check.py counterfactual.py lineage.py independent.so inject.so >raw/predev.sha256
"$P" -B development.py
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 "$P" -B handref.py
"$P" -B replay.py
"$P" -B counterfactual.py
"$P" -B audit_data.py
