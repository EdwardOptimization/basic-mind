export TMPDIR=$PWD/.cache HOME=$PWD/.cache XDG_CACHE_HOME=$PWD/.cache PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_PATH=$PWD/.cache/cuda WARP_CACHE_PATH=$PWD/.cache/warp OPENBLAS_NUM_THREADS=1
P=/home/quyaonan/workspace/basic_mind/.venvs/gpu_physics/bin/python
B=../s3_body_b1_lphi_mirror
H=../s2h3b_phylo_cube_multiobj
S=/home/quyaonan/workspace/streamdna
PHI=$S/results/04_stage25_evolved_mirror/champ_mirror_pure_seed303.bin
PY=$P
export OMP_NUM_THREADS=16
