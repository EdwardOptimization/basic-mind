export B=$PWD S=$PWD/../s3b1_isomorphic_streamblock_3d V=/home/quyaonan/workspace/basic_mind/.venvs/gpu_physics T=/home/quyaonan/workspace/streamdna
export PYTHONDONTWRITEBYTECODE=1 HOME=$B/cache TMPDIR=$B/tmp XDG_CACHE_HOME=$B/cache WARP_CACHE_PATH=$B/cache/warp CUDA_CACHE_PATH=$B/cache/cuda MPLCONFIGDIR=$B/cache/mpl OPENBLAS_NUM_THREADS=1
export PATH=$V/bin:$PATH
export OMP_NUM_THREADS=24 PY="$V/bin/python"
ulimit -c 0
