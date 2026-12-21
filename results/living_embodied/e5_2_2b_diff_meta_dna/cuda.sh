source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export LD_LIBRARY_PATH="/home/quyaonan/miniforge3/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}"
mkdir -p .cache/torch/kernels
