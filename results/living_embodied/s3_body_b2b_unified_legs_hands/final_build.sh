set -eu
source env.sh
bash build.sh
bash build_exam.sh
"$P" cuda_build.py
"$P" instrument.py
"$P" stable_rms.py
nvcc -std=c++17 -O3 -arch=sm_120 --fmad=false --shared -Xcompiler=-fPIC .cache/gpu.cu -o .cache/gpu.so
