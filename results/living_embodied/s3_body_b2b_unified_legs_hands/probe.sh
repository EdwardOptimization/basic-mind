set -e
source env.sh
"$P" cuda_build.py
"$P" instrument.py
"$P" detail.py
nvcc -std=c++17 -O3 -arch=sm_120 --fmad=false --shared -Xcompiler=-fPIC .cache/gpu.cu -o .cache/instrument.so
timeout "$("$P" -c 'import time,os;print(int(4772-(time.time()-os.stat("raw/g01.npz").st_mtime)))')" "$P" -u probe.py
