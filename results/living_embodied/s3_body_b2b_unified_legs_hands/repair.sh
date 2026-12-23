set -e
source env.sh
"$P" cuda_build.py
"$P" instrument.py
"$P" stable_rms.py
nvcc -std=c++17 -O3 -arch=sm_120 --fmad=false --shared -Xcompiler=-fPIC .cache/gpu.cu -o .cache/instrument.so
"$P" -u retest.py >results/retest.log 2>&1
timeout "$("$P" -c 'import time,os;print(int(4772-(time.time()-os.stat("raw/g01.npz").st_mtime)))')" "$P" -u resume.py
