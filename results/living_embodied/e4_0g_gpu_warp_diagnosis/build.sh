source env.sh
sha256sum -c lock.sha256
sha256sum -c inputs.sha256
for n in 6 8; do
 nvcc -O3 -arch=sm_120 --fmad=false -DMOTOR_COUNT=$n -Xcompiler -fPIC --shared "$B/controller.cu" -o kernels$n.so
done
