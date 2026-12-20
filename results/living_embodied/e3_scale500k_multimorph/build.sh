source env.sh
for n in 8 6; do
 if [ "$n" = 8 ]; then m=quad; f=net; else m=crawler; f=crawler; fi
 build_native -fno-tree-vectorize -DMOTOR_COUNT="$n" -DMODEL_PATH=\"raw/$m.xml\" -DNET_PATH=\"raw/$f.bin\" native.cpp -o native$n.so
 nvcc -arch=sm_120 --fmad=false -DMOTOR_COUNT="$n" -O3 --shared -Xcompiler=-fPIC controller.cu -o kernels$n.so
 sed "s/N=int(os.environ.get(\"BODY\",8))/N=$n/" sim.py > sim$n.py
 cp gpu.py gpu$n.py
done
