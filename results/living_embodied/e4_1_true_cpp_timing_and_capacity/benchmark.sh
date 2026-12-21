source env.sh
compile_native -I../e3_scale500k_multimorph -DMODEL_PATH=\"raw/quad.xml\" -DNET_PATH=\"raw/net.bin\" benchmark.cpp -o tmp/bench.so
"$P" -B benchmark.py
