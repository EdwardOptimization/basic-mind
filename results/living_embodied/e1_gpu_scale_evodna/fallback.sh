set -eu
source env.sh
unset E1_NATIVE
test ! -e results/evolution.csv
sha256sum PLAN.md core.hpp native.cpp native.so evolve.py policy.py sim.py isolate.py development.py handref.py raw/net.bin raw/quad.xml >raw/pretrain.sha256
python3 -Bu evolve.py >raw/evolution.log 2>&1
sha256sum -c raw/pretrain.sha256
python3 -Bu development.py >raw/development.log
for lib in native.so dense.so stateless.so
do E1_NATIVE=$lib python3 -B ablate.py
done
python3 -B replay.py
