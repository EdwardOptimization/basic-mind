source "$(dirname "$0")/env.sh"
sha256sum --quiet -c inputs.sha256
sha256sum LOCK.md env.sh build.sh common.py core.hpp stage.cpp engine.hpp decay.hpp paths.hpp world.hpp stage.so run.py evolve.py unit.cpp unit.py unit.so train.sh inputs.sha256 results/cal*.csv results/oracle.csv results/search.csv raw/oracle*.npy > locked.sha256
