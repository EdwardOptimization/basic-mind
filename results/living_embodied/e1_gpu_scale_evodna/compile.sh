set -eu
source env.sh
bash build.sh native
OUTPUT=dense.so bash build.sh native -DDENSE_CONTROL
OUTPUT=stateless.so bash build.sh native -DSTATELESS_CONTROL
