#!/bin/bash
set -euo pipefail
test "${CELL_SESSION:?use with-gpu}" = "bm-cell-a100"
cli=/home/quyaonan/.local/bin/colab
"$cli" sessions|grep -F '[bm-cell-a100] '
# A previous result may have reached us before the CLI stops reporting BUSY.
# Wait without running a second scientific task or changing the lease.
ready=0
for retry in {1..18}; do
  if "$cli" status -s "$CELL_SESSION" | grep -F IDLE; then ready=1; break; fi
  sleep 2
done
test "$ready" = 1
source=$(realpath "$1")
request=$(realpath "$2")
target=$(realpath -m "$3")
test ! -e "$target"
mkdir "$target"
job=cmgc10_$(basename "$target")_$(date +%s)
cd "$target"
echo "$job" > remote_name.txt
cp -r "$source" src
cp "$request" request.json
if test -n "${4:-}";then cp -r "$4" inputs;fi
find src request.json $(test ! -d inputs || echo inputs) -type f -print0 | sort -z | xargs -0 sha256sum >input.sha256
tar -czf in.tgz src request.json input.sha256 $(test ! -d inputs || echo inputs)
{ printf "JOB = '%s'\n" "$job";cat src/worker.py; } > launch.py
"$cli" upload -s "$CELL_SESSION" in.tgz "/content/${job}.tgz"
"$cli" exec -s "$CELL_SESSION" --timeout 18000 -f "$target/launch.py" | tee remote.log
bash src/fetch.sh
