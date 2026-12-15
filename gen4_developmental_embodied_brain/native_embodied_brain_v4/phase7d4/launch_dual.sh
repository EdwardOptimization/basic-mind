#!/usr/bin/env bash
# Run through with-gpu from the project root. Only reuse the pre-existing session.
set -euo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8
test "${CELL_SESSION:?use with-gpu}" = bm-cell-a100
cli=/home/quyaonan/.local/bin/colab
base=$PWD/results/native_embodied_brain_v4/phase7d4/meta
src=$PWD/native_embodied_brain_v4/phase7d4
cd "$base"
test -s PROTOCOL.json
"$cli" sessions | grep -F '[bm-cell-a100] '
"$cli" status -s bm-cell-a100 | grep -F IDLE
job=phase7d4_$(date +%s)
echo "$job" >> remote_name.txt
scratch=$(mktemp -d)

tar czf "$scratch/input.tgz" inputs
digest=$(sha256sum "$scratch/input.tgz" | cut -d' ' -f1)
split -d -b 960K "$scratch/input.tgz" "$scratch/$job."
chunks=$(find "$scratch" -name "$job.*" | wc -l)
(printf "JOB = '%s'\nEXPECTED = '%s'\nCHUNKS = %s\n" "$job" "$digest" "$chunks"; sed '/^else:$/,$d' "$src/deliver.py") > "$scratch/remote.py"
export cli
echo "$job $digest $chunks $scratch"
find "$scratch" -name "$job.*" -print0 | sort -z | xargs -0 -P 4 -n 1 bash -ec '
    for attempt in {1..5}; do
        "$cli" upload -s "$CELL_SESSION" "$0" "/content/${0##*/}" && exit 0
    done
    exit 1'
"$cli" exec -s "$CELL_SESSION" --timeout 180 -f "$scratch/remote.py" | tee upload.log
grep -q "VERIFIED $digest" upload.log
(printf "JOB = '%s'\n" "$job"; sed -n '1,/^root = /p; /^root.mkdir/,$p' "$src/deliver.py") > "$scratch/remote.py"
(cd inputs && python -Bu meta_worker.py --output ../local --lineages 0 1 2 3 4 5 6) > local.log 2>&1 &
local_pid=$!
cloud_job(){
    "$cli" exec -s "$CELL_SESSION" --timeout 7200 -f "$scratch/remote.py" | tee remote.log
    digest=$(awk '/^D4_DIGEST /{print $2}' remote.log)
    [[ "$digest" =~ ^[a-f0-9]{64}$ ]]
    for attempt in {1..5}; do
        "$cli" download -s "$CELL_SESSION" "/content/${job}_return.tgz" "$scratch/result.tgz" && break
    done
    printf "%s  %s\n" "$digest" "$scratch/result.tgz" | sha256sum -c -
    test ! -e cloud
    tar -xzf "$scratch/result.tgz"
}
cloud_job &
cloud_pid=$!
echo "paired workers started $job $local_pid $cloud_pid"
wait "$local_pid"
wait "$cloud_pid"
echo "both returned"
