#!/bin/bash
set -euo pipefail
test "${CELL_SESSION:?use with-gpu}" = "bm-cell-a100"
cli=/home/quyaonan/.local/bin/colab
"$cli" sessions|grep -F '[bm-cell-a100] '
"$cli" status -s "$CELL_SESSION"|grep -F IDLE
source=$(realpath "$1")
request=$(realpath "$2")
target=$(realpath -m "$3")
test ! -e "$target"
mkdir "$target"
job=mgv4_$(basename "$target")_$(date +%s)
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
checksum=$(awk '/^V4_OUTPUT /{print $2}' remote.log)
test "${#checksum}" -eq 64
mkdir parts
awk '/^V4_PART /{print $2,$3}' remote.log > chunks
test -s chunks
while read -r number digest; do
    [[ "$number" =~ ^[0-9]{4}$ && "$digest" =~ ^[a-f0-9]{64}$ ]]
    "$cli" download -s "$CELL_SESSION" "/content/${job}_out.tgz.$number" "$target/parts/$number"
    echo "$digest  parts/$number" | sha256sum -c -
done < chunks
cat parts/[0-9][0-9][0-9][0-9] > out.tgz
echo "$checksum  out.tgz" | sha256sum -c -
mkdir out
tar -xzf out.tgz -C out
test "$(cat out/return.txt)" = 0
echo VERIFIED "$target"



