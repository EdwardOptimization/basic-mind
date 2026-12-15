#!/bin/bash
# Fetch exactly the committed shards. No kernel submissions or lease operations.
set -euo pipefail
test "$CELL_SESSION" = bm-cell-a100
job=$(cat remote_name.txt)
[[ "$job" =~ ^cmgc10_[a-zA-Z0-9_]+$ ]]
checksum=$(awk '/^C10_OUTPUT /{print $2}' remote.log)
[[ "$checksum" =~ ^[0-9a-f]{64}$ ]]
cli=/home/quyaonan/.local/bin/colab
mkdir -p parts
awk '/^C10_PART /{print $2,$3}' remote.log > chunks
test -s chunks
download_chunk(){
    local number="$1" digest="$2" k
    [[ "$number" =~ ^[0-9]{4}$ && "$digest" =~ ^[a-f0-9]{64}$ ]]
    for k in 1 2 3 4; do
        if test -f "parts/$number" && echo "$digest  parts/$number"|sha256sum -c --quiet -;then return 0;fi
        printf "attempt %s part %s\n" "$k" "$number"
        if "$cli" download -s "$CELL_SESSION" "/content/${job}_out.tgz.$number" "$PWD/parts/$number.new" 2>/dev/null;then
            mv "parts/$number.new" "parts/$number"
        fi
    done
    echo "$digest  parts/$number" |sha256sum -c -
}
pids=()
while read -r number digest; do
    download_chunk "$number" "$digest" &
    pids+=("$!")
done <chunks
rc=0
for pid in "${pids[@]}";do wait "$pid" || rc=1;done
test "$rc" = 0
cat parts/[0-9][0-9][0-9][0-9] > out.tgz
echo "$checksum  out.tgz" | sha256sum -c -
mkdir out
tar -xzf out.tgz -C out
test "$(cat out/return.txt)" = 0
echo VERIFIED
