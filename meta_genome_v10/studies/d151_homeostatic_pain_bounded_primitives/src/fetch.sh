#!/bin/bash
# Fetch exactly the committed shards. No kernel submissions or lease operations.
set -euo pipefail
test "$CELL_SESSION" = bm-cell-a100
job=$(cat remote_name.txt)
[[ "$job" =~ ^mgv10_[a-zA-Z0-9_]+$ ]]
checksum=$(awk '/^V10_OUTPUT /{print $2}' remote.log)
[[ "$checksum" =~ ^[0-9a-f]{64}$ ]]
cli=/home/quyaonan/.local/bin/colab
mkdir -p parts
awk '/^V10_PART /{print $2,$3}' remote.log > chunks
test -s chunks
while read -r number digest; do
    [[ "$number" =~ ^[0-9]{4}$ && "$digest" =~ ^[a-f0-9]{64}$ ]]
    for k in 1 2 3 4; do
        if test -f "parts/$number" && echo "$digest  parts/$number"|sha256sum -c --quiet -;then break;fi
        printf "attempt %s part %s\n" "$k" "$number"
        if "$cli" download -s "$CELL_SESSION" "/content/${job}_out.tgz.$number" "$PWD/parts/$number.new" 2>/dev/null;then
            mv "parts/$number.new" "parts/$number"
        fi
    done
    echo "$digest  parts/$number" |sha256sum -c -
done <chunks
cat parts/[0-9][0-9][0-9][0-9] > out.tgz
echo "$checksum  out.tgz" | sha256sum -c -
mkdir out
tar -xzf out.tgz -C out
test "$(cat out/return.txt)" = 0
echo VERIFIED
