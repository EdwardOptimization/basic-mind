#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR="$PWD/tmp"
test ! -e checksums.sha256
for f in initial training frozen exam dev blind_input blind; do
    sha256sum --quiet -c "$f.sha256"
done
test -s REPORT.md
test -s figures/s15c3_atp_sparse_synaptogenesis.png
find . -path ./tmp -prune -o -type f ! -name checksums.sha256 -printf '%P\0' | LC_ALL=C sort -z | xargs -0 sha256sum > checksums.sha256
python3 -B verify.py
