#!/bin/bash
source "$(dirname "$0")/env.sh"
find . -path ./cache -prune -o -type f ! -name checksums.sha256 -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > checksums.sha256
"$PY" -u verify.py > cache/verify.log 2>&1
tail -5 cache/verify.log
sha256sum -c checksums.sha256 > cache/check.log
printf '%s verified files\n' "$(grep -c ': OK$' cache/check.log)"
