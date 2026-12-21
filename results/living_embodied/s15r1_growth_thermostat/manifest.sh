#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
find . -type f ! -path './tmp/*' ! -name 'checksums.sha256' -printf '%P\0' | LC_ALL=C sort -z | xargs -0 sha256sum > checksums.sha256
