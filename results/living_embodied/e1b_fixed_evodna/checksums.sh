set -eu
find . -type f ! -path './tmp/*' ! -path './.cache/*' ! -path './__pycache__/*' ! -name 'checksums.sha256' -printf '%P\0' | LC_ALL=C sort -z | xargs -0 sha256sum >checksums.sha256
sha256sum --quiet -c checksums.sha256
