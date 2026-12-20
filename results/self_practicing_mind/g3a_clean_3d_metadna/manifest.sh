set -eu
find raw results dev figures -type f -print0 | sort -z | xargs -0 sha256sum >checksums.sha256
sha256sum *.py *.md frozen.json manifest.sh >>checksums.sha256
