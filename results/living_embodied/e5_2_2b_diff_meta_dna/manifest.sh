source "$(dirname "$0")/env.sh"
find . -type f ! -path './tmp/*' ! -path './.cache/*' ! -path './.mpl/*' ! -name checksums.sha256 -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > checksums.sha256
sha256sum -c --quiet checksums.sha256
