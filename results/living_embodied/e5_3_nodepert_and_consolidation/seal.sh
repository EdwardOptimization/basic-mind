source "$(dirname "$0")/env.sh"
find . -type f ! -path './tmp/*' ! -name checksums.sha256 -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > checksums.sha256
python3 -B verify.py
