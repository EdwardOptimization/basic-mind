source ./env.sh
find . -type f ! -name checksums.sha256 -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > checksums.sha256
sha256sum --quiet -c checksums.sha256
python -B verify.py
