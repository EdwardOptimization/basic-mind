source ./env.sh
sha256sum -c lock.sha256
sha256sum -c inputs.sha256
find . -type f ! -path './cache/*' ! -path './tmp/*' ! -path './home/*' ! -name checksums.sha256 -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > checksums.sha256
"$py" -B verify.py
sha256sum --quiet -c checksums.sha256
