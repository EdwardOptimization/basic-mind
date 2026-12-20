set -eu
{ find . -maxdepth 1 -type f ! -name checksums.sha256 -printf '%P\n'; find raw figures results -type f; } | LC_ALL=C sort | xargs sha256sum > checksums.sha256
