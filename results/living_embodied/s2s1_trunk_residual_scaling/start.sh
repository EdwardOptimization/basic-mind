set -eu
sha256sum -c initial.sha256
python3 -B coverage0.py >results/coverage.log 2>&1 &
pid=$!
python3 -B probe.py >results/probe.log 2>&1 &
probe=$!
python3 -B gates.py pre >results/gates.log 2>&1 &
gate=$!
status=0
for id in "$pid" "$probe" "$gate"; do wait "$id" || status=1; done
test "$status" = 0
python3 -B train.py >results/train.log 2>&1
