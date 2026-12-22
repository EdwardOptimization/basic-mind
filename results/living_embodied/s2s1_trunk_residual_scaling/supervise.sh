set -eu
until test -s raw/panel.npz; do
  if ! pgrep -f '^python3 -B train[.]py$' >/dev/null; then test -s raw/panel.npz || exit 1; fi
  sleep 10
done
sleep 1
python3 -B health.py >results/health.log 2>&1
