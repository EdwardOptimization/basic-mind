#!/usr/bin/env bash
set -euo pipefail
R=results/native_embodied_brain_v4/phase7d3
test ! -e "$R/training_shards/shared/contact"
pids=()
for start in 0 5 10 15 20 25 30 35; do
  python -Bu -m native_embodied_brain_v4.phase7d3.contact_tape "$start" "$((start+5))" >"$R/logs/sensory_$start.log" 2>&1 &
  pids+=("$!")
done
for p in "${pids[@]}"; do wait "$p"; done
