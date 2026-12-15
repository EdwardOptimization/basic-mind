#!/usr/bin/env bash
# Called from repo root, before any development or evaluation.
set -euo pipefail
M=native_embodied_brain_v4.phase7d2
R=results/native_embodied_brain_v4/phase7d2
test ! -e "$R/training_shards"
test -f "$R/EVAL_PLAN.md"
mkdir -p "$R/logs"
pids=()
for arm in shared NativeBrain_V4_7D2_Full V4_Flat_NoSlowCortex_Abl V4_Unconstrained_NoInnate_Abl Static_ActionChunk_VLA_Baseline; do
    python -Bu -m "$M.collect" "$arm" > "$R/logs/collect_$arm.log" 2>&1 &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
python -Bu -m "$M.calibrate" | tee "$R/logs/calibration.log"
python -Bu -m "$M.train_vla" | tee "$R/logs/train_vla.log"
