#!/usr/bin/env bash
# One progression per native arm, stopping on the first failed step.
set -euo pipefail
M=native_embodied_brain_v4.phase7d4
R=results/native_embodied_brain_v4/phase7d4
arms=(NativeBrain_V4_7D4_Full V4_Flat_NoSlowCortex_Abl V4_Unconstrained_NoInnate_Abl)
for arm in "${arms[@]}"; do
    python -Bu -m "$M.develop" "$arm" | tee "$R/logs/develop_${arm}_1.log"
done
for arm in "${arms[@]}"; do
    python -Bu -m "$M.refine" "$arm" | tee "$R/logs/refine_${arm}.log"
done
for arm in "${arms[@]}"; do
    python -Bu -m "$M.develop" "$arm" --final | tee "$R/logs/develop_${arm}_2.log"
done
