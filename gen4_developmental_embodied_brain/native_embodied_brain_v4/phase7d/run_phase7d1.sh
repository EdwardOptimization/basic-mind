#!/usr/bin/env bash
# Entry points for a clean training tree and for an existing frozen package.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTEST_ADDOPTS="-p no:cacheprovider" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
ulimit -c 0
P=native_embodied_brain_v4/phase7d
R=results/native_embodied_brain_v4/phase7d
M=native_embodied_brain_v4.phase7d
MODEL=$R/v4_7d1_models.pt

run_phase7d_module() {
    local entry="$1"
    shift
    python -Bu -m "$M.$entry" "$@"
}
test_phase7d_pair() {
    pytest -q "$P/tests/test_phase7d_gates.py"
    pytest -q native_embodied_brain_v4/phase7c_bis/tests/test_phase7cbis_gates.py
    pytest -q "$P/tests/test_phase7d_transfer.py"
}
case "${1:-verify}" in
  verify)
    run_phase7d_module audit_results | cmp - "$R/replay_audit.json"
    if [[ -f "$R/witness_audit.json" ]]; then
        python -B -c 'from native_embodied_brain_v4.phase7d.audit_results import timing_report
import json
print(json.dumps(timing_report(), indent=2))' | cmp - "$R/witness_audit.json"
    fi
    test_phase7d_pair
    ;;
  replay)
    target="$R/independent_$(date -u +%Y%m%dT%H%M%S)_$$.json"
    run_phase7d_module run_phase7d1_benchmark --threads 16 --load-models "$MODEL" --out "$target"
    python -B -c 'from native_embodied_brain_v4.phase7d.audit_results import compare_replay
import sys
print(compare_replay(replay_path=sys.argv[1]))' "$target"
    ;;
  train)
    for file in training_shards v4_7d1_models.pt FROZEN.json v4_7d1_benchmark_results.json v4_7d1_replay.json; do
        if [[ -e $R/$file ]]; then
            echo "Found existing $R/$file. Training requires an empty experiment directory." >&2
            exit 1
        fi
    done
    mkdir -p "$R/logs"
    native=(NativeBrain_V4_7D1_Full V4_Flat_NoSlowCortex_Abl V4_Unconstrained_NoInnate_Abl)
    pids=()
    for arm in shared "${native[@]}" Static_ActionChunk_VLA_Baseline; do
        run_phase7d_module collect "$arm" > "$R/logs/collect_$arm.log" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
    run_phase7d_module train_vla | tee "$R/logs/train_vla.log"
    run_phase7d_module calibrate | tee "$R/logs/calibration.log"
    for arm in "${native[@]}"; do
        run_phase7d_module develop "$arm" | tee "$R/logs/first_$arm.log"
        run_phase7d_module refine "$arm" | tee "$R/logs/refine_$arm.log"
        run_phase7d_module develop "$arm" --final | tee "$R/logs/second_$arm.log"
    done
    run_phase7d_module world_model | tee "$R/logs/world_model.log"
    run_phase7d_module run_phase7d1_benchmark --threads 16 | tee "$R/logs/benchmark.log"
    run_phase7d_module run_phase7d1_benchmark --threads 16 --load-models "$MODEL" | tee "$R/logs/replay.log"
    run_phase7d_module audit_results > "$R/replay_audit.json"
    run_phase7d_module transfer_diagnostics > "$R/transfer_diagnostics.json"
    test_phase7d_pair
    ;;
  *)
    echo "Usage: bash $P/run_phase7d1.sh [verify|replay|train]" >&2
    exit 2
    ;;
esac
