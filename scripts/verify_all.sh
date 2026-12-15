#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONDONTWRITEBYTECODE=1

TMP_CACHE="$(mktemp -d /tmp/basic_mind_pytest_XXXXXX)"
trap 'rm -rf "$TMP_CACHE"' EXIT

echo "=================================================================="
echo "[1/23] Verifying Gen 1: gen1_monotonic_boundary (LHBMCoreV2)"
echo "=================================================================="
(
  cd "$ROOT_DIR/gen1_monotonic_boundary"
  PYTHONPATH=. python3 -O -B scripts/verify_release.py
  PYTHONPATH=. pytest -q -o cache_dir="$TMP_CACHE/g1" tests/
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
    pytest -q -o cache_dir="$TMP_CACHE/g1_adv" -W error -k "not test_real_minilm_384d_cosine_state_gating" fast_track/lhbm_v2/test_lhbm_v2.py
)

echo "=================================================================="
echo "[2/23] Verifying Gen 2: gen2_lifelong_plasticity (Prototypes 1-9)"
echo "=================================================================="
(
  cd "$ROOT_DIR/gen2_lifelong_plasticity"
  PYTHONPATH=. python3 -O -B scripts/verify_release.py
  PYTHONPATH=. pytest -q -o cache_dir="$TMP_CACHE/g2" tests/
)

echo "=================================================================="
echo "[3/23] Verifying Gen 3: gen3_developmental_plasticity (V2 + V3)"
echo "=================================================================="
(
  cd "$ROOT_DIR/gen3_developmental_plasticity"
  PYTHONPATH=. python3 -B scripts/verify_release.py
  PYTHONPATH=. pytest -q -o cache_dir="$TMP_CACHE/g3" tests/test_release.py
)

echo "=================================================================="
echo "[4/23] Verifying Gen 4: gen4_developmental_embodied_brain (V4 Phase 7C-bis -> 7D-4: 2/100 -> 77/100, 32B G3D Meta-Genome)"
echo "=================================================================="
(
  cd "$ROOT_DIR/gen4_developmental_embodied_brain"
  PYTHONPATH=. python3 -B scripts/verify_release.py
  PYTHONPATH=. pytest -q -o cache_dir="$TMP_CACHE/g4" tests/test_release.py
)

echo "=================================================================="
echo "[5/23] Verifying Meta-Genome v1: meta_genome_v1 (200-Byte Genome)"
echo "=================================================================="
(
  cd "$ROOT_DIR/meta_genome_v1"
  PYTHONPATH=. python3 -B scripts/verify_release.py
  PYTHONPATH=. pytest -q -o cache_dir="$TMP_CACHE/mg1" tests/test_release.py
)

echo "=================================================================="
echo "[6/23] Verifying Meta-Genome v2: meta_genome_v2 (304-Byte Genome)"
echo "=================================================================="
(
  cd "$ROOT_DIR/meta_genome_v2"
  PYTHONPATH=. python3 -B scripts/verify_release.py
  PYTHONPATH=. pytest -q -o cache_dir="$TMP_CACHE/mg2" tests/test_release.py
)

echo "=================================================================="
echo "[7/23] Verifying Meta-Genome v3: meta_genome_v3 (284-Byte PVP Genome)"
echo "=================================================================="
(
  cd "$ROOT_DIR/meta_genome_v3"
  PYTHONPATH=. python3 -B scripts/verify_release.py
  PYTHONPATH=. pytest -q -o cache_dir="$TMP_CACHE/mg3" tests/test_release.py
)

echo "=================================================================="
echo "[8/23] Verifying Meta-Genome v4: meta_genome_v4 (304-Byte Zygote Multicellular Genome)"
echo "=================================================================="
(
  cd "$ROOT_DIR/meta_genome_v4"
  PYTHONPATH=. python3 -B scripts/verify_release.py
  PYTHONPATH=. pytest -q -o cache_dir="$TMP_CACHE/mg4" tests/test_release.py
)

echo "=================================================================="
echo "[9/23] Verifying Meta-Genome v5: meta_genome_v5 (384-Byte Chemical Synaptogenesis Genome)"
echo "=================================================================="
(
  cd "$ROOT_DIR/meta_genome_v5"
  PYTHONPATH=. python3 -B scripts/verify_release.py
  PYTHONPATH=. pytest -q -o cache_dir="$TMP_CACHE/mg5" tests/test_release.py
)

echo "=================================================================="
echo "[10/23] Verifying Meta-Genome v6: meta_genome_v6 (512-Byte GRN Persistence Diagnostic Genome)"
echo "=================================================================="
(
  cd "$ROOT_DIR/meta_genome_v6"
  PYTHONPATH=. python3 -B scripts/verify_release.py
  PYTHONPATH=. pytest -q -o cache_dir="$TMP_CACHE/mg6" tests/test_release.py
)

echo "=================================================================="
echo "[11/23] Verifying Meta-Genome v7: meta_genome_v7 (180-Byte Zero-Spill Fast-Protocol Diagnostic Genome)"
echo "=================================================================="
(
  cd "$ROOT_DIR/meta_genome_v7"
  PYTHONPATH=. python3 -B scripts/verify_release.py
  PYTHONPATH=. pytest -q -o cache_dir="$TMP_CACHE/mg7" tests/test_release.py
)

echo "=================================================================="
echo "[12/23] Verifying Meta-Genome v8: meta_genome_v8 (120-Byte Plastic Context, Physical TD & Dual-Recycling Genome)"
echo "=================================================================="
(
  cd "$ROOT_DIR/meta_genome_v8"
  PYTHONPATH=. python3 -B scripts/verify_release.py
  PYTHONPATH=. pytest -q -o cache_dir="$TMP_CACHE/mg8" tests/test_release.py
)

echo "=================================================================="
echo "[13/23] Verifying Meta-Genome v9: meta_genome_v9 (120-Byte Shared-Trunk Residual & 0/64 Zero-Mask Reversal Genome)"
echo "=================================================================="
(
  cd "$ROOT_DIR/meta_genome_v9"
  PYTHONPATH=. python3 -B scripts/verify_release.py
  PYTHONPATH=. pytest -q -o cache_dir="$TMP_CACHE/mg9" tests/test_release.py
)

echo "=================================================================="
echo "[14/23] Verifying Meta-Genome v10: meta_genome_v10 (120-Byte Homeostatic Forgetting & 6-Player PVP Tuned-Victory Genome)"
echo "=================================================================="
(
  cd "$ROOT_DIR/meta_genome_v10"
  PYTHONPATH=. python3 -B scripts/verify_release.py
  PYTHONPATH=. pytest -q -o cache_dir="$TMP_CACHE/mg10" tests/test_release.py
)

echo "=================================================================="
echo "[15/23] Verifying Continuous Meta-Genome c2: meta_genome_c2 (144-Byte Continuous Vector & Delayed-Trace Genome)"
echo "=================================================================="
(
  cd "$ROOT_DIR/meta_genome_c2"
  PYTHONPATH=. python3 -B scripts/verify_release.py
  PYTHONPATH=. pytest -q -o cache_dir="$TMP_CACHE/cmg2" tests/test_release.py
)

echo "=================================================================="
echo "[16/23] Verifying Continuous Meta-Genome c3: meta_genome_c3 (144-Byte 4-Way Spontaneous 2-Cell Continuous Working-Memory Genome)"
echo "=================================================================="
(
  cd "$ROOT_DIR/meta_genome_c3"
  PYTHONPATH=. python3 -B scripts/verify_release.py
  PYTHONPATH=. pytest -q -o cache_dir="$TMP_CACHE/cmg3" tests/test_release.py
)

echo "=================================================================="
echo "[17/23] Verifying Continuous Meta-Genome c4: meta_genome_c4 (144-Byte Route-A Graduation Odd-Walsh & 6-Player PVP Champion Genome)"
echo "=================================================================="
(
  cd "$ROOT_DIR/meta_genome_c4"
  PYTHONPATH=. python3 -B scripts/verify_release.py
  PYTHONPATH=. pytest -q -o cache_dir="$TMP_CACHE/cmg4" tests/test_release.py
)

echo "=================================================================="
echo "[18/23] Verifying Continuous Meta-Genome c5: meta_genome_c5 (148-Byte Route B->A Mixed-Actuator Gauge-Invariance & 9.84x PVP Champion Genome)"
echo "=================================================================="
(
  cd "$ROOT_DIR/meta_genome_c5"
  PYTHONPATH=. python3 -B scripts/verify_release.py
  PYTHONPATH=. pytest -q -o cache_dir="$TMP_CACHE/cmg5" tests/test_release.py
)

echo "=================================================================="
echo "[19/23] Verifying Continuous Meta-Genome c6: meta_genome_c6 (152-Byte Directional Unloading, 5/6 Servo Gauge & 30.20x PVP Champion Genome)"
echo "=================================================================="
(
  cd "$ROOT_DIR/meta_genome_c6"
  PYTHONPATH=. python3 -B scripts/verify_release.py
  PYTHONPATH=. pytest -q -o cache_dir="$TMP_CACHE/cmg6" tests/test_release.py
)

echo "=================================================================="
echo "[20/23] Verifying Continuous Meta-Genome c7: meta_genome_c7 (152-Byte Route B->A Regraduation 20/20 Clean-Sweep Mixed-Actuator Genome)"
echo "=================================================================="
(
  cd "$ROOT_DIR/meta_genome_c7"
  PYTHONPATH=. python3 -B scripts/verify_release.py
  PYTHONPATH=. pytest -q -o cache_dir="$TMP_CACHE/cmg7" tests/test_release.py
)

echo "=================================================================="
echo "[21/23] Verifying Continuous Meta-Genome c8: meta_genome_c8 (156-Byte Hold-Relative Pre-Impact Antagonist Braking & 26/27 Second B->A Reforge Genome)"
echo "=================================================================="
(
  cd "$ROOT_DIR/meta_genome_c8"
  PYTHONPATH=. python3 -B scripts/verify_release.py
  PYTHONPATH=. pytest -q -o cache_dir="$TMP_CACHE/cmg8" tests/test_release.py
)

echo "=================================================================="
echo "[22/23] Verifying Continuous Meta-Genome c9: meta_genome_c9 (156-Byte Second B->A Regraduation 27/27 Clean-Sweep Pre-Impact Braking Genome)"
echo "=================================================================="
(
  cd "$ROOT_DIR/meta_genome_c9"
  PYTHONPATH=. python3 -B scripts/verify_release.py
  PYTHONPATH=. pytest -q -o cache_dir="$TMP_CACHE/cmg9" tests/test_release.py
)

echo "=================================================================="
echo "[23/23] Verifying Continuous Meta-Genome c10: meta_genome_c10 (160-Byte Third B->A Regraduation 31/31 Clean-Sweep Substep Impulse Observer & Dual-Arena Tuned-Victory Genome)"
echo "=================================================================="
(
  cd "$ROOT_DIR/meta_genome_c10"
  PYTHONPATH=. python3 -B scripts/verify_release.py
  PYTHONPATH=. pytest -q -o cache_dir="$TMP_CACHE/cmg10" tests/test_release.py
)

echo "=================================================================="
echo "ALL 23 MODULES IN BASIC-MIND VERIFIED SUCCESSFULLY."
echo "=================================================================="
