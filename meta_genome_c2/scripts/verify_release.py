#!/usr/bin/env python3
"""End-to-end verifier for sealed Continuous Meta-Genome c2 (D159-D162) continuous vector policy, delayed int16 trace & r/K PVP split artifacts."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
OBSERVER_DIR = ROOT / "observer"
D159_DIR = ROOT / "studies" / "d159_continuous_delayed_trace_primitives"
D161_DIR = ROOT / "studies" / "d161_calibration_observer"
D162_DIR = ROOT / "studies" / "d162_five_zone_continuous_holdout"

EXPECTED_C2_BANK_SHA256 = "f4058db2b371098241729283a418362181e841d75bf2ed46eb239cbf0c656b2d"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sealed_c2_hashes_observer_and_d162_ledger() -> dict:
    c2_bank = OBSERVER_DIR / "c2.i8"
    frozen_meta = json.loads((D161_DIR / "FROZEN.json").read_text(encoding="utf-8"))

    assert c2_bank.stat().st_size == 16 * 144 == 2304, f"Expected 2304 bytes, got {c2_bank.stat().st_size}"
    assert sha256_file(c2_bank) == EXPECTED_C2_BANK_SHA256 == frozen_meta["hashes"]["c2.i8"]
    for rel_key, expected_hash in frozen_meta["hashes"].items():
        if rel_key.startswith("observer/"):
            fname = rel_key.split("/", 1)[1]
            assert sha256_file(OBSERVER_DIR / fname) == expected_hash, f"Hash mismatch on {rel_key}"

    # 1. Run zero-dependency C++17 continuous observer replay across packaged dev.z contact streams (2,000B pool parity)
    proc = subprocess.run(
        [sys.executable, "-I", "-B", str(OBSERVER_DIR / "cmg2_shadow.py")],
        cwd=str(OBSERVER_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    obs_summary = json.loads(proc.stdout.strip())
    assert obs_summary["streams"] > 0 and obs_summary["differences"] == 0, obs_summary

    # 2. Verify sealed D162 audit.json (53,546,816 real force steps / 104,569,344 positions, 0 diffs) & 7/48 honest gate ledger
    audit_meta = json.loads((D162_DIR / "audit.json").read_text(encoding="utf-8"))
    assert audit_meta["differences"] == 0
    assert audit_meta["actual_actions"] == 53546816 and audit_meta["scalar_positions"] == 104569344
    assert audit_meta["pool"] == 2000 and audit_meta["scheduled"] == 4136951808
    assert audit_meta["fields"] == 86 and audit_meta["worlds"] == 7152

    with (D162_DIR / "score" / "gates.csv").open(encoding="utf-8") as f:
        gates = list(csv.DictReader(f))
    assert len(gates) == 48
    passed = [g for g in gates if g["pass_gate"] == "True"]
    assert len(passed) == 7

    pvp_tuned = [g for g in gates if g["group"] == "battle" and g["field"] == "pvp" and g["name"] == "tuned"]
    assert len(pvp_tuned) == 1 and pvp_tuned[0]["pass_gate"] == "True"

    required_reports = [
        ROOT / "docs" / "CONTINUOUS_META_GENOME_C2_HANDOFF.md",
        D159_DIR / "BODY.md",
        D159_DIR / "REPORT.md",
        ROOT / "studies" / "d160_continuous_pvp_evolution" / "REPORT.md",
        D161_DIR / "REPORT.md",
        D162_DIR / "REPORT.md",
        D162_DIR / "MECHANISM.md",
        D162_DIR / "RECEIPTS.md",
    ]
    for rp in required_reports:
        assert rp.is_file() and rp.stat().st_size > 500, f"Missing or empty report: {rp}"

    return {
        "observer": obs_summary,
        "d162_passed_gates": f"{len(passed)}/{len(gates)}",
        "pvp_vs_tuned_pass": True,
        "d162_force_steps": audit_meta["actual_actions"],
        "reports_checked": len(required_reports),
    }


def verify_d159_102_continuous_physics_and_delayed_xor_suites() -> dict:
    """Compile and run D159 102-assertion C++17 continuous inertial/shear-latch/delayed-flight-XOR test suite."""
    d159_src = D159_DIR / "src"
    with tempfile.TemporaryDirectory(prefix="cmg2_d159_") as tmp:
        unit_bin = Path(tmp) / "d159_unit"
        common_flags = [
            "g++",
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Wno-unknown-pragmas",
            "-Wno-unused-parameter",
            "-Wno-missing-field-initializers",
            "-Wno-unused-variable",
        ]
        subprocess.run([*common_flags, f"-I{d159_src}", str(d159_src / "unit.cc"), "-o", str(unit_bin)], check=True)

        unit_proc = subprocess.run([str(unit_bin)], capture_output=True, text=True, check=True)
        unit_lines = [line.strip() for line in unit_proc.stdout.splitlines() if line.strip()]
        assert unit_lines[-1] == "102 tests passed", unit_lines[-5:]

    return {"d159_assertions": 102, "tail": unit_lines[-1]}


def main() -> None:
    obs = verify_sealed_c2_hashes_observer_and_d162_ledger()
    unit = verify_d159_102_continuous_physics_and_delayed_xor_suites()
    print("[meta_genome_c2] Release verification PASSED:", json.dumps({**obs, **unit}, ensure_ascii=False))


if __name__ == "__main__":
    main()
