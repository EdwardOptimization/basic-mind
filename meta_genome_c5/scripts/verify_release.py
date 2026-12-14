#!/usr/bin/env python3
"""End-to-end verifier for sealed Continuous Meta-Genome c5 (D171-D174) Route B->A Mixed-Actuator Gauge-Invariance Reforge module: hold-relative net-drive estimation, shifted-origin servo compliance, 9.84x 6-player PVP tuned-champion victory & honest 5-cluster satisfaction-bleed / unsigned-brake diagnostic."""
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
D171_DIR = ROOT / "studies" / "d171_gauge_invariant_primitives"
D172_DIR = ROOT / "studies" / "d172_mixed_actuator_pvp_evolution"
D173_DIR = ROOT / "studies" / "d173_calibration_observer"
D174_DIR = ROOT / "studies" / "d174_mixed_actuator_continuous_holdout"

EXPECTED_C5_BANK_SHA256 = "c9195f1fc180219db6fe2700f09a882a4eed6ab8c0f55c4dae9612a9bdacd7e3"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sealed_c5_hashes_observer_and_d174_gauge_ledger() -> dict:
    c5_bank = OBSERVER_DIR / "c5.i8"
    frozen_meta = json.loads((D173_DIR / "FROZEN.json").read_text(encoding="utf-8"))

    assert c5_bank.stat().st_size == 16 * 148 == 2368, f"Expected 2368 bytes, got {c5_bank.stat().st_size}"
    assert sha256_file(c5_bank) == EXPECTED_C5_BANK_SHA256 == frozen_meta["hashes"]["c5.i8"]
    for rel_key, expected_hash in frozen_meta["hashes"].items():
        if rel_key.startswith("observer/"):
            fname = rel_key.split("/", 1)[1]
            assert sha256_file(OBSERVER_DIR / fname) == expected_hash, f"Hash mismatch on {rel_key}"

    # 1. Run zero-dependency C++17 continuous observer replay across packaged dev.z contact streams (2,036B pool parity)
    proc = subprocess.run(
        [sys.executable, "-I", "-B", str(OBSERVER_DIR / "cmg5_shadow.py")],
        cwd=str(OBSERVER_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    obs_summary = json.loads(proc.stdout.strip())
    assert obs_summary["streams"] > 0 and obs_summary["differences"] == 0, obs_summary

    # 2. Verify sealed D174 audit.json (72,006,508 real force steps / 143,007,744 positions, 0 diffs) & 47/68 ledger
    audit_meta = json.loads((D174_DIR / "audit.json").read_text(encoding="utf-8"))
    assert audit_meta["differences"] == 0
    assert audit_meta["actual_actions"] == 72006508 and audit_meta["scalar_positions"] == 143007744
    assert audit_meta["pool"] == 2036 and audit_meta["scheduled"] == 5696452608
    assert audit_meta["fields"] == 120 and audit_meta["worlds"] == 7152

    with (D174_DIR / "score" / "gates.csv").open(encoding="utf-8") as f:
        gates = list(csv.DictReader(f))
    assert len(gates) == 68
    passed = [g for g in gates if g["pass_gate"] == "True"]
    assert len(passed) == 47

    # Key gauge-invariance, PVP, and mid-lap pain-protection assertions:
    for pvp_foe in ("tuned", "unicell", "nosynapse", "nodiff", "blank", "sham"):
        row = [g for g in gates if g["group"] == "battle" and g["field"] == "pvp" and g["name"] == pvp_foe]
        assert len(row) == 1 and row[0]["pass_gate"] == "True", f"Expected PVP victory over {pvp_foe}"

    for arena in ("solo", "pvp"):
        for group, name in (
            ("fork", "raw_cmd_effort"),
            ("fork", "no_hold"),
            ("gauge", "servo_R"),
            ("gauge", "servo_wrong_way_force"),
            ("contact", "mid_damage_saved"),
            ("memory", "per_lap"),
            ("fork", "remote_only_cut"),
            ("fork", "unsynapse"),
            ("fork", "mute_silent"),
            ("fork", "flatten_grn"),
        ):
            row = [g for g in gates if g["group"] == group and g["field"] == arena and g["name"] == name]
            assert len(row) == 1 and row[0]["pass_gate"] == "True", f"Expected pass on {arena}/{group}/{name}"

    grad_meta = json.loads((D174_DIR / "score" / "graduation.json").read_text(encoding="utf-8"))
    assert grad_meta["pvp_tuned_win"] is True and grad_meta["science_conjunction"] is False

    required_reports = [
        ROOT / "docs" / "CONTINUOUS_META_GENOME_C5_HANDOFF.md",
        D171_DIR / "BODY.md",
        D171_DIR / "REPORT.md",
        D172_DIR / "REPORT.md",
        D173_DIR / "REPORT.md",
        D174_DIR / "REPORT.md",
        D174_DIR / "MECHANISM.md",
        D174_DIR / "RECEIPTS.md",
    ]
    for rp in required_reports:
        assert rp.is_file() and rp.stat().st_size > 500, f"Missing or empty report: {rp}"

    return {
        "observer": obs_summary,
        "d174_passed_gates": f"{len(passed)}/{len(gates)}",
        "pvp_vs_tuned_pass": True,
        "gauge_servo_wrong_way_pass": True,
        "science_conjunction": grad_meta["science_conjunction"],
        "d174_force_steps": audit_meta["actual_actions"],
        "reports_checked": len(required_reports),
    }


def verify_d171_102_gauge_invariant_and_mixed_actuator_suites() -> dict:
    """Compile and run D171 102-assertion C++17 shifted-origin PD servo gauge-invariance, hold-relative effort & delayed working-memory suite."""
    d171_src = D171_DIR / "src"
    with tempfile.TemporaryDirectory(prefix="cmg5_d171_") as tmp:
        unit_bin = Path(tmp) / "d171_unit"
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
        subprocess.run([*common_flags, f"-I{d171_src}", str(d171_src / "unit.cc"), "-o", str(unit_bin)], check=True)

        unit_proc = subprocess.run([str(unit_bin)], capture_output=True, text=True, check=True)
        unit_lines = [line.strip() for line in unit_proc.stdout.splitlines() if line.strip()]
        assert unit_lines[-1] == "102 tests passed", unit_lines[-5:]

    return {"d171_assertions": 102, "tail": unit_lines[-1]}


def main() -> None:
    obs = verify_sealed_c5_hashes_observer_and_d174_gauge_ledger()
    unit = verify_d171_102_gauge_invariant_and_mixed_actuator_suites()
    print("[meta_genome_c5] Release verification PASSED:", json.dumps({**obs, **unit}, ensure_ascii=False))


if __name__ == "__main__":
    main()
