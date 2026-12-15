#!/usr/bin/env python3
"""End-to-end verifier for sealed Continuous Meta-Genome c7 (D179-D182) Route B->A Regraduation Milestone module: Dale's-Law divisive size-normalizing inhibition, self-predicted delayed-trace context critic (72.78% -> 0.31% post-error false satisfaction), open-clearance instant axial brake release (95.38/96 evolved unloading, 99% servo overpressure reduction), and 20/20 (16/16 clusters) Route-A Regraduation clean sweep."""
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
D179_DIR = ROOT / "studies" / "d179_regraduation_primitives"
D180_DIR = ROOT / "studies" / "d180_mixed_actuator_pvp_evolution"
D181_DIR = ROOT / "studies" / "d181_calibration_observer"
D182_DIR = ROOT / "studies" / "d182_mixed_actuator_continuous_holdout"

EXPECTED_C7_BANK_SHA256 = "25e1ff690ff6ee1b9be43b0e8deeb822a29e9a1ec130f02a72dae4d8ea0bcfca"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sealed_c7_hashes_observer_and_d182_regraduation_ledger() -> dict:
    c7_bank = OBSERVER_DIR / "c7.i8"
    frozen_meta = json.loads((D181_DIR / "FROZEN.json").read_text(encoding="utf-8"))

    assert c7_bank.stat().st_size == 16 * 152 == 2432, f"Expected 2432 bytes, got {c7_bank.stat().st_size}"
    assert sha256_file(c7_bank) == EXPECTED_C7_BANK_SHA256 == frozen_meta["hashes"]["c7.i8"]
    for rel_key, expected_hash in frozen_meta["hashes"].items():
        if rel_key.startswith("observer/"):
            fname = rel_key.split("/", 1)[1]
            assert sha256_file(OBSERVER_DIR / fname) == expected_hash, f"Hash mismatch on {rel_key}"

    # 1. Run zero-dependency C++17 continuous observer replay across packaged dev.z contact streams (2,036B pool parity)
    proc = subprocess.run(
        [sys.executable, "-I", "-B", str(OBSERVER_DIR / "cmg7_shadow.py")],
        cwd=str(OBSERVER_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    obs_summary = json.loads(proc.stdout.strip())
    assert obs_summary["streams"] > 0 and obs_summary["differences"] == 0, obs_summary

    # 2. Verify sealed D182 audit.json (75,698,684 real force steps / 143,007,744 positions, 0 diffs) & 49/68 (20/20 required!) ledger
    audit_meta = json.loads((D182_DIR / "audit.json").read_text(encoding="utf-8"))
    assert audit_meta["differences"] == 0
    assert audit_meta["actual_actions"] == 75698684 and audit_meta["scalar_positions"] == 143007744
    assert audit_meta["pool"] == 2036 and audit_meta["scheduled"] == 5696452608
    assert audit_meta["fields"] == 120 and audit_meta["worlds"] == 7152

    with (D182_DIR / "score" / "gates.csv").open(encoding="utf-8") as f:
        gates = list(csv.DictReader(f))
    assert len(gates) == 68
    passed = [g for g in gates if g["pass_gate"] == "True"]
    assert len(passed) == 49

    # Verify full 20/20 Route-A Regraduation Conjunction (science_conjunction == True):
    grad_meta = json.loads((D182_DIR / "score" / "graduation.json").read_text(encoding="utf-8"))
    assert grad_meta["science_conjunction"] is True
    assert grad_meta["pvp_tuned_win"] is True and grad_meta["pvp_tuned_5pct"] is True
    for fam, expected_total in (("memory", 4), ("memory_cuts", 6), ("mixed_effort", 2), ("pvp", 2), ("servo", 6)):
        assert grad_meta["tests"][fam]["passed"] == expected_total
        assert grad_meta["tests"][fam]["failed"] == []

    for pvp_foe in ("tuned", "unicell", "nosynapse", "nodiff", "blank", "sham"):
        row = [g for g in gates if g["group"] == "battle" and g["field"] == "pvp" and g["name"] == pvp_foe]
        assert len(row) == 1 and row[0]["pass_gate"] == "True", f"Expected PVP victory over {pvp_foe}"

    for arena in ("solo", "pvp"):
        for group, name in (
            ("memory", "per_lap"),
            ("memory", "opposite_b"),
            ("fork", "remote_only_cut"),
            ("fork", "unsynapse"),
            ("fork", "mute_silent"),
            ("fork", "raw_cmd_effort"),
            ("fork", "no_hold"),
            ("gauge", "servo_R"),
            ("gauge", "servo_wrong_way_force"),
            ("gauge", "damage_saved"),
        ):
            row = [g for g in gates if g["group"] == group and g["field"] == arena and g["name"] == name]
            assert len(row) == 1 and row[0]["pass_gate"] == "True", f"Expected pass on {arena}/{group}/{name}"
            assert int(row[0]["wins"]) == 16, f"Expected 16/16 cluster sweep on {arena}/{group}/{name}, got {row[0]['wins']}"

    required_reports = [
        ROOT / "docs" / "CONTINUOUS_META_GENOME_C7_HANDOFF.md",
        D179_DIR / "BODY.md",
        D179_DIR / "REPORT.md",
        D180_DIR / "REPORT.md",
        D180_DIR / "AXES.md",
        D181_DIR / "REPORT.md",
        D182_DIR / "REPORT.md",
        D182_DIR / "MECHANISM.md",
        D182_DIR / "DETAILS.md",
        D182_DIR / "RECEIPTS.md",
    ]
    for rp in required_reports:
        assert rp.is_file() and rp.stat().st_size > 500, f"Missing or empty report: {rp}"

    return {
        "observer": obs_summary,
        "d182_passed_gates": f"{len(passed)}/{len(gates)}",
        "regraduation_conjunction": True,
        "required_20_of_20_16x16_sweep": True,
        "d182_force_steps": audit_meta["actual_actions"],
        "reports_checked": len(required_reports),
    }


def verify_d179_133_regraduation_primitives_and_gauge_suites() -> dict:
    """Compile and run D179 133-assertion C++17 Dale's-Law divisive inhibition, self-predicted trace critic, open-clearance brake release & mixed-actuator working-memory suite."""
    d179_src = D179_DIR / "src"
    with tempfile.TemporaryDirectory(prefix="cmg7_d179_") as tmp:
        unit_bin = Path(tmp) / "d179_unit"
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
        subprocess.run([*common_flags, f"-I{d179_src}", str(d179_src / "unit.cc"), "-o", str(unit_bin)], check=True)

        unit_proc = subprocess.run([str(unit_bin)], capture_output=True, text=True, check=True)
        unit_lines = [line.strip() for line in unit_proc.stdout.splitlines() if line.strip()]
        assert unit_lines[-1] == "133 tests passed", unit_lines[-5:]

    return {"d179_assertions": 133, "tail": unit_lines[-1]}


def main() -> None:
    obs = verify_sealed_c7_hashes_observer_and_d182_regraduation_ledger()
    unit = verify_d179_133_regraduation_primitives_and_gauge_suites()
    print("[meta_genome_c7] Release verification PASSED:", json.dumps({**obs, **unit}, ensure_ascii=False))


if __name__ == "__main__":
    main()
