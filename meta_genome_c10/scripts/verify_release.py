#!/usr/bin/env python3
"""End-to-end verifier for sealed Continuous Meta-Genome c10 (D191-D194) Third Route B->A Regraduation 31/31 Clean-Sweep & Dual-Arena Tuned-Victory Milestone module: efference-copy expected-velocity kinematic impulse residual observer (AUC = 1.0000 on hidden substep-0/1 rigid travel-stop impacts vs 0.0290/0.0256 end-of-tick touch), pain-sensitized somatic caution gain, contact-bounce u_hold contamination shield, and 31/31 (science_conjunction = true, 65/76 total gates, Solo 1.31x + 6-Player PVP 14.02x simultaneous victory over tuned-c10) regraduation clean sweep."""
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
D191_DIR = ROOT / "studies" / "d191_substep_kinematic_impulse_observer"
D192_DIR = ROOT / "studies" / "d192_three_substep_pvp_evolution"
D193_DIR = ROOT / "studies" / "d193_calibration_observer"
D194_DIR = ROOT / "studies" / "d194_substep_impulse_continuous_holdout"

EXPECTED_C10_BANK_SHA256 = "14272b0cd3c86c4527408429e90f1b0a2841e2e0a0c373a022a7612b96f568a2"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sealed_c10_hashes_observer_and_d194_regraduation_ledger() -> dict:
    c10_bank = OBSERVER_DIR / "c10.i8"
    frozen_meta = json.loads((D193_DIR / "FROZEN.json").read_text(encoding="utf-8"))

    assert c10_bank.stat().st_size == 16 * 160 == 2560, f"Expected 2560 bytes, got {c10_bank.stat().st_size}"
    assert sha256_file(c10_bank) == EXPECTED_C10_BANK_SHA256 == frozen_meta["hashes"]["c10.i8"]
    for rel_key, expected_hash in frozen_meta["hashes"].items():
        if rel_key.startswith("observer/"):
            fname = rel_key.split("/", 1)[1]
            assert sha256_file(OBSERVER_DIR / fname) == expected_hash, f"Hash mismatch on {rel_key}"

    # 1. Run zero-dependency C++17 continuous observer replay across packaged dev.z contact streams (2,044B pool parity)
    proc = subprocess.run(
        [sys.executable, "-I", "-B", str(OBSERVER_DIR / "cmg10_shadow.py")],
        cwd=str(OBSERVER_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    obs_summary = json.loads(proc.stdout.strip())
    assert obs_summary["streams"] > 0 and obs_summary["differences"] == 0, obs_summary

    # 2. Verify sealed D194 audit.json (77,415,487 real force steps / 158,383,104 positions, 0 diffs) & 65/76 (31/31 required!) ledger
    audit_meta = json.loads((D194_DIR / "audit.json").read_text(encoding="utf-8"))
    assert audit_meta["differences"] == 0
    assert audit_meta["actual_actions"] == 77415487 and audit_meta["scalar_positions"] == 158383104
    assert audit_meta["pool"] == 2044 and audit_meta["scheduled"] == 6320252928
    assert audit_meta["fields"] == 144 and audit_meta["worlds"] == 7152

    with (D194_DIR / "score" / "gates.csv").open(encoding="utf-8") as f:
        gates = list(csv.DictReader(f))
    assert len(gates) == 76
    passed = [g for g in gates if g["pass_gate"] == "True"]
    assert len(passed) == 65

    # Verify full 31/31 Route-A Regraduation Conjunction (science_conjunction == True):
    grad_meta = json.loads((D194_DIR / "score" / "graduation.json").read_text(encoding="utf-8"))
    assert grad_meta["science_conjunction"] is True
    assert grad_meta["passed"] == 31 and grad_meta["required"] == 31
    assert grad_meta["pvp_tuned_win"] is True and grad_meta["pvp_tuned_5pct"] is True
    for fam, expected_total in (
        ("impulse_R", 2),
        ("impulse_safety", 2),
        ("memory", 4),
        ("memory_cuts", 6),
        ("mixed_effort", 2),
        ("pain_safety", 2),
        ("prebrake_R", 2),
        ("prebrake_safety", 2),
        ("pvp", 3),
        ("servo", 6),
    ):
        assert grad_meta["tests"][fam]["passed"] == expected_total
        assert grad_meta["tests"][fam]["failed"] == []

    # First-ever Dual-Arena statistical victory over tuned-c10 AND unicell/nosynapse/nodiff/blank/sham in BOTH Solo and 6-Player PVP!
    for arena in ("solo", "pvp"):
        for foe in ("tuned", "unicell", "nosynapse", "nodiff", "blank", "sham"):
            row = [g for g in gates if g["group"] == "battle" and g["field"] == arena and g["name"] == foe]
            assert len(row) == 1 and row[0]["pass_gate"] == "True", f"Expected {arena} victory over {foe}"

        for group, name in (
            ("memory", "per_lap"),
            ("memory", "opposite_b"),
            ("fork", "remote_only_cut"),
            ("fork", "unsynapse"),
            ("fork", "mute_silent"),
            ("fork", "flatten_grn"),
            ("fork", "raw_cmd_effort"),
            ("fork", "no_prebrake"),
            ("fork", "no_impulse"),
            ("fork", "unbounded"),
            ("impulse", "mid_damage_saved"),
            ("prebrake", "mid_damage_saved"),
            ("contact", "mid_damage_saved"),
            ("contact", "damage_saved"),
            ("gauge", "servo_R"),
            ("gauge", "servo_wrong_way_force"),
            ("gauge", "damage_saved"),
        ):
            row = [g for g in gates if g["group"] == group and g["field"] == arena and g["name"] == name]
            assert len(row) == 1 and row[0]["pass_gate"] == "True", f"Expected pass on {arena}/{group}/{name}"

    required_reports = [
        ROOT / "docs" / "CONTINUOUS_META_GENOME_C10_HANDOFF.md",
        D191_DIR / "ARENA.md",
        D191_DIR / "BODY.md",
        D191_DIR / "REPORT.md",
        D192_DIR / "REPORT.md",
        D192_DIR / "AXES.md",
        D193_DIR / "REPORT.md",
        D193_DIR / "FACTORS.md",
        D194_DIR / "REPORT.md",
        D194_DIR / "MECHANISM.md",
        D194_DIR / "RECEIPTS.md",
    ]
    for rp in required_reports:
        assert rp.is_file() and rp.stat().st_size > 500, f"Missing or empty report: {rp}"

    return {
        "observer": obs_summary,
        "d194_passed_gates": f"{len(passed)}/{len(gates)}",
        "required_gates_passed": "31/31",
        "regraduation_conjunction": True,
        "dual_arena_tuned_win": True,
        "d194_force_steps": audit_meta["actual_actions"],
        "reports_checked": len(required_reports),
    }


def verify_d191_177_substep_kinematic_impulse_observer_suites() -> dict:
    """Compile and run D191 177-assertion C++17 3-substep kinematic impulse residual observer, bounce u_hold contamination shield, pain-sensitized caution & mixed-actuator working-memory suite."""
    d191_src = D191_DIR / "src"
    with tempfile.TemporaryDirectory(prefix="cmg10_d191_") as tmp:
        unit_bin = Path(tmp) / "d191_unit"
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
        subprocess.run([*common_flags, f"-I{d191_src}", str(d191_src / "unit.cc"), "-o", str(unit_bin)], check=True)

        unit_proc = subprocess.run([str(unit_bin)], capture_output=True, text=True, check=True)
        unit_lines = [line.strip() for line in unit_proc.stdout.splitlines() if line.strip()]
        assert unit_lines[-1] == "177 tests passed", unit_lines[-5:]

    return {"d191_assertions": 177, "tail": unit_lines[-1]}


def main() -> None:
    obs = verify_sealed_c10_hashes_observer_and_d194_regraduation_ledger()
    unit = verify_d191_177_substep_kinematic_impulse_observer_suites()
    print("[meta_genome_c10] Release verification PASSED:", json.dumps({**obs, **unit}, ensure_ascii=False))


if __name__ == "__main__":
    main()
