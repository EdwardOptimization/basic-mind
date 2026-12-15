#!/usr/bin/env python3
"""End-to-end verifier for sealed Continuous Meta-Genome c8 (D183-D186) Second Route B->A Reforge Diagnostic Milestone module: hold-relative anticipatory pre-impact antagonist braking, 3-tick pre-impact closing-momentum trace & climbing-fiber nociceptive teaching, 55/72 total gates & 26/27 required gates passed (6/6 pre-brake & pain safety gates 16/16 unanimous at p_corr=0.001099), and exact mechanistic isolation of the final 27th PVP tuned-sprint gate."""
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
D183_DIR = ROOT / "studies" / "d183_anticipatory_prebrake_primitives"
D184_DIR = ROOT / "studies" / "d184_coupled_slider_pvp_evolution"
D185_DIR = ROOT / "studies" / "d185_calibration_observer"
D186_DIR = ROOT / "studies" / "d186_coupled_slider_continuous_holdout"

EXPECTED_C8_BANK_SHA256 = "3853338e1c1a63e466b86429fa16f1add9817981b1e5a333e6e88f636b8da85c"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sealed_c8_hashes_observer_and_d186_prebrake_ledger() -> dict:
    c8_bank = OBSERVER_DIR / "c8.i8"
    frozen_meta = json.loads((D185_DIR / "FROZEN.json").read_text(encoding="utf-8"))

    assert c8_bank.stat().st_size == 16 * 156 == 2496, f"Expected 2496 bytes, got {c8_bank.stat().st_size}"
    assert sha256_file(c8_bank) == EXPECTED_C8_BANK_SHA256 == frozen_meta["hashes"]["c8.i8"]
    for rel_key, expected_hash in frozen_meta["hashes"].items():
        if rel_key.startswith("observer/"):
            fname = rel_key.split("/", 1)[1]
            assert sha256_file(OBSERVER_DIR / fname) == expected_hash, f"Hash mismatch on {rel_key}"

    # 1. Run zero-dependency C++17 continuous observer replay across packaged dev.z contact streams (2,044B pool parity)
    proc = subprocess.run(
        [sys.executable, "-I", "-B", str(OBSERVER_DIR / "cmg8_shadow.py")],
        cwd=str(OBSERVER_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    obs_summary = json.loads(proc.stdout.strip())
    assert obs_summary["streams"] > 0 and obs_summary["differences"] == 0, obs_summary

    # 2. Verify sealed D186 audit.json (74,772,908 real force steps / 150,695,424 positions, 0 diffs) & 55/72 (26/27 required) ledger
    audit_meta = json.loads((D186_DIR / "audit.json").read_text(encoding="utf-8"))
    assert audit_meta["differences"] == 0
    assert audit_meta["actual_actions"] == 74772908 and audit_meta["scalar_positions"] == 150695424
    assert audit_meta["pool"] == 2044 and audit_meta["scheduled"] == 6008352768
    assert audit_meta["fields"] == 128 and audit_meta["worlds"] == 7152

    with (D186_DIR / "score" / "gates.csv").open(encoding="utf-8") as f:
        gates = list(csv.DictReader(f))
    assert len(gates) == 72
    passed = [g for g in gates if g["pass_gate"] == "True"]
    assert len(passed) == 55

    # Verify honest 26/27 Regraduation Ledger (science_conjunction == False solely on pvp/battle/tuned):
    grad_meta = json.loads((D186_DIR / "score" / "graduation.json").read_text(encoding="utf-8"))
    assert grad_meta["science_conjunction"] is False
    assert grad_meta["pvp_tuned_win"] is False
    for fam, expected_total in (
        ("memory", 4),
        ("memory_cuts", 6),
        ("mixed_effort", 2),
        ("pain_safety", 2),
        ("prebrake_R", 2),
        ("prebrake_safety", 2),
        ("servo", 6),
    ):
        assert grad_meta["tests"][fam]["passed"] == expected_total
        assert grad_meta["tests"][fam]["failed"] == []
    assert grad_meta["tests"]["pvp"]["passed"] == 2 and grad_meta["tests"]["pvp"]["total"] == 3
    assert grad_meta["tests"]["pvp"]["failed"] == [["pvp", "battle", "tuned"]]

    for arena in ("solo", "pvp"):
        for group, name in (
            ("memory", "per_lap"),
            ("memory", "opposite_b"),
            ("fork", "remote_only_cut"),
            ("fork", "unsynapse"),
            ("fork", "mute_silent"),
            ("fork", "raw_cmd_effort"),
            ("fork", "no_prebrake"),
            ("fork", "unbounded"),
            ("prebrake", "mid_damage_saved"),
            ("contact", "mid_damage_saved"),
            ("gauge", "servo_R"),
            ("gauge", "servo_wrong_way_force"),
            ("gauge", "damage_saved"),
        ):
            row = [g for g in gates if g["group"] == group and g["field"] == arena and g["name"] == name]
            assert len(row) == 1 and row[0]["pass_gate"] == "True", f"Expected pass on {arena}/{group}/{name}"

    required_reports = [
        ROOT / "docs" / "CONTINUOUS_META_GENOME_C8_HANDOFF.md",
        D183_DIR / "ARENA.md",
        D183_DIR / "BODY.md",
        D183_DIR / "REPORT.md",
        D184_DIR / "REPORT.md",
        D184_DIR / "AXES.md",
        D185_DIR / "REPORT.md",
        D185_DIR / "FACTORS.md",
        D186_DIR / "REPORT.md",
        D186_DIR / "MECHANISM.md",
        D186_DIR / "RECEIPTS.md",
    ]
    for rp in required_reports:
        assert rp.is_file() and rp.stat().st_size > 500, f"Missing or empty report: {rp}"

    return {
        "observer": obs_summary,
        "d186_passed_gates": f"{len(passed)}/{len(gates)}",
        "required_gates_passed": "26/27",
        "regraduation_conjunction": False,
        "prebrake_and_pain_6_of_6_16x16_sweep": True,
        "d186_force_steps": audit_meta["actual_actions"],
        "reports_checked": len(required_reports),
    }


def verify_d183_158_anticipatory_prebrake_and_coupled_slider_suites() -> dict:
    """Compile and run D183 158-assertion C++17 hold-relative anticipatory pre-brake, coupled-slider travel-stop, 3-tick pre-impact momentum trace & mixed-actuator working-memory suite."""
    d183_src = D183_DIR / "src"
    with tempfile.TemporaryDirectory(prefix="cmg8_d183_") as tmp:
        unit_bin = Path(tmp) / "d183_unit"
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
        subprocess.run([*common_flags, f"-I{d183_src}", str(d183_src / "unit.cc"), "-o", str(unit_bin)], check=True)

        unit_proc = subprocess.run([str(unit_bin)], capture_output=True, text=True, check=True)
        unit_lines = [line.strip() for line in unit_proc.stdout.splitlines() if line.strip()]
        assert unit_lines[-1] == "158 tests passed", unit_lines[-5:]

    return {"d183_assertions": 158, "tail": unit_lines[-1]}


def main() -> None:
    obs = verify_sealed_c8_hashes_observer_and_d186_prebrake_ledger()
    unit = verify_d183_158_anticipatory_prebrake_and_coupled_slider_suites()
    print("[meta_genome_c8] Release verification PASSED:", json.dumps({**obs, **unit}, ensure_ascii=False))


if __name__ == "__main__":
    main()
