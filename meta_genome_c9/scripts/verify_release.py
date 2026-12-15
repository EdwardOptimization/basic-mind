#!/usr/bin/env python3
"""End-to-end verifier for sealed Continuous Meta-Genome c9 (D187-D190) Second Route B->A Regraduation Clean-Sweep Milestone module: mid-course mechanical impact climbing-fiber specificity (0/1,383 & 0/1,071 terminal bleed, zero cruise w[3] corruption), public z[5] reaction-load coupled-inertia momentum scaling, free-slide static brake release, and 27/27 (science_conjunction = true, 3.55x 6-Player PVP victory over tuned-c9) regraduation clean sweep."""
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
D187_DIR = ROOT / "studies" / "d187_mechanical_impact_specificity"
D188_DIR = ROOT / "studies" / "d188_coupled_slider_pvp_evolution"
D189_DIR = ROOT / "studies" / "d189_calibration_observer"
D190_DIR = ROOT / "studies" / "d190_coupled_slider_continuous_holdout"

EXPECTED_C9_BANK_SHA256 = "05c100debb66d90a0f2817f6d8fd138a7cabef006b368386b7ad2fff1cb0c5db"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sealed_c9_hashes_observer_and_d190_regraduation_ledger() -> dict:
    c9_bank = OBSERVER_DIR / "c9.i8"
    frozen_meta = json.loads((D189_DIR / "FROZEN.json").read_text(encoding="utf-8"))

    assert c9_bank.stat().st_size == 16 * 156 == 2496, f"Expected 2496 bytes, got {c9_bank.stat().st_size}"
    assert sha256_file(c9_bank) == EXPECTED_C9_BANK_SHA256 == frozen_meta["hashes"]["c9.i8"]
    for rel_key, expected_hash in frozen_meta["hashes"].items():
        if rel_key.startswith("observer/"):
            fname = rel_key.split("/", 1)[1]
            assert sha256_file(OBSERVER_DIR / fname) == expected_hash, f"Hash mismatch on {rel_key}"

    # 1. Run zero-dependency C++17 continuous observer replay across packaged dev.z contact streams (2,044B pool parity)
    proc = subprocess.run(
        [sys.executable, "-I", "-B", str(OBSERVER_DIR / "cmg9_shadow.py")],
        cwd=str(OBSERVER_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    obs_summary = json.loads(proc.stdout.strip())
    assert obs_summary["streams"] > 0 and obs_summary["differences"] == 0, obs_summary

    # 2. Verify sealed D190 audit.json (72,831,990 real force steps / 150,695,424 positions, 0 diffs) & 56/72 (27/27 required!) ledger
    audit_meta = json.loads((D190_DIR / "audit.json").read_text(encoding="utf-8"))
    assert audit_meta["differences"] == 0
    assert audit_meta["actual_actions"] == 72831990 and audit_meta["scalar_positions"] == 150695424
    assert audit_meta["pool"] == 2044 and audit_meta["scheduled"] == 6008352768
    assert audit_meta["fields"] == 128 and audit_meta["worlds"] == 7152

    with (D190_DIR / "score" / "gates.csv").open(encoding="utf-8") as f:
        gates = list(csv.DictReader(f))
    assert len(gates) == 72
    passed = [g for g in gates if g["pass_gate"] == "True"]
    assert len(passed) == 56

    # Verify full 27/27 Route-A Regraduation Conjunction (science_conjunction == True):
    grad_meta = json.loads((D190_DIR / "score" / "graduation.json").read_text(encoding="utf-8"))
    assert grad_meta["science_conjunction"] is True
    assert grad_meta["pvp_tuned_win"] is True and grad_meta["pvp_tuned_5pct"] is True
    for fam, expected_total in (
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
        ROOT / "docs" / "CONTINUOUS_META_GENOME_C9_HANDOFF.md",
        D187_DIR / "ARENA.md",
        D187_DIR / "BODY.md",
        D187_DIR / "REPORT.md",
        D188_DIR / "REPORT.md",
        D188_DIR / "AXES.md",
        D189_DIR / "REPORT.md",
        D189_DIR / "FACTORS.md",
        D190_DIR / "REPORT.md",
        D190_DIR / "MECHANISM.md",
        D190_DIR / "RECEIPTS.md",
    ]
    for rp in required_reports:
        assert rp.is_file() and rp.stat().st_size > 500, f"Missing or empty report: {rp}"

    return {
        "observer": obs_summary,
        "d190_passed_gates": f"{len(passed)}/{len(gates)}",
        "required_gates_passed": "27/27",
        "regraduation_conjunction": True,
        "pvp_tuned_win": True,
        "d190_force_steps": audit_meta["actual_actions"],
        "reports_checked": len(required_reports),
    }


def verify_d187_170_mechanical_impact_specificity_and_coupled_slider_suites() -> dict:
    """Compile and run D187 170-assertion C++17 mid-course mechanical impact specificity, coupled-load z[5] momentum scaling, free-slide brake release & mixed-actuator working-memory suite."""
    d187_src = D187_DIR / "src"
    with tempfile.TemporaryDirectory(prefix="cmg9_d187_") as tmp:
        unit_bin = Path(tmp) / "d187_unit"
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
        subprocess.run([*common_flags, f"-I{d187_src}", str(d187_src / "unit.cc"), "-o", str(unit_bin)], check=True)

        unit_proc = subprocess.run([str(unit_bin)], capture_output=True, text=True, check=True)
        unit_lines = [line.strip() for line in unit_proc.stdout.splitlines() if line.strip()]
        assert unit_lines[-1] == "170 tests passed", unit_lines[-5:]

    return {"d187_assertions": 170, "tail": unit_lines[-1]}


def main() -> None:
    obs = verify_sealed_c9_hashes_observer_and_d190_regraduation_ledger()
    unit = verify_d187_170_mechanical_impact_specificity_and_coupled_slider_suites()
    print("[meta_genome_c9] Release verification PASSED:", json.dumps({**obs, **unit}, ensure_ascii=False))


if __name__ == "__main__":
    main()
