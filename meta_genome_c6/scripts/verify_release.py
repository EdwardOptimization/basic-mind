#!/usr/bin/env python3
"""End-to-end verifier for sealed Continuous Meta-Genome c6 (D175-D178) Route B->A Reforge Round 2 module: context-isolated satisfaction gate, directional axial/transverse unloading (5/6 servo gauge gates + Solo servo damage_saved PASS), 30.20x 6-player PVP victory & honest anti-divisive slope / open-corridor brake-holdover diagnostic."""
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
D175_DIR = ROOT / "studies" / "d175_isolated_directional_primitives"
D176_DIR = ROOT / "studies" / "d176_mixed_actuator_pvp_evolution"
D177_DIR = ROOT / "studies" / "d177_calibration_observer"
D178_DIR = ROOT / "studies" / "d178_mixed_actuator_continuous_holdout"

EXPECTED_C6_BANK_SHA256 = "79cc8bf019f26cb21f245c922816a923cc7ec56fb3ee4c3d28062cced7c7ee22"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sealed_c6_hashes_observer_and_d178_gauge_ledger() -> dict:
    c6_bank = OBSERVER_DIR / "c6.i8"
    frozen_meta = json.loads((D177_DIR / "FROZEN.json").read_text(encoding="utf-8"))

    assert c6_bank.stat().st_size == 16 * 152 == 2432, f"Expected 2432 bytes, got {c6_bank.stat().st_size}"
    assert sha256_file(c6_bank) == EXPECTED_C6_BANK_SHA256 == frozen_meta["hashes"]["c6.i8"]
    for rel_key, expected_hash in frozen_meta["hashes"].items():
        if rel_key.startswith("observer/"):
            fname = rel_key.split("/", 1)[1]
            assert sha256_file(OBSERVER_DIR / fname) == expected_hash, f"Hash mismatch on {rel_key}"

    # 1. Run zero-dependency C++17 continuous observer replay across packaged dev.z contact streams (2,036B pool parity)
    proc = subprocess.run(
        [sys.executable, "-I", "-B", str(OBSERVER_DIR / "cmg6_shadow.py")],
        cwd=str(OBSERVER_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    obs_summary = json.loads(proc.stdout.strip())
    assert obs_summary["streams"] > 0 and obs_summary["differences"] == 0, obs_summary

    # 2. Verify sealed D178 audit.json (70,039,072 real force steps / 143,007,744 positions, 0 diffs) & 50/68 ledger
    audit_meta = json.loads((D178_DIR / "audit.json").read_text(encoding="utf-8"))
    assert audit_meta["differences"] == 0
    assert audit_meta["actual_actions"] == 70039072 and audit_meta["scalar_positions"] == 143007744
    assert audit_meta["pool"] == 2036 and audit_meta["scheduled"] == 5696452608
    assert audit_meta["fields"] == 120 and audit_meta["worlds"] == 7152

    with (D178_DIR / "score" / "gates.csv").open(encoding="utf-8") as f:
        gates = list(csv.DictReader(f))
    assert len(gates) == 68
    passed = [g for g in gates if g["pass_gate"] == "True"]
    assert len(passed) == 50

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
            ("fork", "no_relax"),
        ):
            row = [g for g in gates if g["group"] == group and g["field"] == arena and g["name"] == name]
            assert len(row) == 1 and row[0]["pass_gate"] == "True", f"Expected pass on {arena}/{group}/{name}"

    # Solo persistent-servo damage_saved PASSED in c6 (95.13 -> 58.21 cal, p_corr = 0.006226):
    solo_servo_dmg = [g for g in gates if g["group"] == "gauge" and g["field"] == "solo" and g["name"] == "damage_saved"]
    assert len(solo_servo_dmg) == 1 and solo_servo_dmg[0]["pass_gate"] == "True"

    grad_meta = json.loads((D178_DIR / "score" / "graduation.json").read_text(encoding="utf-8"))
    assert grad_meta["pvp_tuned_win"] is True and grad_meta["science_conjunction"] is False

    required_reports = [
        ROOT / "docs" / "CONTINUOUS_META_GENOME_C6_HANDOFF.md",
        D175_DIR / "BODY.md",
        D175_DIR / "REPORT.md",
        D176_DIR / "REPORT.md",
        D176_DIR / "AXES.md",
        D177_DIR / "REPORT.md",
        D178_DIR / "REPORT.md",
        D178_DIR / "MECHANISM.md",
        D178_DIR / "DETAILS.md",
        D178_DIR / "RECEIPTS.md",
    ]
    for rp in required_reports:
        assert rp.is_file() and rp.stat().st_size > 500, f"Missing or empty report: {rp}"

    return {
        "observer": obs_summary,
        "d178_passed_gates": f"{len(passed)}/{len(gates)}",
        "pvp_vs_tuned_pass": True,
        "solo_servo_damage_saved_pass": True,
        "science_conjunction": grad_meta["science_conjunction"],
        "d178_force_steps": audit_meta["actual_actions"],
        "reports_checked": len(required_reports),
    }


def verify_d175_122_isolated_directional_and_gauge_suites() -> dict:
    """Compile and run D175 122-assertion C++17 context-isolated satisfaction, directional unloading, surprise hold estimation & delayed working-memory suite."""
    d175_src = D175_DIR / "src"
    with tempfile.TemporaryDirectory(prefix="cmg6_d175_") as tmp:
        unit_bin = Path(tmp) / "d175_unit"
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
        subprocess.run([*common_flags, f"-I{d175_src}", str(d175_src / "unit.cc"), "-o", str(unit_bin)], check=True)

        unit_proc = subprocess.run([str(unit_bin)], capture_output=True, text=True, check=True)
        unit_lines = [line.strip() for line in unit_proc.stdout.splitlines() if line.strip()]
        assert unit_lines[-1] == "122 tests passed", unit_lines[-5:]

    return {"d175_assertions": 122, "tail": unit_lines[-1]}


def main() -> None:
    obs = verify_sealed_c6_hashes_observer_and_d178_gauge_ledger()
    unit = verify_d175_122_isolated_directional_and_gauge_suites()
    print("[meta_genome_c6] Release verification PASSED:", json.dumps({**obs, **unit}, ensure_ascii=False))


if __name__ == "__main__":
    main()
