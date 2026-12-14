#!/usr/bin/env python3
"""End-to-end verifier for sealed Continuous Meta-Genome c3 (D163-D166) 4-way continuous Walsh-Hadamard working memory & lean 2-cell circuit artifacts."""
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
D163_DIR = ROOT / "studies" / "d163_four_way_walsh_primitives"
D165_DIR = ROOT / "studies" / "d165_calibration_observer"
D166_DIR = ROOT / "studies" / "d166_four_way_continuous_holdout"

EXPECTED_C3_BANK_SHA256 = "1553f3ed2152dcff068807f1f96b11fec496271dc5f3a9de863703753567bb31"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sealed_c3_hashes_observer_and_d166_ledger() -> dict:
    c3_bank = OBSERVER_DIR / "c3.i8"
    frozen_meta = json.loads((D165_DIR / "FROZEN.json").read_text(encoding="utf-8"))

    assert c3_bank.stat().st_size == 16 * 144 == 2304, f"Expected 2304 bytes, got {c3_bank.stat().st_size}"
    assert sha256_file(c3_bank) == EXPECTED_C3_BANK_SHA256 == frozen_meta["hashes"]["c3.i8"]
    for rel_key, expected_hash in frozen_meta["hashes"].items():
        if rel_key.startswith("observer/"):
            fname = rel_key.split("/", 1)[1]
            assert sha256_file(OBSERVER_DIR / fname) == expected_hash, f"Hash mismatch on {rel_key}"

    # 1. Run zero-dependency C++17 continuous observer replay across packaged dev.z contact streams (1,964B pool parity)
    proc = subprocess.run(
        [sys.executable, "-I", "-B", str(OBSERVER_DIR / "cmg3_shadow.py")],
        cwd=str(OBSERVER_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    obs_summary = json.loads(proc.stdout.strip())
    assert obs_summary["streams"] > 0 and obs_summary["differences"] == 0, obs_summary

    # 2. Verify sealed D166 audit.json (57,516,939 real force steps / 112,257,024 positions, 0 diffs) & 35/50 gate ledger
    audit_meta = json.loads((D166_DIR / "audit.json").read_text(encoding="utf-8"))
    assert audit_meta["differences"] == 0
    assert audit_meta["actual_actions"] == 57516939 and audit_meta["scalar_positions"] == 112257024
    assert audit_meta["pool"] == 1964 and audit_meta["scheduled"] == 4448851968
    assert audit_meta["fields"] == 94 and audit_meta["worlds"] == 7152

    with (D166_DIR / "score" / "gates.csv").open(encoding="utf-8") as f:
        gates = list(csv.DictReader(f))
    assert len(gates) == 50
    passed = [g for g in gates if g["pass_gate"] == "True"]
    assert len(passed) == 35

    memory_gates = [g for g in gates if g["group"] == "memory"]
    assert len(memory_gates) == 4 and all(g["pass_gate"] == "True" for g in memory_gates)

    pvp_unicell = [g for g in gates if g["group"] == "battle" and g["field"] == "pvp" and g["name"] == "unicell"]
    pvp_nosynapse = [g for g in gates if g["group"] == "battle" and g["field"] == "pvp" and g["name"] == "nosynapse"]
    assert pvp_unicell[0]["pass_gate"] == "True" and pvp_nosynapse[0]["pass_gate"] == "True"

    required_reports = [
        ROOT / "docs" / "CONTINUOUS_META_GENOME_C3_HANDOFF.md",
        D163_DIR / "BODY.md",
        D163_DIR / "REPORT.md",
        ROOT / "studies" / "d164_four_way_pvp_evolution" / "REPORT.md",
        D165_DIR / "REPORT.md",
        D166_DIR / "REPORT.md",
        D166_DIR / "MECHANISM.md",
        D166_DIR / "RECEIPTS.md",
    ]
    for rp in required_reports:
        assert rp.is_file() and rp.stat().st_size > 500, f"Missing or empty report: {rp}"

    return {
        "observer": obs_summary,
        "d166_passed_gates": f"{len(passed)}/{len(gates)}",
        "memory_gates": "4/4",
        "d166_force_steps": audit_meta["actual_actions"],
        "reports_checked": len(required_reports),
    }


def verify_d163_70_four_way_walsh_and_delayed_memory_suites() -> dict:
    """Compile and run D163 70-assertion C++17 4-way continuous fork, refractory recruitment & delayed Walsh-Hadamard working-memory suite."""
    d163_src = D163_DIR / "src"
    with tempfile.TemporaryDirectory(prefix="cmg3_d163_") as tmp:
        unit_bin = Path(tmp) / "d163_unit"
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
        subprocess.run([*common_flags, f"-I{d163_src}", str(d163_src / "unit.cc"), "-o", str(unit_bin)], check=True)

        unit_proc = subprocess.run([str(unit_bin)], capture_output=True, text=True, check=True)
        unit_lines = [line.strip() for line in unit_proc.stdout.splitlines() if line.strip()]
        assert unit_lines[-1] == "70 tests passed", unit_lines[-5:]

    return {"d163_assertions": 70, "tail": unit_lines[-1]}


def main() -> None:
    obs = verify_sealed_c3_hashes_observer_and_d166_ledger()
    unit = verify_d163_70_four_way_walsh_and_delayed_memory_suites()
    print("[meta_genome_c3] Release verification PASSED:", json.dumps({**obs, **unit}, ensure_ascii=False))


if __name__ == "__main__":
    main()
