#!/usr/bin/env python3
"""End-to-end verifier for sealed Continuous Meta-Genome c4 (D167-D170) Route-A Graduation module: 4D orthogonal Walsh-Hadamard basis, Q7 sub-LSB carry, satisfaction-gated exploration, odd-symmetric split eligibility & 6-player PVP tuned-champion victory."""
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
D167_DIR = ROOT / "studies" / "d167_odd_walsh_primitives"
D169_DIR = ROOT / "studies" / "d169_calibration_observer"
D170_DIR = ROOT / "studies" / "d170_four_way_continuous_holdout"

EXPECTED_C4_BANK_SHA256 = "6cbb36c62a881dcb0614f23b58f5c76ec407748e0ebbfc786dc847344964d78b"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sealed_c4_hashes_observer_and_d170_graduation_ledger() -> dict:
    c4_bank = OBSERVER_DIR / "c4.i8"
    frozen_meta = json.loads((D169_DIR / "FROZEN.json").read_text(encoding="utf-8"))

    assert c4_bank.stat().st_size == 16 * 144 == 2304, f"Expected 2304 bytes, got {c4_bank.stat().st_size}"
    assert sha256_file(c4_bank) == EXPECTED_C4_BANK_SHA256 == frozen_meta["hashes"]["c4.i8"]
    for rel_key, expected_hash in frozen_meta["hashes"].items():
        if rel_key.startswith("observer/"):
            fname = rel_key.split("/", 1)[1]
            assert sha256_file(OBSERVER_DIR / fname) == expected_hash, f"Hash mismatch on {rel_key}"

    # 1. Run zero-dependency C++17 continuous observer replay across packaged dev.z contact streams (2,032B pool parity)
    proc = subprocess.run(
        [sys.executable, "-I", "-B", str(OBSERVER_DIR / "cmg4_shadow.py")],
        cwd=str(OBSERVER_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    obs_summary = json.loads(proc.stdout.strip())
    assert obs_summary["streams"] > 0 and obs_summary["differences"] == 0, obs_summary

    # 2. Verify sealed D170 audit.json (64,546,484 real force steps / 127,632,384 positions, 0 diffs) & 43/58 Route-A graduation ledger
    audit_meta = json.loads((D170_DIR / "audit.json").read_text(encoding="utf-8"))
    assert audit_meta["differences"] == 0
    assert audit_meta["actual_actions"] == 64546484 and audit_meta["scalar_positions"] == 127632384
    assert audit_meta["pool"] == 2032 and audit_meta["scheduled"] == 5072652288
    assert audit_meta["fields"] == 104 and audit_meta["worlds"] == 7152

    with (D170_DIR / "score" / "gates.csv").open(encoding="utf-8") as f:
        gates = list(csv.DictReader(f))
    assert len(gates) == 58
    passed = [g for g in gates if g["pass_gate"] == "True"]
    assert len(passed) == 43

    # Route-A Positive Graduation Gate assertions:
    memory_gates = [g for g in gates if g["group"] == "memory"]
    assert len(memory_gates) == 4 and all(g["pass_gate"] == "True" for g in memory_gates)

    for pvp_foe in ("tuned", "unicell", "nosynapse", "nodiff", "blank", "sham"):
        row = [g for g in gates if g["group"] == "battle" and g["field"] == "pvp" and g["name"] == pvp_foe]
        assert len(row) == 1 and row[0]["pass_gate"] == "True", f"Expected PVP victory over {pvp_foe}"

    required_reports = [
        ROOT / "docs" / "CONTINUOUS_META_GENOME_C4_HANDOFF.md",
        D167_DIR / "BODY.md",
        D167_DIR / "REPORT.md",
        ROOT / "studies" / "d168_four_way_pvp_evolution" / "REPORT.md",
        D169_DIR / "REPORT.md",
        D170_DIR / "REPORT.md",
        D170_DIR / "MECHANISM.md",
        D170_DIR / "RECEIPTS.md",
    ]
    for rp in required_reports:
        assert rp.is_file() and rp.stat().st_size > 500, f"Missing or empty report: {rp}"

    return {
        "observer": obs_summary,
        "d170_passed_gates": f"{len(passed)}/{len(gates)}",
        "memory_gates": "4/4",
        "pvp_vs_tuned_pass": True,
        "d170_force_steps": audit_meta["actual_actions"],
        "reports_checked": len(required_reports),
    }


def verify_d167_87_odd_walsh_and_zero_crosstalk_suites() -> dict:
    """Compile and run D167 87-assertion C++17 odd-symmetric eligibility, 4D Walsh-Hadamard zero-crosstalk & delayed working-memory suite."""
    d167_src = D167_DIR / "src"
    with tempfile.TemporaryDirectory(prefix="cmg4_d167_") as tmp:
        unit_bin = Path(tmp) / "d167_unit"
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
        subprocess.run([*common_flags, f"-I{d167_src}", str(d167_src / "unit.cc"), "-o", str(unit_bin)], check=True)

        unit_proc = subprocess.run([str(unit_bin)], capture_output=True, text=True, check=True)
        unit_lines = [line.strip() for line in unit_proc.stdout.splitlines() if line.strip()]
        assert unit_lines[-1] == "87 tests passed", unit_lines[-5:]

    return {"d167_assertions": 87, "tail": unit_lines[-1]}


def main() -> None:
    obs = verify_sealed_c4_hashes_observer_and_d170_graduation_ledger()
    unit = verify_d167_87_odd_walsh_and_zero_crosstalk_suites()
    print("[meta_genome_c4] Release verification PASSED:", json.dumps({**obs, **unit}, ensure_ascii=False))


if __name__ == "__main__":
    main()
