#!/usr/bin/env python3
"""End-to-end verifier for sealed Meta-Genome v7 (D139-D142) zero-spill dendritic & evolutionary-shutdown diagnostic artifacts."""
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
D139_DIR = ROOT / "studies" / "d139_dendritic_primitives"
D141_DIR = ROOT / "studies" / "d141_calibration_observer"
D142_DIR = ROOT / "studies" / "d142_five_layer_holdout"

EXPECTED_V7_BANK_SHA256 = "2cabac2a132df2f97c99160f8c24528797099fe73639ef817d11196c845df09a"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sealed_v7_hashes_observer_and_d142_ledger() -> dict:
    v7_bank = OBSERVER_DIR / "v7.i8"
    frozen_meta = json.loads((D141_DIR / "FROZEN.json").read_text())

    assert v7_bank.stat().st_size == 16 * 180 == 2880, f"Expected 2880 bytes, got {v7_bank.stat().st_size}"
    assert sha256_file(v7_bank) == EXPECTED_V7_BANK_SHA256 == frozen_meta["hashes"]["v7.i8"]
    for rel_key, expected_hash in frozen_meta["hashes"].items():
        if rel_key.startswith("observer/"):
            fname = rel_key.split("/", 1)[1]
            assert sha256_file(OBSERVER_DIR / fname) == expected_hash, f"Hash mismatch on {rel_key}"

    # 1. Run zero-dependency C++17 observer replay across packaged dev.z contact streams (1,604B pool parity)
    proc = subprocess.run(
        [sys.executable, "-I", "-B", str(OBSERVER_DIR / "mg7_shadow.py")],
        cwd=str(OBSERVER_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    obs_summary = json.loads(proc.stdout.strip())
    assert obs_summary["streams"] > 0 and obs_summary["differences"] == 0, obs_summary

    # 2. Verify sealed D142 audit.json (51,004,800 full-pool C++17 checks, 0 diffs) & 14/48 honest gate ledger
    audit_meta = json.loads((D142_DIR / "audit.json").read_text())
    assert audit_meta["differences"] == 0
    assert audit_meta["sample"] == 51004800 and audit_meta["private_bytes"] == 1604
    assert audit_meta["positions"] == 2690924544 and audit_meta["cross_card_samples"] == 49

    with (D142_DIR / "score" / "gates.csv").open(encoding="utf-8") as f:
        gates = list(csv.DictReader(f))
    assert len(gates) == 48
    passed = [g for g in gates if g["pass_gate"] == "True"]
    assert len(passed) == 14

    required_reports = [
        ROOT / "docs" / "META_GENOME_V7_HANDOFF.md",
        D139_DIR / "REPORT.md",
        ROOT / "studies" / "d140_fast_pvp_evolution" / "REPORT.md",
        D141_DIR / "REPORT.md",
        D142_DIR / "REPORT.md",
        D142_DIR / "MECHANISM.md",
    ]
    for rp in required_reports:
        assert rp.is_file() and rp.stat().st_size > 500, f"Missing or empty report: {rp}"

    return {
        "observer": obs_summary,
        "d142_passed_gates": f"{len(passed)}/{len(gates)}",
        "d142_spot_positions": audit_meta["sample"],
        "reports_checked": len(required_reports),
    }


def verify_d139_50_unit_suites_and_synthetic_xor_readout() -> dict:
    """Compile and run D139 50-assertion C++17 unit suite & D142 33-tick synthetic dual-spine XOR readout test."""
    d139_src = D139_DIR / "src"
    d142_src = D142_DIR / "src"
    with tempfile.TemporaryDirectory(prefix="mg7_d139_") as tmp:
        unit_bin = Path(tmp) / "d139_unit"
        xor_bin = Path(tmp) / "d142_xor"
        common_flags = ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Wno-unknown-pragmas", "-Wno-unused-parameter"]
        subprocess.run([*common_flags, f"-I{d139_src}", str(d139_src / "unit.cc"), "-o", str(unit_bin)], check=True)
        subprocess.run(
            [*common_flags, f"-I{d142_src}", f"-I{d139_src}", str(D142_DIR / "analysis" / "test_readout.cc"), "-o", str(xor_bin)],
            check=True,
        )

        unit_proc = subprocess.run([str(unit_bin)], capture_output=True, text=True, check=True)
        unit_lines = [line.strip() for line in unit_proc.stdout.splitlines() if line.strip()]
        assert unit_lines[-1] == "PASS 50", unit_lines[-5:]

        xor_proc = subprocess.run([str(xor_bin)], capture_output=True, text=True, check=True)
        xor_out = xor_proc.stdout.strip()

    return {"d139_assertions": 50, "d142_synthetic_xor": xor_out.splitlines()[-1] if xor_out else "OK"}


def main() -> None:
    obs = verify_sealed_v7_hashes_observer_and_d142_ledger()
    unit = verify_d139_50_unit_suites_and_synthetic_xor_readout()
    print("[meta_genome_v7] Release verification PASSED:", json.dumps({**obs, **unit}, ensure_ascii=False))


if __name__ == "__main__":
    main()
