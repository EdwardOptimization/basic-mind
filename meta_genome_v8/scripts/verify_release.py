#!/usr/bin/env python3
"""End-to-end verifier for sealed Meta-Genome v8 (D143-D146) plastic combinatorial table, physical TD & dual-recycling artifacts."""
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
D143_DIR = ROOT / "studies" / "d143_combinatorial_td_primitives"
D145_DIR = ROOT / "studies" / "d145_calibration_observer"
D146_DIR = ROOT / "studies" / "d146_five_layer_holdout"

EXPECTED_V8_BANK_SHA256 = "30b58931d922f2380e8d1603ab434a3bc1cdea2c9a8008c1e698ecee0155ca47"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sealed_v8_hashes_observer_and_d146_ledger() -> dict:
    v8_bank = OBSERVER_DIR / "v8.i8"
    frozen_meta = json.loads((D145_DIR / "FROZEN.json").read_text(encoding="utf-8"))

    assert v8_bank.stat().st_size == 16 * 120 == 1920, f"Expected 1920 bytes, got {v8_bank.stat().st_size}"
    assert sha256_file(v8_bank) == EXPECTED_V8_BANK_SHA256 == frozen_meta["hashes"]["v8.i8"]
    for rel_key, expected_hash in frozen_meta["hashes"].items():
        if rel_key.startswith("observer/"):
            fname = rel_key.split("/", 1)[1]
            assert sha256_file(OBSERVER_DIR / fname) == expected_hash, f"Hash mismatch on {rel_key}"

    # 1. Run zero-dependency C++17 observer replay across packaged dev.z contact streams (1,988B pool parity)
    proc = subprocess.run(
        [sys.executable, "-I", "-B", str(OBSERVER_DIR / "mg8_shadow.py")],
        cwd=str(OBSERVER_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    obs_summary = json.loads(proc.stdout.strip())
    assert obs_summary["streams"] > 0 and obs_summary["differences"] == 0, obs_summary

    # 2. Verify sealed D146 audit.json (55,125,504 full-pool C++17 checks, 0 diffs) & 16/50 honest gate ledger
    audit_meta = json.loads((D146_DIR / "audit.json").read_text(encoding="utf-8"))
    assert audit_meta["differences"] == 0
    assert audit_meta["sample"] == 55125504 and audit_meta["private_bytes"] == 1988
    assert audit_meta["positions"] == 2910781440 and audit_meta["cross_card_samples"] == 49
    assert audit_meta["fields"] == 48 and audit_meta["worlds"] == 7152

    with (D146_DIR / "score" / "gates.csv").open(encoding="utf-8") as f:
        gates = list(csv.DictReader(f))
    assert len(gates) == 50
    passed = [g for g in gates if g["pass_gate"] == "True"]
    assert len(passed) == 16

    required_reports = [
        ROOT / "docs" / "META_GENOME_V8_HANDOFF.md",
        D143_DIR / "REPORT.md",
        ROOT / "studies" / "d144_extended_phase_evolution" / "REPORT.md",
        D145_DIR / "REPORT.md",
        D146_DIR / "REPORT.md",
        D146_DIR / "MECHANISM.md",
        D146_DIR / "RECEIPTS.md",
    ]
    for rp in required_reports:
        assert rp.is_file() and rp.stat().st_size > 500, f"Missing or empty report: {rp}"

    return {
        "observer": obs_summary,
        "d146_passed_gates": f"{len(passed)}/{len(gates)}",
        "d146_spot_positions": audit_meta["sample"],
        "reports_checked": len(required_reports),
    }


def verify_d143_62_unit_suites_and_d146_xor_readout() -> dict:
    """Compile and run D143 62-assertion C++17 unit suite (incl. 3x door permutation XOR) & D146 C++17 world/readout suites."""
    d143_src = D143_DIR / "src"
    d146_src = D146_DIR / "src"
    with tempfile.TemporaryDirectory(prefix="mg8_d143_") as tmp:
        unit_bin = Path(tmp) / "d143_unit"
        world_bin = Path(tmp) / "d146_world"
        xor_bin = Path(tmp) / "d146_xor"
        common_flags = [
            "g++",
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Wno-unknown-pragmas",
            "-Wno-unused-parameter",
        ]
        subprocess.run([*common_flags, f"-I{d143_src}", str(d143_src / "unit.cc"), "-o", str(unit_bin)], check=True)
        subprocess.run([*common_flags, f"-I{d146_src}", str(d146_src / "test146.cc"), "-o", str(world_bin)], check=True)
        subprocess.run([*common_flags, f"-I{d146_src}", str(d146_src / "test_readout.cc"), "-o", str(xor_bin)], check=True)

        unit_proc = subprocess.run([str(unit_bin)], capture_output=True, text=True, check=True)
        unit_lines = [line.strip() for line in unit_proc.stdout.splitlines() if line.strip()]
        assert unit_lines[-1] == "PASS 62", unit_lines[-5:]

        world_proc = subprocess.run([str(world_bin)], capture_output=True, text=True, check=True)
        world_out = world_proc.stdout.strip()
        assert world_out.endswith("pass"), world_out

        xor_proc = subprocess.run([str(xor_bin)], capture_output=True, text=True, check=True)
        xor_out = xor_proc.stdout.strip()
        assert xor_out.startswith("PASS "), xor_out

    return {
        "d143_assertions": 62,
        "d146_world_check": world_out.splitlines()[-1],
        "d146_synthetic_readout": xor_out.splitlines()[-1],
    }


def main() -> None:
    obs = verify_sealed_v8_hashes_observer_and_d146_ledger()
    unit = verify_d143_62_unit_suites_and_d146_xor_readout()
    print("[meta_genome_v8] Release verification PASSED:", json.dumps({**obs, **unit}, ensure_ascii=False))


if __name__ == "__main__":
    main()
