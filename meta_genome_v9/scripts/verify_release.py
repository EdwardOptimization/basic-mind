#!/usr/bin/env python3
"""End-to-end verifier for sealed Meta-Genome v9 (D147-D150) shared-trunk zero-sum residual, non-progress closure & 0/64 zero-mask reversal artifacts."""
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
D147_DIR = ROOT / "studies" / "d147_shared_residual_closure_primitives"
D149_DIR = ROOT / "studies" / "d149_calibration_observer"
D150_DIR = ROOT / "studies" / "d150_five_layer_holdout"

EXPECTED_V9_BANK_SHA256 = "28aa7f8b1981ec0ec93a35ab1558cc83885d490530146483dc44bca419dab29c"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sealed_v9_hashes_observer_and_d150_ledger() -> dict:
    v9_bank = OBSERVER_DIR / "v9.i8"
    frozen_meta = json.loads((D149_DIR / "FROZEN.json").read_text(encoding="utf-8"))

    assert v9_bank.stat().st_size == 16 * 120 == 1920, f"Expected 1920 bytes, got {v9_bank.stat().st_size}"
    assert sha256_file(v9_bank) == EXPECTED_V9_BANK_SHA256 == frozen_meta["hashes"]["v9.i8"]
    for rel_key, expected_hash in frozen_meta["hashes"].items():
        if rel_key.startswith("observer/"):
            fname = rel_key.split("/", 1)[1]
            assert sha256_file(OBSERVER_DIR / fname) == expected_hash, f"Hash mismatch on {rel_key}"

    # 1. Run zero-dependency C++17 observer replay across packaged dev.z contact streams (1,920B pool parity)
    proc = subprocess.run(
        [sys.executable, "-I", "-B", str(OBSERVER_DIR / "mg9_shadow.py")],
        cwd=str(OBSERVER_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    obs_summary = json.loads(proc.stdout.strip())
    assert obs_summary["streams"] > 0 and obs_summary["differences"] == 0, obs_summary

    # 2. Verify sealed D150 audit.json (63,366,912 full-pool C++17 checks, 0 diffs) & 35/54 honest gate ledger
    audit_meta = json.loads((D150_DIR / "audit.json").read_text(encoding="utf-8"))
    assert audit_meta["differences"] == 0
    assert audit_meta["sample"] == 63366912 and audit_meta["private_bytes"] == 1920
    assert audit_meta["positions"] == 3350495232 and audit_meta["cross_card_samples"] == 49
    assert audit_meta["fields"] == 52 and audit_meta["worlds"] == 7152

    with (D150_DIR / "score" / "gates.csv").open(encoding="utf-8") as f:
        gates = list(csv.DictReader(f))
    assert len(gates) == 54
    passed = [g for g in gates if g["pass_gate"] == "True"]
    assert len(passed) == 35

    required_reports = [
        ROOT / "docs" / "META_GENOME_V9_HANDOFF.md",
        D147_DIR / "REPORT.md",
        ROOT / "studies" / "d148_zero_mask_reversal_evolution" / "REPORT.md",
        D149_DIR / "REPORT.md",
        D150_DIR / "REPORT.md",
        D150_DIR / "MECHANISM.md",
        D150_DIR / "RECEIPTS.md",
    ]
    for rp in required_reports:
        assert rp.is_file() and rp.stat().st_size > 500, f"Missing or empty report: {rp}"

    return {
        "observer": obs_summary,
        "d150_passed_gates": f"{len(passed)}/{len(gates)}",
        "d150_spot_positions": audit_meta["sample"],
        "reports_checked": len(required_reports),
    }


def verify_d147_98_unit_suites_and_d150_xor_readout() -> dict:
    """Compile and run D147 98-assertion C++17 unit suite & D150 C++17 world/readout suites."""
    d147_src = D147_DIR / "src"
    d150_src = D150_DIR / "src"
    with tempfile.TemporaryDirectory(prefix="mg9_d147_") as tmp:
        unit_bin = Path(tmp) / "d147_unit"
        world_bin = Path(tmp) / "d150_world"
        xor_bin = Path(tmp) / "d150_xor"
        common_flags = [
            "g++",
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Wno-unknown-pragmas",
            "-Wno-unused-parameter",
        ]
        subprocess.run([*common_flags, f"-I{d147_src}", str(d147_src / "unit.cc"), "-o", str(unit_bin)], check=True)
        subprocess.run([*common_flags, f"-I{d150_src}", str(d150_src / "test150.cc"), "-o", str(world_bin)], check=True)
        subprocess.run([*common_flags, f"-I{d150_src}", str(d150_src / "test_readout.cc"), "-o", str(xor_bin)], check=True)

        unit_proc = subprocess.run([str(unit_bin)], capture_output=True, text=True, check=True)
        unit_lines = [line.strip() for line in unit_proc.stdout.splitlines() if line.strip()]
        assert unit_lines[-1] == "PASS 98", unit_lines[-5:]

        world_proc = subprocess.run([str(world_bin)], capture_output=True, text=True, check=True)
        world_out = world_proc.stdout.strip()
        assert world_out.endswith("pass"), world_out

        xor_proc = subprocess.run([str(xor_bin)], capture_output=True, text=True, check=True)
        xor_out = xor_proc.stdout.strip()
        assert xor_out.startswith("PASS "), xor_out

    return {
        "d147_assertions": 98,
        "d150_world_check": world_out.splitlines()[-1],
        "d150_synthetic_readout": xor_out.splitlines()[-1],
    }


def main() -> None:
    obs = verify_sealed_v9_hashes_observer_and_d150_ledger()
    unit = verify_d147_98_unit_suites_and_d150_xor_readout()
    print("[meta_genome_v9] Release verification PASSED:", json.dumps({**obs, **unit}, ensure_ascii=False))


if __name__ == "__main__":
    main()
