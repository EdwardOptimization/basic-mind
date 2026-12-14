#!/usr/bin/env python3
"""End-to-end verifier for sealed Meta-Genome v10 (D151-D154) homeostatic forgetting, pain-bounded TD, 6-player PVP tuned-champion victory & 2D Stage-2 finale artifacts."""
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
D151_DIR = ROOT / "studies" / "d151_homeostatic_pain_bounded_primitives"
D153_DIR = ROOT / "studies" / "d153_calibration_observer"
D154_DIR = ROOT / "studies" / "d154_five_layer_holdout"

EXPECTED_V10_BANK_SHA256 = "b2d76ef1a425fc3738afb5bc8a0c654c4445a2c4689cd8f03641b65761d140f0"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sealed_v10_hashes_observer_and_d154_ledger() -> dict:
    v10_bank = OBSERVER_DIR / "v10.i8"
    frozen_meta = json.loads((D153_DIR / "FROZEN.json").read_text(encoding="utf-8"))

    assert v10_bank.stat().st_size == 16 * 120 == 1920, f"Expected 1920 bytes, got {v10_bank.stat().st_size}"
    assert sha256_file(v10_bank) == EXPECTED_V10_BANK_SHA256 == frozen_meta["hashes"]["v10.i8"]
    for rel_key, expected_hash in frozen_meta["hashes"].items():
        if rel_key.startswith("observer/"):
            fname = rel_key.split("/", 1)[1]
            assert sha256_file(OBSERVER_DIR / fname) == expected_hash, f"Hash mismatch on {rel_key}"

    # 1. Run zero-dependency C++17 observer replay across packaged dev.z contact streams (1,920B pool parity)
    proc = subprocess.run(
        [sys.executable, "-I", "-B", str(OBSERVER_DIR / "mg10_shadow.py")],
        cwd=str(OBSERVER_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    obs_summary = json.loads(proc.stdout.strip())
    assert obs_summary["streams"] > 0 and obs_summary["differences"] == 0, obs_summary

    # 2. Verify sealed D154 audit.json (79,849,728 full-pool C++17 checks, 0 diffs) & 25/62 honest gate ledger
    audit_meta = json.loads((D154_DIR / "audit.json").read_text(encoding="utf-8"))
    assert audit_meta["differences"] == 0
    assert audit_meta["sample"] == 79849728 and audit_meta["private_bytes"] == 1920
    assert audit_meta["positions"] == 4229922816 and audit_meta["cross_card_samples"] == 49
    assert audit_meta["fields"] == 56 and audit_meta["worlds"] == 7152

    with (D154_DIR / "score" / "gates.csv").open(encoding="utf-8") as f:
        gates = list(csv.DictReader(f))
    assert len(gates) == 62
    passed = [g for g in gates if g["pass_gate"] == "True"]
    assert len(passed) == 25

    pvp_tuned = [g for g in gates if g["group"] == "battle" and g["field"] == "pvp" and g["name"] == "tuned"]
    assert len(pvp_tuned) == 1 and pvp_tuned[0]["pass_gate"] == "True"

    required_reports = [
        ROOT / "docs" / "META_GENOME_V10_HANDOFF.md",
        D151_DIR / "REPORT.md",
        ROOT / "studies" / "d152_multiroom_pvp_evolution" / "REPORT.md",
        D153_DIR / "REPORT.md",
        D154_DIR / "REPORT.md",
        D154_DIR / "MECHANISM.md",
        D154_DIR / "RECEIPTS.md",
    ]
    for rp in required_reports:
        assert rp.is_file() and rp.stat().st_size > 500, f"Missing or empty report: {rp}"

    return {
        "observer": obs_summary,
        "d154_passed_gates": f"{len(passed)}/{len(gates)}",
        "pvp_vs_tuned_pass": True,
        "d154_spot_positions": audit_meta["sample"],
        "reports_checked": len(required_reports),
    }


def verify_d151_116_unit_suites_and_d154_xor_readout() -> dict:
    """Compile and run D151 116-assertion C++17 unit suite & D154 C++17 world/readout suites."""
    d151_src = D151_DIR / "src"
    d154_src = D154_DIR / "src"
    with tempfile.TemporaryDirectory(prefix="mg10_d151_") as tmp:
        unit_bin = Path(tmp) / "d151_unit"
        world_bin = Path(tmp) / "d154_world"
        xor_bin = Path(tmp) / "d154_xor"
        common_flags = [
            "g++",
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Wno-unknown-pragmas",
            "-Wno-unused-parameter",
        ]
        subprocess.run([*common_flags, f"-I{d151_src}", str(d151_src / "unit.cc"), "-o", str(unit_bin)], check=True)
        subprocess.run([*common_flags, f"-I{d154_src}", str(d154_src / "test154.cc"), "-o", str(world_bin)], check=True)
        subprocess.run([*common_flags, f"-I{d154_src}", str(d154_src / "test_readout.cc"), "-o", str(xor_bin)], check=True)

        unit_proc = subprocess.run([str(unit_bin)], capture_output=True, text=True, check=True)
        unit_lines = [line.strip() for line in unit_proc.stdout.splitlines() if line.strip()]
        assert unit_lines[-1] == "PASS 116", unit_lines[-5:]

        world_proc = subprocess.run([str(world_bin)], capture_output=True, text=True, check=True)
        world_out = world_proc.stdout.strip()
        assert world_out.endswith("pass"), world_out

        xor_proc = subprocess.run([str(xor_bin)], capture_output=True, text=True, check=True)
        xor_out = xor_proc.stdout.strip()
        assert xor_out.startswith("PASS "), xor_out

    return {
        "d151_assertions": 116,
        "d154_world_check": world_out.splitlines()[-1],
        "d154_synthetic_readout": xor_out.splitlines()[-1],
    }


def main() -> None:
    obs = verify_sealed_v10_hashes_observer_and_d154_ledger()
    unit = verify_d151_116_unit_suites_and_d154_xor_readout()
    print("[meta_genome_v10] Release verification PASSED:", json.dumps({**obs, **unit}, ensure_ascii=False))


if __name__ == "__main__":
    main()
