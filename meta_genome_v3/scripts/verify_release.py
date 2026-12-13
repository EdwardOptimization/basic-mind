#!/usr/bin/env python3
"""End-to-end verifier for sealed Meta-Genome v3 (D123-D126) release artifacts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
OBSERVER_DIR = ROOT / "observer"
D123_SRC = ROOT / "studies" / "d123_primitives" / "src"

EXPECTED_V3_ALL_SHA256 = "da92d0b49c2f40cb0c29888635a6fc48a514f6ad95f3e04860a19c8c120dd498"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sealed_v3_hashes_and_observer() -> dict:
    v3_all = OBSERVER_DIR / "v3_all.bin"
    v3_seed0 = OBSERVER_DIR / "v3_seed0.bin"
    selection_meta = json.loads((OBSERVER_DIR / "selection.json").read_text())
    manifest_meta = json.loads((OBSERVER_DIR / "manifest.json").read_text())

    assert v3_all.stat().st_size == 16 * 284 == 4544, f"Expected 4544 bytes, got {v3_all.stat().st_size}"
    assert v3_seed0.stat().st_size == 284, f"Expected 284 bytes, got {v3_seed0.stat().st_size}"
    assert sha256_file(v3_all) == EXPECTED_V3_ALL_SHA256 == selection_meta["main"] == manifest_meta["files"]["v3_all.bin"]
    assert v3_all.read_bytes()[:284] == v3_seed0.read_bytes()

    # Run zero-dependency C++17 dual-state-image observer replay (64,119 action boundaries across 128 histories)
    proc = subprocess.run(
        [sys.executable, "-I", "-B", str(OBSERVER_DIR / "mg3_shadow.py")],
        cwd=str(OBSERVER_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "PASS 16 programs, 128 histories, 64119 action boundaries" in proc.stdout, proc.stdout

    required_reports = [
        ROOT / "docs" / "META_GENOME_V3_HANDOFF.md",
        ROOT / "studies" / "d123_primitives" / "REPORT.md",
        ROOT / "studies" / "d124_pvp_outer_evolution" / "REPORT.md",
        ROOT / "studies" / "d125_calibration_delivery" / "REPORT.md",
        ROOT / "studies" / "d126_six_step_pvp_holdout" / "REPORT.md",
        ROOT / "studies" / "d126_six_step_pvp_holdout" / "MECHANISM.md",
    ]
    for rp in required_reports:
        assert rp.is_file() and rp.stat().st_size > 500, f"Missing or empty report: {rp}"

    return {"observer_stdout": proc.stdout.strip(), "reports_checked": len(required_reports)}


def verify_d123_pvp_apoptosis_and_245k_byte_image_parity() -> dict:
    """Compile and run D123 C++17 16-suite unit test & 245,295 x 964B full snapshot parity check."""
    with tempfile.TemporaryDirectory() as tmp:
        bin_path = Path(tmp) / "d123_unit"
        subprocess.run(
            [
                "g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Wno-unknown-pragmas",
                str(D123_SRC / "unit.cc"), "-o", str(bin_path),
            ],
            check=True,
        )
        proc = subprocess.run([str(bin_path)], capture_output=True, text=True, check=True)
        assert "paired byte images 245295 x 964" in proc.stdout, proc.stdout
        assert "PASS 16" in proc.stdout, proc.stdout
    return {"d123_unit_tail": [line.strip() for line in proc.stdout.splitlines()[-4:] if line.strip()]}


def main() -> None:
    obs = verify_sealed_v3_hashes_and_observer()
    unit = verify_d123_pvp_apoptosis_and_245k_byte_image_parity()
    print("[meta_genome_v3] Release verification PASSED:", json.dumps({**obs, **unit}, ensure_ascii=False))


if __name__ == "__main__":
    main()
