#!/usr/bin/env python3
"""End-to-end verifier for sealed Meta-Genome v2 (D119-D122) release artifacts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
OBSERVER_DIR = ROOT / "observer"
D119_SRC = ROOT / "studies" / "d119_primitives" / "src"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_sealed_v2_hashes_and_observer() -> dict:
    v2_all = (OBSERVER_DIR / "v2_all.bin").read_bytes()
    v2_seed0 = (OBSERVER_DIR / "v2_seed0.bin").read_bytes()
    release_meta = json.loads((OBSERVER_DIR / "release.json").read_text())

    assert len(v2_all) == 16 * 304 == 4864, f"Expected 4864 bytes, got {len(v2_all)}"
    assert len(v2_seed0) == 304, f"Expected 304 bytes, got {len(v2_seed0)}"
    assert v2_all[:304] == v2_seed0

    candidates = release_meta["candidate"]
    assert len(candidates) == 16
    for idx, expected_sha in enumerate(candidates):
        gene_slice = v2_all[idx * 304 : (idx + 1) * 304]
        assert sha256_bytes(gene_slice) == expected_sha, f"Lineage {idx} SHA-256 mismatch"

    # Run zero-dependency dual-interpreter C++17 observer replay (36,864 ticks across 16 seeds + death/mismatch guards)
    proc = subprocess.run(
        [sys.executable, "-B", str(OBSERVER_DIR / "mg2_shadow.py")],
        cwd=str(OBSERVER_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "PASS replay, reset, mismatch, omission, zero and death 36864 ticks 16 seeds" in proc.stdout, proc.stdout

    required_reports = [
        ROOT / "docs" / "META_GENOME_V2_HANDOFF.md",
        ROOT / "studies" / "d119_primitives" / "REPORT.md",
        ROOT / "studies" / "d120_outer_evolution" / "REPORT.md",
        ROOT / "studies" / "d121_calibration_delivery" / "REPORT.md",
        ROOT / "studies" / "d122_four_step_relay_holdout" / "REPORT.md",
        ROOT / "studies" / "d122_four_step_relay_holdout" / "MECHANISM.md",
    ]
    for rp in required_reports:
        assert rp.is_file() and rp.stat().st_size > 500, f"Missing or empty report: {rp}"

    return {"observer_stdout": proc.stdout.strip(), "lineages_verified": 16, "reports_checked": len(required_reports)}


def verify_d119_cpp_register_and_death_primitives() -> dict:
    """Compile and run D119 C++17 primitive & 98,304-action scalar witness register parity suite."""
    with tempfile.TemporaryDirectory() as tmp:
        bin_path = Path(tmp) / "d119_tests"
        subprocess.run(
            [
                "g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Wno-unknown-pragmas",
                str(D119_SRC / "tests.cc"), "-o", str(bin_path),
            ],
            check=True,
        )
        proc = subprocess.run([str(bin_path)], capture_output=True, text=True, check=True)
        assert "sizeof Brain 964 Gene 304 Pool payload 464" in proc.stdout, proc.stdout
        assert "synthetic scalar parity 98304 moves" in proc.stdout, proc.stdout
    return {"d119_primitive_tests": [line.strip() for line in proc.stdout.splitlines() if line.strip()]}


def main() -> None:
    obs = verify_sealed_v2_hashes_and_observer()
    prim = verify_d119_cpp_register_and_death_primitives()
    print("[meta_genome_v2] Release verification PASSED:", json.dumps({**obs, **prim}, ensure_ascii=False))


if __name__ == "__main__":
    main()
