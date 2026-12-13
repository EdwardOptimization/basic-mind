#!/usr/bin/env python3
"""End-to-end verifier for sealed Meta-Genome v4 (D127-D130) zygote multicellularity release artifacts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
OBSERVER_DIR = ROOT / "observer"
D127_SRC = ROOT / "studies" / "d127_zygote_primitives" / "src"
D130_DIR = ROOT / "studies" / "d130_four_layer_pvp_holdout"

EXPECTED_V4_BANK_SHA256 = "8a67982b3c1077ddb3e3511349bde2fa6233c1d5836b40cda260b0d2055cdbfa"
EXPECTED_D130_CONTACT_REPLAY_SHA256 = "9956c73fe13c5ad7a83c26f761ba1c6c66d49d2b5bff8c8705e9e7dacc930d60"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sealed_v4_hashes_observer_and_d130_ledger() -> dict:
    v4_bank = OBSERVER_DIR / "v4.i8"
    files_meta = json.loads((OBSERVER_DIR / "files.json").read_text())

    assert v4_bank.stat().st_size == 16 * 304 == 4864, f"Expected 4864 bytes, got {v4_bank.stat().st_size}"
    assert sha256_file(v4_bank) == EXPECTED_V4_BANK_SHA256 == files_meta["v4.i8"]
    for name, expected_hash in files_meta.items():
        assert sha256_file(OBSERVER_DIR / name) == expected_hash, f"Hash mismatch on {name}"

    # 1. Run zero-dependency C++17 observer replay across all 128 packaged histories (16 seeds, 131,072 ticks x 2,296B)
    proc = subprocess.run(
        [sys.executable, "-I", "-B", str(OBSERVER_DIR / "mg4_shadow.py")],
        cwd=str(OBSERVER_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    obs_summary = json.loads(proc.stdout.strip())
    assert obs_summary["cases"] == 128 and obs_summary["seeds"] == 16, obs_summary
    assert obs_summary["ticks"] == 131072 and obs_summary["differences"] == 0, obs_summary

    # 2. Replay sealed D130 6-player 4-layer ABA focal trace (contact.bin) & verify bit-exact 2,040B pool output SHA256
    with tempfile.TemporaryDirectory(prefix="mg4_d130_") as tmp:
        out_bin = Path(tmp) / "public.bin"
        trace_proc = subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                str(OBSERVER_DIR / "mg4_shadow.py"),
                "--seed",
                "0",
                "--trace",
                str(D130_DIR / "examples" / "contact.bin"),
                "--out",
                str(out_bin),
            ],
            cwd=str(OBSERVER_DIR),
            capture_output=True,
            text=True,
            check=True,
        )
        trace_summary = json.loads(trace_proc.stdout.strip())
        assert sha256_file(out_bin) == EXPECTED_D130_CONTACT_REPLAY_SHA256 == trace_summary["sha256"]

    # 3. Verify sealed D130 dual-GPU 4.22 TB pool check & 18/22 hypothesis verdict ledger
    check_meta = json.loads((D130_DIR / "check.json").read_text())
    verdict_meta = json.loads((D130_DIR / "primary" / "verdict.json").read_text())
    assert check_meta["mismatches"] == 0 and check_meta["blocks"] == 2032
    assert check_meta["ticks"] == 2069889024 and check_meta["memory_bytes"] == 4222573608960
    assert verdict_meta["paired_tests"] == 18 and verdict_meta["total"] == 22
    assert verdict_meta["scaling"] is True and verdict_meta["economy"] is True
    assert verdict_meta["planning"]["solo"]["supported"] is True and verdict_meta["planning"]["pvp"]["supported"] is True
    assert verdict_meta["dual"] is False and verdict_meta["wiring"] == {"solo": False, "pvp": False}

    required_reports = [
        ROOT / "docs" / "META_GENOME_V4_HANDOFF.md",
        ROOT / "studies" / "d127_zygote_primitives" / "REPORT.md",
        ROOT / "studies" / "d128_zygote_pvp_evolution" / "REPORT.md",
        ROOT / "studies" / "d129_calibration_observer" / "REPORT.md",
        ROOT / "studies" / "d130_four_layer_pvp_holdout" / "REPORT.md",
        ROOT / "studies" / "d130_four_layer_pvp_holdout" / "MECHANISM.md",
    ]
    for rp in required_reports:
        assert rp.is_file() and rp.stat().st_size > 500, f"Missing or empty report: {rp}"

    return {
        "observer": obs_summary,
        "d130_trace_mitosis": trace_summary["mitosis"],
        "d130_paired_tests": f"{verdict_meta['paired_tests']}/{verdict_meta['total']}",
        "reports_checked": len(required_reports),
    }


def verify_d127_zygote_22_unit_suites() -> dict:
    """Compile and run D127 C++17 22-suite single-zygote mitosis, yolk, apoptosis & empty-plate test suite."""
    with tempfile.TemporaryDirectory(prefix="mg4_d127_") as tmp:
        bin_path = Path(tmp) / "d127_unit"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Wno-unknown-pragmas",
                str(D127_SRC / "unit.cc"),
                "-o",
                str(bin_path),
            ],
            check=True,
        )
        proc = subprocess.run([str(bin_path)], capture_output=True, text=True, check=True)
        lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        ok_lines = [line for line in lines if line.startswith("ok ")]
        assert len(ok_lines) == 22, f"Expected 22 ok lines, got {len(ok_lines)}: {lines}"
        assert lines[-1] == "bytes 304 2040 40 44", lines[-1]
    return {"d127_ok_suites": len(ok_lines), "layout": lines[-1]}


def main() -> None:
    obs = verify_sealed_v4_hashes_observer_and_d130_ledger()
    unit = verify_d127_zygote_22_unit_suites()
    print("[meta_genome_v4] Release verification PASSED:", json.dumps({**obs, **unit}, ensure_ascii=False))


if __name__ == "__main__":
    main()
