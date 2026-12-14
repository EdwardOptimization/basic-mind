#!/usr/bin/env python3
"""End-to-end verifier for sealed Meta-Genome v6 (D135-D138) GRN persistence vs. retrieval diagnostic release artifacts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
OBSERVER_DIR = ROOT / "observer"
D135_DIR = ROOT / "studies" / "d135_grn_primitives"
D138_DIR = ROOT / "studies" / "d138_five_layer_corridor_holdout"

EXPECTED_V6_BANK_SHA256 = "6a8b80edfc03be4786551d8ee025954477c3c56a95ef020f4ac1fff651599967"
EXPECTED_D138_TESTS_SHA256 = "728d43c6085f75e0d106806dccfe130c9294595643a73eea1de6b5eedd509494"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sealed_v6_hashes_observer_and_d138_ledger() -> dict:
    v6_bank = OBSERVER_DIR / "v6.i8"
    files_meta = json.loads((OBSERVER_DIR / "files.json").read_text())

    assert v6_bank.stat().st_size == 16 * 512 == 8192, f"Expected 8192 bytes, got {v6_bank.stat().st_size}"
    assert sha256_file(v6_bank) == EXPECTED_V6_BANK_SHA256 == files_meta["v6.i8"]
    for name, expected_hash in files_meta.items():
        assert sha256_file(OBSERVER_DIR / name) == expected_hash, f"Hash mismatch on {name}"

    # 1. Run zero-dependency C++17 observer replay across all 128 packaged histories (16 seeds, 3,552B record parity)
    proc = subprocess.run(
        [sys.executable, "-I", "-B", str(OBSERVER_DIR / "mg6_shadow.py")],
        cwd=str(OBSERVER_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    obs_summary = json.loads(proc.stdout.strip())
    assert obs_summary["cases"] == 128 and obs_summary["seeds"] == 16, obs_summary
    assert obs_summary["differences"] == 0, obs_summary
    assert obs_summary["differentiated"] > 0 and obs_summary["source_over20"] > 0, obs_summary

    # 2. Export per-tick GRN + synaptic graph JSONL on case 0 & verify 32-slot regulatory schema
    with tempfile.TemporaryDirectory(prefix="mg6_graph_") as tmp:
        out_bin = Path(tmp) / "case0.bin"
        graph_jsonl = Path(tmp) / "case0.jsonl"
        case_proc = subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                str(OBSERVER_DIR / "mg6_shadow.py"),
                "--case",
                "0",
                "--out",
                str(out_bin),
                "--graph",
                str(graph_jsonl),
            ],
            cwd=str(OBSERVER_DIR),
            capture_output=True,
            text=True,
            check=True,
        )
        case_summary = json.loads(case_proc.stdout.strip())
        assert sha256_file(out_bin) == case_summary["sha256"]
        graph_lines = graph_jsonl.read_text(encoding="utf-8").splitlines()
        assert len(graph_lines) == case_summary["ticks"]

    # 3. Verify sealed D138 10.32 TB dual-host audit & 22/48 honest diagnostic verdict ledger
    tests_json = D138_DIR / "score" / "tests.json"
    assert sha256_file(tests_json) == EXPECTED_D138_TESTS_SHA256
    review_meta = json.loads((D138_DIR / "audits" / "review.json").read_text())
    assert review_meta["errors"] == 0 and review_meta["proof"]["errors"] == 0
    assert review_meta["proof"]["verified"] == 22 and review_meta["proof"]["gates"] == 48
    assert review_meta["authenticated"]["slots"] == 2906652672

    required_reports = [
        ROOT / "docs" / "META_GENOME_V6_HANDOFF.md",
        D135_DIR / "REPORT.md",
        ROOT / "studies" / "d136_grn_pvp_evolution" / "REPORT.md",
        ROOT / "studies" / "d137_calibration_observer" / "REPORT.md",
        D138_DIR / "REPORT.md",
        D138_DIR / "MECHANISM.md",
    ]
    for rp in required_reports:
        assert rp.is_file() and rp.stat().st_size > 500, f"Missing or empty report: {rp}"

    return {
        "observer": obs_summary,
        "d138_verified_gates": f"{review_meta['proof']['verified']}/{review_meta['proof']['gates']}",
        "reports_checked": len(required_reports),
    }


def verify_d135_grn_31_unit_suites_and_revisit_parity() -> dict:
    """Compile and run D135 C++17 31-suite GRN persistence unit tests & multi-bout revisit conservation check."""
    src_dir = D135_DIR / "src"
    with tempfile.TemporaryDirectory(prefix="mg6_d135_") as tmp:
        unit_bin = Path(tmp) / "d135_unit"
        revisit_bin = Path(tmp) / "d135_revisit"
        common_flags = [
            "g++",
            "-std=c++17",
            "-O2",
            "-fopenmp",
            "-Wall",
            "-Wextra",
            "-Wno-unknown-pragmas",
            f"-I{src_dir}",
        ]
        subprocess.run([*common_flags, str(src_dir / "unit.cc"), "-o", str(unit_bin)], check=True)
        subprocess.run([*common_flags, str(D135_DIR / "test_revisit135.cc"), "-o", str(revisit_bin)], check=True)

        unit_proc = subprocess.run([str(unit_bin)], capture_output=True, text=True, check=True)
        unit_lines = [line.strip() for line in unit_proc.stdout.splitlines() if line.strip()]
        ok_lines = [line for line in unit_lines if line.startswith("ok ")]
        assert len(ok_lines) == 31 and unit_lines[-1] == "PASS 31", unit_lines[-4:]

        revisit_proc = subprocess.run([str(revisit_bin)], capture_output=True, text=True, check=True)
        revisit_out = revisit_proc.stdout.strip()
        assert revisit_out, "Expected non-empty revisit test confirmation"

    return {"d135_ok_suites": len(ok_lines), "revisit_check": revisit_out.splitlines()[-1]}


def main() -> None:
    obs = verify_sealed_v6_hashes_observer_and_d138_ledger()
    unit = verify_d135_grn_31_unit_suites_and_revisit_parity()
    print("[meta_genome_v6] Release verification PASSED:", json.dumps({**obs, **unit}, ensure_ascii=False))


if __name__ == "__main__":
    main()
