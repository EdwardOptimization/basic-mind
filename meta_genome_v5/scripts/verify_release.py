#!/usr/bin/env python3
"""End-to-end verifier for sealed Meta-Genome v5 (D131-D134) chemical synaptogenesis release artifacts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
OBSERVER_DIR = ROOT / "observer"
D131_DIR = ROOT / "studies" / "d131_synapse_primitives"
D134_DIR = ROOT / "studies" / "d134_five_layer_aliased_holdout"

EXPECTED_V5_BANK_SHA256 = "3e0cedd806f45fd32428a61fbbedcca8607bdf7d54f5dfebe3cfe7690d80d149"
EXPECTED_CASE1_RAW_SHA256 = "52b2eb55ec7cf277bf904bf54053ef6567b305f1a4e8649d0ab507ececbcb178"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sealed_v5_hashes_observer_and_d134_ledger() -> dict:
    v5_bank = OBSERVER_DIR / "v5.i8"
    files_meta = json.loads((OBSERVER_DIR / "files.json").read_text())

    assert v5_bank.stat().st_size == 16 * 384 == 6144, f"Expected 6144 bytes, got {v5_bank.stat().st_size}"
    assert sha256_file(v5_bank) == EXPECTED_V5_BANK_SHA256 == files_meta["v5.i8"]
    for name, expected_hash in files_meta.items():
        assert sha256_file(OBSERVER_DIR / name) == expected_hash, f"Hash mismatch on {name}"

    # 1. Run zero-dependency C++17 observer replay across all 128 packaged histories (16 seeds, 2,912B record parity)
    proc = subprocess.run(
        [sys.executable, "-I", "-B", str(OBSERVER_DIR / "mg5_shadow.py")],
        cwd=str(OBSERVER_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    obs_summary = json.loads(proc.stdout.strip())
    assert obs_summary["cases"] == 128 and obs_summary["seeds"] == 16, obs_summary
    assert obs_summary["differences"] == 0 and obs_summary["connections"] > 0 and obs_summary["multihop"] > 0, obs_summary

    # 2. Replay sealed D134 5-layer specimen (1.bmg5, seed 0) + export full per-tick chemical synapse graph JSONL
    cases_index = json.loads((D134_DIR / "bridge" / "cases" / "index.json").read_text())
    case1_meta = next(item for item in cases_index if item["case"] == 1)
    assert case1_meta["raw"] == EXPECTED_CASE1_RAW_SHA256
    assert sha256_file(D134_DIR / "bridge" / "cases" / "1.bmg5") == case1_meta["sample"]

    with tempfile.TemporaryDirectory(prefix="mg5_d134_") as tmp:
        out_bin = Path(tmp) / "case1.bin"
        graph_jsonl = Path(tmp) / "case1.jsonl"
        trace_proc = subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                str(OBSERVER_DIR / "mg5_shadow.py"),
                "--seed",
                "0",
                "--trace",
                str(D134_DIR / "bridge" / "cases" / "1.bmg5"),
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
        trace_summary = json.loads(trace_proc.stdout.strip())
        assert sha256_file(out_bin) == EXPECTED_CASE1_RAW_SHA256 == trace_summary["sha256"]
        graph_lines = graph_jsonl.read_text(encoding="utf-8").splitlines()
        assert len(graph_lines) == 3584 == trace_summary["ticks"]
        last_frame = json.loads(graph_lines[-1])
        assert len(last_frame["nodes"]) == trace_summary["cells"] > 1
        assert len(last_frame["edges"]) == trace_summary["edges"] > 0

    # 3. Verify sealed D134 7.62 TB dual-host closure & 23/30 hypothesis verdict ledger
    closure_meta = json.loads((D134_DIR / "closure.json").read_text())
    verdict_meta = json.loads((D134_DIR / "score" / "verdict.json").read_text())
    assert closure_meta["action_comparison"]["errors"] == 0
    assert closure_meta["checked_at_each_host"]["private_u8"] == 7618399567872
    assert verdict_meta["passed"] == 23 and verdict_meta["total"] == 30
    assert verdict_meta["alias"] == 2 and verdict_meta["edge"] == 2 and verdict_meta["scaling"] == 2
    assert verdict_meta["dual"] is False and verdict_meta["shrink"] is False

    required_reports = [
        ROOT / "docs" / "META_GENOME_V5_HANDOFF.md",
        D131_DIR / "REPORT.md",
        ROOT / "studies" / "d132_synapse_pvp_evolution" / "REPORT.md",
        ROOT / "studies" / "d133_calibration_observer" / "REPORT.md",
        D134_DIR / "REPORT.md",
        D134_DIR / "MECHANISM.md",
    ]
    for rp in required_reports:
        assert rp.is_file() and rp.stat().st_size > 500, f"Missing or empty report: {rp}"

    return {
        "observer": obs_summary,
        "d134_case1_connections": trace_summary["connections"],
        "d134_case1_multihop": trace_summary["multihop"],
        "d134_passed_gates": f"{verdict_meta['passed']}/{verdict_meta['total']}",
        "reports_checked": len(required_reports),
    }


def verify_d131_synapse_31_unit_suites_and_148k_paired_stress() -> dict:
    """Compile and run D131 C++17 31-suite chemical-synapse unit tests & 148,180-tick dual-host stress test."""
    src_dir = D131_DIR / "src"
    with tempfile.TemporaryDirectory(prefix="mg5_d131_") as tmp:
        unit_bin = Path(tmp) / "d131_unit"
        paired_bin = Path(tmp) / "d131_paired"
        common_flags = ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Wno-unknown-pragmas", f"-I{src_dir}"]
        subprocess.run([*common_flags, str(src_dir / "unit.cc"), "-o", str(unit_bin)], check=True)
        subprocess.run([*common_flags, str(D131_DIR / "paired131.cc"), "-o", str(paired_bin)], check=True)

        unit_proc = subprocess.run([str(unit_bin)], capture_output=True, text=True, check=True)
        unit_lines = [line.strip() for line in unit_proc.stdout.splitlines() if line.strip()]
        ok_lines = [line for line in unit_lines if line.startswith("ok ")]
        assert len(ok_lines) == 31 and unit_lines[-1] == "PASS 31", unit_lines[-3:]

        paired_proc = subprocess.run([str(paired_bin)], capture_output=True, text=True, check=True)
        paired_out = paired_proc.stdout.strip()
        assert "hosts crossed, exact ticks 148180, deaths 1024" in paired_out, paired_out

    return {"d131_ok_suites": len(ok_lines), "paired_stress": paired_out}


def main() -> None:
    obs = verify_sealed_v5_hashes_observer_and_d134_ledger()
    unit = verify_d131_synapse_31_unit_suites_and_148k_paired_stress()
    print("[meta_genome_v5] Release verification PASSED:", json.dumps({**obs, **unit}, ensure_ascii=False))


if __name__ == "__main__":
    main()
