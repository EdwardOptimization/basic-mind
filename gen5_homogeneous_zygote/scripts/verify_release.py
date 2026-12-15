#!/usr/bin/env python3
"""
End-to-end isolated verification suite for `gen5_homogeneous_zygote`
(V5 · Phase 8B: 16-Byte Homogeneous Single-Zygote Meta-Operator Across Heterogeneous Bodies & Honest Falsification).

Verifies 5 release invariants via live execution (ZERO external parent-repo imports):
  1. Zero external Python import leaks & exact FROZEN.json SHA-256 pins across all 40 packaged
     source/input/island files (`G.bin` = 16 B `03c508e740aaa65c0ffe4416cb7f61ba`,
     `Unicell.bin` = 16 B, `PRIMARY_STARTED.json` pre-registration seal, 1,792 disjoint world IDs > 50,000,000).
  2. Full Dual-GPU (`RTX 5080` + `A100 80GB`) evolutionary pedigree & overlap replay (`12,582,912`
     scored births across 8 islands x 2 lines x 128 gens, `256` overlapping generations / `1,572,864`
     births at `0` disagreements, and exact runoff reconstruction).
  3. Live C++17 (`g++ -std=c++17`) compilation & execution of:
     - `unit.cpp` (1-cell unlabeled zygote birth, 100% state clearing, 24-mount x 288-step signed
       channel-permutation equivariance, mitosis/apoptosis/pruning/recurrent wiring, clamps, absorbing death);
     - `latency.cpp` (1-thread CPU activation + feedback p95 < 1.5 ms across 16->3, 14->2, 19->4, and
       full 8-cell 296-bundle worst-case graph);
     - `apparatus.cpp` (live MuJoCo 4.0 3D revolute gravity/Coriolis arm H1 + underactuated planar tool H2
       + non-spatial delayed MIMO H3 reachability & overload physics across 3 x 64 fixtures).
  4. Shard-free `test_phase8b_audit.py` pytest verification (`test_overlap_and_surplus` &
     `test_separate_input_reversal_bench`).
  5. Honest scientific & diagnostic ledger verification (`criterion_7_2 == False`, `0/3` sample-halving,
     `8/39` Holm rejections, `6/6` constant-direction vs `0/6` changing-input socket calibration,
     `233/256` H1 unlocks -> `231` post-goal shatters with `0.256 -> 0.517` command surge,
     `0` main divisions across `856,403` checks `P <= -55`, and `3` independent 16-worker PIDs
     matching `95,158,272`-byte `panel.bin` SHA-256 with `0` byte differences).
"""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "homogeneous_zygote_v5" / "phase8b"
RES = ROOT / "results" / "homogeneous_zygote_v5" / "phase8b"

EXPECTED_G_HEX = "03c508e740aaa65c0ffe4416cb7f61ba"
EXPECTED_G_SHA256 = "cb3415897350a22366d0713efa60fbafb50a225456c2b3be7eee8cc81914fe41"
EXPECTED_UNICELL_SHA256 = "650693ecfa6d0f5a4ab29cadb90c342d883813c4875f72957ab5219b72311d35"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_1_no_external_imports_and_frozen_pins() -> dict:
    forbidden = {
        "lifelong_plasticity",
        "embodied_plasticity_v2",
        "developmental_plasticity_v3",
        "native_embodied_brain_v4",
        "fast_track",
    }
    py_files = sorted(SRC.rglob("*.py"))
    for pf in py_files:
        tree = ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    assert a.name.split(".")[0] not in forbidden, f"External import leak in {pf}: {a.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"External import leak in {pf}: {node.module}"

    frozen = json.loads((RES / "FROZEN.json").read_text(encoding="utf-8"))
    started = json.loads((RES / "PRIMARY_STARTED.json").read_text(encoding="utf-8"))
    assert started["seal"] == sha256_file(RES / "FROZEN.json")

    checked = 0
    for rel_key, expected_sha in frozen["inputs"].items():
        if rel_key.endswith("upstream.before.json"):
            continue
        target = ROOT / rel_key
        assert target.is_file(), f"Missing pinned input file: {rel_key}"
        assert sha256_file(target) == expected_sha, f"SHA-256 mismatch on {rel_key}"
        checked += 1
    assert checked == 40

    g_bytes = (RES / "selection" / "G.bin").read_bytes()
    assert len(g_bytes) == 16 and g_bytes.hex() == EXPECTED_G_HEX
    assert sha256_file(RES / "selection" / "G.bin") == EXPECTED_G_SHA256
    assert sha256_file(RES / "selection" / "Unicell.bin") == EXPECTED_UNICELL_SHA256

    worlds = json.loads((RES / "worlds.json").read_text(encoding="utf-8"))
    ids = sum(worlds.values(), [])
    assert len(ids) == len(set(ids)) == 7 * 256 and min(ids) > 50_000_000

    doc = ROOT / "docs" / "V5_PHASE8B_HANDOFF.md"
    assert doc.is_file() and doc.stat().st_size > 5000

    return {"checked_py_files": len(py_files), "pinned_inputs_verified": checked, "g_bytes": 16}


def check_2_dual_gpu_pedigree_and_overlap_replay() -> dict:
    sys.path.insert(0, str(SRC))
    try:
        import pedigree
    finally:
        sys.path.pop(0)

    books, overlap_sec = pedigree.read_files()
    assert len(books) == 8 and overlap_sec > 15.0
    short, idx = pedigree.ancestry(books)
    genomes_meta = json.loads((RES / "selection" / "GENOMES.json").read_text(encoding="utf-8"))
    assert genomes_meta["selection_births"] == 12_582_912
    assert genomes_meta["overlap_births"] == 1_572_864
    assert genomes_meta["overlap_generations"] == 256

    for u, name in enumerate(("G.bin", "Unicell.bin")):
        scores = [row[0] for row in genomes_meta["runoff_ledger"][u]]
        best = scores.index(max(scores))
        assert short[u, best].tobytes() == (RES / "selection" / name).read_bytes()
        assert genomes_meta["winners"][name]["row"] == int(idx[u, best])
        assert genomes_meta["winners"][name]["site"] == best // 4

    return {
        "selection_births": genomes_meta["selection_births"],
        "overlap_births": genomes_meta["overlap_births"],
        "overlap_generations": genomes_meta["overlap_generations"],
        "g_runoff_sum_R": genomes_meta["winners"]["G.bin"]["sum_R"],
    }


def check_3_live_cpp17_kernel_latency_and_mujoco_apparatus() -> dict:
    mj_dir = Path(mujoco.__file__).resolve().parent
    mj_libs = sorted(mj_dir.glob("libmujoco.so*"))
    assert mj_libs, f"libmujoco.so not found in {mj_dir}"
    mj_lib = mj_libs[0]
    g_path = str(RES / "selection" / "G.bin")

    with tempfile.TemporaryDirectory(prefix="gen5_cpp_") as tmp:
        tmp_dir = Path(tmp)

        # 1. Pure C++17 homogeneous zygote & signed channel-permutation equivariance unit test
        unit_bin = tmp_dir / "unit"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-fno-fast-math",
                "-Wall",
                "-Wextra",
                "-I",
                str(SRC),
                str(SRC / "unit.cpp"),
                "-o",
                str(unit_bin),
            ],
            check=True,
        )
        unit_out = subprocess.check_output([str(unit_bin), g_path], text=True).strip()
        assert "signed equivariance, 24 mounts x 288, DNA=16" in unit_out

        # 2. Single-thread CPU latency gate (< 1,500 us across H1/H2/H3 & full 8-cell 296-bundle graph)
        lat_bin = tmp_dir / "latency"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-fno-fast-math",
                "-Wall",
                "-Wextra",
                "-I",
                str(SRC),
                str(SRC / "latency.cpp"),
                "-o",
                str(lat_bin),
            ],
            check=True,
        )
        lat_lines = subprocess.check_output([str(lat_bin), g_path], text=True).strip().splitlines()
        assert len(lat_lines) == 4
        p95_us = [float(ln.split()[4]) for ln in lat_lines]
        assert all(v < 1500.0 for v in p95_us), f"Latency gate exceeded: {p95_us}"

        # 3. Live MuJoCo 4.0 H1/H2 + delayed MIMO H3 apparatus reachability & overload physics check
        app_bin = tmp_dir / "apparatus"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-fno-fast-math",
                "-Wall",
                "-Wextra",
                "-Wno-deprecated-declarations",
                "-I",
                str(mj_dir / "include"),
                "-I",
                str(SRC),
                str(SRC / "apparatus.cpp"),
                f"-Wl,-rpath,{mj_dir}",
                str(mj_lib),
                "-lcrypto",
                "-o",
                str(app_bin),
            ],
            check=True,
        )
        app_out = subprocess.check_output([str(app_bin)], text=True).strip()
        assert app_out.count("goal_zero_input=0") == 3
        assert "gravity=64 coupling=64" in app_out

    return {"unit_ok": True, "p95_us": [round(x, 3) for x in p95_us], "mujoco_apparatus_ok": True}


def check_4_shard_free_audit_pytests() -> dict:
    env = os.environ.copy()
    env.update(
        PYTHONPATH=str(SRC),
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    with tempfile.TemporaryDirectory(prefix="gen5_pytest_") as tmp:
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "pytest",
                "-q",
                "-o",
                f"cache_dir={tmp}/p8b",
                "-k",
                "test_overlap_and_surplus or test_separate_input_reversal_bench",
                str(SRC / "tests" / "test_phase8b_audit.py"),
            ],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        tail = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()][-1]
    return {"pytest_audit": tail}


def check_5_honest_falsification_and_replay_ledger() -> dict:
    decision = json.loads((RES / "score" / "decision.json").read_text(encoding="utf-8"))
    assert decision["criterion_7_2"] is False
    assert decision["halving_domains"] == []
    assert decision["any_main_division"] is False
    assert decision["active_adult_synapse_bytes_100x"] is True
    assert decision["adult_dynamic_scalars_100x"] is False
    assert decision["calibrated_sockets"] is True
    assert decision["family_size"] == 39 and decision["paired_rejections"] == 8
    assert decision["evaluated_steps"] == 7_157_461
    assert decision["substeps_mujoco"] == 14_348_908

    with (RES / "score" / "holm.csv").open(encoding="utf-8") as f:
        holm_rows = list(csv.DictReader(f))
    assert len(holm_rows) == 39
    assert sum(r["significant"] == "True" for r in holm_rows) == 8

    with (RES / "score" / "outcomes.csv").open(encoding="utf-8") as f:
        outcomes = {(r["domain"], r["arm"]): r for r in csv.DictReader(f)}
    h1_main = outcomes[("H1", "Evolved-G")]
    assert int(h1_main["ever"]) == 233 and int(h1_main["broken_after_pass"]) == 231
    assert int(h1_main["passed_rounds"]) == 925 and int(h1_main["broke"]) == 254
    assert int(outcomes[("H2", "Evolved-G")]["passed_rounds"]) == 103
    assert int(outcomes[("H3", "Evolved-G")]["passed_rounds"]) == 323

    # Verify fixed-direction socket calibration (6/6) vs input-reversing challenge (0/6)
    with (RES / "score" / "sockets.csv").open(encoding="utf-8") as f:
        sock_rows = list(csv.DictReader(f))
    assert len(sock_rows) == 6 and all(r["passed"] == "True" for r in sock_rows)
    with (RES / "diagnostic" / "directions.csv").open(encoding="utf-8") as f:
        dir_rows = list(csv.DictReader(f))
    assert len(dir_rows) == 6 and all(r["consistent"] == "False" for r in dir_rows)

    # Verify post-goal command surge & 856,403 non-dividing opportunities (P <= -55)
    telem = json.loads((RES / "diagnostic" / "telemetry.json").read_text(encoding="utf-8"))
    h1_tel = telem["domains"]["H1"]
    assert h1_tel["peak_pressure"] == -55 and h1_tel["positive_ticks"] == 0
    assert 0.25 < h1_tel["before_or_at_first_hit"]["mean_abs"] < 0.26
    assert 0.51 < h1_tel["strictly_after_first_hit"]["mean_abs"] < 0.52
    elig_sum = sum(telem["domains"][d]["eligible_ticks"] for d in ("H1", "H2", "H3"))
    assert elig_sum == 856_403

    # Verify 3 independent 16-worker process receipts share bit-exact panel.bin & socket.csv SHA-256
    receipts = [
        json.loads((RES / "assay" / f"{tag}.json").read_text(encoding="utf-8"))
        for tag in ("primary", "replay1", "replay2")
    ]
    assert len({doc["runs"][0]["pid"] for doc in receipts}) == 3
    for doc in receipts:
        assert doc["workers"] == 16
        assert doc["records"] == receipts[0]["records"]
        assert doc["records"]["panel.bin"]["bytes"] == 95_158_272
        assert doc["records"]["panel.bin"]["sha256"] == telem["panel_sha256"]
        assert doc["records"]["socket.csv"]["sha256"] == sha256_file(RES / "assay" / "socket.csv")

    return {
        "criterion_7_2": False,
        "holm_passed": "8/39",
        "h1_ever_unlocked_vs_broken": "233/256 -> 231 broken",
        "socket_fixed_vs_changing": "6/6 vs 0/6",
        "division_checks_all_negative": elig_sum,
        "three_independent_16worker_replays_zero_diff": True,
    }


def check_6_phase8b2_continuous_2d_sensory_closure_and_shortcut_audit() -> dict:
    src2 = ROOT / "homogeneous_zygote_v5" / "phase8b2"
    res2 = ROOT / "results" / "homogeneous_zygote_v5" / "phase8b2"

    # 1. Zero external imports & FROZEN.json pins on all packaged phase8b2 files
    forbidden = {
        "lifelong_plasticity",
        "embodied_plasticity_v2",
        "developmental_plasticity_v3",
        "native_embodied_brain_v4",
        "fast_track",
    }
    py_files = sorted(src2.rglob("*.py"))
    for pf in py_files:
        tree = ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    assert a.name.split(".")[0] not in forbidden, f"External import leak in {pf}: {a.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"External import leak in {pf}: {node.module}"

    frozen = json.loads((res2 / "FROZEN.json").read_text(encoding="utf-8"))
    started = json.loads((res2 / "PRIMARY_STARTED.json").read_text(encoding="utf-8"))
    assert started["frozen"] == sha256_file(res2 / "FROZEN.json")

    pinned_checked = 0
    for rel_key, expected_sha in frozen["sha256"].items():
        if rel_key.endswith(("upstream.before.json", "sanity_0.npy")) or "/island_" in rel_key:
            continue
        target = ROOT / rel_key
        assert target.is_file(), f"Missing phase8b2 pinned file: {rel_key}"
        assert sha256_file(target) == expected_sha, f"SHA-256 mismatch on {rel_key}"
        pinned_checked += 1
    assert pinned_checked == 31

    dna_b = res2 / "selection" / "DNA_B.bin"
    dna_u = res2 / "selection" / "DNA_Unicell.bin"
    assert dna_b.stat().st_size == 80 and dna_u.stat().st_size == 80

    # 2. Dual-GPU overlap & 37.75M-birth provenance check
    loc_rec = json.loads((res2 / "selection" / "local" / "receipt.json").read_text(encoding="utf-8"))
    cld_rec = json.loads((res2 / "selection" / "cloud" / "receipt.json").read_text(encoding="utf-8"))
    assert loc_rec["sites"] == [0, 1, 2, 3, 4] and cld_rec["sites"] == [4, 5, 6, 7]
    assert loc_rec["probe"]["pool_sha256"] == cld_rec["probe"]["pool_sha256"]
    overlap_s = min(loc_rec["utc_end"], cld_rec["utc_end"]) - max(loc_rec["utc_start"], cld_rec["utc_start"])
    assert overlap_s > 60.0
    genomes_meta = json.loads((res2 / "selection" / "GENOMES.json").read_text(encoding="utf-8"))
    assert genomes_meta["selection_births"] == 37_748_736
    assert genomes_meta["overlap_generations"] == 384

    # 3. Live C++17 compilation & execution of phase8b2 unit.cpp and latency.cpp (< 1,500,000 ns)
    with tempfile.TemporaryDirectory(prefix="gen5_8b2_cpp_") as tmp:
        tmp_dir = Path(tmp)
        unit_bin = tmp_dir / "unit8b2"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-fno-fast-math",
                "-Wall",
                "-Wextra",
                "-I",
                str(src2),
                str(src2 / "unit.cpp"),
                "-o",
                str(unit_bin),
            ],
            check=True,
        )
        unit_out = subprocess.check_output([str(unit_bin)], text=True).strip()
        assert "admissible range, structural, socket, contact, occlusion and accounting checks passed" in unit_out

        lat_bin = tmp_dir / "lat8b2"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-fno-fast-math",
                "-Wall",
                "-Wextra",
                "-I",
                str(src2),
                str(src2 / "latency.cpp"),
                "-o",
                str(lat_bin),
            ],
            check=True,
        )
        lat_lines = subprocess.check_output([str(lat_bin), str(dna_b)], text=True).strip().splitlines()
        assert len(lat_lines) == 2
        p95_ns = [int(ln.split()[4]) for ln in lat_lines]
        assert all(ns < 1_500_000 for ns in p95_ns), f"Latency gate exceeded: {p95_ns}"

    # 4. Verify 13/29 Holm family (4/4 live sensing + 3/3 mobile tracking + 0/8 multicell + 0/6 capacity) & 3x replay parity
    verdict = json.loads((res2 / "verdict.json").read_text(encoding="utf-8"))
    assert verdict["family"] == 29 and verdict["holm_passed"] == 13
    assert verdict["by_question"]["live_sensing"]["passed"] == 4
    assert verdict["by_question"]["mobile_tracking"]["passed"] == 3
    assert verdict["by_question"]["plasticity_and_random"]["passed"] == 4
    assert verdict["by_question"]["multicell"]["passed"] == 0
    assert verdict["by_question"]["capacity"]["passed"] == 0
    assert verdict["expanded_blind_strict_zero"] is False

    rep_aud = json.loads((res2 / "replay_audit.json").read_text(encoding="utf-8"))
    assert rep_aud["different_bytes"] == 0 and rep_aud["lives"] == 29_184
    recs = [json.loads((res2 / f"{k}.json").read_text(encoding="utf-8")) for k in ("primary", "replay1", "replay2")]
    assert len({r["pid"] for r in recs}) == 3
    assert all(r["tape"] == rep_aud["ledger"] for r in recs)
    assert all(r["trajectory_sha256"] == rep_aud["trajectory_sha256"] for r in recs)

    doc2 = ROOT / "docs" / "V5_PHASE8B2_HANDOFF.md"
    assert doc2.is_file() and doc2.stat().st_size > 5000

    return {
        "pinned_verified": pinned_checked,
        "selection_births": 37_748_736,
        "holm_passed": "13/29 (4/4 live sensing, 3/3 mobile tracking, 0/8 multicell)",
        "p95_ns": p95_ns,
        "replay_different_bytes": 0,
    }


def main() -> None:
    c1 = check_1_no_external_imports_and_frozen_pins()
    c2 = check_2_dual_gpu_pedigree_and_overlap_replay()
    c3 = check_3_live_cpp17_kernel_latency_and_mujoco_apparatus()
    c4 = check_4_shard_free_audit_pytests()
    c5 = check_5_honest_falsification_and_replay_ledger()
    c6 = check_6_phase8b2_continuous_2d_sensory_closure_and_shortcut_audit()
    summary = {"pins": c1, "pedigree": c2, "live_cpp_mujoco": c3, "pytests": c4, "ledger": c5, "phase8b2": c6}
    print("[gen5_homogeneous_zygote] Release verification PASSED:", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
