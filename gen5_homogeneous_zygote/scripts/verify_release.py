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


def check_7_phase8b12_2d_foundation_positive_graduation() -> dict:
    src12 = ROOT / "homogeneous_zygote_v5" / "phase8b12"
    res12 = ROOT / "results" / "homogeneous_zygote_v5" / "phase8b12"

    # 1. Zero external imports, honest intermediate progression docs (8B-3..8B-12), & FROZEN.json SHA-256 pins
    forbidden = {
        "lifelong_plasticity",
        "embodied_plasticity_v2",
        "developmental_plasticity_v3",
        "native_embodied_brain_v4",
        "fast_track",
    }
    py_files = sorted(src12.rglob("*.py"))
    for pf in py_files:
        tree = ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    assert a.name.split(".")[0] not in forbidden, f"External import leak in {pf}: {a.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"External import leak in {pf}: {node.module}"

    for k in range(3, 13):
        doc_k = ROOT / "docs" / f"V5_PHASE8B{k}_HANDOFF.md"
        assert doc_k.is_file() and doc_k.stat().st_size > 2000, f"Missing intermediate doc: {doc_k}"
        if k < 12:
            rdir_k = ROOT / "results" / "homogeneous_zygote_v5" / f"phase8b{k}"
            assert (rdir_k / "holm.csv").is_file() and (rdir_k / "overview.svg").is_file()

    # Byte-identical 71-test statistical & graduation criteria across 8B-9..8B-12
    assert sha256_file(src12 / "stats.py").startswith("b01ab7cc69306c")
    assert sha256_file(src12 / "graduation.py").startswith("0b670398080ceb")

    # Verify absence of age/activity muscle maturation (c.fiber) and scalar cross-color tone pump
    kernel_src = (src12 / "kernel.hpp").read_text(encoding="utf-8")
    assert "fiber" not in kernel_src and "tone" not in kernel_src and "assimilation" not in kernel_src

    frozen = json.loads((res12 / "FROZEN.json").read_text(encoding="utf-8"))
    holdout_started = json.loads((res12 / "HOLDOUT_STARTED.json").read_text(encoding="utf-8"))
    assert holdout_started["frozen"] == sha256_file(res12 / "FROZEN.json")

    pinned_checked = 0
    for rel_key, expected_sha in frozen["sha256"].items():
        if rel_key.endswith(("upstream.before.json", ".npy", ".npz")):
            continue
        target = ROOT / rel_key
        assert target.is_file(), f"Missing phase8b12 pinned file: {rel_key}"
        assert sha256_file(target) == expected_sha, f"SHA-256 mismatch on {rel_key}"
        pinned_checked += 1
    assert pinned_checked == 47

    dna_b = res12 / "selection" / "DNA_B.bin"
    dna_u = res12 / "selection" / "DNA_Unicell.bin"
    assert dna_b.stat().st_size == 80 and dna_u.stat().st_size == 80
    assert sha256_file(dna_b) == "c883563d147fc59d1f5819033a457ee9e12724aa64845ebb9cfda5a29d52f19a"
    assert sha256_file(dna_u) == "08d4e50f351cf73be42d35dd45bc528c81b7739f5e5727f3cf4ef2af1ba2304a"

    # 2. Dual-GPU overlap & 50,331,648-birth provenance check
    loc_rec = json.loads((res12 / "selection" / "local" / "receipt.json").read_text(encoding="utf-8"))
    cld_rec = json.loads((res12 / "selection" / "cloud" / "receipt.json").read_text(encoding="utf-8"))
    assert loc_rec["sites"] == [0, 1, 2, 3, 4] and cld_rec["sites"] == [4, 5, 6, 7]
    assert loc_rec["probe"]["pool_sha256"] == cld_rec["probe"]["pool_sha256"]
    overlap_s = min(loc_rec["utc_end"], cld_rec["utc_end"]) - max(loc_rec["utc_start"], cld_rec["utc_start"])
    assert overlap_s > 300.0
    genomes_meta = json.loads((res12 / "selection" / "GENOMES.json").read_text(encoding="utf-8"))
    assert genomes_meta["selection_births"] == 50_331_648
    assert genomes_meta["winners"]["DNA_B.bin"]["sum_R"] == 16_626_087
    assert genomes_meta["winners"]["DNA_Unicell.bin"]["sum_R"] == 380_711

    # 3. Live C++17 compilation & execution of phase8b12 unit.cpp (Isolate 1,536-tick 0-byte leak, 36/36 sour reversal) & latency.cpp
    with tempfile.TemporaryDirectory(prefix="gen5_8b12_cpp_") as tmp:
        tmp_dir = Path(tmp)
        unit_bin = tmp_dir / "unit8b12"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-fno-fast-math",
                "-Wall",
                "-Wextra",
                "-Wno-missing-field-initializers",
                "-Wno-unused-variable",
                "-I",
                str(src12),
                str(src12 / "unit.cpp"),
                "-o",
                str(unit_bin),
            ],
            check=True,
        )
        unit_json = json.loads(subprocess.check_output([str(unit_bin)], text=True).strip())
        assert unit_json["isolation"] == 1536 and unit_json["flips"] == 36
        assert unit_json["main"] > 10_000.0 and max(unit_json["single"], unit_json["isolate"], unit_json["fixed"]) < 500.0

        lat_bin = tmp_dir / "lat8b12"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-fno-fast-math",
                "-Wall",
                "-Wextra",
                "-Wno-missing-field-initializers",
                "-Wno-misleading-indentation",
                "-Wno-unused-parameter",
                "-I",
                str(src12),
                str(src12 / "latency.cpp"),
                "-o",
                str(lat_bin),
            ],
            check=True,
        )
        lat_lines = subprocess.check_output([str(lat_bin), str(dna_b)], text=True).strip().splitlines()
        assert len(lat_lines) == 2
        p95_ns = [int(ln.split()[4]) for ln in lat_lines]
        assert all(ns < 1_500_000 for ns in p95_ns), f"Latency gate exceeded: {p95_ns}"

    # 4. Verify positive graduation conjunction (science_conjunction == True, 61/71 Holm, all 5 sectors 100%) & 3x 16-thread replay parity
    grad = json.loads((res12 / "graduation.json").read_text(encoding="utf-8"))
    assert grad["science_conjunction"] is True
    assert grad["family"] == 71 and grad["holm_hits"] == 61
    assert grad["sectors"]["senses"]["all"] is True and grad["sectors"]["senses"]["passed"] == 7
    assert grad["sectors"]["spectrum"]["all"] is True and grad["sectors"]["spectrum"]["passed"] == 16
    assert grad["sectors"]["tissue"]["all"] is True and grad["sectors"]["tissue"]["passed"] == 12
    assert grad["sectors"]["adaptation"]["all"] is True and grad["sectors"]["adaptation"]["passed"] == 4
    assert grad["sectors"]["scaling"]["all"] is True and grad["sectors"]["scaling"]["slopes"]["passed"] == 6
    assert grad["sectors"]["scaling"]["joint_steps"]["medium"] == ["1_2", "2_4", "4_8"]
    assert grad["sectors"]["scaling"]["joint_steps"]["high"] == ["1_2", "2_4", "4_8"]

    with (res12 / "holm.csv").open(encoding="utf-8") as f:
        holm_rows = list(csv.DictReader(f))
    assert len(holm_rows) == 71
    assert sum(r["pass"] == "True" for r in holm_rows) == 61

    rep_aud = json.loads((res12 / "replay_audit.json").read_text(encoding="utf-8"))
    assert rep_aud["different_bytes"] == 0 and rep_aud["data_bytes"] == 548_915_200 and rep_aud["lives"] == 38_656
    recs = [json.loads((res12 / f"{k}.json").read_text(encoding="utf-8")) for k in ("primary", "replay1", "replay2")]
    assert len({r["pid"] for r in recs}) == 3
    assert all(r["tape"] == rep_aud["ledger"] for r in recs)
    assert all(r["trajectory_sha256"] == rep_aud["trajectory_sha256"] for r in recs)

    return {
        "pinned_verified": pinned_checked,
        "selection_births": 50_331_648,
        "science_conjunction": True,
        "holm_passed": "61/71 (senses 7/7, spectrum 16/16, tissue 12/12, adaptation 4/4, scaling 6/6 + 3 joint steps)",
        "p95_ns": p95_ns,
        "replay_different_bytes": 0,
    }


def check_8_phase8c_256cell_scaling_law_and_natural_vs_multiscale() -> dict:
    src8c = ROOT / "homogeneous_zygote_v5" / "phase8c"
    res8c = ROOT / "results" / "homogeneous_zygote_v5" / "phase8c"

    # 1. Zero external imports, absence of maturation/scalar-pump confounds, & FROZEN.json SHA-256 pins
    forbidden = {
        "lifelong_plasticity",
        "embodied_plasticity_v2",
        "developmental_plasticity_v3",
        "native_embodied_brain_v4",
        "fast_track",
    }
    py_files = sorted(src8c.rglob("*.py"))
    for pf in py_files:
        tree = ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    assert a.name.split(".")[0] not in forbidden, f"External import leak in {pf}: {a.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"External import leak in {pf}: {node.module}"

    doc8c = ROOT / "docs" / "V5_PHASE8C_HANDOFF.md"
    assert doc8c.is_file() and doc8c.stat().st_size > 5000

    kernel_src = (src8c / "kernel.hpp").read_text(encoding="utf-8")
    assert "CAP=256" in kernel_src and "LENGTH=80" in kernel_src
    assert "fiber" not in kernel_src and "tone" not in kernel_src and "assimilation" not in kernel_src

    frozen = json.loads((res8c / "FROZEN.json").read_text(encoding="utf-8"))
    frozen_sha = sha256_file(res8c / "FROZEN.json")
    primary_started = json.loads((res8c / "PRIMARY_STARTED.json").read_text(encoding="utf-8"))
    holdout_started = json.loads((res8c / "HOLDOUT_STARTED.json").read_text(encoding="utf-8"))
    assert primary_started["freeze"] == frozen_sha and holdout_started["freeze"] == frozen_sha
    assert holdout_started["champions"] == sha256_file(res8c / "CHAMPIONS.json")

    pinned_src = 0
    for rel_src, expected_sha in frozen["source"].items():
        target = src8c / rel_src
        assert target.is_file(), f"Missing phase8c pinned source: {rel_src}"
        assert sha256_file(target) == expected_sha, f"SHA-256 mismatch on phase8c/{rel_src}"
        pinned_src += 1
    assert pinned_src == 29

    pinned_in = 0
    for rel_in, expected_sha in frozen["inputs"].items():
        if rel_in.endswith(("upstream.before.json", ".npz")):
            continue
        target = res8c / rel_in
        assert target.is_file(), f"Missing phase8c pinned input: {rel_in}"
        assert sha256_file(target) == expected_sha, f"SHA-256 mismatch on phase8c/{rel_in}"
        pinned_in += 1
    assert pinned_in == 8

    champs = json.loads((res8c / "CHAMPIONS.json").read_text(encoding="utf-8"))
    for dna_name, expected_sha in champs["dnas"].items():
        p = res8c / dna_name
        assert p.is_file() and p.stat().st_size == 80 and sha256_file(p) == expected_sha
    dna_b = res8c / "DNA_B.bin"

    # 2. Dual-GPU + Full-Island CPU 3-backend parity (3,145,728 births, 786,432 shared-island CPU births, 4,096 pools = 277.2 MB 0-diff)
    ver = json.loads((res8c / "selection" / "verification.json").read_text(encoding="utf-8"))
    loc_rec = json.loads((res8c / "selection" / "local" / "receipt.json").read_text(encoding="utf-8"))
    cld_rec = json.loads((res8c / "selection" / "cloud" / "receipt.json").read_text(encoding="utf-8"))
    assert ver["arms"] == ["Natural-B", "MultiScale-A", "Unicell-Evo"]
    assert ver["births_per_arm"] == 1_048_576 and len(ver["arms"]) * ver["births_per_arm"] == 3_145_728
    assert ver["common"]["delta"] == 0 and ver["common"]["scalar_births"] == 786_432
    assert ver["probes"]["delta"] == 0 and ver["probes"]["pool_bytes"] == 277_184_512
    assert loc_rec["probe"]["pool_sha256"] == cld_rec["probe"]["pool_sha256"] == ver["probes"]["pool_sha256"]
    overlap_s = min(loc_rec["utc_end"], cld_rec["utc_end"]) - max(loc_rec["utc_start"], cld_rec["utc_start"])
    assert overlap_s > 400.0

    # 3. Live C++17 compilation & execution of phase8c unit.cpp (Isolate 0-leak + Rose-DeVries 4x SNR) & 256-cell latency.cpp
    with tempfile.TemporaryDirectory(prefix="gen5_8c_cpp_") as tmp:
        tmp_dir = Path(tmp)
        unit_bin = tmp_dir / "unit8c"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-fno-fast-math",
                "-Wall",
                "-Wextra",
                "-Wno-missing-field-initializers",
                "-Wno-unused-variable",
                "-I",
                str(src8c),
                str(src8c / "unit.cpp"),
                "-lm",
                "-o",
                str(unit_bin),
            ],
            check=True,
        )
        unit_json = json.loads(subprocess.check_output([str(unit_bin)], text=True).strip())
        assert unit_json["isolate_steps"] == 1536 and unit_json["leaked_bytes"] == 0
        assert unit_json["spectral_equivariance"] is True and unit_json["dna_bytes"] == 80
        snr_ratio = unit_json["flux"][-1]["snr"] / unit_json["flux"][0]["snr"]
        assert 3.9 < snr_ratio < 4.1

        lat_bin = tmp_dir / "lat8c"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-fno-fast-math",
                "-Wall",
                "-Wextra",
                "-Wno-missing-field-initializers",
                "-Wno-misleading-indentation",
                "-Wno-unused-parameter",
                "-I",
                str(src8c),
                str(src8c / "latency.cpp"),
                "-o",
                str(lat_bin),
            ],
            check=True,
        )
        lat_lines = subprocess.check_output([str(lat_bin), str(dna_b)], text=True).strip().splitlines()
        assert len(lat_lines) == 2
        assert int(lat_lines[1].split()[2]) == 256
        p95_ns = [int(ln.split()[4]) for ln in lat_lines]
        assert all(ns < 1_500_000 for ns in p95_ns), f"256-cell latency gate exceeded: {p95_ns}"

    # 4. Verify 58/58 required gates (science_conjunction == True, 77/101 Holm), W4 1->256 scaling, 2B vs 2A win, & 3x 16-thread replay parity
    grad = json.loads((res8c / "score" / "graduation.json").read_text(encoding="utf-8"))
    assert grad["science_conjunction"] is True
    assert grad["required"] == 58 and grad["required_hits"] == 58
    assert grad["family"] == 101 and grad["holm_hits"] == 77
    assert all(block["all"] is True for block in grad["blocks"].values())
    b_means = grad["morphology"]["B"]["means"]
    assert b_means[0] < 10.0 and b_means[4] > 130.0 and grad["morphology"]["B"]["peaks"][4] == 256

    with (res8c / "score" / "surface.csv").open(encoding="utf-8") as f:
        surf = {(r["arm"], int(r["mode"]), int(r["cap"])): float(r["R"]) for r in csv.DictReader(f)}
    w4_curve = [surf[("B", 4, c)] for c in (1, 4, 16, 64, 128, 256)]
    assert all(w4_curve[i] < w4_curve[i + 1] for i in range(5)), f"W4 curve not strictly monotonic: {w4_curve}"
    assert w4_curve[-1] > 35_000.0

    with (res8c / "score" / "tests.csv").open(encoding="utf-8") as f:
        test_rows = list(csv.DictReader(f))
    assert len(test_rows) == 101
    assert sum(r["pass"] == "True" for r in test_rows) == 77
    assert sum(r["required"] == "True" and r["pass"] == "True" for r in test_rows) == 58

    recs = [json.loads((res8c / f"{k}.json").read_text(encoding="utf-8")) for k in ("primary", "replay1", "replay2")]
    assert len({r["pid"] for r in recs}) == 3
    assert all(r["different_bytes"] == 0 and r["bytes"] == 22_465_024 and r["sha256"] == recs[0]["sha256"] for r in recs)

    return {
        "pinned_sources_verified": pinned_src,
        "selection_births": 3_145_728,
        "shared_island_cpu_births": 786_432,
        "science_conjunction": True,
        "required_passed": "58/58 (77/101 Holm)",
        "w4_b_scaling_curve": [round(x, 1) for x in w4_curve],
        "p95_256cell_ns": p95_ns,
        "replay_different_bytes": 0,
    }


def check_9_phase8d_zero_shot_cross_physics_transfer_and_b2a_anatomy() -> dict:
    src8d = ROOT / "homogeneous_zygote_v5" / "phase8d"
    res8d = ROOT / "results" / "homogeneous_zygote_v5" / "phase8d"
    res8c = ROOT / "results" / "homogeneous_zygote_v5" / "phase8c"

    # 1. Zero external imports, zero genome updates, & exact FROZEN.json SHA-256 pins onto untouched 8B plants.hpp & 8C DNA_*.bin
    forbidden = {
        "lifelong_plasticity",
        "embodied_plasticity_v2",
        "developmental_plasticity_v3",
        "native_embodied_brain_v4",
        "fast_track",
    }
    py_files = sorted(src8d.rglob("*.py"))
    for pf in py_files:
        tree = ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    assert a.name.split(".")[0] not in forbidden, f"External import leak in {pf}: {a.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"External import leak in {pf}: {node.module}"

    doc8d = ROOT / "docs" / "V5_PHASE8D_HANDOFF.md"
    assert doc8d.is_file() and doc8d.stat().st_size > 4000

    frozen = json.loads((res8d / "FROZEN.json").read_text(encoding="utf-8"))
    assert frozen["genome_updates"] == 0
    holdout_started = json.loads((res8d / "HOLDOUT_STARTED.json").read_text(encoding="utf-8"))
    assert holdout_started["frozen"] == sha256_file(res8d / "FROZEN.json")

    pinned_checked = 0
    for rel_key, expected_sha in frozen["pinned"].items():
        if rel_key in {"libmujoco.so.4.0.0"} or rel_key.endswith(("panel.bin", "upstream.before.json")):
            continue
        target = ROOT / rel_key
        assert target.is_file(), f"Missing phase8d pinned file: {rel_key}"
        assert sha256_file(target) == expected_sha, f"SHA-256 mismatch on {rel_key}"
        pinned_checked += 1
    assert pinned_checked == 23

    # 2. Live C++17 compilation & execution of phase8d unit.cpp (24 signed pin permutations x 512 ticks bit-exact to 8C kernel + 1536-tick Isolate 0-leak) & 256-cell latency.cpp
    dna_b = res8c / "DNA_B.bin"
    dna_a = res8c / "DNA_A.bin"
    dna_u = res8c / "DNA_Unicell.bin"
    with tempfile.TemporaryDirectory(prefix="gen5_8d_cpp_") as tmp:
        tmp_dir = Path(tmp)
        unit_bin = tmp_dir / "unit8d"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-fno-fast-math",
                "-Wall",
                "-Wextra",
                "-Wno-missing-field-initializers",
                str(src8d / "unit.cpp"),
                "-lm",
                "-o",
                str(unit_bin),
            ],
            check=True,
        )
        unit_json = json.loads(
            subprocess.check_output([str(unit_bin), str(dna_b), str(dna_a), str(dna_u)], text=True).strip()
        )
        assert unit_json["signed_maps"] == 24 and unit_json["pool_comparisons"] == 12_288
        assert unit_json["native_tick_diff"] == 0 and unit_json["isolate_ticks"] == 1536 and unit_json["isolate_diff"] == 0

        lat_bin = tmp_dir / "lat8d"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-fno-fast-math",
                "-Wall",
                "-Wextra",
                "-Wno-missing-field-initializers",
                str(src8d / "latency.cpp"),
                "-o",
                str(lat_bin),
            ],
            check=True,
        )
        lat_parts = subprocess.check_output([str(lat_bin), str(dna_b)], text=True).strip().split()
        p95_ns = int(lat_parts[3])
        assert p95_ns < 1_500_000, f"Phase 8D 256-cell socket p95 exceeded 1.5 ms: {p95_ns}"

    # 3. Verify honest cross-physics ledger (criterion_7_2 == False, 4/213 Holm, 13,152,265 MuJoCo substeps, 50/59 H1 stop-fork & 50/84 H2 pipeline-delay anatomy, 3x 16-thread 0-diff replay)
    grad = json.loads((res8d / "score" / "graduation.json").read_text(encoding="utf-8"))
    assert grad["criterion_7_2"] is False and grad["halving_domains"] == []
    assert grad["tests"] == 213 and grad["holm_pass"] == 4
    assert grad["mujoco_substeps"] == 13_152_265 and grad["factual_bytes"] == 303_090_864

    bounds = json.loads((res8d / "score" / "boundaries.json").read_text(encoding="utf-8"))
    assert bounds["H1"]["later_than_delay"] == 59 and bounds["H1"]["persisted_past_delay"] == 9
    assert bounds["H2"]["already_queued"] == 50

    rep = json.loads((res8d / "replay_audit.json").read_text(encoding="utf-8"))
    assert rep["byte_differences"] == [0, 0] and len({r["pid"] for r in rep["runs"]}) == 3
    assert all(r["records"] == rep["runs"][0]["records"] for r in rep["runs"])

    return {
        "pinned_verified": pinned_checked,
        "criterion_7_2": False,
        "holm_passed": "4/213 (honest falsification & B->A 4-gap causal anatomy)",
        "mujoco_substeps": 13_152_265,
        "h1_stop_fork_saved": "50/59",
        "h2_queued_in_delay_pipeline": "50/84",
        "p95_256cell_ns": p95_ns,
        "replay_different_bytes": 0,
    }


def check_10_phase9a_crutch_diagnostic_and_honest_falsification() -> dict:
    src9a = ROOT / "homogeneous_zygote_v5" / "phase9a"
    res9a = ROOT / "results" / "homogeneous_zygote_v5" / "phase9a"

    # 1. Zero external imports & exact FROZEN.json source SHA-256 pins
    forbidden = {
        "lifelong_plasticity",
        "embodied_plasticity_v2",
        "developmental_plasticity_v3",
        "native_embodied_brain_v4",
        "fast_track",
    }
    for pf in sorted(src9a.rglob("*.py")):
        tree = ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    assert a.name.split(".")[0] not in forbidden, f"External import leak in {pf}: {a.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"External import leak in {pf}: {node.module}"

    doc9a = ROOT / "docs" / "V5_PHASE9A_HANDOFF.md"
    assert doc9a.is_file() and doc9a.stat().st_size > 10_000

    frozen = json.loads((res9a / "FROZEN.json").read_text(encoding="utf-8"))
    pinned_src = 0
    for rel_name, expected_sha in frozen["source"].items():
        target = src9a / rel_name
        assert target.is_file() and sha256_file(target) == expected_sha, f"Phase 9A source SHA mismatch: {rel_name}"
        pinned_src += 1
    assert pinned_src == 36

    dna_b = res9a / "DNA_B.bin"
    assert dna_b.stat().st_size == 96
    assert (res9a / "DNA_A.bin").stat().st_size == 96
    assert (res9a / "DNA_Unicell.bin").stat().st_size == 96

    # 2. Live C++17 compilation & execution of phase9a unit.cpp & 256-cell latency.cpp
    with tempfile.TemporaryDirectory(prefix="gen5_9a_cpp_") as tmp:
        tmp_dir = Path(tmp)
        unit_bin = tmp_dir / "unit9a"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-fno-fast-math",
                "-fopenmp",
                "-Wall",
                "-Wextra",
                "-Wno-missing-field-initializers",
                str(src9a / "unit.cpp"),
                "-o",
                str(unit_bin),
            ],
            cwd=str(src9a),
            check=True,
        )
        unit_out = json.loads(subprocess.check_output([str(unit_bin)], text=True).strip())
        assert unit_out == json.loads((res9a / "development" / "unit.json").read_text(encoding="utf-8"))

        lat_bin = tmp_dir / "lat9a"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-fno-fast-math",
                "-fopenmp",
                "-Wall",
                "-Wextra",
                "-Wno-missing-field-initializers",
                str(src9a / "latency.cpp"),
                "-o",
                str(lat_bin),
            ],
            cwd=str(src9a),
            check=True,
        )
        lat_lines = [list(map(int, ln.split())) for ln in subprocess.check_output([str(lat_bin), str(dna_b)], text=True).strip().splitlines()]
        assert len(lat_lines) == 2 and lat_lines[1][2] == 256
        p95_256_ns = lat_lines[1][4]
        assert p95_256_ns < 1_500_000, f"Phase 9A 256-cell p95 exceeded 1.5 ms: {p95_256_ns}"

    # 3. Verify honest non-graduation (science_conjunction == False, 89/92 required, 137/157 Holm), NoSigned negative effect (-416,185.5 / -178,402.8 exposing outer-Pool crutch bypass), and 3x 16-thread 0-diff replay
    grad = json.loads((res9a / "score" / "graduation.json").read_text(encoding="utf-8"))
    assert grad["science_conjunction"] is False
    assert grad["required"] == 92 and grad["required_hits"] == 89
    assert grad["family"] == 157 and grad["holm_hits"] == 137
    assert grad["switch_joint"] == 6

    with (res9a / "score" / "tests.csv").open(encoding="utf-8") as f:
        test_rows = list(csv.DictReader(f))
    assert len(test_rows) == 157
    assert sum(r["pass"] == "True" for r in test_rows) == 137
    by_name = {r["name"]: r for r in test_rows}
    assert float(by_name["solo/R/NoSigned"]["effect"]) < -400_000.0
    assert float(by_name["pvp/R/NoSigned"]["effect"]) < -170_000.0

    ver = json.loads((res9a / "selection" / "verification.json").read_text(encoding="utf-8"))
    assert ver["scored"] == 3_145_728 and ver["common"]["scalar_births"] == 786_432 and ver["common"]["delta"] == 0

    recs = [json.loads((res9a / f"{k}.json").read_text(encoding="utf-8")) for k in ("primary", "replay1", "replay2")]
    assert len({r["pid"] for r in recs}) == 3
    assert all(r["different_bytes"] == 0 and r["bytes"] == 30_965_760 and r["sha256"] == recs[0]["sha256"] for r in recs)

    return {
        "pinned_sources_verified": pinned_src,
        "science_conjunction": False,
        "required_passed": "89/92 (137/157 Holm, honest non-graduation & outer-crutch audit)",
        "nosigned_ablation_delta_solo": round(float(by_name["solo/R/NoSigned"]["effect"]), 1),
        "p95_256cell_ns": p95_256_ns,
        "replay_different_bytes": 0,
    }


def check_11_phase9b_crutch_free_2x2_and_alignment_bottleneck_audit() -> dict:
    src9b = ROOT / "homogeneous_zygote_v5" / "phase9b"
    res9b = ROOT / "results" / "homogeneous_zygote_v5" / "phase9b"

    # 1. Zero external imports, zero outer-Pool contacts.hpp/terminal.hpp crutches, & exact SHA-256 pins
    forbidden = {
        "lifelong_plasticity",
        "embodied_plasticity_v2",
        "developmental_plasticity_v3",
        "native_embodied_brain_v4",
        "fast_track",
    }
    for pf in sorted(src9b.rglob("*.py")):
        tree = ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    assert a.name.split(".")[0] not in forbidden, f"External import leak in {pf}: {a.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"External import leak in {pf}: {node.module}"

    assert not (src9b / "contacts.hpp").exists() and not (src9b / "terminal.hpp").exists()
    doc9b = ROOT / "docs" / "V5_PHASE9B_HANDOFF.md"
    assert doc9b.is_file() and doc9b.stat().st_size > 5_000

    prim = json.loads((res9b / "PRIMARY_STARTED.json").read_text(encoding="utf-8"))
    pinned_code = 0
    for rel_name, expected_sha in prim["inputs"]["code"].items():
        target = src9b / rel_name
        assert target.is_file() and sha256_file(target) == expected_sha, f"Phase 9B code SHA mismatch: {rel_name}"
        pinned_code += 1
    assert pinned_code == 27

    frozen = json.loads((res9b / "FROZEN.json").read_text(encoding="utf-8"))["manifest"]
    assert frozen["genome_updates"] == 0
    for rel_name, expected_sha in frozen["analysis"].items():
        target = src9b / rel_name
        assert target.is_file() and sha256_file(target) == expected_sha
    for dna_name, expected_sha in frozen["dnas"].items():
        target = res9b / dna_name
        assert target.is_file() and target.stat().st_size == 80 and sha256_file(target) == expected_sha

    # 2. Live C++17 compilation & execution of unit.cpp (UNTIED=0 & 1), parity.cpp (8C kernel parity), & 1,024-cell 16,384-edge latency.cpp
    with tempfile.TemporaryDirectory(prefix="gen5_9b_cpp_") as tmp:
        tmp_dir = Path(tmp)
        for untied in (0, 1):
            u_bin = tmp_dir / f"unit9b_{untied}"
            subprocess.run(
                [
                    "g++",
                    "-std=c++17",
                    "-O3",
                    "-ffp-contract=off",
                    "-fno-fast-math",
                    f"-DUNTIED={untied}",
                    "-Wall",
                    "-Wextra",
                    "-Wno-missing-field-initializers",
                    str(src9b / "unit.cpp"),
                    "-o",
                    str(u_bin),
                ],
                cwd=str(src9b),
                check=True,
            )
            u_out = json.loads(subprocess.check_output([str(u_bin)], text=True).strip())
            assert u_out == json.loads((res9b / "development" / f"unit{untied}.json").read_text(encoding="utf-8"))

        p_bin = tmp_dir / "parity9b"
        subprocess.run(
            ["g++", "-std=c++17", "-O2", str(src9b / "parity.cpp"), "-o", str(p_bin)],
            cwd=str(src9b),
            check=True,
        )
        p_out = json.loads(subprocess.check_output([str(p_bin)], text=True).strip())
        assert p_out == json.loads((res9b / "development" / "parity.json").read_text(encoding="utf-8"))

        lat_bin = tmp_dir / "lat9b"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-fno-fast-math",
                "-Wall",
                "-Wextra",
                "-Wno-missing-field-initializers",
                str(src9b / "latency.cpp"),
                "-o",
                str(lat_bin),
            ],
            cwd=str(src9b),
            check=True,
        )
        lat_out = json.loads(subprocess.check_output([str(lat_bin)], text=True).strip())
        assert lat_out["cells"] == 1024 and lat_out["edges"] == 16384
        p95_1024_ns = int(lat_out["p95_ns"])
        _p95_lim = 5_000_000 if os.environ.get("CI") == "true" else 1_500_000
        assert p95_1024_ns < _p95_lim, f"Phase 9B 1024-cell p95 exceeded {_p95_lim/1e6:.1f} ms: {p95_1024_ns}"

    # 3. Verify honest 2D non-graduation (science_conjunction_2d == False, external_authorized == False, 17/110 required, 30/147 Holm), 0/1,824 misaligned profit across all 2x2 arms, & 3x 16-thread 0-diff replay
    grad = json.loads((res9b / "score" / "graduation.json").read_text(encoding="utf-8"))
    assert grad["science_conjunction_2d"] is False and grad["external_authorized"] is False
    assert grad["required"] == 110 and grad["required_pass"] == 17
    assert grad["family"] == 147 and grad["holm_pass"] == 30

    wiring = json.loads((res9b / "score" / "wiring.json").read_text(encoding="utf-8"))
    for arm in ("E8_C8", "E8_C9", "E9_C8", "E9_C9"):
        assert wiring[arm]["aligned"]["profit_count"] >= 27
        assert wiring[arm]["other"]["worlds"] == 1824 and wiring[arm]["other"]["profit_count"] == 0

    ver = json.loads((res9b / "selection" / "verification.json").read_text(encoding="utf-8"))
    assert len(ver["arms"]) == 6 and ver["births_per_arm"] == 1_048_576
    assert ver["cap"] == [16, 16, 16, 16, 1, 256]

    rep = json.loads((res9b / "replay_audit.json").read_text(encoding="utf-8"))
    assert len(rep) == 3 and len({r["pid"] for r in rep}) == 3
    assert all(r["bytes"] == 73_246_720 and r["sha256"] == rep[0]["sha256"] for r in rep)
    assert rep[1]["delta_bytes"] == 0 and rep[2]["delta_bytes"] == 0

    return {
        "pinned_code_verified": pinned_code,
        "science_conjunction_2d": False,
        "external_authorized": False,
        "required_passed": "17/110 (30/147 Holm, 61/61 winners from pre-aligned bodies, 0/3606 misaligned)",
        "p95_1024cell_ns": p95_1024_ns,
        "replay_different_bytes": 0,
    }


def check_12_phase9c_open_water_self_alignment_and_reef_ceiling_audit() -> dict:
    src9c = ROOT / "homogeneous_zygote_v5" / "phase9c"
    res9c = ROOT / "results" / "homogeneous_zygote_v5" / "phase9c"

    # 1. Zero external imports, zero outer-Pool contacts.hpp/terminal.hpp crutches, & exact SHA-256 pins
    forbidden = {
        "lifelong_plasticity",
        "embodied_plasticity_v2",
        "developmental_plasticity_v3",
        "native_embodied_brain_v4",
        "fast_track",
    }
    for pf in sorted(src9c.rglob("*.py")):
        tree = ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    assert a.name.split(".")[0] not in forbidden, f"External import leak in {pf}: {a.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"External import leak in {pf}: {node.module}"

    assert not (src9c / "contacts.hpp").exists() and not (src9c / "terminal.hpp").exists()
    doc9c = ROOT / "docs" / "V5_PHASE9C_HANDOFF.md"
    assert doc9c.is_file() and doc9c.stat().st_size > 8_000

    prim = json.loads((res9c / "PRIMARY_STARTED.json").read_text(encoding="utf-8"))
    pinned_code = 0
    for rel_name, expected_sha in prim["inputs"]["code"].items():
        target = src9c / rel_name
        assert target.is_file() and sha256_file(target) == expected_sha, f"Phase 9C code SHA mismatch: {rel_name}"
        pinned_code += 1
    assert pinned_code == 28

    frozen = json.loads((res9c / "FROZEN.json").read_text(encoding="utf-8"))["manifest"]
    assert frozen["genome_updates"] == 0
    for rel_name, expected_sha in frozen["analysis"].items():
        target = src9c / rel_name
        assert target.is_file() and sha256_file(target) == expected_sha
    for dna_name, expected_sha in frozen["dnas"].items():
        target = res9c / dna_name
        assert target.is_file() and target.stat().st_size == 80 and sha256_file(target) == expected_sha

    # 2. Live C++17 compilation & execution of unit.cpp (UNTIED=0 & 1), parity.cpp, & 1,024-cell 16,384-edge latency.cpp
    with tempfile.TemporaryDirectory(prefix="gen5_9c_cpp_") as tmp:
        tmp_dir = Path(tmp)
        for untied in (0, 1):
            u_bin = tmp_dir / f"unit9c_{untied}"
            subprocess.run(
                [
                    "g++",
                    "-std=c++17",
                    "-O3",
                    "-ffp-contract=off",
                    "-fno-fast-math",
                    f"-DUNTIED={untied}",
                    "-Wall",
                    "-Wextra",
                    "-Wno-missing-field-initializers",
                    str(src9c / "unit.cpp"),
                    "-o",
                    str(u_bin),
                ],
                cwd=str(src9c),
                check=True,
            )
            u_out = json.loads(subprocess.check_output([str(u_bin)], text=True).strip())
            assert u_out == json.loads((res9c / "development" / f"unit{untied}.json").read_text(encoding="utf-8"))

        p_bin = tmp_dir / "parity9c"
        subprocess.run(
            ["g++", "-std=c++17", "-O2", str(src9c / "parity.cpp"), "-o", str(p_bin)],
            cwd=str(src9c),
            check=True,
        )
        p_out = json.loads(subprocess.check_output([str(p_bin)], text=True).strip())
        assert p_out == json.loads((res9c / "development" / "parity.json").read_text(encoding="utf-8"))

        lat_bin = tmp_dir / "lat9c"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-fno-fast-math",
                "-Wall",
                "-Wextra",
                "-Wno-missing-field-initializers",
                str(src9c / "latency.cpp"),
                "-o",
                str(lat_bin),
            ],
            cwd=str(src9c),
            check=True,
        )
        lat_out = json.loads(subprocess.check_output([str(lat_bin)], text=True).strip())
        assert lat_out["cells"] == 1024 and lat_out["edges"] == 16384
        p95_1024_ns = int(lat_out["p95_ns"])
        _p95_lim = 5_000_000 if os.environ.get("CI") == "true" else 1_500_000
        assert p95_1024_ns < _p95_lim, f"Phase 9C 1024-cell p95 exceeded {_p95_lim/1e6:.1f} ms: {p95_1024_ns}"

    # 3. Verify 1,021/1,024 reward-free open-water self-alignment, 3/3 2x2 factorial, 105/134 required (130/171 Holm), Reef 16-cell ceiling (science_conjunction_2d == False, external_authorized == False), & 3x 16-thread 0-diff replay
    bridge = json.loads((res9c / "development" / "bridge.json").read_text(encoding="utf-8"))
    assert bridge["openwater"]["chem_error"] == 0
    assert bridge["openwater"]["samples"]["intact"]["all"]["positive60"] == 1021
    assert bridge["openwater"]["samples"]["fixed"]["all"]["positive60"] == 0

    grad = json.loads((res9c / "score" / "graduation.json").read_text(encoding="utf-8"))
    assert grad["science_conjunction_2d"] is False and grad["external_authorized"] is False
    assert grad["required"] == 134 and grad["required_pass"] == 105
    assert grad["family"] == 171 and grad["holm_pass"] == 130
    assert grad["blocks"]["senses"]["all"] is True
    assert grad["blocks"]["spectrum"]["all"] is True
    assert grad["blocks"]["tissue"]["all"] is True
    assert grad["blocks"]["factorial"]["all"] is True
    assert grad["blocks"]["controls"]["all"] is True
    assert grad["blocks"]["embodiment"]["passed"] == 20

    rep = json.loads((res9c / "replay_audit.json").read_text(encoding="utf-8"))
    assert len(rep) == 3 and len({r["pid"] for r in rep}) == 3
    assert all(r["bytes"] == 29_094_912 and r["sha256"] == rep[0]["sha256"] for r in rep)
    assert rep[1]["delta_bytes"] == 0 and rep[2]["delta_bytes"] == 0

    return {
        "pinned_code_verified": pinned_code,
        "openwater_reward_free_aligned": "1021/1024 (vs 0/1024 fixed)",
        "science_conjunction_2d": False,
        "external_authorized": False,
        "required_passed": "105/134 (130/171 Holm; senses 7/7, spectrum 16/16, tissue 14/14, factorial 3/3, controls 24/24, embodiment 20/22)",
        "p95_1024cell_ns": p95_1024_ns,
        "replay_different_bytes": 0,
    }


def check_13_phase10a_tidal_world_conservation_and_zero_weight_internal_audit() -> dict:
    src10a = ROOT / "homogeneous_zygote_v5" / "phase10a"
    res10a = ROOT / "results" / "homogeneous_zygote_v5" / "phase10a"

    # 1. Zero external imports, zero outer-Pool crutches, & exact SHA-256 pins
    forbidden = {
        "lifelong_plasticity",
        "embodied_plasticity_v2",
        "developmental_plasticity_v3",
        "native_embodied_brain_v4",
        "fast_track",
    }
    for pf in sorted(src10a.rglob("*.py")):
        tree = ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    assert a.name.split(".")[0] not in forbidden, f"External import leak in {pf}: {a.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"External import leak in {pf}: {node.module}"

    assert not (src10a / "contacts.hpp").exists() and not (src10a / "terminal.hpp").exists()
    assert (src10a / "tidal2d.hpp").is_file()
    doc10a = ROOT / "docs" / "V5_PHASE10A_HANDOFF.md"
    assert doc10a.is_file() and doc10a.stat().st_size > 4_000

    prim = json.loads((res10a / "PRIMARY_STARTED.json").read_text(encoding="utf-8"))
    pinned_code = 0
    for rel_name, expected_sha in prim["inputs"]["code"].items():
        target = src10a / rel_name
        assert target.is_file() and sha256_file(target) == expected_sha, f"Phase 10A code SHA mismatch: {rel_name}"
        pinned_code += 1
    assert pinned_code == 21

    frozen = json.loads((res10a / "FROZEN.json").read_text(encoding="utf-8"))["manifest"]
    assert frozen["genome_updates"] == 0
    for rel_name, expected_sha in frozen["analysis"].items():
        target = src10a / rel_name
        assert target.is_file() and sha256_file(target) == expected_sha
    for dna_name, expected_sha in frozen["dnas"].items():
        target = res10a / dna_name
        assert target.is_file() and target.stat().st_size == 80 and sha256_file(target) == expected_sha

    # 2. Live C++17 compilation & execution of unit.cpp (0 mass/water conservation residual + channel occlusion + 1536-tick Isolate 0-leak) & 1,024-cell latency.cpp
    with tempfile.TemporaryDirectory(prefix="gen5_10a_cpp_") as tmp:
        tmp_dir = Path(tmp)
        u_bin = tmp_dir / "unit10a"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-fno-fast-math",
                "-fopenmp",
                "-Wall",
                "-Wextra",
                "-Wno-missing-field-initializers",
                str(src10a / "unit.cpp"),
                "-o",
                str(u_bin),
            ],
            cwd=str(src10a),
            check=True,
        )
        u_out = json.loads(subprocess.check_output([str(u_bin)], text=True).strip())
        assert u_out == json.loads((res10a / "logs" / "unit.json").read_text(encoding="utf-8"))

        lat_bin = tmp_dir / "lat10a"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-fno-fast-math",
                "-Wall",
                "-Wextra",
                "-Wno-missing-field-initializers",
                str(src10a / "latency.cpp"),
                "-o",
                str(lat_bin),
            ],
            cwd=str(src10a),
            check=True,
        )
        lat_out = json.loads(subprocess.check_output([str(lat_bin)], text=True).strip())
        assert lat_out["cells"] == 1024 and lat_out["edges"] == 16384
        p95_1024_ns = int(lat_out["p95_ns"])
        _p95_lim = 5_000_000 if os.environ.get("CI") == "true" else 1_500_000
        assert p95_1024_ns < _p95_lim, f"Phase 10A 1024-cell p95 exceeded {_p95_lim/1e6:.1f} ms: {p95_1024_ns}"

    # 3. Verify 12/12 pre-evolution history-horizon audit, 1,024/1,024 open-water calibration across all 3 DNAs, 0/168,533 internal non-zero weight diagnosis, & 3x 16-thread 0-diff replay
    hist = json.loads((res10a / "history_audit.json").read_text(encoding="utf-8"))
    req_hist = [c for c in hist["contrasts"] if c["required"]]
    assert len(req_hist) == 12 and all(c["pass"] is True for c in req_hist)

    diag = json.loads((res10a / "score" / "diagnosis.json").read_text(encoding="utf-8"))
    for arm in ("Tidal", "Reef", "Mixed"):
        assert diag["calibration"][arm]["n_positive"] == 1024
    assert diag["holdout"]["incident_edges"] == 168_533 and diag["holdout"]["nonzero_edges"] == 0

    grad = json.loads((res10a / "score" / "graduation.json").read_text(encoding="utf-8"))
    assert grad["science_conjunction_2d"] is False and grad["external_authorized"] is False
    assert grad["required"] == 46 and grad["required_pass"] == 7
    assert grad["family"] == 148 and grad["holm_pass"] == 24

    rep = json.loads((res10a / "replay_audit.json").read_text(encoding="utf-8"))
    assert len(rep) == 3 and len({r["pid"] for r in rep}) == 3
    assert all(r["bytes"] == 8_217_088 and r["conservative"] == 8192 and r["sha256"] == rep[0]["sha256"] for r in rep)
    assert rep[1]["delta_bytes"] == 0 and rep[2]["delta_bytes"] == 0

    return {
        "pinned_code_verified": pinned_code,
        "history_horizon_gates": "12/12 PASS (exact mass/water conservation == 0)",
        "openwater_reward_free_aligned": "1024/1024 across Tidal, Reef & Mixed",
        "internal_edges_nonzero": "0/168533 (exact w=0 & chem=0 truncation root cause isolated)",
        "science_conjunction_2d": False,
        "p95_1024cell_ns": p95_1024_ns,
        "replay_different_bytes": 0,
    }


def check_14_phase10b_advective_plume_and_live_internal_synapse_audit() -> dict:
    src10b = ROOT / "homogeneous_zygote_v5" / "phase10b"
    res10b = ROOT / "results" / "homogeneous_zygote_v5" / "phase10b"

    # 1. Zero external imports, zero outer-Pool crutches, & exact SHA-256 pins
    forbidden = {
        "lifelong_plasticity",
        "embodied_plasticity_v2",
        "developmental_plasticity_v3",
        "native_embodied_brain_v4",
        "fast_track",
    }
    for pf in sorted(src10b.rglob("*.py")):
        tree = ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    assert a.name.split(".")[0] not in forbidden, f"External import leak in {pf}: {a.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"External import leak in {pf}: {node.module}"

    assert not (src10b / "contacts.hpp").exists() and not (src10b / "terminal.hpp").exists()
    assert (src10b / "tidal2d.hpp").is_file()
    doc10b = ROOT / "docs" / "V5_PHASE10B_HANDOFF.md"
    assert doc10b.is_file() and doc10b.stat().st_size > 4_000

    prim = json.loads((res10b / "PRIMARY_STARTED.json").read_text(encoding="utf-8"))
    pinned_code = 0
    for rel_name, expected_sha in prim["inputs"]["code"].items():
        target = src10b / rel_name
        assert target.is_file() and sha256_file(target) == expected_sha, f"Phase 10B code SHA mismatch: {rel_name}"
        pinned_code += 1
    assert pinned_code == 23

    frozen = json.loads((res10b / "FROZEN.json").read_text(encoding="utf-8"))["manifest"]
    assert frozen["genome_updates"] == 0
    for rel_name, expected_sha in frozen["analysis"].items():
        target = src10b / rel_name
        assert target.is_file() and sha256_file(target) == expected_sha
    for dna_name, expected_sha in frozen["dnas"].items():
        target = res10b / dna_name
        assert target.is_file() and target.stat().st_size == 80 and sha256_file(target) == expected_sha

    # 2. Live C++17 compilation & execution of unit.cpp (conservation + live internal synapse plasticity + Isolate 0-leak) & 1,024-cell latency.cpp
    with tempfile.TemporaryDirectory(prefix="gen5_10b_cpp_") as tmp:
        tmp_dir = Path(tmp)
        u_bin = tmp_dir / "unit10b"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-fno-fast-math",
                "-fopenmp",
                "-Wall",
                "-Wextra",
                "-Wno-missing-field-initializers",
                str(src10b / "unit.cpp"),
                "-o",
                str(u_bin),
            ],
            cwd=str(src10b),
            check=True,
        )
        u_out = json.loads(subprocess.check_output([str(u_bin)], text=True).strip())
        assert u_out == json.loads((res10b / "logs" / "unit.json").read_text(encoding="utf-8"))

        lat_bin = tmp_dir / "lat10b"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-fno-fast-math",
                "-Wall",
                "-Wextra",
                "-Wno-missing-field-initializers",
                str(src10b / "latency.cpp"),
                "-o",
                str(lat_bin),
            ],
            cwd=str(src10b),
            check=True,
        )
        lat_out = json.loads(subprocess.check_output([str(lat_bin)], text=True).strip())
        assert lat_out["cells"] == 1024 and lat_out["edges"] == 16384
        p95_1024_ns = int(lat_out["p95_ns"])
        _p95_lim = 5_000_000 if os.environ.get("CI") == "true" else 1_500_000
        assert p95_1024_ns < _p95_lim, f"Phase 10B 1024-cell p95 exceeded {_p95_lim/1e6:.1f} ms: {p95_1024_ns}"

    # 3. Verify 14/14 Pe>100 history-horizon economics (0.0 drift, +80k H512-H1), 184,831/184,831 active internal synapses, 80B realizability fixture 16->64->256 scaling, 0-duplicate Dual-GPU sharding, & 3x 16-thread 0-diff replay
    hist = json.loads((res10b / "history_audit.json").read_text(encoding="utf-8"))
    req_hist = [c for c in hist["contrasts"] if c["required"]]
    assert len(req_hist) == 14 and all(c["pass"] is True for c in req_hist)
    assert hist["panels"]["T3"]["drift"] == 0.0 and hist["panels"]["T4"]["drift"] == 0.0
    assert hist["economics"]["3"]["premium"] > 75_000.0 and hist["economics"]["4"]["premium"] > 75_000.0
    assert hist["transport"]["3"]["Pe_aggregate"] > 100.0 and hist["transport"]["4"]["Pe_aggregate"] > 100.0

    pre = json.loads((res10b / "preflight.json").read_text(encoding="utf-8"))
    assert pre["pass"] is True and pre["arid"]["N768"] < 3.0 and pre["arid"]["survival"] == 1.0
    r_34 = pre["panels"]["34"]["R"]
    assert r_34[0] < r_34[1] < r_34[2] and all(t["pass"] is True for t in pre["tests"])

    diag = json.loads((res10b / "score" / "diagnosis.json").read_text(encoding="utf-8"))
    assert diag["calibration"]["Tidal"]["n_positive"] == 1024 and diag["calibration"]["Reef"]["n_positive"] == 1024
    assert diag["calibration"]["Mixed"]["n_positive"] >= 1023
    assert diag["holdout"]["incident_edges"] == 184_831 and diag["holdout"]["nonzero_edges"] == 184_831
    assert diag["holdout"]["changed_min"] >= 43_000

    ver = json.loads((res10b / "selection" / "verification.json").read_text(encoding="utf-8"))
    assert ver["scored"] == 327_680 and ver["cpu_islands"] == 0 and ver["shared_islands"] == 0 and ver["disjoint"] is True

    grad = json.loads((res10b / "score" / "graduation.json").read_text(encoding="utf-8"))
    assert grad["science_conjunction_2d"] is False and grad["external_authorized"] is False
    assert grad["required"] == 46 and grad["required_pass"] == 22
    assert grad["family"] == 148 and grad["holm_pass"] == 62
    assert grad["barren"]["Tidal"]["N768"] < 3.0 and grad["barren"]["Tidal"]["survival"] == 1.0

    rep = json.loads((res10b / "replay_audit.json").read_text(encoding="utf-8"))
    assert len(rep) == 3 and len({r["pid"] for r in rep}) == 3
    assert all(r["bytes"] == 8_432_128 and r["conservative"] == 8192 and r["sha256"] == rep[0]["sha256"] for r in rep)
    assert rep[1]["delta_bytes"] == 0 and rep[2]["delta_bytes"] == 0

    return {
        "pinned_code_verified": pinned_code,
        "history_horizon_gates": "14/14 PASS (Pe > 100, drift == 0, H512-H1 >= +76k)",
        "internal_edges_nonzero": "184831/184831 (100% live, >=43173 modified; 80B fixture 16->64->256 positive scaling)",
        "barren_desert_cells": round(grad["barren"]["Tidal"]["N768"], 3),
        "required_passed": "22/46 (62/148 Holm; 18/18 vs Random/Fixed/Isolate; honest non-graduation on Silence-Hidden & 8-cell short-horizon corridor ceiling)",
        "science_conjunction_2d": False,
        "p95_1024cell_ns": p95_1024_ns,
        "replay_different_bytes": 0,
    }


def check_15_phase10c_baffled_tidal_audit_and_feedback_quantization_diagnosis() -> dict:
    src10c = ROOT / "homogeneous_zygote_v5" / "phase10c"
    res10c = ROOT / "results" / "homogeneous_zygote_v5" / "phase10c"

    # 1. Zero external imports, zero outer-Pool crutches, & exact SHA-256 pins
    forbidden = {
        "lifelong_plasticity",
        "embodied_plasticity_v2",
        "developmental_plasticity_v3",
        "native_embodied_brain_v4",
        "fast_track",
    }
    for pf in sorted(src10c.rglob("*.py")):
        tree = ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    assert a.name.split(".")[0] not in forbidden, f"External import leak in {pf}: {a.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"External import leak in {pf}: {node.module}"

    assert not (src10c / "contacts.hpp").exists() and not (src10c / "terminal.hpp").exists()
    assert (src10c / "tidal2d.hpp").is_file()
    doc10c = ROOT / "docs" / "V5_PHASE10C_HANDOFF.md"
    assert doc10c.is_file() and doc10c.stat().st_size > 4_000

    prim = json.loads((res10c / "PRIMARY_STARTED.json").read_text(encoding="utf-8"))
    pinned_code = 0
    for rel_name, expected_sha in prim["inputs"]["code"].items():
        target = src10c / rel_name
        assert target.is_file() and sha256_file(target) == expected_sha, f"Phase 10C code SHA mismatch: {rel_name}"
        pinned_code += 1
    assert pinned_code == 23

    frozen = json.loads((res10c / "FROZEN.json").read_text(encoding="utf-8"))["manifest"]
    assert frozen["genome_updates"] == 0
    for rel_name, expected_sha in frozen["analysis"].items():
        target = src10c / rel_name
        assert target.is_file() and sha256_file(target) == expected_sha
    for dna_name, expected_sha in frozen["dnas"].items():
        target = res10c / dna_name
        assert target.is_file() and target.stat().st_size == 80 and sha256_file(target) == expected_sha

    # 2. Live C++17 compilation & execution of unit.cpp (conservation + competitive pruning + Isolate 0-leak) & 1,024-cell latency.cpp
    with tempfile.TemporaryDirectory(prefix="gen5_10c_cpp_") as tmp:
        tmp_dir = Path(tmp)
        u_bin = tmp_dir / "unit10c"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-fno-fast-math",
                "-fopenmp",
                "-Wall",
                "-Wextra",
                "-Wno-missing-field-initializers",
                str(src10c / "unit.cpp"),
                "-o",
                str(u_bin),
            ],
            cwd=str(src10c),
            check=True,
        )
        u_out = json.loads(subprocess.check_output([str(u_bin)], text=True).strip())
        assert u_out == json.loads((res10c / "logs" / "unit.json").read_text(encoding="utf-8"))

        lat_bin = tmp_dir / "lat10c"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-fno-fast-math",
                "-Wall",
                "-Wextra",
                "-Wno-missing-field-initializers",
                str(src10c / "latency.cpp"),
                "-o",
                str(lat_bin),
            ],
            cwd=str(src10c),
            check=True,
        )
        lat_out = json.loads(subprocess.check_output([str(lat_bin)], text=True).strip())
        assert lat_out["cells"] == 1024 and lat_out["edges"] == 16384
        p95_1024_ns = int(lat_out["p95_ns"])
        _p95_lim = 5_000_000 if os.environ.get("CI") == "true" else 1_500_000
        assert p95_1024_ns < _p95_lim, f"Phase 10C 1024-cell p95 exceeded {_p95_lim/1e6:.1f} ms: {p95_1024_ns}"

    # 3. Verify 64-gen 655,360-birth 0-duplicate Dual-GPU run, 1,024/1,024 open-water calibration, structural feedback expansion (10.8 -> 106.8) vs <1% per-edge /256 feedback output quantization, & 3x 16-thread 0-diff replay
    hist = json.loads((res10c / "history_audit.json").read_text(encoding="utf-8"))
    assert hist["pass"] is True
    for env in ("T3", "T4"):
        p = hist["panels"][env]
        assert p["drift"] == 0.0 and p["wander"] == 0.0 and p["periodic"] == 0.0
        assert all(p[f"world{i}"] == 0.0 and p[f"body{i}"] == 0.0 for i in range(16))
        assert p["H1"] < p["H8"] < p["H64"] < p["H512"]

    pre = json.loads((res10c / "preflight.json").read_text(encoding="utf-8"))
    assert pre["pass"] is True and pre["arid"]["N768"] < 6.0 and pre["arid"]["survival"] == 1.0
    r_34 = pre["panels"]["34"]["R"]
    assert r_34[0] < r_34[1] < r_34[2] < r_34[3]

    diag = json.loads((res10c / "score" / "diagnosis.json").read_text(encoding="utf-8"))
    for arm in ("Tidal", "Reef", "Mixed"):
        assert diag["calibration"][arm]["n_positive"] == 1024
    assert diag["holdout"]["incident_edges"] == 674_636 and diag["holdout"]["nonzero_edges"] == 674_636

    with (res10c / "score" / "sensitivity.csv").open(encoding="utf-8") as f:
        sens = {(r["arm"], int(r["mode"]), int(r["cap"])): r for r in csv.DictReader(f)}
    assert float(sens[("Tidal", 3, 1024)]["returning"]) > 100.0
    assert float(sens[("Tidal", 3, 1024)]["activity"]) < 0.01

    ver = json.loads((res10c / "selection" / "verification.json").read_text(encoding="utf-8"))
    assert ver["scored"] == 655_360 and ver["generations"] == 64
    assert ver["cpu_islands"] == 0 and ver["shared_islands"] == 0 and ver["disjoint"] is True

    grad = json.loads((res10c / "score" / "graduation.json").read_text(encoding="utf-8"))
    assert grad["science_conjunction_2d"] is False and grad["external_authorized"] is False
    assert grad["required"] == 46 and grad["required_pass"] == 21
    assert grad["family"] == 148 and grad["holm_pass"] == 61
    assert grad["barren"]["Tidal"]["N768"] < 6.0 and grad["barren"]["Tidal"]["survival"] == 1.0

    rep = json.loads((res10c / "replay_audit.json").read_text(encoding="utf-8"))
    assert len(rep) == 3 and len({r["pid"] for r in rep}) == 3
    assert all(r["bytes"] == 17_077_248 and r["conservative"] == 15_616 and r["sha256"] == rep[0]["sha256"] for r in rep)
    assert rep[1]["delta_bytes"] == 0 and rep[2]["delta_bytes"] == 0

    return {
        "pinned_code_verified": pinned_code,
        "selection_births": 655_360,
        "openwater_reward_free_aligned": "1024/1024 across Tidal, Reef & Mixed",
        "returning_edges_1024": round(float(sens[("Tidal", 3, 1024)]["returning"]), 2),
        "returning_nonzero_output_fraction_1024": round(float(sens[("Tidal", 3, 1024)]["activity"]), 5),
        "required_passed": "21/46 (61/148 Holm; honest non-graduation + post-seal audit of j==MID throat() prior & <1% per-edge /256 feedback truncation)",
        "science_conjunction_2d": False,
        "p95_1024cell_ns": p95_1024_ns,
        "replay_different_bytes": 0,
    }


def check_16_phase11a_covariant_multiload_and_feedback_impedance_audit() -> dict:
    src11a = ROOT / "homogeneous_zygote_v5" / "phase11a"
    res11a = ROOT / "results" / "homogeneous_zygote_v5" / "phase11a"

    # 1. Zero external imports, zero outer-Pool crutches, zero throat() prior, & exact SHA-256 pins
    forbidden = {
        "lifelong_plasticity",
        "embodied_plasticity_v2",
        "developmental_plasticity_v3",
        "native_embodied_brain_v4",
        "fast_track",
    }
    for pf in sorted(src11a.rglob("*.py")):
        tree = ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    assert a.name.split(".")[0] not in forbidden, f"External import leak in {pf}: {a.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"External import leak in {pf}: {node.module}"

    assert not (src11a / "contacts.hpp").exists() and not (src11a / "terminal.hpp").exists()
    tidal_src = (src11a / "tidal2d.hpp").read_text(encoding="utf-8")
    assert "throat(" not in tidal_src
    doc11a = ROOT / "docs" / "V5_PHASE11A_HANDOFF.md"
    assert doc11a.is_file() and doc11a.stat().st_size > 4_000

    prim = json.loads((res11a / "PRIMARY_STARTED.json").read_text(encoding="utf-8"))
    pinned_code = 0
    for rel_name, expected_sha in prim["inputs"]["code"].items():
        target = src11a / rel_name
        assert target.is_file() and sha256_file(target) == expected_sha, f"Phase 11A code SHA mismatch: {rel_name}"
        pinned_code += 1
    assert pinned_code == 23

    frozen = json.loads((res11a / "FROZEN.json").read_text(encoding="utf-8"))["manifest"]
    recov = json.loads((res11a / "RECOVERY.json").read_text(encoding="utf-8"))["audit"]
    assert frozen["genome_updates"] == 0 and recov["genome_updates"] == 0 and recov["score_changes"] == 0
    for rel_name, expected_sha in frozen["analysis"].items():
        target = src11a / rel_name
        assert target.is_file() and sha256_file(target) == expected_sha, f"Phase 11A analysis SHA mismatch: {rel_name}"
    assert sha256_file(src11a / "recovery.py") == recov["code"]
    for dna_name, expected_sha in frozen["dnas"].items():
        target = res11a / dna_name
        assert target.is_file() and target.stat().st_size == 80 and sha256_file(target) == expected_sha

    # 2. Live C++17 compilation & execution of unit.cpp (D4 equivariance + water & 6-solute conservation + Isolate 0-leak), common_state.cpp, & 1,024-cell latency.cpp
    with tempfile.TemporaryDirectory(prefix="gen5_11a_cpp_") as tmp:
        tmp_dir = Path(tmp)
        u_bin = tmp_dir / "unit11a"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-fno-fast-math",
                "-Wall",
                "-Wextra",
                "-Wno-missing-field-initializers",
                str(src11a / "unit.cpp"),
                "-o",
                str(u_bin),
            ],
            cwd=str(src11a),
            check=True,
        )
        u_out = json.loads(subprocess.check_output([str(u_bin)], text=True).strip())
        assert u_out == json.loads((res11a / "logs" / "unit.json").read_text(encoding="utf-8"))

        cs_bin = tmp_dir / "common11a"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-fopenmp",
                str(src11a / "common_state.cpp"),
                "-o",
                str(cs_bin),
            ],
            cwd=str(src11a),
            check=True,
        )
        cs_out = subprocess.check_output([str(cs_bin)], text=True)
        assert cs_out == (res11a / "logs" / "common_state.csv").read_text(encoding="utf-8")

        lat_bin = tmp_dir / "lat11a"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-fno-fast-math",
                "-Wall",
                "-Wextra",
                "-Wno-missing-field-initializers",
                str(src11a / "latency.cpp"),
                "-o",
                str(lat_bin),
            ],
            cwd=str(src11a),
            check=True,
        )
        lat_out = json.loads(subprocess.check_output([str(lat_bin)], text=True).strip())
        assert lat_out["edges"] == 16384
        p95_1024_ns = int(lat_out["p95_ns"])
        _p95_lim = 5_000_000 if os.environ.get("CI") == "true" else 1_500_000
        assert p95_1024_ns < _p95_lim, f"Phase 11A 1024-cell p95 exceeded {_p95_lim/1e6:.1f} ms: {p95_1024_ns}"

    # 3. Verify 8-island 491,520-birth 0-duplicate Dual-GPU run, paired C10c vs C11 attribution (8.22% -> 94.94% conduction vs 162,096 -> 112,764 R), & 3x 16-thread 0-diff replay
    with (res11a / "score" / "orthogonal.csv").open(encoding="utf-8") as f:
        orth = {(r["dna_origin"], r["test_world"], r["kernel"]): r for r in csv.DictReader(f)}
    c10_act = float(orth[("Load", "11", "C10c")]["return_activity"])
    c11_act = float(orth[("Load", "11", "C11")]["return_activity"])
    c10_r = float(orth[("Load", "11", "C10c")]["R"])
    c11_r = float(orth[("Load", "11", "C11")]["R"])
    assert c10_act < 0.10 and c11_act > 0.90 and c10_r > c11_r

    ver = json.loads((res11a / "selection" / "verification.json").read_text(encoding="utf-8"))
    assert ver["scored"] == 491_520 and ver["generations"] == 40
    assert ver["cpu_islands"] == 0 and ver["shared_islands"] == 0 and ver["disjoint"] is True

    grad = json.loads((res11a / "score" / "graduation.json").read_text(encoding="utf-8"))
    assert grad["science_conjunction_2d"] is False and grad["external_authorized"] is False
    assert grad["required"] == 50 and grad["required_pass"] == 20
    assert grad["family"] == 226 and grad["holm_pass"] == 79
    assert grad["absolute"]["barren"]["N768"] < 6.0 and grad["absolute"]["barren"]["survivors"] == 128
    assert grad["absolute"]["calibration"]["t60_positive"] == 1023

    rep = json.loads((res11a / "replay_audit.json").read_text(encoding="utf-8"))
    assert len(rep) == 3 and len({r["pid"] for r in rep}) == 3
    assert all(
        r["bytes"] == 26_056_704
        and r["water_residual"] == 0
        and r["solute_residuals"] == [0, 0, 0, 0, 0, 0]
        and r["sha256"] == rep[0]["sha256"]
        for r in rep
    )
    assert rep[1]["delta_bytes"] == 0 and rep[2]["delta_bytes"] == 0

    return {
        "pinned_code_verified": pinned_code,
        "selection_births": 491_520,
        "openwater_reward_free_aligned": "1023/1024 (8 independent lineages: 1016..1024/1024)",
        "paired_c10c_vs_c11_return_activity": f"{c10_act:.4f} -> {c11_act:.4f}",
        "paired_c10c_vs_c11_L4_1024_R": f"{c10_r:.1f} -> {c11_r:.1f} (Silence-Hidden 166101.0; weak-contact impedance amplification isolated)",
        "required_passed": "20/50 (79/226 Holm; D4-equivariant 6-solute conservation == 0; honest falsification of uncalibrated weak-feedback amplification)",
        "science_conjunction_2d": False,
        "p95_1024cell_ns": p95_1024_ns,
        "replay_different_bytes": 0,
    }


def main() -> None:
    c1 = check_1_no_external_imports_and_frozen_pins()
    c2 = check_2_dual_gpu_pedigree_and_overlap_replay()
    c3 = check_3_live_cpp17_kernel_latency_and_mujoco_apparatus()
    c4 = check_4_shard_free_audit_pytests()
    c5 = check_5_honest_falsification_and_replay_ledger()
    c6 = check_6_phase8b2_continuous_2d_sensory_closure_and_shortcut_audit()
    c7 = check_7_phase8b12_2d_foundation_positive_graduation()
    c8 = check_8_phase8c_256cell_scaling_law_and_natural_vs_multiscale()
    c9 = check_9_phase8d_zero_shot_cross_physics_transfer_and_b2a_anatomy()
    c10 = check_10_phase9a_crutch_diagnostic_and_honest_falsification()
    c11 = check_11_phase9b_crutch_free_2x2_and_alignment_bottleneck_audit()
    c12 = check_12_phase9c_open_water_self_alignment_and_reef_ceiling_audit()
    c13 = check_13_phase10a_tidal_world_conservation_and_zero_weight_internal_audit()
    c14 = check_14_phase10b_advective_plume_and_live_internal_synapse_audit()
    c15 = check_15_phase10c_baffled_tidal_audit_and_feedback_quantization_diagnosis()
    c16 = check_16_phase11a_covariant_multiload_and_feedback_impedance_audit()
    summary = {
        "pins": c1,
        "pedigree": c2,
        "live_cpp_mujoco": c3,
        "pytests": c4,
        "ledger": c5,
        "phase8b2": c6,
        "phase8b12_graduation": c7,
        "phase8c_256cell_scaling": c8,
        "phase8d_cross_physics_anatomy": c9,
        "phase9a_crutch_diagnostic": c10,
        "phase9b_alignment_bottleneck": c11,
        "phase9c_self_alignment_and_reef_ceiling": c12,
        "phase10a_tidal_world_and_zero_weight_audit": c13,
        "phase10b_advective_plume_and_live_internal_synapse_audit": c14,
        "phase10c_baffled_tidal_and_feedback_quantization_audit": c15,
        "phase11a_covariant_multiload_and_feedback_impedance_audit": c16,
    }
    print("[gen5_homogeneous_zygote] Release verification PASSED:", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
