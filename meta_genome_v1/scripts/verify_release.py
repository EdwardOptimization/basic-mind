#!/usr/bin/env python3
"""End-to-end verifier for sealed Meta-Genome v1 (D113-D118) release artifacts."""
from __future__ import annotations

import ctypes as ct
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OBSERVER_DIR = ROOT / "observer"
D116_SRC = ROOT / "studies" / "d116_two_step_holdout" / "src"

EXPECTED_V1_ALL_SHA256 = "6d01eb921b029f225c27fa17dd40e92c2b8014cef8f8be29efd51597ed3b424a"
EXPECTED_V1_SEED0_SHA256 = "7c8e7e525da34b5e8c40eca8e3ecdcff4a6614fac6638233e2686eaef7d4752d"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sealed_hashes_and_observer() -> dict:
    v1_all = OBSERVER_DIR / "v1_all.bin"
    v1_seed0 = OBSERVER_DIR / "v1_seed0.bin"
    release_meta = json.loads((OBSERVER_DIR / "release.json").read_text())

    assert v1_all.stat().st_size == 3200, f"Expected 3200 bytes, got {v1_all.stat().st_size}"
    assert v1_seed0.stat().st_size == 200, f"Expected 200 bytes, got {v1_seed0.stat().st_size}"
    assert sha256_file(v1_all) == EXPECTED_V1_ALL_SHA256 == release_meta["primary"]
    assert sha256_file(v1_seed0) == EXPECTED_V1_SEED0_SHA256 == release_meta["files"]["v1_seed0.bin"]
    assert v1_all.read_bytes()[:200] == v1_seed0.read_bytes()

    # Run zero-dependency C++17 observer self-test (compiles mg1_shadow.cc + replays 3,072 witness contacts)
    proc = subprocess.run(
        [sys.executable, "-B", str(OBSERVER_DIR / "mg1_shadow.py")],
        cwd=str(OBSERVER_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "verified 3072 observations" in proc.stdout, proc.stdout

    # Check required sealed study reports exist
    required_reports = [
        ROOT / "docs" / "META_GENOME_V1_HANDOFF.md",
        ROOT / "studies" / "d113_primitives" / "REPORT.md",
        ROOT / "studies" / "d114_outer_evolution" / "REPORT.md",
        ROOT / "studies" / "d115_calibration_delivery" / "REPORT.md",
        ROOT / "studies" / "d116_two_step_holdout" / "REPORT.md",
        ROOT / "studies" / "d117_bio_muon_falsification" / "REPORT.md",
        ROOT / "studies" / "d118_dormant_branching" / "REPORT.md",
    ]
    for rp in required_reports:
        assert rp.is_file() and rp.stat().st_size > 500, f"Missing or empty report: {rp}"

    return {"observer_stdout": proc.stdout.strip(), "reports_checked": len(required_reports)}


def _build_d116_holdout_worlds_subset(worlds_per_rep: int = 8) -> np.ndarray:
    """Deterministic prefix of D116's 20,000,000+ two-step hidden-latch holdout worlds."""
    reps, full_worlds, words, offset = 16, 512, 9, 20_000_000
    size = reps * full_worlds
    ids = np.arange(offset, offset + size, dtype=np.uint64)
    h = np.random.default_rng([116, 20261213, 1])
    d = np.zeros((size, words), dtype=np.uint32)
    d[:, 0] = ids * np.uint64(2654435761) + np.uint64(0x640DB9D7)
    d[:, 1] = 116
    d[:, 2] = h.integers(2, 5, size)
    d[:, 3] = 6
    d[:, 4] = h.choice((0, 4, 5), size)
    d[:, 5] = h.integers(3, size=size)
    d[:, 6] = h.choice((0, 3, 15, 31), size)
    d[:, 8] = np.random.default_rng([116, 20261213, 2]).integers(2**32, size=size, dtype=np.uint32)
    return np.ascontiguousarray(d.reshape(reps, full_worlds, words)[:, :worlds_per_rep, :])


def verify_two_step_holdout_cross_witness_parity(worlds_per_rep: int = 8) -> dict:
    """Compile packed mg1::Brain and zero-shared-header audit::Machine and verify 100% bit-exact parity."""
    raw = np.frombuffer((OBSERVER_DIR / "v1_all.bin").read_bytes(), dtype=np.int8).reshape(16, 200)
    # Build [16, 3, 204] policies: Arm 0 = v1, Arm 1 = NOELIG (flag 4), Arm 2 = FORK_NOSEEK (flag 1<<30)
    policies = np.zeros((16, 3, 204), dtype=np.int8)
    policies[:, :, :200] = raw[:, None, :]
    policies[:, 1, 200:].view(np.uint32)[:, 0] = np.uint32(4)          # NOELIG
    policies[:, 2, 200:].view(np.uint32)[:, 0] = np.uint32(1 << 30)    # FORK post-shift NOSEEK

    worlds_by_rep = _build_d116_holdout_worlds_subset(worlds_per_rep=worlds_per_rep)
    attempts, actions, bins, event_words = 1024, 2, 64, 16

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        host_so = tmp_path / "lock_host.so"
        wit_so = tmp_path / "lock_witness.so"
        for src_name, out_so in (("lock_host.cc", host_so), ("lock_witness.cc", wit_so)):
            subprocess.run(
                [
                    "g++", "-std=c++17", "-O3", "-Wall", "-Wextra",
                    "-fopenmp", "-fPIC", "-shared",
                    str(D116_SRC / src_name), "-o", str(out_so),
                ],
                check=True,
            )

        def bind_measure(so_path: Path):
            fn = ct.CDLL(str(so_path)).measure
            fn.argtypes = [
                ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_int,
                ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ]
            fn.restype = ct.c_int
            return fn

        fn_host = bind_measure(host_so)
        fn_wit = bind_measure(wit_so)

        v1_net, noelig_net = [], []
        v1_post_hits, fork_post_hits = 0, 0
        total_fields_verified = 0

        for rep in range(16):
            g = np.ascontiguousarray(policies[rep])
            w = np.ascontiguousarray(worlds_by_rep[rep])
            shape = (len(g), len(w))

            vals_h = np.empty((*shape, bins), dtype=np.int32)
            vals_w = np.empty((*shape, bins), dtype=np.int32)
            # Full step-by-step action & receipt trace check on rep 0
            check_trace = rep == 0
            det_h = np.empty((*shape, attempts * actions, event_words), dtype=np.uint32) if check_trace else None
            det_w = np.empty((*shape, attempts * actions, event_words), dtype=np.uint32) if check_trace else None
            clk = ct.c_float()

            rc1 = fn_host(
                g.ctypes.data, w.ctypes.data, len(w), len(g), attempts,
                vals_h.ctypes.data, det_h.ctypes.data if check_trace else None, ct.byref(clk),
            )
            rc2 = fn_wit(
                g.ctypes.data, w.ctypes.data, len(w), len(g), attempts,
                vals_w.ctypes.data, det_w.ctypes.data if check_trace else None, ct.byref(clk),
            )
            assert rc1 == 0 and rc2 == 0
            np.testing.assert_array_equal(vals_h, vals_w)
            total_fields_verified += vals_h.size
            if check_trace:
                np.testing.assert_array_equal(det_h, det_w)
                total_fields_verified += det_h.size

            v1_net.append(float(vals_h[0, :, 0].mean()) / attempts)
            noelig_net.append(float(vals_h[1, :, 0].mean()) / attempts)
            v1_post_hits += int((vals_h[0, :, 29] > 0).sum())
            fork_post_hits += int((vals_h[2, :, 29] > 0).sum())

        mean_v1 = float(np.mean(v1_net))
        mean_noelig = float(np.mean(noelig_net))
        assert mean_v1 > mean_noelig + 5.0, f"Expected strong gap-eligibility gain, got {mean_v1} vs {mean_noelig}"
        assert v1_post_hits > fork_post_hits * 10, (
            f"Expected active curiosity to unlock >>10x more shifted worlds: {v1_post_hits} vs {fork_post_hits}"
        )

    return {
        "fields_bit_exact": total_fields_verified,
        "mean_v1_net_per_trial": round(mean_v1, 4),
        "mean_noelig_net_per_trial": round(mean_noelig, 4),
        "shifted_worlds_unlocked_with_curiosity": f"{v1_post_hits}/{16 * worlds_per_rep}",
        "shifted_worlds_unlocked_without_curiosity": f"{fork_post_hits}/{16 * worlds_per_rep}",
    }


def main() -> None:
    obs = verify_sealed_hashes_and_observer()
    parity = verify_two_step_holdout_cross_witness_parity(worlds_per_rep=8)
    print("[meta_genome_v1] Release verification PASSED:", json.dumps({**obs, **parity}, ensure_ascii=False))


if __name__ == "__main__":
    main()
