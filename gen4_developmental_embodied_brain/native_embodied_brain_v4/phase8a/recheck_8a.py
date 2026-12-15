"""Offline Phase 8A verifier. Run with python -B and --readonly --full from any directory."""

import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.update(
    PYTHONDONTWRITEBYTECODE="1",
    PYTHONHASHSEED="0",
    CUDA_VISIBLE_DEVICES="",
    PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    NUMEXPR_NUM_THREADS="1",
    PYTHONPATH=str(ROOT),
    MUJOCO_GL="egl",
)


def check_tree():
    from native_embodied_brain_v4.phase8a.panel import R, HERE, digest

    handoff = ROOT / "docs/V4_PHASE8A_HANDOFF.md"
    roots = [R, HERE]
    entries = sorted([handoff, *roots, *(p for d in roots for p in d.rglob("*"))])
    manifest = R / "SHA256SUMS"
    actual = {}
    for p in entries:
        assert not p.is_symlink(), p
        expected = 0o555 if p.is_dir() else 0o444
        assert p.stat().st_mode & 0o777 == expected, p
        if p.is_file() and p != manifest:
            actual[p.relative_to(ROOT).as_posix()] = digest(p)
    expected = "".join(f"{v}  {k}\n" for k, v in sorted(actual.items()))
    assert manifest.read_text() == expected, "Check SHA256SUMS from the workspace root"
    return len(actual), digest(manifest)


def run_tests():
    import subprocess

    for path in (
        "phase7c_bis/tests/test_phase7cbis_gates.py",
        "phase7d4/tests/test_phase7d4_gates.py",
        "phase7d4/tests/test_phase7d4_transfer.py",
        "phase8a/tests/test_phase8a_audit.py",
    ):
        print(path, flush=True)
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "pytest",
                "-q",
                "-p",
                "no:cacheprovider",
                "native_embodied_brain_v4/" + path,
            ],
            cwd=ROOT,
            check=True,
        )


def main():
    import argparse

    if not __debug__:
        raise RuntimeError("Run without optimization. Assertions are required.")
    parser = argparse.ArgumentParser()
    parser.add_argument("--readonly", required=True, action="store_true")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    signature = check_tree()
    print("Phase 8A sealed files and manifest", signature, flush=True)
    from native_embodied_brain_v4.phase8a.panel import R, verify
    from native_embodied_brain_v4.phase8a.evidence import audit, read
    from native_embodied_brain_v4.phase8a.upstream import snapshot

    locked = verify()
    before = read(R / "upstream.before.json")
    assert before == read(R / "upstream.after.json")
    print(
        "Frozen checkpoint",
        locked["checkpoint"],
        "upstream",
        before["release"],
        flush=True,
    )
    if args.full:
        run_tests()
        from native_embodied_brain_v4.phase8a import analysis, risk, breakdown, viewer

        assert snapshot() == before
        print(
            "Upstream pins OK. Rebuilding raw digests, all Newton peaks and numerical receipts.",
            flush=True,
        )
        evidence = audit()
        assert evidence == read(R / "replay_audit.json")
        print(
            "Two independent replays, complete byte match",
            evidence["per_run"],
            flush=True,
        )
        scores = analysis.outputs()
        measured = risk.outputs()
        extra = breakdown.outputs(measured["risk_worlds.csv"])
        analysis.export({**scores, **measured, **extra}, check=True)
        assert viewer.build() == (R / "paired_view.html").read_text()
        print(
            "Both estimands, trial pairs, Holm family, exact sign flips, CIs, subgroup AUCs and attributions OK",
            flush=True,
        )
        assert check_tree() == signature
    print("PASS Phase 8A offline read-only", flush=True)


if __name__ == "__main__":
    main()
