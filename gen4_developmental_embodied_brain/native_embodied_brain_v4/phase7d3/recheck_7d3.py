"""Offline audit entry. Run from the root with python -B .../recheck_7d3.py --readonly --full."""
import argparse
import json
import hashlib
import os
from pathlib import Path
import subprocess
import sys

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[1]
REPORT = ROOT / "docs/V4_PHASE7D3_HANDOFF.md"
RESULT = ROOT / "results/native_embodied_brain_v4/phase7d3"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest():
    return sorted([REPORT] + [p for d in (CODE, RESULT) for p in d.rglob("*")
                               if p.is_file() and p != RESULT / "SHA256SUMS"])


def seals():
    entries = {p.relative_to(ROOT).as_posix(): digest(p) for p in manifest()}
    known = {}
    for row in (RESULT / "SHA256SUMS").read_text().splitlines():
        value, path = row.split(maxsplit=1)
        assert path not in known
        known[path] = value
    assert entries == known, ([k for k, v in entries.items() if known.get(k) != v], known.keys()-entries.keys())
    for base in (CODE, RESULT):
        for path in (base, *base.rglob("*")):
            assert not path.is_symlink() and (path.stat().st_mode & 0o777) == (0o555 if path.is_dir() else 0o444), path
    print("Manifest and read-only modes verified", len(entries), flush=True)
    return entries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--readonly", action="store_true", required=True)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    if not __debug__ or not sys.dont_write_bytecode:
        raise RuntimeError("Use python -B with assertions enabled")
    os.chdir(ROOT)
    os.environ.update(PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0",
                      PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      NUMEXPR_NUM_THREADS="1", MKL_NUM_THREADS="1", CUBLAS_WORKSPACE_CONFIG=":4096:8",
                      MUJOCO_GL="egl")
    sys.path.insert(0, str(ROOT))
    records = seals()
    from native_embodied_brain_v4.phase7d3.upstream import snapshot
    from native_embodied_brain_v4.phase7d3.audit_results import audit, timing_report, read
    from native_embodied_brain_v4.phase7d3.run_phase7d3_benchmark import source_pins
    from native_embodied_brain_v4.phase7d3.meta_verify import validate
    from native_embodied_brain_v4.phase7d3.checkpoint import safe, MODEL
    from native_embodied_brain_v4.phase7d3.collect import CACHE
    from native_embodied_brain_v4.phase7d3.evidence.summarize import validate_tables
    before = read(RESULT / "upstream.before.json")
    assert before == read(RESULT / "upstream.after.json") == snapshot()
    assert digest(RESULT / "upstream.before.json") == digest(RESULT / "upstream.after.json")
    f = read(RESULT / "FROZEN.json")
    assert source_pins() == f["code"]
    primary = read(RESULT / "PRIMARY_STARTED.json")
    assert primary["frozen"] == digest(RESULT / "FROZEN.json") and primary["time"] > f["unix_sec"]
    assert primary["model"] == f["sha256"] == digest(MODEL)
    assert f["plan"] == "20b4a6a6f84dcd34483b0f1f4f334c2b8c6a7bab72fc197ef3e344aed2c3cd04"
    assert f["upstream"] == digest(RESULT/"upstream.before.json")
    for key, folder in (("training", CACHE), ("meta_train", RESULT / "meta")):
        assert f[key] == {str(p.relative_to(folder)): digest(p) for p in folder.rglob("*") if p.is_file()}
    blob = safe(MODEL)
    gene = validate()
    assert gene == blob["train_stats"]["meta"] and f["gene"] == gene["gene"] == blob["gene"].tolist()
    a = audit()
    assert a == read(RESULT / "replay_audit.json")
    contacts = json.loads(json.dumps(timing_report()))
    assert contacts == read(RESULT / "witness_audit.json")
    assert gene["G3D"]["scalars_per_gene"] > 100
    validate_tables()
    print("Replays OK", {k:a[k] for k in ("threads", "digests_compared", "float64_leaves","differences")},
          "substeps", contacts["samples"], "upstream",before["validated"], flush=True)
    if args.full:
        def call(*cmd):
            subprocess.run([sys.executable, "-B", "-m", *cmd], check=True)
        for tests in (CODE.parent/"phase7c_bis/tests/test_phase7cbis_gates.py",
                      CODE/"tests/test_phase7d3_gates.py", CODE/"tests/test_phase7d3_transfer.py"):
            call("pytest", "-q", "-p", "no:cacheprovider", str(tests))
        for module, saved in (("transfer_diagnostics","transfer_diagnostics"), ("readout_audit","readout_audit")):
            raw = subprocess.check_output([sys.executable, "-B", "-m","native_embodied_brain_v4.phase7d3." + module])
            assert json.loads(raw) == read(RESULT/(saved+".json")), module
        assert snapshot() == before
        assert records == seals()
    print("Phase 7D-3 archive verified. No retraining and no new benchmark openings.")


if __name__ == "__main__":
    main()
