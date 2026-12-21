"""From this directory, use source env.sh and "$P" -B verify.py."""

import runtime
import json, sys, shutil, subprocess, os, tempfile
from pathlib import Path

scratch = tempfile.TemporaryDirectory(dir=runtime.ROOT)
for key, leaf in [
    ("WARP_CACHE_PATH", "warp"),
    ("CUDA_CACHE_PATH", "cuda"),
    ("XDG_CACHE_HOME", "xdg"),
    ("TMPDIR", "tmp"),
    ("HOME", "home"),
]:
    p = Path(scratch.name) / leaf
    p.mkdir()
    os.environ[key] = str(p)
import numpy as np
import pipeline as src, audit_math as check
from parity import parity


def replay(lib, exam):
    label = "blind" if exam else "selection"
    genes = src.blindgenes() if exam else src.panel()
    s, r, p, stats = src.run(lib, exam, genes)
    raw = np.load(f"raw/{label}.npz")
    prev = json.loads(Path(f"raw/{label}.json").read_text())
    for k in ["n", "checks", "sha"]:
        assert stats[k] == prev[k], (label, k)
    check.close(s, raw["scores"], 0)
    _, jobs, data = src.jobs_and_streams(exam, genes.shape[1])
    # Validate noise schedule and independent intentions.
    assert (np.linalg.norm(data[2], axis=-1) <= 1.2).all()
    if not exam:
        check.close(data[0][:8, 1000:2000, :50], 10 * data[0][8:, 1000:2000, :50], 0)
        check.close(data[0][:8, 2000:], data[0][8:, 2000:], 0)
        check.close(data[1][:8, 20:40], 10 * data[1][8:, 20:40], 0)
        check.close(data[2][:8], data[2][8:], 0)
        assert not s[2:, ..., 3].any()
        check.close(s[2:, :, :, 0], s[2:, :, :, 1], 0)
        check.close(s[2:, :, :, 0], s[2:, :, :, 2], 0)
        scores = 2 * s[..., :2].sum(-1).mean((-2, -1))
        rows = check.read("selection")
        check.close([float(v["score"]) for v in rows], scores.ravel())
        assert stats["checks"] == 36864000
        champions = src.loadgenes()
        for i, c in enumerate(scores.argmax(-1)):
            g = champions[i]
            assert g.dtype == np.float32 and g.nbytes == 244 + 8 * (i % 2)
            assert int(rows[i * 8 + c]["frozen"]) == 1
            check.close(g, genes[i, c, : len(g)], 0)
        assert len(set(src.digest(x) for x in champions)) == 4
    else:
        check.close(p, raw["probe"], 0)
        check.close(r.astype("f"), raw["rec"], 0)
        assert (
            stats["checks"]
            == 6
            * 32
            * sum(x.bit_count() for x in [10, 160, 0, 40, 170])
            * (240 + 24 + 30)
            * 200
        )
        check.close(r[[1, 3], :, :, :60], r[[4, 5], :, :, :60], 0)
        assert (
            np.abs(r[[1, 3], :, :, 60:] - r[[4, 5], :, :, 60:]).sum((1, 2, 3, 4)) > 0
        ).all()
        check.stats(r, p)
        # Check every exported row against full precision replay.
        from analysis import analyze

        with tempfile.TemporaryDirectory(dir="tmp") as temp:
            saved = Path.cwd()
            try:
                os.chdir(temp)
                Path("results").mkdir()
                analyze(s, r, p)
                for f in Path("results").iterdir():
                    assert f.read_bytes() == (saved / f).read_bytes(), f
            finally:
                os.chdir(saved)
    check.observer(s, r, genes, jobs, data[2])
    worst = max(np.max(arr) for d in [stats, prev] for arr in d["p99_ms"].values())
    assert worst < 0.2, worst
    return dict(
        lives=stats["n"],
        torque_checks=stats["checks"],
        max_abs_disconnected=0,
        sha256_replay_equal=True,
        observer_seconds=stats["n"] * 330,
        p99_max_ms=worst,
        replay_s=stats["seconds"],
    )


def main():
    assert __debug__
    record = sys.argv[1:] == ["--record"]
    assert record or len(sys.argv) == 1
    src.check("initial", "sources", "training", "native", "frozen", "stage2")
    if not record:
        src.check("checksums")
    t = check.evolution()
    from gpu_engine import init

    init()
    audit = dict(
        training_lives=983040,
        formal_generations=len(t["gens"]),
        gen_seconds=t["L"],
        gpu_overflows=0,
        gpu_torque_checks=sum(g[k][4] for g in t["gens"] for k in ["quad", "crawler"]),
        gpu_torque_nonzero=0,
        gpu_full_audit_generations=[1, 60],
        pilot_extra_lives=16384 if t["L"] != 240 else 0,
        global_Holm=90,
        pretraining_parity=parity("recheck"),
        champion_parity=parity("winners", src.loadgenes()),
    )
    lib = src.compile_native("independent")
    audit["selection"] = replay(lib, False)
    audit["blind"] = replay(lib, True)
    audit["worst_p99_ms"] = max(audit[k]["p99_max_ms"] for k in ["selection", "blind"])
    audit["engineering"] = "PASS"
    audit["utc"] = src.utc()
    if record:
        assert not Path("checksums.sha256").exists()
        src.dump("results/audit.json", audit)
    else:
        src.check("checksums")
        assert (
            json.loads(Path("results/audit.json").read_text())["engineering"] == "PASS"
        )
    print(json.dumps(audit, indent=2))
    print(
        "PASS: all native FP64 life logs identical, observer, origins, controls, 90 exact tests, parity and hashes"
    )


if __name__ == "__main__":
    try:
        main()
    finally:
        scratch.cleanup()
        for tag in ["independent", "winners", "recheck"]:
            Path(f"tmp/{tag}.so").unlink(missing_ok=True)
    size = sum(p.stat().st_size for p in Path(".").rglob("*") if p.is_file())
    print("archive bytes", size)
    assert size < 30000000
