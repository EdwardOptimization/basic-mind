import os, sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["TMPDIR"] = os.getcwd()
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay import replay_all, replay
from soup_3d_m7 import check, sha, json, Path


def verify(build=False):
    assert __debug__
    for f, h in json.loads(Path("frozen.json").read_text()).items():
        assert sha(f) == h, f
    assert sha("soup_3d_m7.py") == sha("../m6b_root_imagined_emergence/soup_3d_m6b.py")
    physics = check()
    assert physics == json.loads(Path("physics_check.json").read_text()) and not any(
        physics["error"].values()
    )
    from independent import independent
    from report import render
    from controls_check import controls

    audit = controls() | independent()
    meta = [replay(f, True) for f in sorted(Path("raw").glob("*.npz"))]
    counts = [sum(v) for v in zip(*meta)]
    assert counts == [1920000, 9600000, 10]
    audit.update(
        m1_max_error=max(physics["error"].values()),
        formal_ticks=counts[0],
        depth_samples=counts[1],
        preflip_equal=counts[2] == 10,
        frozen_unchanged=counts[2] == 10,
    )
    if build:
        Path("results/audit.json").write_text(json.dumps(audit, indent=2))
        Path("REPORT.md").write_text(render())
        return
    assert json.loads(Path("results/audit.json").read_text()) == audit
    assert render() == Path("REPORT.md").read_text()
    files = inventory()
    assert files == Path("checksums.sha256").read_text()
    print(
        "AST / priors / SE(2) / symmetry / statistics / report / SHA passed", flush=True
    )
    ticks = replay_all()
    assert ticks == audit["formal_ticks"]
    print(
        "PASS",
        ticks,
        "ticks",
        ticks * 5,
        "depth samples",
        len(files.splitlines()),
        "SHA-256",
    )


def inventory():
    return "".join(
        sha(f) + "  " + str(f) + "\n"
        for f in sorted(Path(".").rglob("*"))
        if f.is_file()
        and f.name != "checksums.sha256"
        and f.parts[0] not in ["mpl", "torchinductor_quyaonan", "__pycache__"]
    )


if __name__ == "__main__":
    assert len(sys.argv) == 1
    verify()
