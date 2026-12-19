from replay import replay
from formal import check, forbid
from independent import *
from soup_3d_m5 import tiny, twitch
import hashlib, inspect, sys, subprocess
from multiprocessing import Pool


def digest(file):
    with open(file, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def manifest():
    files = sorted(
        p
        for p in Path(".").rglob("*")
        if p.is_file()
        and not any(
            s.startswith(".") or s in ("__pycache__", "torchinductor_quyaonan")
            for s in p.parts
        )
        and p.name != "checksums.sha256"
    )
    return "".join(f"{digest(p)}  {p}\n" for p in files)


def same(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def isolation():
    for file in ["train_m5", "slots_z", "world_model_3d", "run_m5", "soup_3d_m5"]:
        code = Path(file + ".py").read_text()
        assert "qfrc_actuator" not in code
        if file in ["slots_z", "world_model_3d", "train_m5"]:
            assert not any(
                s in code
                for s in (
                    "body_mass",
                    "geom_friction",
                    "MjModel",
                    "worlds",
                    "switch(",
                    "clock",
                    "time.",
                )
            )
    assert list(inspect.signature(SlotBank.observe).parameters) == [
        "self",
        "s",
        "a",
        "R",
        "y",
    ]
    assert list(inspect.signature(WorldNet.encode).parameters) == [
        "self",
        "s",
        "a",
        "y",
    ]
    assert list(inspect.signature(WorldNet.forward).parameters) == [
        "self",
        "s",
        "a",
        "A",
        "R",
        "z",
    ]
    x = np.random.default_rng(3).normal(size=(12, 8, 13)).astype("f")
    y = x.copy()
    y[..., 12] = 0
    same(sensors(x).cpu().numpy(), sensors(y).cpu().numpy())


def prefix(f):
    s = f["state"]
    assert (s[:, 12:, 8] == 0).all()
    assert (f["z"][:, 36:] == 0).all()
    for k, v in f.items():
        if k == "A":
            continue
        same(v[:, 12:24], v[:, 24:36])
        for j in range(12):
            until = next(iter(np.flatnonzero(s[:, j, 8])), 1260)
            stop = until if k == "state" else min(1260, until + 1)
            same(v[:stop, j], v[:stop, j + 24])
    for j in range(12):
        for k in range(5):
            slot = s[s[:, j, 8] > k, j, 10 + k * 4 : 14 + k * 4]
            if len(slot):
                assert (slot == slot[0]).all() and slot[0].nbytes == 16


@t.no_grad()
def audit():
    hp = check()
    isolation()
    t.autograd.grad = t.autograd.backward = t.Tensor.backward = forbid
    cfg = json.loads(Path("frozen.json").read_text())
    assert hp == cfg["grid"][np.mean(cfg["scores"], 0).argmin()]
    phy = dict(initial=0.0, training={}, deployment={})
    weights = []
    with Pool(6) as pool:
        for seed in seeds:
            for name in tiny:
                f = np.load(f"raw/{seed}_{name}.npz")
                records = pool.map(twitch, [(name, seed, i) for i in range(48)])
                for j, x in enumerate(zip(*records)):
                    v = np.asarray(x)
                    same(v, f[f"arr_{j}"])
                    assert np.isfinite(v).all()
                assert v.max() < 0.026
                phy["training"][str(seed) + name] = v.max()
    for seed in seeds:
        net = load(seed)
        count = sum(p.numel() for p in net.parameters())
        assert count * 4 <= 81920 and all(
            p.dtype == t.float32 and t.isfinite(p).all() for p in net.parameters()
        )
        weights.append(path(seed).stat().st_size)
        assert weights[-1] <= 81920
        for n in names:
            f = dict(np.load(f"raw/{seed}_{n}.npz"))
            prefix(f)
            other = replay(seed, n, hp, f)
            for k in f:
                same(f[k], other[k])
            del other
            validate_clip(seed, n, f)
            phy["deployment"][str(seed) + n] = float(f["depth"].max())
            print("replayed", seed, n, flush=True)
    statistics()
    from recall import table

    pd.testing.assert_frame_equal(table(), read("recall"), check_exact=True)
    return phy, dict(
        parameters=count,
        bytes=4 * count,
        files=weights,
        slot_bytes=16,
        backward=0,
        grad=0,
        nonfinite=0,
        max_diff=0.0,
        mismatches=0,
        prefix_mismatches=0,
        training_replays=720,
        closed_loop_replays=480,
        channel12="noise at input, all arrays byte compared",
        labels="static source and interface check",
        peak_reserved=t.cuda.max_memory_reserved(),
    )


if __name__ == "__main__":
    seal = not Path("checksums.sha256").exists()
    file = Path("checksums.sha256")
    if not seal:
        assert file.read_text() == manifest()
    phy, info = audit()
    from report import render

    outputs = {
        "physics_check.json": json.dumps(phy, indent=2),
        "results/audit.json": json.dumps(info, indent=2),
    }
    for k, v in outputs.items():
        if seal:
            Path(k).write_text(v)
        else:
            old = json.loads(Path(k).read_text())
            new = json.loads(v)
            if "peak_reserved" in old:
                assert (
                    old.pop("peak_reserved") <= 2.5 * 2**30
                    and new.pop("peak_reserved") <= 2.5 * 2**30
                )
            assert old == new
    if seal:
        Path("REPORT.md").write_text(render())
        file.write_text(manifest())
    assert Path("REPORT.md").read_text() == render()
    assert file.read_text() == manifest()
    print("PASS", info)
