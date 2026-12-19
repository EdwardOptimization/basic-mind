import os, sys, json, ast, inspect, hashlib
from pathlib import Path

os.environ.update(
    OPENBLAS_NUM_THREADS="1", TMPDIR=str(Path.cwd()), CUDA_CACHE_DISABLE="1"
)
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from scipy.stats import ttest_rel
from replay import replay
from slots_3d import SlotBank


def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def isolate():
    assert list(inspect.signature(SlotBank.observe).parameters) == [
        "self",
        "action",
        "sensors",
        "errors",
        "working",
        "choice",
        "dx",
    ]
    tree = ast.parse(Path("slots_3d.py").read_text())
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            assert [x.name for x in n.names] == ["numpy"]
        if isinstance(n, ast.ImportFrom):
            assert n.module == "collections"
        if isinstance(n, ast.Name):
            assert (
                n.id
                not in "phase time hit flip weak mask mass model gear regime seed switch bodies friction open eval exec globals getattr __import__".split()
            )
    calls = [
        ast.unparse(n)
        for n in ast.walk(ast.parse(Path("run_m3.py").read_text()))
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "observe"
    ]
    assert calls == [
        "b.observe(u[j], obs1[j], errors[:k + 2, j], work, ids[j] if crawl else None, dx[j] if crawl else None)"
    ], calls

    # synthetic sensor-only novelty, return and recall, with dummy external contexts
    def probe(dummy):
        bank = SlotBank(True)
        seq = []
        for gain in [1] * 10 + [-1] * 35 + [1] * 15 + [-1] * 12:
            z = np.zeros((2, 13), "f")
            z[:, 12] = gain
            bank.observe(
                np.ones(2, "f"),
                z,
                np.zeros((len(bank.slots) + 2, 2, 13), "f"),
                [np.ones(2, "f") for _ in range(3)] + [np.zeros((2, 14, 28), "f")],
            )
            seq.append((bank.active, len(bank.slots)))
        return seq

    s = probe(0)
    assert s == probe(99) and s[-1] == (1, 1) and s[-13] == (0, 1)


def data(f, q):
    d = dict(np.load(f))
    assert all(np.isfinite(v).all() for v in d.values() if v.dtype.kind != "U")
    assert (
        not any(int(d[k]) for k in ("grad", "backward", "nonfinite"))
        and not d["initial"].any()
    )
    assert d["peak"] <= 2.5 * 2**30 and d["depth"].max() < 0.026
    seed, task, name = f.stem.split("_")
    w, L, N = (350, 250, 4) if task == "B" else (0, 150, 7)
    assert d["motor"].shape == (w + N * L, 48, int(name[-1]))
    K = d["K"][:, :12]
    assert not d["K"][:, 12:].any() and (np.diff(K, axis=0) >= 0).all()
    prefix = np.vstack([np.ones(12, bool), K[:-1] == 0])
    a, b = d["hashes"].transpose(1, 0, 2)
    assert np.array_equal(a != "", prefix) and (a[prefix] == b[prefix]).all()
    for key in ["obs", "target", "motor", "gait", "dx", "depth"]:
        v = d[key]
        assert v[:, :12][prefix].tobytes() == v[:, 12:24][prefix].tobytes()
    z = d["obs"][w:]
    r = (
        np.maximum(
            np.maximum(
                np.abs(z[..., 0]) / np.float32(1.04), z[..., 11] / np.float32(0.65)
            ),
            abs(z[..., 12]) / np.float32(0.94),
        )
        / np.float32(q)
        > 1
    )
    if w:
        r = r[:, np.arange(48), np.tile(d["hit"].flatten(), 4)]

    def pack(y):
        return y.reshape(N, L, 4, -1).mean(3, dtype=float)

    return dict(
        red=pack(r),
        mse=pack(np.square(z[..., 0] - d["target"][w:])),
        speed=pack(d["dx"][w:]) * 50,
        added=np.diff(K[w + L - 1 :: L].mean(1), prepend=0),
    )


def independent(files, q):
    raw = {f.stem: data(f, q) for f in files}
    c = pd.read_csv("results/contrasts.csv")
    assert (
        len(c) == 26
        and not c.duplicated(["group", "metric", "window", "name", "control"]).any()
    )
    ps = []
    for _, row in c.iterrows():
        group = row["group"]
        metric = row.metric
        task = "B" if group == 3 else "A"
        v = np.stack(
            [raw[f"{seed}_{task}_{row['name']}"][metric] for seed in range(31, 36)]
        )
        if metric == "added":
            x, y = v[:, 3:6].mean(1), v[:, 1:3].mean(1)
        else:
            if group == 1:
                z = (
                    v[:, 3:6, :50].mean((1, 2))
                    if row.window == "P456"
                    else v[:, 4, :50].mean(1)
                )
            elif group == 2:
                z = v[:, 6, -50:].mean(1)
            else:
                z = v[:, 3, : (100 if row.window == "acute" else 250)].mean(1)
            x, y = z[:, 0], z[:, 1 if row.control == "Frozen" else 2]
        margin = {"red": 0.02, "mse": 0.03}.get(metric, 0) if group == 2 else 0
        np.testing.assert_allclose(
            row[["d" + str(i) for i in range(31, 36)]].to_numpy(float),
            x - y,
            atol=1e-11,
        )
        if np.ptp(x - y) == 0:
            p = 1
            lo = hi = (x - y).mean()
        else:
            p = ttest_rel(x, y + margin).pvalue
            lo, hi = ttest_rel(x, y).confidence_interval()
        np.testing.assert_allclose(
            [x.mean(), y.mean(), lo, hi, p, margin, (x - y).mean()],
            [row.growing, row.baseline, row.lo, row.hi, row.p, row.margin, row["diff"]],
            atol=1e-11,
        )
        ps.append(p)
    order = sorted(range(26), key=ps.__getitem__)
    bound = 0
    for rank, i in enumerate(order):
        bound = min(1, max(bound, (26 - rank) * ps[i]))
        assert abs(c.holm[i] - bound) < 1e-10
        assert c.passed[i] == (
            bound < 0.05
            and (
                c["diff"][i] > 0
                if c.metric[i] == "speed"
                else c["diff"][i] < c.margin[i]
            )
        )


def main():
    manifest = {}
    for line in Path("checksums.sha256").read_text().splitlines():
        h, p = line.split("  ", 1)
        assert h == sha(p), p
        manifest[p] = h
    from seal import fileset

    assert set(manifest) == set(fileset())
    frozen = json.load(open("frozen.json"))
    for p, h in frozen.items():
        assert sha(p) == h
    isolate()
    files = sorted(Path("raw").glob("*.npz"))
    assert len(files) == 15
    q = json.load(open("../m1_mujoco_soup_prior/physics.json"))["q"]
    independent(files, q)
    import analysis as an

    df, g = an.records()
    for key, ref in [
        ("slot_growth", g),
        ("per_seed", df),
        (
            "summary",
            df.groupby(["task", "name", "arm", "phase", "window"], as_index=False)[
                ["mse", "red", "speed", "recover"]
            ].mean(),
        ),
    ]:
        pd.testing.assert_frame_equal(
            pd.read_csv("results/" + key + ".csv"), ref, check_exact=False, atol=1e-11
        )
    a = an.audit()
    assert a == json.load(open("results/audit.json")) and not a["mismatches"]
    from report import render

    assert render() == Path("REPORT.md").read_text()
    print(
        "PASS manifest, preregistration, interface, prefix bytes, statistics and report",
        a,
        flush=True,
    )
    with ProcessPoolExecutor(6) as pool:
        peak = max(pool.map(replay, files))
    assert peak * 1000 == a["max_mm"]
    import soup_3d_m3 as m

    assert m.check() == json.load(open("physics_check.json")) and not any(
        m.check().values()
    )
    for name in ["Snake6", "Quad8"]:
        for seed in [1, 2]:
            b = m.World.__new__(m.World)
            args = (name, seed, 0, 3000)
            m.Body.__init__(b, *args, lift=False)
            other = m.old.Body(*args)
            for act in other.r.uniform(-1, 1, (200, b.m.nu)):
                for l, r in zip(
                    (*b.step(act), b.d.qpos, b.d.qvel),
                    (*other.step(act), other.d.qpos, other.d.qvel),
                ):
                    assert np.array_equal(l, r)
    with m.t.no_grad():
        for seed in range(31, 36):
            net = m.init(seed)
            assert not any(x.requires_grad for x in net.parameters())
        assert m.t.autograd.backward is m.t.Tensor.backward
        for fn in (m.t.autograd.backward, m.t.Tensor.backward, m.t.autograd.grad):
            try:
                fn()
            except RuntimeError as e:
                assert str(e) in ("grad", "backward")
            else:
                raise AssertionError
    print(
        "PASS M1 SHA and zero-error open loop, hooks (separate negative test), 720 trajectories replayed, peak mm",
        peak * 1000,
    )


if __name__ == "__main__":
    main()
