"""Independent command replay, reconstruction and family-wise statistical audit."""

import os

os.environ.update(OPENBLAS_NUM_THREADS="1", TMPDIR=os.getcwd())
import ast, inspect, multiprocessing as mp
from replay import *
from scipy import stats
import pandas as pd

ARMS = "EgoNav-Full OpenLoop-NoSteer StaticStanding PD-EgoNav EgoNav-Slots EgoNav-FrozenSlots EgoNav-WorkingOnly EgoNav-StaticPrior".split()
METRICS = "speed captures nearest inverted red injured peak_mm".split()


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=2e-10, atol=2e-12)


def independently_reduce():
    expected = {}
    growth = []
    for path in sorted(Path("raw").glob("*.npz")):
        seed, n = path.stem.split("_")
        x = dict(np.load(path))
        for j, arm in enumerate(ARMS):
            spans = (
                [("A", 0, 1000)]
                if j < 4
                else [
                    ("P1", 0, 250),
                    ("P2", 250, 500),
                    ("P3", 500, 750),
                    ("P4early", 750, 875),
                    ("P4", 750, 1000),
                ]
            )
            for w, a, b in spans:
                bodies = []
                for k in range(j * 12, j * 12 + 12):
                    t = x["target"][a:b, k]
                    dx, dy = (x["end"][a:b, k] - t).T
                    end = np.hypot(dx, dy)
                    # Accumulate each uninterrupted waypoint separately.
                    starts = np.r_[
                        0, np.flatnonzero(np.any(np.diff(t, axis=0), axis=1)) + 1
                    ]
                    ends = np.r_[starts[1:] - 1, b - a - 1]
                    delta = sum(
                        np.linalg.norm(t[i] - x["p"][a + i, k]) - end[h]
                        for i, h in zip(starts, ends)
                    )
                    r = x["red"][a:b, k].astype(np.int64)
                    bodies.append(
                        [
                            delta * 50000 / (b - a),
                            np.count_nonzero(end <= 0.18),
                            min(end),
                            np.mean(x["up"][a:b, k] < 0),
                            r.sum() / r.size,
                            r[:, x["hitidx"][k]].sum() / (2 * (b - a)),
                            x["depth"][a:b, k].max() * 1000,
                        ]
                    )
                v = np.mean(bodies, axis=0)
                v[-1] = max(b[-1] for b in bodies)
                expected[n, int(seed), w, arm] = v
        for k in range(12):
            count, active = x["slots"][:, k].T
            assert (
                not x["slots"][:, 12:, 0].any()
                and max(count) <= 2
                and min(np.diff(count)) >= 0
            )
            growth.append(
                [
                    n,
                    int(seed),
                    k,
                    *[count[i * 250 - 1] for i in range(1, 5)],
                    np.sum(active[500:750] == 0) / 250,
                    np.sum(active[750:] == 1) / 250,
                ]
            )
    per = pd.read_csv("results/per_seed.csv")
    assert len(expected) == len(per) == 240
    for row in per.itertuples(index=False, name=None):
        close(row[4:], expected[row[:4]])
    growth_df = pd.read_csv("results/slot_growth.csv").sort_values(
        ["name", "seed", "body"]
    )
    pd.testing.assert_frame_equal(
        growth_df.reset_index(drop=True),
        pd.DataFrame(sorted(growth), columns=growth_df.columns),
    )
    summary = pd.read_csv("results/summary.csv")
    assert len(summary) == 48

    def get(n, w, arm):
        return np.stack([expected[n, s, w, arm] for s in range(31, 36)])

    for n, w, arm, *v in summary.itertuples(index=False, name=None):
        a = get(n, w, arm)
        close(v[:-1], a.mean(0)[:-1])
        close(v[-1], max(a[:, -1]))
    contrasts = pd.read_csv("results/contrasts.csv")
    assert len(contrasts) == 30
    required = {
        (1, n, "A", ARMS[0], ref, m)
        for n in ("Snake6", "Quad8")
        for ref in ARMS[1:3]
        for m in METRICS[:3]
    }
    required.update(
        (3, n, w, ARMS[4], ref, m)
        for n in ("Snake6", "Quad8")
        for w in ("P4early", "P4")
        for ref in ARMS[5:7]
        for m in ("speed", "injured")
    )
    required.update(
        [
            (2, "Quad8", "A", ARMS[0], "20.0", "speed"),
            (2, "Quad8", "A", ARMS[0], "0.1", "inverted"),
        ]
    )
    ps = []
    for r in contrasts.itertuples():
        required.remove((r.criterion, r.name, r.window, r.arm, r.reference, r.metric))
        idx = METRICS.index(r.metric)
        a = get(r.name, r.window, r.arm)[:, idx]
        b = (
            get(r.name, r.window, r.reference)[:, idx]
            if r.reference in ARMS
            else np.full(5, float(r.reference))
        )
        diff = a - b
        if np.ptp(diff):
            test = stats.ttest_rel(a, b)
            low, high = test.confidence_interval()
            p = test.pvalue
        else:
            low = high = diff[0]
            p = 1
        ps.append(p)
        close([r.delta, r.low, r.high, r.p], [np.mean(diff), low, high, p])
    assert not required
    for i, r in enumerate(contrasts.itertuples()):
        adjusted = min(
            1, max(v * (30 - j) for j, v in enumerate(sorted(ps)) if v <= ps[i])
        )
        close(r.holm, adjusted)
        assert r.sign == (1 if r.metric in ["speed", "captures"] else -1)
        assert r.passed == (
            (adjusted < 0.05 and r.sign * r.delta > 0)
            or (r.metric == "inverted" and r.delta == -0.1)
        )


def gates():
    assert __debug__ and mj.mj_versionString() == "4.0.0"
    for f, v in json.load(open("frozen.json")).items():
        assert sha(f) == v
    assert json.load(open(checked("physics.json")))["q"] == 1.1162607669830322
    for seed in range(31, 36):
        checked(f"raw/{seed}_SymNorm3D.pt")
    assert check() == json.load(open("physics_check.json"))
    for n in ["Snake6", "Quad8", "Hex12"]:
        a = old.Body(n, 1, 0, 200)
        b = World.__new__(World)
        Body.__init__(b, n, 1, 0, 200, lift=False)
        for u in a.r.uniform(-1, 1, (200, a.m.nu)):
            s, r = a.step(u)
            b.move(u)
            z, q = b.obs()
            for left, right in [
                (s, z),
                (r, q),
                (a.d.qpos, b.d.qpos),
                (a.d.qvel, b.d.qvel),
            ]:
                same(left, right)
    assert (
        list(inspect.signature(Cortex.step).parameters)
        == "self bearing distance risk tilt".split()
    )
    assert (
        list(inspect.signature(Bank.observe).parameters)
        == "self command torque alpha beta choice ready".split()
    )
    for cls in (Cortex, Bank):
        for v in ast.walk(ast.parse(inspect.getsource(cls))):
            if isinstance(v, (ast.Name, ast.Attribute)):
                assert (
                    getattr(v, "id", getattr(v, "attr", None))
                    not in "world worlds seed switch flip hit ice regime qpos xmat yaw_world mj MjModel target".split()
                )
    tree = ast.parse(Path("run_m4.py").read_text())
    calls = [ast.unparse(v) for v in ast.walk(tree) if isinstance(v, ast.Call)]
    assert (
        "b.observe(u[l], torque[l], alpha[l], beta[l], cortex.choice[l], i >= 160)"
        in calls
    )
    assert "cortex.step(e, d, risk, np.maximum(0, 1 - up))" in calls
    assert "c.update(s, a, A, R, z, i, 7 * B)" in calls
    audit = json.load(open("results/audit.json"))
    assert all(audit[k] == 0 for k in ["backward", "grad", "nonfinite"])
    assert (
        "5080" in audit["device"]
        and audit["reserved"] < 2.5 * 2**30
        and audit["q"] == 1.1162607669830322
    )
    assert pd.read_csv("gpu.csv").device_MiB.max() <= 2560


def verify():
    for line in Path("checksums.sha256").read_text().splitlines():
        digest, f = line.split("  ", 1)
        assert sha(f) == digest, f
    gates()
    independently_reduce()
    import runpy
    render=runpy.run_path("report.py")["render"]

    assert Path("REPORT.md").read_text() == render()
    paths = sorted(Path("raw").glob("*.npz"))
    assert len(paths) == 10
    with mp.Pool(10) as pool:
        out = pool.map(replay, paths)
    print(
        "PASS",
        len(out) * 96,
        "trajectories, peak mm",
        max(v for _, v in out) * 1000,
        "30 contrasts, SE(2), probes, slots, M1 and checksums",
    )


if __name__ == "__main__":
    verify()
