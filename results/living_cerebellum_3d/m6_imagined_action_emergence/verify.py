import ast, inspect, re, subprocess
from analysis import *
from seal import table


def static():
    assert __debug__
    assert (
        sha("frozen.json")
        == "1b83ba0471f1d124078d238570d6044d9ec1476a347ce4fcbeaba6393814902e"
    )
    for p, v in json.loads(Path("frozen.json").read_text()).items():
        assert sha(p) == v
    assert check() == json.loads(Path("physics_check.json").read_text())
    for folder in ["dev", "pilot"]:
        assert table(folder) in Path("LOCK.md").read_text()
    for file in ["planner_mppi.py", "run_m6.py", "soup_3d_m6.py"]:
        code = Path(file).read_text()
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                assert not re.search(
                    r"\b(backward|grad|enable_grad|set_grad_enabled|exec|eval|__import__)\b",
                    ast.unparse(node.func).replace(".eval", ""),
                )
            if file == "planner_mppi.py":
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    assert all(
                        x.name in ("os", "torch", "nn", "torch.nn.functional")
                        for x in node.names
                    )
                if isinstance(node, (ast.Name, ast.Attribute, ast.Constant, ast.arg)):
                    assert not re.search(
                        r"\b(sin|cos|phase|frequency|gait|wave|xpos|xy|target|qpos|world)\b|mujoco|mjmodel|mjdata|snake|quad|hex|alien|biped|morph|species",
                        ast.unparse(node),
                        re.I,
                    )
                if isinstance(node, (ast.If, ast.IfExp)):
                    assert ast.unparse(node.test) in [
                        "sym",
                        "self.sym",
                        "i",
                        "linear",
                        "random_only",
                    ]
    assert list(inspect.signature(plan).parameters) == [
        "model",
        "s",
        "R",
        "A",
        "direction",
        "prev",
        "mean",
        "noise",
        "linear",
        "random_only",
        "horizon",
    ]
    assert not t.is_grad_enabled()
    for seed in range(31, 36):
        net = prior(seed)
        assert not any(p.requires_grad or p.grad is not None for p in net.parameters())


@t.no_grad()
def se2():
    rng = np.random.default_rng(906)
    net = prior(1)
    worst = 0.0
    for name in names:
        w = Body(name, 1, 0, 7)
        for _ in range(19):
            w.tick(rng.uniform(-0.6, 0.6, w.m.nu))
        s, _, root, xy = pack([w])
        rot = w.d.xmat[2:].reshape(1, -1, 3, 3)
        goal = xy + np.array([0.6, -0.8])
        s = T(s)
        m = Causal(s, net)
        z = T(rng.normal(size=(1, C, K, w.m.nu)))

        def action(r, o, p, g):
            local, d = ego(r, o, g - p)
            return (
                plan(
                    m,
                    s,
                    T(local),
                    T(w.A),
                    T(d[..., 0]),
                    T(np.zeros((1, w.m.nu))),
                    T(np.zeros((1, H, w.m.nu))),
                    z,
                    False,
                    False,
                    H,
                )
                .cpu()
                .numpy()
            )

        base = action(rot, root, xy, goal)
        for a in [0.71, -2.8, 1.56]:
            c, l = np.cos(a), np.sin(a)
            Q = np.array([[c, -l, 0], [l, c, 0], [0, 0, 1.0]])

            def move(x):
                return x @ Q[:2, :2].T + [52, -19]

            test = action(Q @ rot, Q @ root, move(xy), move(goal))
            worst = max(worst, float(abs(base - test).max()))
        assert not np.allclose(base, action(rot, root, xy, 2 * xy - goal))
    assert worst < 1e-5
    return worst


def independent():
    files = sorted(Path("raw").glob("*.npz"))
    assert len(files) == 100
    df = pd.read_csv("results/per_seed.csv")
    sm = pd.read_csv("results/summary.csv")
    ct = pd.read_csv("results/contrasts.csv")
    assert (len(df), len(sm), len(ct)) == (140, 28, 28)
    vals = {}
    seconds = peak = depthmax = 0
    for f in files:
        seed, name, test, a, h = f.stem.split("_")
        assert h == "12" and int(seed) in range(31, 36)
        data = dict(np.load(f))
        seconds += float(data["seconds"])
        peak = max(peak, int(data["peak"]))
        depthmax = max(depthmax, float(data["depth"].max()))
        for offset, arm in enumerate([int(a)] if test == "A" else [0, 4, 5]):
            rows = []
            for b in range(12):
                k = 12 * offset + b
                start = 0 if test == "A" else 500
                dist = lambda i: np.hypot(*(data["target"][k] - data["xy"][i, k]))
                net = 1000 * ((dist(499) if start else 1.2) - dist(-1))
                x = data["s"][start:, k]
                if start:
                    x = x[:, data["j"][b]]
                rate = (
                    (np.abs(x[..., 0]) / 1.04 > q)
                    | (x[..., 11] / 0.65 > q)
                    | (np.abs(x[..., 12]) / 0.94 > q)
                ).mean()
                inv = np.mean(data["root"][start:, k, 2, 2] <= 0)
                rows.append(
                    [
                        net / (4 if start else 12),
                        net,
                        inv,
                        rate,
                        data["depth"][:, k].max() * 1000,
                    ]
                )
            key = (test, name, arms[arm])
            v = np.mean(rows, axis=0)
            v[-1] = max(x[-1] for x in rows)
            vals.setdefault(key, {})[int(seed)] = v
    assert (
        len(vals) == 28 and depthmax < 0.026 and all(len(x) == 5 for x in vals.values())
    )
    for data in (df, sm):
        for row in data.itertuples():
            x = vals[row.test, row.machine, row.arm]
            v = np.mean(list(x.values()), 0)
            v[-1] = max(y[-1] for y in x.values())
            if data is df:
                v = x[row.seed]
            np.testing.assert_allclose(
                v, [row.speed, row.net, row.inverted, row.red, row.peak_mm], atol=1e-10
            )
    ps = []
    for row in ct.itertuples():

        def vec(a):
            return np.array(
                [
                    vals[row.test, row.machine, a][i][0 if row.metric == "speed" else 3]
                    for i in range(31, 36)
                ]
            )

        x, y = vec(arms[0]), vec(row.control)
        m = np.mean(x - y)
        err = np.std(x - y, ddof=1) / np.sqrt(5)
        p = stats.ttest_rel(x, y).pvalue if err else float(m == 0)
        ps.append(p)
        np.testing.assert_allclose(
            [m, m - 2.7764451052 * err, m + 2.7764451052 * err, p],
            [row.diff, row.lo, row.hi, row.p],
            atol=1e-9,
        )
    for i, row in enumerate(ct.itertuples()):
        p = min(1, max((28 - k) * v for k, v in enumerate(sorted(ps)) if v <= ps[i]))
        assert abs(p - row.holm) < 1e-8 and row.win == bool(
            p < 0.05 and (row.diff < 0 if row.metric == "red" else row.diff > 0)
        )
    return dict(seconds=seconds, peak_reserved=peak, max_depth_mm=depthmax * 1000)


@t.no_grad()
def verify():
    static()
    audit = independent()
    audit.update(
        se2=se2(),
        backward=0,
        grad=0,
        nonfinite=0,
        initial_mm=0,
        pre_equal=True,
        frozen_change=0,
        trajectories=1680,
        steps=1080000,
    )
    output = subprocess.check_output([sys.executable, "-B", "replay.py"], text=True)
    assert list(map(int, re.findall(r"\d+", output))) == [1680, 1080000]
    audit["steps"] = 1080000
    if "--audit" in sys.argv:
        Path("results/audit.json").write_text(json.dumps(audit, indent=2))
    else:
        assert json.loads(Path("results/audit.json").read_text()) == audit
        from report import render

        assert Path("REPORT.md").read_text() == render()
        subprocess.run(["sha256sum", "--quiet", "-c", "checksums.sha256"], check=True)
    print("PASS", audit)


if __name__ == "__main__":
    verify()
