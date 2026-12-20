from run_u1 import (
    jobs,
    arms,
    np,
    json,
    mj,
    Path,
    Driver,
    hashlib,
    Pool,
    copy,
    sense,
    prepare,
    drop,
    policy,
    step,
)
import ast, inspect
from scipy import stats
import pandas as pd

out = Path("results")


def check_source():
    src = Path("driver.py").read_text()
    for term in "qfrc actuator torque current mujoco xml quad hex mantis randmorph eigh eig( backward grad torch".split():
        assert term not in src.lower()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.If):
            assert all(
                ast.unparse(x) in ("len(self.data)", "len(self.progress)")
                for x in ast.walk(node.test)
                if isinstance(x, ast.Call) and ast.unparse(x.func) == "len"
            )
        if isinstance(node, ast.Import):
            assert [x.name for x in node.names] == ["numpy"]
        if isinstance(node, ast.ImportFrom):
            assert node.module == "scipy.optimize"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in ("exec", "eval", "open", "__import__", "getattr")
        if isinstance(node, ast.If):
            assert not any(
                isinstance(x, (ast.Name, ast.Attribute))
                and getattr(x, "id", getattr(x, "attr", "")) in ("n", "shape", "size")
                for x in ast.walk(node.test)
            )
    assert list(inspect.signature(Driver.step).parameters) == [
        "self",
        "q",
        "dq",
        "z",
        "odom",
        "goal",
        "mode",
        "freeze",
        "adapt",
    ]


def validate(job):
    kind, s, _ = job
    key = kind + str(s)
    info = json.load(open("raw/" + key + ".json"))
    a = np.load("raw/" + key + ".npz")
    m, xml, legs, rejected, off = prepare(kind, s)
    assert (
        Path("raw/" + key + ".xml").read_text() == xml
        and info["legs"] == legs
        and info["rejected"] == rejected
        and info["off"] == off.tolist()
    )
    assert (m.geom_contype[1:] == 1).all() and (m.geom_conaffinity[1:] == 3).all()
    n = m.nu
    d = drop(m)
    assert d.ncon == 0
    for f, b in [("flip", "frozen"), ("lock", "old")]:
        assert a[f][:300].tobytes() == a[b][:300].tobytes()
    # Reconstruct the closed loop in fresh physics. Move random streams with motor ports.
    rng = np.random.default_rng(s)
    enc, ports = rng.permutation(n), rng.permutation(n)
    inverse = ports.argsort()
    c = Driver(n, ports)
    wire, sign = np.array(info["wire"]), np.array(info["sign"])

    def transform(p):
        angle = 0.713
        u, v = np.cos(angle), np.sin(angle)
        return np.array(
            [p[0] * u - p[1] * v + 0.35, p[0] * v + p[1] * u - 0.8, p[2] + angle]
        )

    checks = []
    for k in ["learn", "full"]:
        trace = a[k]
        meter = np.zeros(4)
        prev = transform(trace[0])
        for t, r in enumerate(trace):
            d.qfrc_actuator[:] = rng.normal(0, 1e6, m.nv)
            now = transform(r)
            goal = transform([*r[3:5], 0])[:2]
            obs = sense(prev, now, goal)
            prev = now
            assert np.allclose(obs, r[6:11], rtol=0, atol=1.1e-9)
            u = c.step(
                d.qpos[7:][enc],
                d.qvel[6:][enc],
                d.xmat[1, 8],
                obs[:3],
                obs[3:],
                **policy(k, t),
            )[inverse]
            assert u.tobytes() == r[-n:].tobytes(), (key, k, t)
            d.ctrl[:] = u[wire] * sign
            step(m, d, meter)
        assert meter.tolist() == info["health"][k][:4]
        if k == "learn":
            c.finish_learning(
                d.qpos[7:][enc],
                d.xmat[1, 8],
                sense(prev, transform(a[k + "_end"]), np.zeros(2))[:3],
            )
            good = wire[enc[c.order]] == c.wire
            assert (
                good.sum() == info["paired"]
                and (good & (sign[enc[c.order]] == c.sign)).sum() == info["correct"]
            )
    # Open-loop independent Python substep replay of all arms for one body per family.
    if s in [1001, 2001, 2101, 2201]:
        model = mj.MjModel.from_xml_string(xml)
        state = drop(model)
        inverted = drop(model, True)
        for _ in range(300):
            inverted.qpos[3:7] = [0, 1, 0, 0]
            inverted.qvel[3:6] = 0
            mj.mj_step(model, inverted)
            mj.mj_forward(model, inverted)
        inverted.qpos[3:7] = [0, 1, 0, 0]
        inverted.qvel[:] = 0
        mj.mj_forward(model, inverted)
        damping = model.dof_damping.copy()
        for k in ["learn", *arms]:
            model.dof_damping[:] = damping
            data = (
                state
                if k == "learn"
                else copy.copy(inverted if k in arms[4:7] else state)
            )
            factor = np.ones(n)
            peak = cnt = limb = 0
            for t, r in enumerate(a[k]):
                assert np.array_equal(data.qpos[7:], r[13 : 13 + n]) and np.array_equal(
                    data.qvel[6:], r[13 + n : 13 + 2 * n]
                )
                assert data.xmat[1, 8] == r[5] and np.array_equal(data.qpos[:2], r[:2])
                if t == 300 and k in arms[7:]:
                    j = info["health"][k][4]
                    if k in arms[7:9]:
                        factor[j] = -0.45
                    else:
                        factor[j] = 0.05
                        model.dof_damping[6 + j] *= 15
                data.ctrl[:] = factor * sign * r[-n:][wire]
                for _ in range(8):
                    mj.mj_step(model, data)
                    for con in data.contact:
                        if min(con.geom) == 0:
                            peak = max(peak, -con.dist)
                        elif con.dist < 0:
                            cnt += 1
                            limb += int(min(con.geom) > 1)
                mj.mj_forward(model, data)
            assert [peak, cnt, limb] == info["health"][k][:3]
            assert np.array_equal(data.qpos[:2], a[k + "_end"][:2])
    rows = []
    for i, k in enumerate(arms):
        x = a[k]
        assert np.isfinite(x).all() and np.isfinite(a[k + "_end"]).all()
        assert len(x) == (1500 if i < 4 else 750 if i < 7 else 900)
        target = x[:, 3:5]
        pos = np.vstack((x[:, :2], a[k + "_end"][:2]))
        before = np.hypot(*(target - pos[:-1]).T)
        after = np.hypot(*(target - pos[1:]).T)
        hits = after <= 0.25
        assert np.array_equal(x[:, 12], hits)
        assert abs(before[0] - 1) < 1e-12 and np.allclose(before[1:][hits[:-1]], 1)
        assert np.array_equal(target[1:][~hits[:-1]], target[:-1][~hits[:-1]])
        offset = np.abs(
            np.angle(((target - pos[:-1]) @ [1, 1j]) * np.exp(-1j * x[:, 2]))
        )[np.r_[True, hits[:-1]]]
        assert offset.min() >= np.pi / 3 and offset.max() <= 2 * np.pi / 3
        j = info["health"][k][4]
        if i >= 7:
            assert j == abs(x[:300, 13 + n : 13 + 2 * n]).sum(0).argmax()
        if 4 <= i < 7:
            assert x[0, 5] == -1
        start = 300 if i >= 7 else 0
        z = x[start:, 5]
        streak = 0
        stamp = np.nan
        for tick, value in enumerate(z, 1):
            streak = streak + 1 if value > 0.5 else 0
            if streak == 50:
                stamp = tick / 50
                break
        count = hits[start:].sum()
        rows.append(
            [
                s,
                n,
                info["paired"],
                info["correct"],
                50000 * (np.round(before, 9) - after)[start:].mean(),
                count,
                count > 0,
                count > 1,
                (z < 0.15).mean(),
                np.isfinite(stamp),
                stamp,
                (abs(x[start:, 13 + j]) > 1.04).mean() if i >= 7 else np.nan,
                info["health"][k][-1],
            ]
        )
    metrics = np.array([off, info["setup"]] + [v[:4] for v in info["health"].values()])
    ph = json.load(open("physics_check.json"))[key]
    assert ph == dict(
        initial=0,
        peak_mm=metrics[:, 0].max() * 1000,
        self=metrics[:, 1].sum(),
        limb=metrics[:, 2].sum(),
        steps=metrics[:, 3].sum(),
        reject=len(rejected),
    )
    assert ph["peak_mm"] < 26
    return rows


def compare(rows):
    df = pd.read_csv(out / "machines.csv")
    close = lambda a, b: np.testing.assert_allclose(
        a, b, rtol=1e-8, atol=1e-10, equal_nan=True
    )
    cols = (
        "seed N pair correct speed hits one two down success time red retries".split()
    )
    close(df[cols], np.vstack(rows))
    assert list(df.arm) == arms * 60
    rand = pd.read_csv(out / "randmorph_24.csv")
    for col in rand:
        k, field = col.split("_") if "_" in col else ("full", col)
        z = df[(df.kind == "Rand") & (df.arm == k)][field]
        if col == "legs":
            assert list(rand[col]) == list(z)
        else:
            close(rand[col], z)
    data = lambda g, k: df[
        (df.arm == k) & ((df.kind != "Rand") if g == "B" else (df.kind == g))
    ].reset_index(drop=True)
    for r in pd.read_csv(out / "summary.csv").itertuples():
        x = data(r.group, r.arm)
        close(
            [
                r.n,
                r.motors,
                r.matched,
                r.signed,
                r.mean_pair,
                r.mean_signed,
                r.hits,
                r.retry,
            ],
            [
                len(x),
                sum(x.N),
                sum(x.pair),
                sum(x.correct),
                np.mean(x.pair / x.N),
                np.mean(x.correct / x.N),
                sum(x.hits),
                sum(x.retries > 0),
            ],
        )
        for field in "speed one two down success time red".split():
            close(getattr(r, field), x[field].mean())
    cs = pd.read_csv(out / "contrasts.csv")
    for r in cs.itertuples():
        x, y = [data(r.group, k)[r.metric].values for k in (r.arm, r.control)]
        diff = x - y
        t = stats.ttest_rel(x, y)
        lo, hi = t.confidence_interval()
        p, w = 1.0, 1.0
        if diff.any():
            p = t.pvalue
            ranks = stats.rankdata(abs(diff[diff != 0]))
            w = 2 * stats.norm.sf(
                abs(ranks @ np.sign(diff[diff != 0])) / np.linalg.norm(ranks)
            )
        close([r.n, r.delta, r.lo, r.hi, r.p, r.w], [len(x), diff.mean(), lo, hi, p, w])
        if r.arm == "right":
            close(
                r.exact,
                min(
                    1.0,
                    2
                    * stats.binom.cdf(
                        min(sum(diff > 0), sum(diff < 0)), sum(diff != 0), 0.5
                    ),
                ),
            )
    for _, group in cs.dropna(subset=["holm"]).groupby(["group", "arm"]):
        g = group.sort_values("p")
        close(
            g.holm,
            np.minimum(1, np.maximum.accumulate(g.p.values * np.arange(len(g), 0, -1))),
        )


def audit():
    check_source()
    for f, h in json.load(open("frozen.json")).items():
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest() == h
    with Pool(16) as pool:
        compare(pool.map(validate, jobs, 1))
    phys = list(json.load(open("physics_check.json")).values())
    meta = [json.load(open("raw/" + k + str(s) + ".json")) for k, s, _ in jobs]
    times = np.array([x["ms"] for x in meta]) / 1e6
    lat = json.load(open(out / "latency_memory.json"))
    assert sum(sum(np.array(x["sign"]) < 0) for x in meta) == 258
    assert (
        lat["formal_mean_ms"] == times[:, 0].mean()
        and lat["formal_max_ms"] == times[:, 4].max()
        and lat["worst_machine_p99_ms"] == times[:, 3].max()
    )
    assert all(x["initial"] == 0 for x in phys) and sum(x["limb"] for x in phys) > 0
    return dict(
        physical_steps=sum(x["steps"] for x in phys),
        peak_ground_mm=max(x["peak_mm"] for x in phys),
        limb_contact_points=sum(x["limb"] for x in phys),
        zero_limb_event_bodies=sum(x["limb"] == 0 for x in phys),
        all_under_one_ms=bool(times[:, 4].max() < 1),
        machines=60,
        paired_prefixes=120,
        permutation_SE2_noise_ticks=60 * 4170,
        independent_substep_replay=[1001, 2001, 2101, 2201],
        backward=0,
        grad=0,
        nonfinite=0,
        stats=True,
        source=True,
    )


if __name__ == "__main__":
    result = audit()
    assert result == json.load(open(out / "audit.json"))
    from report import render

    assert render() == Path("REPORT.md").read_text()
    manifest = Path("checksums.sha256").read_text().splitlines()
    assert set(line.split("  ", 1)[1] for line in manifest) == {
        str(f)
        for f in Path(".").rglob("*")
        if f.is_file()
        and not any(part.startswith(".") or part == "__pycache__" for part in f.parts)
        and f.name != "checksums.sha256"
    }
    for line in manifest:
        h, f = line.split("  ", 1)
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest() == h
    print("PASS", result)
