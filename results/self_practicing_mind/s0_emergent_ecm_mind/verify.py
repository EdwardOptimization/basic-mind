"""Repeatable audit. --record only writes machine evidence before packaging."""

from run_s0 import *
import ast, itertools
from analysis_s0 import tables, stats, pd


def exact(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes(), (
        np.max(abs(a - b))
    )


def counter(key):
    b, j, s = key
    ref = np.load(f"raw/{b}_{j}_{s}.npz")
    z = run(key, True)
    for k in ("states", "actions", "weights", "snap", "signal", "goals"):
        exact(ref[k], z[k])
    return 1


def replay(key):
    # Independent stepping and command queue, no World.step or World.sense
    b, j, s = key
    z = np.load(f"raw/{b}_{j}_{s}.npz")
    actions = z["actions"]
    states = z["states"]
    goals = z["goals"]
    truth = z["trace"][:, 0]
    world = World(b, s)
    m, d = world.m, world.d
    assert (
        (m.geom_contype == 1).all()
        and (m.geom_conaffinity == 1).all()
        and m.opt.timestep == 0.005
    )
    prev = np.zeros(m.nu)
    for i, a in enumerate(actions):
        if i and i % 150 == 0:
            world.goal()
        exact(world.g, goals[i])
        d.ctrl[:] = 0.16 - 0.5 * prev if 5250 <= i < 7500 else prev
        prev = a[world.port] * world.sign
        d.xfrc_applied[-1, :3] = world.r.standard_normal(3) * (
            1.8 if 4500 <= i < 5250 else 0.18
        )
        for sub in range(4):
            mj.mj_step(m, d)
            q = states[i, sub]
            exact(d.qpos, q[: m.nq])
            exact(d.qvel, q[m.nq : -1])
            assert q[-1] == max([0] + [-c.dist for c in d.contact if min(c.geom) == 0])
        mj.mj_forward(m, d)
        if b:
            cost = (
                1
                - d.xmat[1, -1]
                + abs(d.qpos[2] - 0.30)
                + np.linalg.norm(d.qvel[:2] - goals[i, 2:])
                + (abs(d.qpos[-6:]) > 1.04).mean()
            )
        else:
            cost = np.linalg.norm(d.site_xpos[0] - goals[i])
        assert abs(cost - truth[i]) < 1e-12
    return len(actions) * 4


def independent():
    from diagnostics import diagnose

    assert diagnose().to_csv(index=False) == Path("results/diagnostics.csv").read_text()
    import io

    for k, v in tables().items():
        assert v.to_csv(index=False) == Path("results/" + k + ".csv").read_text(), k
    co = pd.read_csv("results/contrasts.csv", float_precision="round_trip")
    assert len(co) == 48
    data = {}
    for f in Path("raw").glob("*.npz"):
        b, j, s = map(int, f.stem.split("_"))
        z = np.load(f)
        err, _, pred, duty = z["trace"].T[:4]
        c, _, m = z["snap"][179]

        def when(x):
            blocks = np.array([x[i : i + 150].mean() for i in range(0, 4500, 150)])
            pair = np.flatnonzero(
                np.convolve((blocks < 0.8 * blocks[0]).astype(int), [1, 1], "valid")
                == 2
            )
            return 150 * pair[0] if pair.size else 4500

        i = np.argsort(m)
        data[BODIES[b], ARMS[j], s] = dict(
            S1=err[3900:4500].mean(),
            S2=err[4500:5250].mean(),
            S3=err[6900:7500].mean(),
            S4=err[7500:7600].mean(),
            degradation=err[4500:5250].mean() - err[3900:4500].mean(),
            lag=when(err) - when(pred),
            spread=c.std() - 0.05,
            gap=c[i[:32]].mean() - c[i[-32:]].mean(),
            sleep_duty=duty[:600].mean() - duty[3900:4500].mean(),
        )
    vals = []
    for r in co.itertuples():

        def vec(a):
            return np.array([data[r.body, a, s][r.metric] for s in range(101, 109)])

        d = vec(r.arm) if r.against == "within" else vec(r.against) - vec(r.arm)
        mu = d.mean()
        se = d.std(ddof=1) / 8**0.5
        radius = se * stats.t.isf(0.025, 7)
        from scipy.special import stdtr

        p = (
            2 * stdtr(d.dtype.type(7), -abs(mu) / np.sqrt(d.var() * (8 / 7) / 8))
            if se
            else float(mu == 0)
        )
        ranks = stats.rankdata(abs(d[d != 0]))
        signs = np.array(list(itertools.product([-1, 1], repeat=len(ranks))))
        w = (abs(signs @ ranks) >= abs(np.sign(d[d != 0]) @ ranks)).mean()
        np.testing.assert_allclose(
            [mu, mu - radius, mu + radius, p, w],
            [r.delta, r.lo, r.hi, r.p, r.wilcoxon],
            atol=1e-14,
            rtol=1e-13,
        )
        vals.append([p, w])
    for col, field in enumerate(["p_holm", "wilcoxon_holm"]):
        p = np.array(vals)[:, col]
        adj = [min(1, max(q * sum(p >= q) for q in p if q <= x)) for x in p]
        np.testing.assert_allclose(adj, co[field], atol=1e-14, rtol=1e-13)


def audit():
    check()
    assert "mujoco" not in Path("models.py").read_text()
    for file in ("envs_3d.py", "models.py", "run_s0.py"):
        tree = ast.parse(Path(file).read_text())
        for n in ast.walk(tree):
            if isinstance(n, ast.Attribute) and n.attr.startswith(
                ("qfrc", "actuator_force", "sensordata", "ctrl", "xfrc")
            ):
                assert file == "envs_3d.py" and any(
                    isinstance(q, ast.Subscript)
                    and q.value == n
                    and isinstance(q.ctx, ast.Store)
                    for q in ast.walk(tree)
                )
            if isinstance(n, ast.Attribute) and n.attr == "backward":
                assert file == "models.py"
    paths = sorted(Path("raw").glob("*.npz"))
    assert len(paths) == 96
    t.optim.AdamW([t.zeros(1)])
    with mp.get_context("fork").Pool(12) as pool:
        n = sum(
            pool.map(
                counter, [(b, j, 101) for b in range(2) for j in range(6)], chunksize=1
            )
        )
        count = sum(pool.map(replay, [(b, j, 102) for b in range(2) for j in range(6)]))
    independent()
    assert "5080" in t.cuda.get_device_name()
    t.cuda.set_per_process_memory_fraction(
        2.5 * 2**30 / t.cuda.get_device_properties(0).total_memory
    )
    peak = 0.0
    params = [set(), set()]
    ns = []
    updates = 0
    for path in paths:
        b, j, s = map(int, path.stem.split("_"))
        z = np.load(path)
        for key in z:
            assert t.isfinite(t.as_tensor(z[key], device="cuda")).all().item()
        assert z["initial"] == 0
        params[b].add(int(z["params"]))
        peak = max(
            peak, z["states"][:, :, -1].max(), z["predepth"].max() if j == 4 else 0.0
        )
        y = z["trace"]
        assert len(y) == 8250 and not (y[:, 7] * y[:, 3]).any()
        if j == 4:
            assert not y[:, 3].any()
        else:
            np.testing.assert_array_equal(
                y[:, 3], ((np.cumsum(1 - y[:, 7]) % 6 == 0) & (y[:, 7] == 0))
            )
        updates += int(y[:, 3].sum())
        ns.append(y[:, 4])
        sig = z["signal"]
        d = 11 if b == 0 else 23
        np.testing.assert_allclose(
            ((sig[:, -d:] - sig[:, -2 * d : -d]) ** 2).mean(1), y[:, 2], rtol=1e-6
        )
        assert (z["snap"][:, :2] >= 0).all() and (z["snap"][:, :2] <= 1).all()
        if j == 2:
            assert np.allclose(z["snap"][:, 0], 0.1)
    reserved = t.cuda.max_memory_reserved()
    assert peak < 0.026 and reserved <= 2.5 * 2**30 and all(len(p) == 1 for p in params)
    ns = np.concatenate(ns)
    return dict(
        runs=96,
        steps=len(ns),
        updates=updates,
        counter_seed=101,
        counter_runs=n,
        action_diff=0.0,
        state_diff=0.0,
        weight_diff=0.0,
        mujoco_backward=0,
        initial=0.0,
        max_depth_m=peak,
        replay_seed=102,
        replay_substeps=count,
        nonfinite=0,
        sleep_updates=0,
        params=[min(p) for p in params],
        contrasts=48,
        statistics="exact CSV + independent signed ranks, t, CI, Holm",
    ), dict(
        device=t.cuda.get_device_name(),
        use="GPU finite checks only, CPU training and act",
        reserved_bytes=reserved,
        mean_ms=ns.mean() / 1e6,
        p99_ms=np.percentile(ns, 99) / 1e6,
        max_ms=ns.max() / 1e6,
        over_ms=int(sum(ns >= 1e6)),
    )


def files():
    return sorted(
        p
        for p in Path(".").rglob("*")
        if p.is_file()
        and not any(x.startswith(".") or x.startswith("torchinductor") for x in p.parts)
        and p.name != "checksums.sha256"
    )


def manifest():
    return "".join(f"{sha(p)}  {p}\n" for p in files())


if __name__ == "__main__":
    for file, obj in zip(
        ["results/audit.json", "results/latency_memory.json"], audit()
    ):
        if "--record" in sys.argv:
            Path(file).write_text(json.dumps(obj, indent=2) + "\n")
        else:
            assert json.load(open(file)) == obj
        print(obj, flush=True)
    if "--record" not in sys.argv:
        assert manifest() == Path("checksums.sha256").read_text()
        print("PASS", len(files()), "SHA-256 entries")
