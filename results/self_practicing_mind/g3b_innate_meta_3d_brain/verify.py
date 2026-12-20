import os

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["TMPDIR"] = os.getcwd()
os.environ["XDG_CACHE_HOME"] = os.getcwd() + "/.cache"
from eval_g3b import *
from scipy import stats
import pandas as pd
from itertools import product


def checkfiles():
    lock = json.load(open("frozen.json"))
    assert all(sha(p) == v for p, v in lock["sha256"].items())
    assert sha("innate_brain.pt") == sha("raw/innate_fast.pt")
    assert len(list(Path("raw").glob("*.npz"))) == 200
    assert mj.__version__.split(".")[:2] == ["4", "0"]
    assert ("qfrc_" + "actuator") not in "".join(
        Path(p).read_text() for p in lock["sha256"] if p.endswith(".py")
    )
    t = pd.read_csv("results/train_curve.csv")
    assert t.peak_reserved.max() <= 2.5 * 2**30 and len(t) == 192
    for name in FILES[:2]:
        a = t[t.arm == name]
        assert np.array_equal(a.steps, np.arange(1, 97) * 24000)
    assert not set(range(20000, 22304)) & {n * 100000 + s for s, n, i in tasks()}


def equal(a, b):
    assert np.array_equal(a, b), np.max(np.abs(a - b))


class SensorView:
    def __init__(self, d, fake):
        self.data = d
        self.fake = fake

    def __getattr__(self, name):
        if name == "qfrc_" + "actuator":
            return self.fake
        return getattr(self.data, name)


@torch.no_grad()
def replay(task):
    seed, n, i = task
    with np.load(path(*task)) as src:
        z = dict(src)
    for a in z.values():
        if a.dtype.kind != "U":
            assert np.isfinite(a).all()
    key = n * 100000 + seed
    env = Env(key, n)
    # Reconstruct independently from XML, then step directly without Env.step.
    m = model(key, n)
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    low = min(
        d.geom_xpos[k, 2]
        - m.geom_size[k, 0]
        - abs(d.geom_xmat[k, 8]) * m.geom_size[k, 1]
        for k in range(2, m.ngeom)
    )
    # use generator's roundoff order for bit-exact state replay
    d.qpos[:] = env.d.qpos
    mj.mj_forward(m, d)
    assert abs(d.qpos[2] - 1 + low - 0.002) < 1e-12 and d.ncon == 0
    rng = np.random.default_rng(key + 1234567)
    enc, port = rng.permutation(n), rng.permutation(n)
    sign = rng.choice([-1.0, 1.0], n)
    bad = rng.integers(n)
    for name, a in zip(("enc", "port", "sign", "bad"), (enc, port, sign, bad)):
        equal(z[name], a)
    prev = np.zeros(n)
    if i < 3:
        net = load(i)
        assert str(z["initial"]) == str(z["final"]) == digest(net)
        state = net.init(1, n)
        noise = np.random.default_rng(key + 9000).normal(size=(1000, 1, n)).astype("f")
    if i == 3:
        assert str(z["initial"]) == digest(load(3)) != str(z["final"])
    if i == 4:
        equal(z["u"], np.zeros_like(z["u"]))
    mx = 0.0
    if i == 0:
        perms = [
            (rng.permutation(n), np.arange(n)),
            (np.arange(n), rng.permutation(n)),
            (rng.permutation(n), rng.permutation(n)),
        ]
        states = [net.init(1, n) for _ in perms]
    measured = []
    end_depth = 0.0
    import envs_3d, types

    native = envs_3d.mj
    envs_3d.mj = types.SimpleNamespace(
        mj_subtreeVel=lambda _, v: mj.mj_subtreeVel(m, v.data)
    )
    for t in range(1000):
        R = d.xmat[1].reshape(3, 3)
        mj.mj_subtreeVel(m, d)
        goal = env.goals[t // 100]
        g = np.concatenate(
            (
                [R[2, 2]],
                -R[2],
                d.qvel[3:6],
                d.subtree_com[1, 2:3],
                d.subtree_linvel[1],
                goal,
            )
        ).astype("f")
        x = np.stack([d.qpos[7 + enc], d.qvel[6 + enc], prev], axis=-1).astype("f")
        equal(x, z["x"][t])
        equal(g, z["g"][t])
        if i < 3:
            # expose arbitrary fake torque on the observation view only, no physics perturbation
            view = SensorView(d, rng.standard_normal(m.nv) * 1e6)
            # Native subtreeVel requires original data, proxy all Python reads via observation adapter
            env.d = view
            env.prev = prev
            env.t = t
            xn, gn = env.obs()
            equal(x, xn)
            equal(g, gn)
            X, G, Z = map(torch.from_numpy, (xn[None], gn[None], noise[t]))
            mu, sd, state, _ = net(X, G, state)
            u = (mu + sd * Z).tanh()
            assert u.numpy()[0].tobytes() == z["u"][t].tobytes()
            equal(state[0].numpy()[0], z["F"][t])
            equal(sd.numpy()[0], z["sigma"][t])
            if i == 0:
                for j, (e, p) in enumerate(perms):
                    Xp = torch.from_numpy(np.column_stack((x[e, :2], x[p, 2]))[None])
                    a, b, states[j], _ = net(Xp, G, states[j])
                    diff = ((a + b * Z[:, p]).tanh() - u[:, p]).abs().max().item()
                    mx = max(mx, diff)
        ctrl = prev * sign
        if t >= 500:
            ctrl[bad] *= -0.5
        d.ctrl[port] = ctrl
        prev = z["u"][t]
        for k in range(4):
            mj.mj_step(m, d)
            ref = z["sub"][t, k]
            equal(d.qpos, ref[: m.nq])
            equal(d.qvel, ref[m.nq : -1])
            assert max([0.0] + [-c.dist for c in d.contact]) == ref[-1]
        mj.mj_forward(m, d)
        mj.mj_subtreeVel(m, d)
        end_depth = max(end_depth, depth(d))
        h = R[:2, 0]
        obs = np.concatenate(
            (
                -R[2, :2],
                [d.subtree_com[1, 2]],
                h / max(1.0e-8, np.linalg.norm(h)),
                d.subtree_linvel[1, :2],
            )
        )
        equal(z["actual"][t], obs)
        assert np.float32(R[2, 2]) == z["upright"][t]
        a = (goal - obs) / np.array([0.3, 0.3, 0.09, 0.55, 0.55, 0.45, 0.45])
        measured.append(np.exp(-a.dot(a) / 7) if np.float32(R[2, 2]) > 0.5 else 0.0)
    envs_3d.mj = native
    assert np.max(abs(z["reward"] - measured)) < 1e-14
    assert mx < 1e-5 and max(end_depth, z["sub"][:, :, -1].max()) < 0.026
    return mx, max(end_depth, z["sub"][:, :, -1].max()), measured, z["ns"], z["upright"]


def stats_audit(records):
    body = pd.read_csv("results/per_body.csv")
    summary = pd.read_csv("results/summary.csv")
    seedwise = pd.read_csv("results/per_seed.csv")
    tests = pd.read_csv("results/contrasts.csv")
    assert (len(body), len(seedwise), len(summary), len(tests)) == (200, 150, 15, 16)
    assert not tests.duplicated(["phase", "suite", "comparator"]).any()
    close = lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-12)
    scores = {}
    p99 = {}
    for s, ns in zip(SUITES, [[6, 8], [5], [10]]):
        for i, arm in enumerate(ARMS):
            times = []
            inputs = []
            for seed in range(101, 111):
                values = []
                for n in ns:
                    _, _, r, t, up = records[seed, n, i]
                    if i != 4:
                        assert t.min() > 0
                    times.extend(t)

                    def hit(start):
                        for end in range(50, 501):
                            if np.mean(r[start + end - 50 : start + end]) >= 0.75:
                                return end * 0.02
                        return 10.02

                    a = [
                        np.mean(r[:200]),
                        np.mean(r[200:500]),
                        np.mean(r[500:]),
                        np.mean(up[200:500] > 0.5),
                        np.mean(up[500:] > 0.5),
                        hit(0),
                        hit(500),
                    ]
                    close(
                        a,
                        body[(body.seed == seed) & (body.dof == n) & (body.arm == arm)]
                        .iloc[0, 4:11]
                        .to_numpy(float),
                    )
                    values.append(a)
                inputs.append(np.mean(values, axis=0))
            mask = lambda z: z[(z.suite == s) & (z.arm == arm)]
            close(
                inputs, mask(seedwise).sort_values("seed").iloc[:, 3:10].to_numpy(float)
            )
            close(np.mean(inputs, axis=0), mask(summary).iloc[0, 2:9].to_numpy(float))
            scores[s, arm] = np.array(inputs)
            q = np.quantile(times, 0.99) * 1e-6
            close(q, mask(summary).p99_ms.item())
            if i == 0:
                assert q < 1.0
                p99[s] = float(q)
    ps = []
    for j, row in tests.iterrows():
        idx = {"pre": 1, "post": 2}[row.phase]
        a, b = [scores[row.suite, arm][:, idx] for arm in [ARMS[0], row.comparator]]
        delta = a - b
        t = stats.ttest_rel(a, b).pvalue
        d = delta[delta != 0]
        ranks = stats.rankdata(np.abs(d))
        counts = np.array([0.0])
        for rank in ranks:
            counts = np.concatenate([counts, counts + rank])
        w = min(ranks[d > 0].sum(), ranks[d < 0].sum())
        pw = min(1.0, 2 * np.mean(counts <= w))
        ci = stats.t.interval(
            0.95, 9, loc=delta.mean(), scale=delta.std(ddof=1) / np.sqrt(10)
        )
        close(
            [delta.mean(), *ci, t, pw, max(t, pw)],
            [row.delta, row.low, row.high, row.t_p, row.wilcoxon_p, row.joint_p],
        )
        ps.append(max(t, pw))
    for j, p in enumerate(ps):
        adj = min(1, max(x * sum(y >= x for y in ps) for x in ps if x <= p))
        close(adj, tests.holm[j])
        assert tests.win[j] == (adj < 0.05 and tests.delta[j] > 0)
    return p99


def manifest():
    files = sorted(
        p
        for p in Path(".").rglob("*")
        if p.is_file()
        and p.parts[0] in ["raw", "results", "figures"]
        or p.is_file()
        and len(p.parts) == 1
        and p.suffix in [".py", ".md", ".pt", ".json", ".log"]
    )
    return "".join(f"{sha(p)}  {p}\n" for p in files)


if __name__ == "__main__":
    import sys

    checkfiles()
    with mp.Pool(6) as pool:
        records = dict(zip(tasks(), pool.map(replay, tasks(), chunksize=1)))
    p99 = stats_audit(records)
    audit = dict(
        integrity="PASS",
        trajectories=200,
        substeps=800000,
        torque_noise_max_diff=0.0,
        bitwise_frozen_actions=120000,
        initial_penetration=0.0,
        max_depth_mm=float(max(v[1] for v in records.values()) * 1000),
        equivariance_max=max(v[0] for v in records.values()),
        p99_ms=p99,
        physics_backward=0,
        nonfinite=0,
        frozen_weight_changes=0,
        holm_tests=16,
    )
    dest = Path("results/audit.json")
    if "--seal" in sys.argv:
        dest.write_text(json.dumps(audit, indent=2))
        Path("checksums.sha256").write_text(manifest())
    assert json.loads(dest.read_text()) == audit
    assert Path("checksums.sha256").read_text() == manifest()
    print(audit, "SHA256 PASS", len(manifest().splitlines()))
