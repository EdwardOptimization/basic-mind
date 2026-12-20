import os
from pathlib import Path

for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[k] = "1"
os.environ["TMPDIR"] = str(Path("cache").resolve())
from eval_g4c import *
import pandas as pd
from scipy.stats import rankdata, t
from itertools import product
from analyze import suite, SUITES
from gate import gate


def eq(a, b):
    assert np.array_equal(a, b), np.max(np.abs(np.asarray(a) - b))


def near(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-12)


def velocity(d):
    return np.concatenate(
        [d.qvel[3:6], d.xmat[1].reshape(3, 3).T.dot(d.qvel[:3])]
    ).astype("f") * np.array([3, 3, 5, 20, 20, 20], "f")


def apply(a, u, t):
    ctrl = u * a.sign
    if t >= 500:
        ctrl[a.fault_port] *= -0.5
    a.d.ctrl[a.port] = ctrl


def probe(a, t):
    pairs = []
    for j in range(a.m.nu):
        vs = []
        for sign in [1, -1]:
            clone = copy.copy(a)
            clone.d = copy.copy(a.d)
            u = a.prev.astype(float)
            u[j] += 0.05 * sign
            apply(clone, u, t)
            for _ in range(4):
                mj.mj_step(a.m, clone.d)
            mj.mj_forward(a.m, clone.d)
            vs.append(velocity(clone.d))
        pairs.append((vs[0] - vs[1]) / 0.1)
    return np.array(pairs).T


@torch.inference_mode()
def replay(args):
    i, n, s = args
    key = n * 100000 + s
    a = Env(key, n)
    z = dict(np.load(path(i, n, s)))
    for v in z.values():
        assert np.isfinite(v).all()
    assert not z["changes"] and depth(a.d) == 0
    for k in ["port", "enc", "sign", "goals"]:
        eq(z[k], getattr(a, k))
    bad = a.fault_port
    assert z["bad"] == bad
    if i < 4:
        net = load(i)
        orig = [p.clone() for p in net.parameters()]
        f = net.init(1, n)
        eps = noise(key, n)
    prev = velocity(a.d)
    delta = np.zeros(6, "f")
    rng = np.random.default_rng(key)
    err = 0.0
    wire = []
    body = []
    preds = []
    bases = []
    for tick in range(1000):
        # Inject output-channel noise immediately before observation, never read it.
        setattr(a.d, "qfrc_actuator", rng.normal(size=a.m.nv) * 1e5)
        x, g = a.obs()
        for k, v in zip(["x", "g", "d", "score"], [x, g, delta, a.score]):
            eq(z[k][tick], v)
        if i == 4:
            u = np.zeros(n, "f")
        else:
            X, G, D = [torch.from_numpy(v)[None] for v in (x, g, delta)]
            mu, _, _, h, q, b, nf = net(X, G, D, f)
            u = (mu + 0.32 * eps[tick]).tanh()[0].numpy()
            if b is not None:
                preds.append(q[0].numpy())
                bases.append(net.bg(G)[0].numpy())
            if tick in TICKS:
                r = TICKS.index(tick)
                e, p = rng.permutation(n), rng.permutation(n)
                xp = X[:, e].clone()
                xp[:, :, 3:] = X[:, p, 3:]
                rows = np.r_[e, np.arange(n, n + 6)] if net.body else e
                fp = f[:, rows][:, :, p] if net.fast else f
                m2, _, _, h2, _, b2, f2 = net(xp, G, D, fp)

                def check(v, w):
                    return float((v - w).abs().max())

                err = max(err, check(mu[:, p], m2))
                if net.fast:
                    err = max(
                        err,
                        check(nf[:, rows][:, :, p], f2),
                        check(h[:, e][:, :, p], h2),
                    )
                    H = h[0].numpy()
                    eq(H, z["H"][r])
                    paired = []
                    signs = []
                    for idx, joint in enumerate(a.enc):
                        j = a.port.tolist().index(joint)
                        paired.append(np.argmax(abs(H[idx])) == j)
                        signs.append(
                            H[idx, j]
                            * a.sign[j]
                            * (-1 if tick >= 500 and j == bad else 1)
                            > 0
                        )
                        if j == bad:
                            k = idx
                    if tick == 499:
                        pre = signs[k]
                        pair = paired[k]
                    flip = int(pre and signs[k]) if tick > 500 else -1
                    wire.append(
                        [
                            np.mean(paired),
                            np.mean(signs),
                            np.mean(np.logical_and(paired, signs)),
                            flip,
                            int(flip and pair and paired[k]) if tick > 500 else -1,
                        ]
                    )
                if net.body:
                    err = max(err, check(b[:, :, p], b2))
                    H = b[0].numpy()
                    F = probe(a, tick)
                    eq(H, z["Hbody"][r])
                    eq(F, z["fd"][r])
                    l = H.astype(float) - H.mean(dtype=float)
                    m = F.astype(float) - F.mean(dtype=float)
                    corr = (l * m).sum() / np.linalg.norm(l) / np.linalg.norm(m)
                    aligned = np.dot(H[:, bad], F[:, bad]) > 0
                    if tick == 499:
                        col = H[:, bad]
                        good = aligned
                    rev = int(np.dot(col, H[:, bad]) < 0) if tick > 500 else -1
                    body.append(
                        [corr, rev, int(rev and aligned and good) if tick > 500 else -1]
                    )
            f = nf
        eq(u, z["u"][tick])
        assert u.tobytes() == z["u"][tick].tobytes()
        apply(a, a.prev, tick)
        a.last = a.d.qvel[6:][a.enc]
        a.applied, a.prev = a.prev, u.copy()
        a.t += 1
        for sub in range(4):
            mj.mj_step(a.m, a.d)
            eq(z["steps"][tick, sub], np.r_[a.d.qpos, a.d.qvel, depth(a.d)])
        mj.mj_forward(a.m, a.d)
        eq(z["enddepth"][tick], depth(a.d))
        new = velocity(a.d)
        delta = new - prev
        prev = new
        eq(delta, z["target"][tick])
    if i < 4:
        assert all(
            torch.equal(v, p) and not p.requires_grad
            for v, p in zip(orig, net.parameters())
        )
    if body:
        eq(preds, z["pred"])
        eq(bases, z["base"])
        y = z["target"].astype(float)
        mse = np.mean((y - preds) ** 2)
        body = [
            [1 - mse / y.var(0).mean(), 1 - mse / np.mean((y - bases) ** 2)] + v
            for v in body
        ]
    return (
        args,
        err,
        max(z["steps"][:, :, -1].max(), z["enddepth"].max()),
        wire,
        body,
        z["ns"],
        [np.mean(z["score"][a:b]) for a, b in [(200, 500), (600, 1000), (0, 1000)]],
    )


def adjust(ps):
    out = np.zeros(len(ps))
    mx = 0
    for rank, k in enumerate(sorted(range(len(ps)), key=ps.__getitem__)):
        mx = max(mx, ps[k] * (len(ps) - rank))
        out[k] = min(1, mx)
    return out


def audit():
    lock = locked()
    assert mj.__version__ == "4.0.0"
    assert json.loads(json.dumps(gate())) == json.load(open("results/task_gate.json"))
    train = pd.read_csv("results/train_curve.csv")
    for arm in ARMS[:3]:
        assert train[
            (train.phase == "B") & (train.arm == arm)
        ].iteration.tolist() == list(range(80))
    jobs = list(product(range(5), NS, lock["seeds"]))
    assert len(list(Path("raw").glob("*.npz"))) == 200
    with mp.Pool(9) as pool:
        rows = pool.map(replay, jobs)
    perm = max(r[1] for r in rows)
    pen = max(r[2] for r in rows)
    latency = json.load(open("results/latency_memory.json"))
    assert (
        perm < 1e-5
        and pen < 0.026
        and latency["frozen_weight_changes"] == latency["peak_reserved_bytes"] == 0
    )
    tables = [
        pd.read_csv("results/" + k + ".csv") for k in ["self_wiring", "body_leverage"]
    ]
    assert [len(v) for v in tables] == [480, 320]
    for (i, n, s), _, _, w, b, _, _ in rows:
        for data, table in zip([w, b], tables):
            if data:
                df = table[(table.seed == s) & (table.n == n) & (table.arm == ARMS[i])]
                eq(df.seconds.values, np.array(TICKS) / 50)
                assert all(df.suite == suite(n))
                near(df.iloc[:, 5:].values, data)
    for i in range(4):
        p = (
            np.quantile(np.concatenate([r[5] for r in rows if r[0][0] == i]), 0.99)
            / 1e6
        )
        near(p, latency["p99_ms"][ARMS[i]])
        assert p < 1
    per = pd.read_csv("results/per_seed.csv")
    avg = pd.read_csv("results/summary.csv")
    contrasts = pd.read_csv("results/contrasts.csv")
    assert (len(per), len(avg), len(contrasts)) == (150, 15, 17)
    a = np.empty((3, 5, 10, 3))
    for k, name in enumerate(SUITES):
        for i, arm in enumerate(ARMS):
            df = per[(per.suite == name) & (per.arm == arm)].sort_values("seed")
            eq(df.seed.values, np.arange(101, 111))
            for j, s in enumerate(range(101, 111)):
                a[k, i, j] = np.mean(
                    [
                        r[-1]
                        for r in rows
                        if r[0][0] == i and suite(r[0][1]) == name and r[0][2] == s
                    ],
                    axis=0,
                )
            near(df.iloc[:, 3:].values, a[k, i])
            near(
                avg[(avg.arm == arm) & (avg.suite == name)].iloc[:, 2:].values,
                a[k, i].mean(0)[None],
            )
    tests = []
    for w, window in enumerate(["pre", "post"]):
        for k, name in enumerate(SUITES):
            for i in range(1, 5):
                if i == 3 and (k or w) or i == 2 and k and not w:
                    continue
                r = contrasts.iloc[len(tests)]
                assert (r.suite, r.window, r.baseline) == (name, window, ARMS[i])
                d = a[k, 0, :, w] - a[k, i, :, w]
                mean = d.mean()
                se = np.std(d, ddof=1) / np.sqrt(10)
                radius = t.ppf(0.975, 9) * se
                d = d[
                    d != 0
                ]  # Wilcoxon zero_method=wilcox, paired t above retains all ten
                ranks = rankdata(abs(d))
                p = np.mean(
                    abs(np.array(list(product([-1, 1], repeat=len(d)))) @ ranks)
                    >= abs(np.sign(d) @ ranks)
                )
                tests.append(
                    [mean, mean - radius, mean + radius, 2 * t.sf(abs(mean) / se, 9), p]
                )
    near(contrasts.iloc[:, 3:8].values, tests)
    adj = np.array([adjust(ps) for ps in np.array(tests).T[-2:]]).T
    near(contrasts.iloc[:, 8:10].values, adj)
    eq(contrasts.win.values, (np.array(tests)[:, 0] > 0) & (adj.max(1) < 0.05))
    result = dict(
        episodes=len(rows),
        substeps=800000,
        initial_depth=0,
        max_depth_mm=1000 * pen,
        permutation_max=perm,
        torque_noise_max=0.0,
        frozen_weight_changes=0,
        mujoco_backward=0,
        nonfinite=0,
        tests=len(tests),
        wins=int(contrasts.win.sum()),
        p99_ms=latency["p99_ms"],
        audit="PASS",
    )
    print(result)
    return result


if __name__ == "__main__":
    assert __debug__
    r = audit()
    out = Path("results/audit.json")
    if sys.argv[1:] == ["build"]:
        out.write_text(json.dumps(r, indent=2))
    else:
        assert json.loads(out.read_text()) == r
        files = {}
        for line in Path("checksums.sha256").read_text().splitlines():
            h, p = line.split("  ", 1)
            assert digest(p) == h, p
            files[p] = h
        expected = {
            str(p)
            for p in Path(".").rglob("*")
            if p.is_file() and p.parts[0] not in ["cache", "checksums.sha256"]
        }
        assert expected == set(files), expected.symmetric_difference(files)
        print(len(files), "SHA-256 PASS")
