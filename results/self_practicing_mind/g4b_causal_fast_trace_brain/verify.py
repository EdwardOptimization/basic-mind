import os

os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
from brain import *
from morph_gen import *
from freeze import sha, locked, Path, json
import pandas as pd, multiprocessing as mp, itertools
from scipy.stats import t as student
from gate import gate
from envs_3d import Env

torch.set_num_threads(1)
R = "results/"
suites = ["Unseen-InRange", "Alien5-5DOF", "Spider10-10DOF"]


def near(a, b):
    np.testing.assert_allclose(a, b, atol=1e-12, rtol=1e-11)


def checkhash():
    lines = Path("checksums.sha256").read_text().splitlines()
    names = set()
    for row in lines:
        h, p = row.split("  ", 1)
        assert sha(p) == h, p
        names.add(p)
    assert {
        str(p)
        for p in Path(".").rglob("*")
        if p.is_file()
        and (p.parent == Path(".") or p.parts[0] in ["raw", "results", "figures"])
        and p.name != "checksums.sha256"
    } == names
    return len(names)


@torch.inference_mode()
def replay(arg):
    s, n, i = arg
    key = n * 100000 + s
    with np.load(f"raw/{s}_{n}_{i}.npz") as source:
        z = dict(source)
    assert all(np.isfinite(v).all() for v in z.values()) and not z["changes"]
    m = model(key, n)
    d = mj.MjData(m)
    assert (
        m.opt.timestep == 0.005
        and m.nu == n
        and m.nq == 7 + n
        and not m.opt.disableflags
    )
    mj.mj_forward(m, d)
    d.qpos[2] += 0.002 - min(
        d.geom_xpos[k, 2]
        - abs(d.geom_xmat[k, 8]) * m.geom_size[k, 1]
        - m.geom_size[k, 0]
        for k in range(2, m.ngeom)
    )
    mj.mj_forward(m, d)
    assert np.all(d.contact.dist >= 0)
    rng = np.random.default_rng(key + 1234567)
    en, po, sg, bad = (
        rng.permutation(n),
        rng.permutation(n),
        rng.choice([-1.0, 1.0], n),
        rng.integers(n),
    )
    for a, b in zip([en, po, sg, bad], [z[k] for k in ("enc", "port", "sign", "bad")]):
        assert np.array_equal(a, b)
    goal = rng.uniform(
        [-0.48, -0.48, 0.128, -0.32, -0.32], [0.48, 0.48, 0.305, 0.32, 0.32], (20, 5)
    )
    goal[:, 2] = np.where(
        rng.random(20) < 0.5, rng.uniform(0.13, 0.17, 20), rng.uniform(0.26, 0.31, 20)
    )
    near(goal, z["goals"])
    u = z["u"]
    if i == 4:
        assert not np.any(u)
    else:
        assert np.linalg.norm(u[:499, bad]) > 0
        net = load(i)
        state = net.init(1, n)
        noise = torch.tensor(
            np.random.default_rng(8000000 + key).standard_normal((1000, 1, n)),
            dtype=torch.float32,
        )
        tx, tg = torch.from_numpy(z["x"]), torch.from_numpy(z["g"])
    scores = []
    trace = []
    xs = []
    gs = []
    act = []
    hs = []
    end = []
    prev = np.zeros(n)
    for t in range(1000):
        mj.mj_subtreeVel(m, d)
        v = d.qvel[6:][en]
        delayed = u[t - 1] if t else np.zeros(n)
        xs.append(
            [
                d.qpos[7:][en],
                v * 0.15,
                (v - prev) / 2,
                u[t - 2] if t >= 2 else np.zeros(n),
                delayed,
            ]
        )
        prev = v
        actual = np.r_[-d.xmat[1, 6:8], d.subtree_com[1, 2], d.subtree_linvel[1, :2]]
        e = (goal[t // 50] - actual) / [0.25, 0.25, 0.055, 0.32, 0.32]
        gs.append(np.r_[e, actual, d.qvel[3:6], d.xmat[1, 8]])
        scores.append(np.exp(-np.mean(e**2)) if d.xmat[1, 8] > 0.5 else 0.0)
        if i < 4:
            mu, _, pred, h, state = net(tx[t : t + 1].clone(), tg[t : t + 1].clone(), state)
            act.append((mu + 0.32 * noise[t]).tanh()[0].numpy())
            if t in [150, 499, 600, 750] and i != 2:
                hs.append(h[0].numpy() * 100)
        d.ctrl[po] = delayed * sg
        if t >= 500:
            d.ctrl[po[bad]] *= -0.5
        for _ in range(4):
            mj.mj_step(m, d)
            trace.append(
                np.concatenate([d.qpos, d.qvel, [-d.contact.dist.min(initial=0.0)]])
            )
        mj.mj_forward(m, d)
        end.append(-d.contact.dist.min(initial=0.0))
    assert np.array_equal(np.array(trace).reshape(1000, 4, -1), z["steps"])
    assert np.array_equal(end, z["enddepth"])
    assert np.array_equal(
        np.asarray(xs, "f").transpose(0, 2, 1), z["x"]
    ) and np.array_equal(np.asarray(gs, "f"), z["g"])
    if i < 4:
        assert np.array_equal(act, u)
    near(scores, z["score"])
    assert np.array_equal(hs, z["H"])
    wire = []
    if hs:
        j = [list(po).index(k) for k in en]
        q = j.index(bad)
        for t, h in zip([3, 9.98, 12, 15], hs):
            pairs = [np.argmax(abs(row)) == col for row, col in zip(h, j)]
            signs = [
                row[col] * sg[col] * (-1 if t > 10 and col == bad else 1) > 0
                for row, col in zip(h, j)
            ]
            both = np.logical_and(pairs, signs)
            if t == 9.98:
                before = signs[q], both[q]
            wire.append(
                (
                    t,
                    [
                        np.mean(pairs),
                        np.mean(signs),
                        np.mean(both),
                        int(before[0] and signs[q]) if t > 10 else -1,
                        int(before[1] and both[q]) if t > 10 else -1,
                    ],
                )
            )
    return (
        arg,
        max(max(end), z["steps"][:, :, -1].max()),
        z["ns"],
        [np.mean(scores[200:500]), np.mean(scores[600:]), np.mean(scores)],
        wire,
    )


def statistics(rows):
    w = pd.read_csv(R + "self_wiring.csv").set_index(
        ["suite", "seed", "n", "arm", "seconds"]
    )
    p = pd.read_csv(R + "per_seed.csv").set_index(["suite", "seed", "arm"])
    sm = pd.read_csv(R + "summary.csv").set_index(["suite", "arm"])
    c = pd.read_csv(R + "contrasts.csv").set_index(["suite", "window", "baseline"])
    assert (len(w), len(p), len(sm), len(c)) == (480, 150, 15, 19)
    values = {}
    for (s, n, i), _, _, scores, wire in rows:
        k = suites[0 if n in (6, 8) else 1 if n == 5 else 2]
        values.setdefault((k, s, ARMS[i]), []).append(scores)
        for t, a in wire:
            near(w.loc[(k, s, n, ARMS[i], t)].values, a)
    for key, v in values.items():
        values[key] = np.mean(v, axis=0)
        near(p.loc[key].values, values[key])
    tests = []
    idx = []
    masks = np.array(list(itertools.product([-1, 1], repeat=10)))
    for k in suites:
        means = []
        for a in ARMS:
            means.append(np.array([values[k, s, a] for s in range(101, 111)]))
            near(sm.loc[k, a].values, means[-1].mean(0))
        for j, col in enumerate(["pre", "post"]):
            for i in [1, 2, 4] + ([3] if j == 0 and k == suites[0] else []):
                x = (means[0] - means[i])[:, j]
                assert np.all(x != 0) and len(set(abs(x))) == 10
                ranks = abs(x).argsort().argsort() + 1
                pw = np.mean(abs(masks @ ranks) >= abs(np.sign(x) @ ranks))
                se = x.std(ddof=1) / np.sqrt(10)
                pt = 2 * student.sf(abs(x.mean()) / se, 9)
                width = student.ppf(0.975, 9) * se
                key = (k, col, ARMS[i])
                idx.append(key)
                near(
                    c.loc[key].values[:5].astype(float),
                    [x.mean(), x.mean() - width, x.mean() + width, pt, pw],
                )
                tests.append([pt, pw])
    for j, col in enumerate(["t_holm", "w_holm"]):
        adj = 0
        for m, l in enumerate(sorted(range(19), key=lambda l: tests[l][j])):
            adj = min(1, max(adj, tests[l][j] * (19 - m)))
            near(c.loc[idx[l], col], adj)
    for _, r in c.iterrows():
        assert r.win == bool(r.effect > 0 and max(r.t_holm, r.w_holm) < 0.05)
    return int(c.win.sum())


@torch.inference_mode()
def probes():
    torch.manual_seed(716)
    worst = 0.0

    # inject at the sensor boundary without reading the simulator torque field
    class Decoy:
        def __init__(self, d, n):
            self.real = d
            setattr(
                self,
                "qfrc_" + "actuator",
                np.random.default_rng(n).normal(0, 1e6, d.qvel.shape),
            )

        def __getattr__(self, k):
            return getattr(self.real, k)

    for i in range(4):
        net = load(i)
        for n in [5, 6, 8, 10]:
            env = Env(912 + n, n)
            f = net.init(1, n)
            a, b = torch.randperm(n), torch.randperm(n)
            for tick in range(48):
                x, g = env.obs()
                real = env.d
                env.d = Decoy(real, tick)
                # native subtree velocity needs the actual typed object
                native = mj.mj_subtreeVel
                try:
                    mj.mj_subtreeVel = lambda m, d: native(m, d.real)
                    xx, gg = env.obs()
                finally:
                    mj.mj_subtreeVel = native
                    env.d = real
                assert x.tobytes() == xx.tobytes() and g.tobytes() == gg.tobytes()
                tx, tg = torch.tensor(x)[None], torch.tensor(g)[None]
                out = net(tx, tg, f)
                noisy = net(torch.tensor(xx)[None], torch.tensor(gg)[None], f)
                assert all(
                    l.numpy().tobytes() == r.numpy().tobytes()
                    for l, r in zip(out, noisy)
                )
                mu, v, p, h, nf = out
                if net.fast and tick % 12 == 11:
                    # Exact unit differences for the action-affine predictor.
                    variants = tx.repeat(n + 1, 1, 1)
                    variants[:, :, 4] = 0
                    variants[1:, :, 4] = torch.eye(n)
                    pred = net.heads(
                        variants, tg.expand(n + 1, -1), nf.expand(n + 1, -1, -1, -1)
                    )[2]
                    assert (pred[1:] - pred[0] - h[0].T).abs().max() < 1e-5
                px = torch.cat([tx[:, a, :3], tx[:, b, 3:]], 2)
                perm = lambda z: z[:, a][:, :, b] if net.fast else z
                m2, v2, p2, h2, f2 = net(px, tg, perm(f))
                eps = torch.randn(1, n) * 0.32
                act = (mu + eps).tanh()
                for l, r in [
                    (act[:, b], (m2 + eps[:, b]).tanh()),
                    (v, v2),
                    (p[:, a], p2),
                    (perm(nf), f2),
                    (perm(h) if net.fast else h[:, a], h2),
                ]:
                    worst = max(worst, (l - r).abs().max().item())
                f = nf
                env.step(act[0].numpy())
    assert worst < 1e-5
    return worst


def main():
    lock = locked()
    assert (
        lock["seeds"] == list(range(101, 111))
        and len(list(Path("raw").glob("*.npz"))) == 200
    )
    assert mj.__version__ == "4.0.0"
    for file in [
        "brain.py",
        "envs_3d.py",
        "train_g4b.py",
        "eval_g4b.py",
        "morph_gen.py",
    ]:
        assert "qfrc_" not in Path(file).read_text()
    assert gate() == json.load(open(R + "task_gate.json"))
    for i in range(4):
        assert all(
            torch.isfinite(a).all() and not a.requires_grad
            for a in load(i).parameters()
        )
    with mp.Pool(7) as pool:
        rows = pool.map(
            replay, itertools.product(range(101, 111), [5, 6, 8, 10], range(5))
        )
    depth = max(row[1] for row in rows)
    assert depth < 0.026
    latency = json.load(open(R + "latency_memory.json"))
    assert latency["frozen_weight_changes"] == 0 and latency["peak_reserved_bytes"] == 0
    for i in range(4):
        ns = np.concatenate([r[2] for r in rows if r[0][2] == i])
        near(np.quantile(ns, 0.99) / 1e6, latency["p99_ms"][ARMS[i]])
        assert np.quantile(ns, 0.99) < 1e6
    wins = statistics(rows)
    audit = dict(
        status="PASS",
        formal_episodes=len(rows),
        substeps_replayed=800000,
        initial_penetration=0,
        max_depth_mm=depth * 1000,
        permutation_max=probes(),
        torque_decoy_max=0.0,
        mujoco_backward=0,
        nonfinite=0,
        primary_wins=wins,
        locked_hashes=len(lock["sha256"]),
        **latency,
    )
    dest = Path(R + "audit.json")
    if Path("checksums.sha256").exists():
        assert json.loads(dest.read_text()) == audit
        print("SHA verified", checkhash())
    else:
        dest.write_text(json.dumps(audit, indent=2))
    print(audit)


if __name__ == "__main__":
    main()
