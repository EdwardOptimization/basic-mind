import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
from run_m9 import *
from freeze import check, digest
import pandas as pd
from scipy import stats
from itertools import product

R = Path("results")
seeds = list(range(101, 121))


@t.no_grad()
def weights():
    t.manual_seed(73)
    assert len(list(Path("raw").glob("*.pt"))) == 60
    err = 0
    for seed, a in product(seeds, (1, 2, 3)):
        p = Path(f"raw/{seed}_A{a}.pt")
        assert p.stat().st_size <= 81920
        net = Net(12 if a == 3 else 13).cuda()
        net.load_state_dict(t.load(p, weights_only=True))
        s = T(np.random.default_rng(seed).normal(size=(3, 8, net.enc.in_features - 2)))
        A = T(Batch(keys([seed], 1)).A)
        u = s[..., 1]
        E = edge(s, A)
        assert t.equal(E, E.transpose(1, 2))
        perm = t.cat([t.tensor([0]), 1 + t.randperm(7)])
        for x, y in zip(
            net(s, u, A), net(s[:, perm], u[:, perm], A[:, perm][:, :, perm])
        ):
            err = max(err, (x[:, perm] - y).abs().max().item())
            assert t.allclose(x[:, perm], y, atol=3e-6)
    return err


def intervention():
    import run_m9 as driver, hashlib

    real_network = driver.network
    streams = []

    def instrument(*args):
        f = real_network(*args)

        def record(*args):
            out = f(*args)
            for tensor in out:
                assert not tensor.requires_grad
                streams[-1].update(tensor.cpu().numpy().tobytes())
            return out

        return record

    driver.network = instrument
    for g in ([1, 2, 3], [4, 5, 6]):

        def test_run(dirty):
            streams.append(hashlib.sha256())
            return run(
                seeds, 3, g, [3], keys(seeds, 1), 1, None, steps=16, garbage=dirty
            )

        x, y = test_run(False), test_run(True)
        for key in ("S", "G", "U", "L"):
            assert x[key].tobytes() == y[key].tobytes()
    driver.network = real_network
    assert streams[-1].digest() == streams[-2].digest()
    # Replace underlying MuJoCo array before reading the sensors
    b = Batch(keys(seeds, 1))
    for w in b.ws:
        w.d.qfrc_actuator[:] = w.r.normal(size=w.m.nv)
    s, _ = b.step(a=3)
    assert not s[..., 12].any()
    direct = network(seeds, 3)
    outputs = []
    for dirty in (False, True):
        x = s.copy()
        if dirty:
            x[..., 12] = np.stack(
                [np.pad(w.d.qfrc_actuator[6:], (1, 7 - w.m.nu)) for w in b.ws]
            )
        state = sense(x, 3, np.random.default_rng(23), None, None)
        outputs.append(
            tuple(
                v.detach().cpu().numpy().tobytes()
                for v in direct(T(state), T(b.mask * 0.2), T(b.A))
            )
        )
    assert outputs[0] == outputs[1]
    assert all(w.d.qfrc_actuator.any() for w in b.ws)


def replay(d, a, h):
    # separate Python MuJoCo stepping, no use of C++ driver
    row = h * 3 + h % 3
    w = Body(*keys(seeds, 4)[h])
    m = w.m
    v = w.d
    inv = d["p"][row].argsort()[1 : m.nu + 1] - 1
    assert w.start == 0 and np.all(m.geom_conaffinity[1:] == 3)
    for i in range(800):
        assert np.array_equal(v.qpos[7:].astype("f"), d["S"][i, row, 1:, 0][inv])
        u = d["U"][i - int(a == 3), row].copy() if i or a != 3 else np.zeros(8, "f")
        if (i // 200) % 2:
            u *= d["fault"][row]
        v.ctrl[:] = u[1:][inv]
        mm = 0
        ct = 0
        for k in range(5):
            if k < 4:
                mj.mj_step(m, v)
            else:
                mj.mj_forward(m, v)
            mm = max(mm, depth(v))
            ct += sum(min(c.geom) > 0 and c.dist <= 0 for c in v.contact)
        assert np.array_equal(
            [mm, ct, v.qpos[0], v.qpos[1], v.xmat[1, 8], 0], d["L"][i + 1, row]
        )


def independently(d):
    angles = d["S"][..., 0]
    count = (d["ref"][:800] != 0).any(0).sum(1).repeat(3)
    e = np.square(angles - np.repeat(d["ref"][:800], 3, 1)).astype(float).sum(2) / count
    risk = np.maximum(np.abs(angles) / 1.04, d["S"][..., 1] / 0.65) > np.float32(
        1.1162607669830322
    )
    risk = (risk & (d["fault"] != 1)).mean(2) * 4
    fallen = d["L"][:-1, :, 4] <= 0
    z = {"heal": e[300:400].mean(0), "acute": e[600:650].mean(0)}
    for p in range(1, 5):
        j = 200 * p
        sl = slice(j - 200, j)
        for name, u in zip(["MSE", "red", "inv"], [e, risk, fallen]):
            z[f"P{p}_{name}"] = u[sl].mean(0)
        z[f"P{p}_speed"] = np.diff(d["L"][[j - 200, j], :, 2], axis=0)[0] * 0.25
        if p % 2 == 0:
            ticks = np.full(720, 200)
            ok = np.zeros(720, int)
            for k in range(j - 200, j):
                ok = (ok + 1) * ((e[k] <= 0.04) & ~fallen[k] & (risk[k] == 0))
                ticks[(ticks == 200) & (ok == 10)] = k - j + 191
            z[f"P{p}_Trec"] = ticks
            z[f"P{p}_miss"] = ticks == 200
    return z


def tables():
    df = pd.read_csv(R / "per_seed.csv", float_precision="round_trip")
    summary = pd.read_csv(R / "summary.csv")
    assert len(df) == 2880 and len(summary) == 144
    probe = np.load("raw/probe.npz")
    l = probe["logs"]
    assert not l[0, :, 0].any()
    score = l[-1, :, 2] - l[0, :, 2] - 0.3 * (l[:, :, 4] <= 0).mean(0)
    assert np.array_equal(score.reshape(4, 240).argmax(0), probe["idx"])
    b = Batch(keys(seeds, 4))
    assert len(set(w.xml for w in b.ws)) == 240
    assert all(w.start == 0 and (w.m.geom_conaffinity[1:] == 3).all() for w in b.ws)
    assert (b.p != np.arange(8)).any(1).all()
    sustained = pd.read_csv(R / "sustained.csv")
    total = 0
    mx = l[..., 0].max()
    for p in Path("raw").glob("*.json"):
        v = json.loads(p.read_text())
        assert v["initial"] == 0
        mx = max(mx, v["depth"])
    for ii, (task, a, g) in enumerate(product([1, 2], [1, 2, 3], [1, 4])):
        d = dict(np.load(f"raw/T{task}A{a}C{g}.npz"))
        assert all(np.isfinite(x).all() for x in d.values())
        assert np.array_equal(d["p"], b.p.repeat(3, 0)) and np.array_equal(
            d["fault"], b.f[b.row, b.p].repeat(3, 0)
        )
        assert np.array_equal(d["ref"], targets(b, task, probe["idx"]))
        assert not d["L"][0, :, 0].any() and not d["L"][..., 5].any()
        mx = max(mx, d["L"][..., 0].max())
        total += d["L"][..., 1].sum()
        replay(d, a, (ii * 17 + ii // 3) % 240)
        z = independently(d)
        for phase in (2, 4):
            ix = slice(200 * phase - 200, 200 * phase)
            inverted = d["L"][ix, :, 4] <= 0
            runlen = 0
            longest = 0
            for q in inverted:
                runlen = (runlen + 1) * q
                longest = np.maximum(longest, runlen)
            x = d["S"][ix]
            over = (
                (
                    (abs(x[..., 0]) > 1.04 * 1.1162607669830322)
                    | (x[..., 1] > 0.65 * 1.1162607669830322)
                )
                & (d["fault"] != 1)
            ).any(-1)
            values = (
                np.stack([longest >= 50, over.mean(0), longest > 0], -1)
                .reshape(20, 3, 4, 3, 3)
                .mean((0, 2))
            )
            for n, name in enumerate(test + ["All"]):
                sub = sustained[
                    (sustained.task == task)
                    & (sustained.a == a)
                    & (sustained.body == name)
                    & (sustained.phase == phase)
                    & sustained.c.between(g, g + 2)
                ]
                np.testing.assert_allclose(
                    sub.iloc[:, -3:].values,
                    values[n] if n < 3 else values.mean(0),
                    atol=1e-13,
                )
        for n, name in enumerate(test + ["All"]):
            sel = lambda f: f[
                (f.task == task) & (f.a == a) & (f.body == name) & f.c.between(g, g + 2)
            ]
            x = sel(df).sort_values(["seed", "c"])
            v = np.stack([z[m] for m in z], -1).reshape(20, 3, 4, 3, -1).mean(2)
            val = v.mean(1) if n == 3 else v[:, n]
            np.testing.assert_allclose(
                x[list(z)].values, val.reshape(60, -1), atol=1e-12
            )
            np.testing.assert_allclose(
                sel(summary).sort_values("c")[list(z)].values, val.mean(0), atol=1e-12
            )
    audit = json.loads((R / "audit.json").read_text())
    assert (
        total == audit["task_contacts"] > 0
        and mx < 0.026
        and abs(mx * 1000 - audit["depth_mm"]) < 1e-10
    )
    assert not any(audit[k] for k in ("initial", "backward", "grad", "nonfinite"))
    c = pd.read_csv(R / "contrasts.csv")
    assert len(c) == 144 * len(z) and c.primary.sum() == 9
    lookup = {
        (task, a, n, i): q.sort_values("seed")
        for (task, a, n, i), q in df.groupby(["task", "a", "body", "c"])
    }
    X, Y = [
        np.array(
            [
                lookup[r.task, r.a, r.body, getattr(r, k)][r.metric].values
                for r in c.itertuples()
            ]
        )
        for k in ["i", "j"]
    ]
    res = stats.ttest_rel(X, Y, axis=1)
    ci = res.confidence_interval()
    for x, y in zip(
        [(X - Y).mean(1), ci.low, ci.high, np.nan_to_num(res.pvalue, nan=1)],
        [c["mean"], c.lo, c.hi, c.p],
    ):
        np.testing.assert_allclose(x, y, atol=1e-11)
    main = c[c.primary == 1].sort_values("p")
    np.testing.assert_allclose(
        main.holm,
        np.clip(np.maximum.accumulate(main.p.values * np.arange(9, 0, -1)), 0, 1),
    )
    diff = (X - Y)[main.index]
    counts = np.zeros(9)
    for j in range(0, 2**20, 32768):
        signs = 1.0 - 2 * ((np.arange(j, j + 32768)[:, None] >> np.arange(20)) & 1)
        counts += (abs(signs @ diff.T) >= abs(diff.sum(1)) - 1e-13).sum(0)
    np.testing.assert_allclose(counts / 2**20, main.flip, atol=1e-14)


if __name__ == "__main__":
    check()
    print("permutation max", weights())
    intervention()
    tables()
    from report import render

    lat = json.loads((R / "latency_memory.json").read_text())
    assert len(lat) == 18
    for k, v in lat.items():
        assert len(v["samples"]) == 100 and sum(v["bytes"].values()) == v["total"]
        assert (
            np.mean(v["samples"]) == v["mean"]
            and np.percentile(v["samples"], 95) == v["p95"]
        )
        assert ("bank" in v["bytes"]) == (k[-1] in "36")
    assert json.loads((R / "gpu.json").read_text())["peak_reserved"] <= 2.5 * 2**30

    assert Path("REPORT.md").read_text() == render()
    for line in Path("checksums.sha256").read_text().splitlines():
        h, p = line.split("  ", 1)
        assert digest(p) == h, p
    print("PASS")
