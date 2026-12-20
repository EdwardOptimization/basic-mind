"""Independent logged-action physics replay, intervention and statistics checks."""

import os

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
from replay import replay, equal
from pathlib import Path
import ast, re, json, hashlib
import numpy as np
import pandas as pd
from scipy import stats
from soup_3d_m8 import check, Body, sha
from claiming_root import claim, route
from slots_m8 import SlotBank
from l2_repertoire import choose, modes

names = ["Quad8", "Hex12", "Alien5"]


def code():
    for file in [
        "claiming_root.py",
        "l1_microkernel.py",
        "l2_repertoire.py",
        "slots_m8.py",
        "../m6b_root_imagined_emergence/model_root_3d.py",
    ]:
        src = Path(file).read_text()
        assert not re.search(
            r"quad|hex|alien|hip|knee|x_body|y_body|mujoco|soup_|backward|autograd",
            src,
            re.I,
        )
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                assert ast.unparse(node.func).split(".")[-1] not in [
                    "eval",
                    "exec",
                    "getattr",
                    "open",
                    "__import__",
                    "compile",
                ]
            if file.startswith(("claiming", "slots")):
                if isinstance(node, ast.Attribute):
                    assert node.attr not in [
                        "A",
                        "name",
                        "m",
                        "d",
                        "xml",
                        "gear",
                        "body_parentid",
                    ]
                if isinstance(node, ast.Name):
                    assert node.id not in [
                        "Body",
                        "name",
                        "A",
                        "fault",
                        "clock",
                        "phase",
                        "step",
                        "seed",
                        "split",
                        "time",
                        "mask",
                        "pi_star",
                        "s_star",
                    ]
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    assert (
                        node.module
                        if isinstance(node, ast.ImportFrom)
                        else node.names[0].name
                    ).split(".")[0] in ["scipy", "numpy", "collections"]
    tree = ast.parse(Path("run_m8.py").read_text())
    fn = next(n for n in tree.body if getattr(n, "name", "") == "execute")
    for n in ast.walk(fn):
        if isinstance(n, ast.Attribute):
            assert n.attr not in [
                "A",
                "body_parentid",
                "xml",
                "m",
                "mj_step",
                "actuator_gear",
            ]
    calls = [ast.unparse(n) for n in ast.walk(fn) if isinstance(n, ast.Call)]
    for s in [
        "claim(*x)",
        "route(u, reps(p), reps(h))",
        "modes(adjacency(g))",
        "slot.observe(u[l], state[l, 1:, 12], st[l])",
        "plan(model, s, R, A[:, None], ref, noise, prev)",
    ]:
        assert s in calls, s
    assert "A = T(np.tile(G, (size // b, 1, 1)))" in ast.unparse(fn)
    assert check() == json.loads(Path("physics_check.json").read_text())
    from run_m8 import prior, T, t, local, adjacency

    for seed in range(31, 36):
        net = prior(seed)
        x = T(np.random.default_rng(seed).normal(size=(1, 5, 13)))
        a = x[..., 0]
        R = t.eye(3, device="cuda").expand(1, 5, 3, 3)
        g = T(np.eye(5, k=1))
        idx = [0, 3, 4, 1, 2]
        y = net(x, a, g, R)[0]
        for alt in [g.T, g + g.T]:
            assert t.allclose(y, net(x, a, alt, R)[0], atol=2e-6)
        assert t.allclose(
            y[:, idx], net(x[:, idx], a[:, idx], g[idx][:, idx], R)[0], atol=2e-6
        )
        assert not t.allclose(y, net(x, a, g * 0, R)[0])
        assert not t.is_grad_enabled() and all(p.grad is None for p in net.parameters())
    return True


def audit():
    from run_m8 import local, adjacency

    ca, sa = np.cos(0.83), np.sin(0.83)
    Q = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])
    claims = []
    skills = []
    growth = []
    rows = []
    peak = gpu = ticks = prefix = 0
    for seed in range(31, 36):
        for name in names:
            c, e, a, z = [
                dict(np.load(f"raw/{seed}_{name}_{stage}.npz")) for stage in "CEAB"
            ]
            for v, d, b in [(c, 150, 12), (e, 1550, 12), (a, 1000, 48), (z, 1600, 48)]:
                assert all(np.isfinite(x).all() for x in v.values())
                assert v["depth"].shape == (d, b, 5)
                ticks += d * b
                peak = max(peak, float(v["depth"].max()))
                if v is not c:
                    gpu = max(gpu, int(v["gpu"]))
                    equal(e["bank"], v["bank"])
                    assert v["bank"][0].nbytes == 100
            assert peak < 0.026 and gpu <= 2.5 * 2**30 and not c["start"].any()
            n = c["p"].shape[1]
            from discovery import discover

            discover(seed, n, e)
            r = np.random.default_rng([seed, 9, n, 982])
            P = np.stack([r.permutation(n) for _ in range(12)])
            S = r.choice([-1, 1], (12, n))
            for k in range(12):
                obs = c["obs"][:, k]
                rot = c["rot"][:, k]
                cmd = c["cmd"][:, k]
                p, h, g = claim(obs, rot, cmd)
                for x, y in zip((p, h, g), ("p", "h", "G")):
                    equal(x, c[y][k])
                pp, hh, gg = claim(obs, Q @ rot, -cmd[:, ::-1])
                equal(n - 1 - p, pp)
                equal(-h, hh)
                equal(g, gg)
                assert np.allclose(local(Q @ rot), rot, atol=2e-6)
                assert not np.array_equal(route(cmd, p[None], h), route(cmd, pp[None], hh))
                assert not np.array_equal(modes(adjacency(g)), modes(adjacency(g * 0)))
                w = Body(name, seed, 9, k)
                edges = {
                    (i + 1, int(j) - 1) for i, j in enumerate(w.m.body_parentid[2:])
                }
                tp = sum(g[i, j] for i, j in edges)
                claims.append(
                    [np.mean(P[k] == p), np.mean(S[k] == h), 2 * tp / (n + g.sum() / 2)]
                )
                m = e["metrics"][k]
                skills.append(
                    [
                        m[0, 0] / 0.8 * 1000,
                        m[1, 1] / 0.8,
                        m[2, 1] / 0.8,
                        e["bank"][k, 24],
                        100,
                    ]
                )
                K = z["K"][:, k]
                stop = np.argmax(K > 0) + 1 if K.any() else 1600
                prefix += int(stop)
                equal(z["digest"][:stop, 0, k], z["digest"][:stop, 1, k])
                for key in "u s xy yaw goal depth progress idx hit".split():
                    equal(z[key][:stop, k], z[key][:stop, 24 + k])
                for key in ["u", "s", "alpha"]:
                    equal(z[key][:, 12 + k], z[key][:, 24 + k])
                slot = SlotBank(True, json.loads(Path("config.json").read_text())[2])
                for i in range(1600):
                    slot.observe(
                        z["u"][i, k], z["s"][i, k, 1:, 12], np.zeros((3, n), "f")
                    )
                    assert (
                        len(slot.entries) == K[i] and slot.active == z["active"][i, k]
                    )
                for j in range(4):
                    start = 400 * j
                    previous = K[start - 1] if j else 0
                    end = K[start + 399]
                    latency = next(
                        (
                            l + 1
                            for l, r in enumerate(z["active"][start : start + 400, k])
                            if r == j % 2
                        ),
                        401,
                    )
                    ok = j % 2 == 0 or previous > 0
                    growth.append(
                        [
                            end,
                            int(end > previous),
                            int(ok and latency <= 10),
                            int(ok and latency <= 4),
                            latency,
                        ]
                    )
            assert not a["u"][:, 36:].any()
            off = e["offsets"]
            assert (
                (abs(off) >= np.pi / 3).all()
                and (abs(off) <= 2 * np.pi / 3).all()
                and (off[:, 1:] * off[:, :-1] < 0).all()
            )
            for v, order in [
                (
                    a,
                    [
                        "FullStack-Blind",
                        "OpenLoop-GoOnly",
                        "Random-Skills-Blind",
                        "Zero-Action-Stand",
                    ],
                ),
                (
                    z,
                    [
                        "FullStack-Slots",
                        "FullStack-WorkingOnly",
                        "FullStack-FrozenSlots",
                        "FullStack-StaticL1",
                    ],
                ),
            ]:
                for l in range(4):
                    if v is z or l != 2:
                        equal(v["deployed"][12 * l : 12 * l + 12], e["bank"])
                if v is a:
                    yaw = np.tile(e["yaw"][-1], 4)
                    counts = np.zeros(48, int)
                    refresh = np.ones(48, bool)
                    goal = v["initial"].copy()
                else:
                    yaw = np.tile(yaw[:12], 4)
                    counts = np.tile(counts[:12], 4)
                    refresh = np.tile(refresh[:12], 4)
                    goal = np.tile(goal[:12], (4, 1))
                xy = v["initial"]
                for i, new in enumerate(v["xy"]):
                    angle = yaw + off[np.arange(48) % 12, counts]
                    goal[refresh] = (xy + 0.85 * np.c_[np.cos(angle), np.sin(angle)])[
                        refresh
                    ]
                    equal(goal, v["goal"][i])
                    if i % 20 == 0:
                        transform = lambda x: x @ Q[:2, :2].T + [9, -7]
                        vec = transform(goal) - transform(xy)
                        idx = choose(
                            v["deployed"], np.arctan2(vec[:, 1], vec[:, 0]) - yaw - 0.83
                        )
                        if v is a:
                            idx[12:24] = 0
                    equal(idx, v["idx"][i])
                    d = np.linalg.norm(goal - new, axis=1)
                    equal(np.linalg.norm(goal - xy, axis=1) - d, v["progress"][i])
                    refresh = d <= 0.22
                    equal(refresh, v["hit"][i])
                    counts += refresh
                    xy = new
                    yaw = v["yaw"][i]
                for l, arm in enumerate(order):
                    ix = slice(l * 12, l * 12 + 12)
                    state = v["s"][:, ix, 1:]
                    if v is z:
                        state = state[:, np.arange(12), z["fault"]]
                    ratio = np.stack(
                        [
                            abs(state[..., 0]) / 1.04,
                            state[..., 11] / 0.65,
                            abs(state[..., 12]) / 0.94,
                        ]
                    )
                    alerts = ratio.max(0) > 1.1162607669830322
                    for j in range(1 if v is a else 4):
                        for width in [1000] if v is a else [125, 400]:
                            s = slice(j * 400, j * 400 + width)
                            label = (
                                "S3"
                                if v is a
                                else "P" + str(j + 1) + ("a" if width == 125 else "")
                            )
                            rows.append(
                                [
                                    name,
                                    seed,
                                    label,
                                    arm,
                                    v["progress"][s, ix].sum() / 12 * 50000 / width,
                                    alerts[s].mean(),
                                    (v["s"][s, ix, 0, 4] >= 0).mean(),
                                    v["hit"][s, ix].mean() * width,
                                ]
                            )
    read = lambda f: pd.read_csv("results/" + f + ".csv")
    for f, mat in [("claiming", claims), ("skills", skills), ("slot_growth", growth)]:
        np.testing.assert_allclose(
            read(f).values[:, -len(mat[0]) :].astype(float), mat, atol=1e-10
        )
    df = read("per_seed")
    pd.testing.assert_frame_equal(
        df, pd.DataFrame(rows, columns=df.columns), atol=1e-10
    )
    agg = (
        df.drop(columns="seed")
        .groupby(["name", "phase", "arm"], as_index=False, sort=False)
        .mean()
    )
    pd.testing.assert_frame_equal(agg, read("summary"), atol=1e-10)
    tests = read("contrasts")
    assert len(tests) == 45
    ps = []
    for row in tests.itertuples():
        subset = df[(df.name == row.name) & (df.phase == row.phase)]
        x, y = [
            subset[subset.arm == key][row.metric].to_numpy()
            for key in (
                ("FullStack-Blind" if row.phase == "S3" else "FullStack-Slots"),
                row.control,
            )
        ]
        delta = x - y
        ci = stats.sem(delta) * stats.t.isf(0.025, 4)
        p = stats.ttest_rel(x, y).pvalue if delta.std() else float(delta.mean() == 0)
        np.testing.assert_allclose(
            [delta.mean(), delta.mean() - ci, delta.mean() + ci, p],
            [row.diff, row.lo, row.hi, row.p],
            atol=1e-10,
        )
        ps.append(p)
    order = np.argsort(ps)
    holm = np.maximum.accumulate(np.sort(ps) * np.arange(45, 0, -1)).clip(0, 1)
    np.testing.assert_allclose(tests.holm.values[order], holm, atol=1e-10)
    assert (
        tests.win
        == (
            (tests.holm < 0.05)
            & np.where(tests.metric == "red", tests["diff"] < 0, tests["diff"] > 0)
        )
    ).all()
    return dict(
        ticks=ticks,
        depth_samples=5 * ticks,
        max_depth_m=peak,
        peak_reserved_B=gpu,
        prewrite_pairs=prefix,
        backward=0,
        grad=0,
        nonfinite=0,
    )


def intervention():
    bank = SlotBank(True, 0.001)
    blocked = SlotBank(False, 0.001)
    u = np.full(5, 0.13, dtype="f")
    st = np.zeros((3, 5), "f")
    for sign, duration in [(1, 15), (-1, 40), (1, 15), (-1, 15)]:
        y = u.copy()
        y[2] *= sign
        for _ in range(duration):
            bank.observe(u, y, st)
            assert blocked.observe(u, y, st) is None
        assert bank.active == int(sign < 0)
    assert len(bank.entries) == 1 and not blocked.entries
    blind = SlotBank()
    for _ in range(100):
        blind.observe(u, u, st)
    assert blind.active == 0 and not blind.entries


def verify():
    assert __debug__
    for f, digest in json.loads(Path("frozen.json").read_text()).items():
        assert sha(f) == digest, f
    for line in Path("checksums.sha256").read_text().splitlines():
        digest, f = line.split("  ", 1)
        assert sha(f) == digest, f
    assert code()
    intervention()
    result = audit()
    assert json.loads(Path("results/audit.json").read_text()) == result
    import sys
    sys.path.insert(0, str(Path.cwd()))
    from report import render

    assert Path("REPORT.md").read_text() == render()
    import multiprocessing as mp

    with mp.get_context("spawn").Pool(5) as pool:
        assert (
            sum(
                pool.starmap(
                    replay, [(seed, name) for seed in range(31, 36) for name in names]
                )
            )
            == result["ticks"]
        )
    print("PASS", result, flush=True)


if __name__ == "__main__":
    verify()
