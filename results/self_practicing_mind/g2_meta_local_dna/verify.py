import os
from pathlib import Path

for key in ["TMPDIR", "XDG_CACHE_HOME", "TORCHINDUCTOR_CACHE_DIR"]:
    os.environ[key] = str(Path.cwd() / ".cache")
Path(".cache").mkdir(exist_ok=True)
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["CUDA_CACHE_DISABLE"] = "1"
from analysis import *


def test_ecm():
    # Compare the actual production function against scalar recurrences,
    # including the post-mean innovation and both clipped/unclipped steps.
    for dissolved in (True, False):
        state = [t.tensor([x], dtype=t.float64) for x in (0.0, 0.0, 0.0, 0.25)]
        z, m, v, c = 0.0, 0.0, 0.0, 0.25
        for g in [3.0, -8.0, 0.0, 1.0] + [1.0] * 180:
            m = 0.9 * m + 0.1 * g
            v = 0.92 * v + 0.08 * (g - m) ** 2
            sn = min(5.0, m * m / (v + 1e-12))
            c = max(0.1, min(1.0, c + (1 - c - 0.8 * sn * c) / 300))
            z -= np.clip(
                0.00055 * m / ((0.1 if dissolved else c) * (np.sqrt(v) + 1e-7)),
                -0.002,
                0.002,
            )
            measured = ecm(
                state[0], t.full_like(state[0], g), *state[1:], 0.00055, dissolved
            )
            np.testing.assert_allclose(
                [float(x.item()) for x in state + [measured]],
                [z, m, v, c, sn],
                rtol=1e-11,
                atol=1e-14,
            )

    # Balanced high variance sequence, constant signal, and zero.
    # EMA noise floor is nonzero even for a perfectly alternating input.
    z = t.zeros(3, dtype=t.float64)
    m, v, c = z.clone(), z.clone(), z.clone().fill_(0.25)
    history = [c.numpy().copy()]
    for i in range(3200):
        grad = t.tensor([100.0 if i % 2 else -100.0, 1.0, 0.0], dtype=t.float64)
        sn = ecm(z, grad, m, v, c, 0.00055)
        history.append(c.numpy().copy())
    history = np.array(history)
    assert (np.diff(history[:, [0, 2]], axis=0) >= 0).all()
    assert sn[0] < 0.004 and v[0] > 8000 and c[0] > 0.997
    assert sn[2] == 0 and c[2] > 0.9999
    # A cold start has transient variance before SNR saturates.
    assert (np.diff(history[100:, 1]) <= 0).all()
    assert sn[1] == 5 and abs(c[1].item() - 1 / (1 + 0.8 * 5)) < 1e-10
    assert z[1] < 0 and z[2] == 0
    return dict(noise=c[0].item(), signal=c[1].item(), zero=c[2].item())


def exact_rank(d):
    # Independent integer subset-sum distribution, including ties.
    x = d[d != 0]
    weights = np.array(
        [2 * (abs(x) < abs(a)).sum() + (abs(x) == abs(a)).sum() + 1 for a in x], int
    )
    dist = np.ones(1, dtype=int)
    for w in weights:
        dist = np.pad(dist, (0, w)) + np.pad(dist, (w, 0))
    delta = abs(weights[x > 0].sum() * 2 - weights.sum())
    return (
        dist[abs(2 * np.arange(len(dist)) - weights.sum()) >= delta].sum() / dist.sum()
    )


def replay(file):
    b, m, s = map(int, Path(file).stem.split("_"))
    with np.load(file) as f:
        z = dict(f)
    assert all(np.isfinite(x).all() for x in z.values())
    assert np.array_equal(z["update"], (np.cumsum(~z["sleep"]) % 6 == 0) & ~z["sleep"])
    assert not (z["update"] & z["sleep"]).any()
    assert len(z["action"]) == 8250 and np.percentile(z["ns"], 99) < 1e6
    assert np.array_equal(z["goal"][3900:4500], z["goal"][7500:8100])
    assert np.array_equal(z["probe"][0, :, 2 : 5 + b], z["probe"][1, :, 2 : 5 + b])
    k = z["winner"]
    st = z["steps"]
    increment = np.diff(st, axis=0, prepend=st[:1])
    assert np.array_equal(increment, np.eye(st.shape[1])[k] * z["update"][:, None])
    assert (z["gate"][np.arange(8250), k] >= 0.5).all()
    assert np.allclose(z["error"], score(z["state"], z["goal"]), rtol=0, atol=1e-14)
    if m == 4:
        assert not z["update"].any()
    if m in (0, 1, 2, 3):
        assert ((z["snr"] >= 0) & (z["snr"] <= 5)).all()
        assert ((z["stiff"] >= 0.1) & (z["stiff"] <= 1)).all()
        if m != 1:
            assert np.array_equal(z["maturity"], z["stiff"])
        for field in ("maturity", "snr", "stiff"):
            assert not ((np.diff(z[field], axis=0) != 0) & (increment[1:] == 0)).any()
    if s == 101:
        # Fresh prefix, in addition to the full counter.py two-stream comparison.
        alt = rollout(b, m, s, True, True)
        assert alt["action"].tobytes() == z["action"][:96].tobytes()
    model = mj.MjModel.from_xml_string(xml(b == 0, 1, 1, 1))
    assert (
        model.opt.timestep == 0.005
        and np.all(model.geom_contype == 1)
        and np.all(model.geom_conaffinity == 1)
    )
    data = mj.MjData(model)
    r = np.random.default_rng(s)
    p = r.permutation(model.nu)
    sign = r.choice([-1, 1], model.nu)
    if b:
        v = np.random.default_rng(s).normal(size=2)
        data.qpos[3:7] = [0.98, *(v / np.linalg.norm(v) * 0.199), 0]
        data.qpos[3:7] /= np.linalg.norm(data.qpos[3:7])

    def depth():
        return max([0.0] + [-c.dist for c in data.contact if 0 in c.geom])

    mj.mj_forward(model, data)
    assert depth() == 0
    hist = np.empty_like(z["sub"])
    delayed = np.zeros(model.nu)
    for i, a in enumerate(z["action"]):
        data.ctrl[:] = -0.5 * delayed + 0.16 if 5250 <= i < 7500 else delayed
        delayed = sign * a[p]
        data.xfrc_applied[-1, :3] = z["force"][i]
        for j in range(4):
            mj.mj_step(model, data)
            hist[i, j, : model.nq] = data.qpos
            hist[i, j, model.nq : -1] = data.qvel
            hist[i, j, -1] = depth()
        mj.mj_forward(model, data)
        hist[i, 3, -1] = max(hist[i, 3, -1], depth())
        if b:
            assert (
                data.xmat[1, 8] == z["state"][i, 0]
                and data.xpos[1, 2] == z["state"][i, 1]
                and np.array_equal(-data.xmat[1, 6:8], z["state"][i, 2:4])
            )
        else:
            assert np.array_equal(data.site_xpos[0], z["state"][i, :3])
    assert np.array_equal(hist, z["sub"]), file
    return max(hist[:, :, -1].max(), z["probe"][:, :, 1].max())


def check_gradients():
    for m in (0, 1, 2, 3):
        agent = Mind(11, 4, 3, m, 1)
        agent.s[1] = 0.5
        agent.tick = 5
        seen = set()
        for i, cell in enumerate(agent.cells):
            for z in cell.p:
                z.register_hook(lambda grad, i=i: seen.add(i))
        x = np.zeros(11)
        g = np.ones(3)
        agent.prepare(x, g)
        assert agent.observe(x, g, agent.act(x, g), x + 0.03)
        assert seen == {0}
        before = [a.detach().clone() for c in agent.cells for a in c.p]
        agent.sleep = True
        agent.tick = 11
        assert not agent.observe(x, g, np.zeros(4), x)
        assert all(
            t.equal(u, v) for u, v in zip(before, [a for c in agent.cells for a in c.p])
        )


def independent_stats():
    frame = pd.read_csv("results/contrasts.csv")
    assert len(frame) == 18
    rows = []
    for b in (0, 1):
        arrays = []
        for m in range(5):
            series = []
            for s in range(101, 113):
                with np.load(f"raw/{b}_{m}_{s}.npz") as z:
                    x, g = z["state"], z["goal"]
                    error = (
                        (
                            1
                            - x[:, 0]
                            + 5 * abs(x[:, 1] - g[:, 1])
                            + np.sqrt(((x[:, 2:4] - g[:, 2:]) ** 2).sum(1))
                        )
                        if b
                        else np.sqrt(((x[:, :3] - g) ** 2).sum(1))
                    )
                    base = error[3900:4500].mean()
                    series.append(
                        [
                            base,
                            error[4500:5250].mean() - base,
                            error[7500:7600].mean(),
                            error[6900:7500].mean(),
                            -(x[3900:4500, 0] > 0.5).mean(),
                        ]
                    )
            arrays.append(np.array(series))
        for j, field in enumerate(["s1", "noise", "r2", "s3", "success"]):
            for m in [[1, 2, 3], [2, 3], [2, 3], [4], [2, 3] if b else []][j]:
                delta = arrays[m][:, j] - arrays[0][:, j]
                row = frame[
                    (frame.body == BODIES[b]) & (frame.test == field + "_" + ARMS[m])
                ].iloc[0]
                if np.ptp(delta):
                    result = stats.ttest_1samp(delta, 0)
                    p = result.pvalue
                    ci = result.confidence_interval()
                else:
                    p, ci = float(delta[0] == 0), [delta[0]] * 2
                w = exact_rank(delta)
                np.testing.assert_allclose(
                    [row.effect, row.lo, row.hi, row.p, row.w],
                    [delta.mean(), *ci, p, w],
                    atol=1e-12,
                )
                rows.append((p, w, row.p_holm, row.w_holm))
    for j in (0, 1):
        adj = 0.0
        for i, r in enumerate(sorted(rows, key=lambda r: r[j])):
            adj = min(1, max(adj, (18 - i) * r[j]))
            assert abs(adj - r[j + 2]) < 1e-11
    for key, df in tables().items():
        pd.testing.assert_frame_equal(
            df,
            pd.read_csv(f"results/{key}.csv"),
            check_dtype=False,
            atol=1e-12,
            rtol=1e-12,
        )


def audit():
    from probe import probe
    import ast

    cfg = json.loads(Path("frozen.json").read_text())
    assert cfg["seeds"] == list(range(101, 113))
    assert all(digest(k) == v for k, v in cfg["hash"].items())
    from calibrate import select
    import models

    assert (
        select(json.loads(Path("results/dev.json").read_text()))
        == list(cfg["selected"].values())
        == [models.ADAM, models.RATE, models.RECRUIT, models.REST]
    )
    assert all(
        cfg["hash"][k] == v
        for k, v in json.loads(Path("results/seal.json").read_text())["hash"].items()
    )
    for name in ["meta_arena.py", "dna.py"]:
        code = Path(name).read_text()
        assert "mujoco" not in code.lower()
        for node in ast.walk(ast.parse(code)):
            if isinstance(node, ast.ImportFrom):
                assert node.module == "dna"
            if isinstance(node, ast.Import):
                assert all(
                    a.name in ("torch", "time", "json", "csv") for a in node.names
                )
    for name in ["models.py", "run_g2.py", "dna.py"]:
        code = Path(name).read_text()
        assert "qfrc_actuator" not in code and "mujoco" not in code
    env = Path("envs_3d.py").read_text()
    assert "torch" not in env and all(
        "d.qfrc_actuator[:] = inject.normal" in a
        for a in env.splitlines()
        if "qfrc_actuator" in a
    )
    p, q = [
        t.load("raw/" + a + "_dna.pt", weights_only=True) for a in ["evolved", "random"]
    ]
    assert (
        p.numel() == q.numel() == 229
        and p.dtype == q.dtype == t.float32
        and not t.equal(p, q)
    )
    np.testing.assert_allclose(
        pd.read_csv("results/dna_probe.csv"),
        np.array(list(probe()), float),
        atol=1e-14,
        equal_nan=True,
    )
    curve = pd.read_csv("results/breeding_curve.csv")
    assert (
        cfg["iteration"] == curve.iteration[curve.val.idxmin()]
        and curve.reserved.max() <= 2.5 * 2**30
    )
    gate = json.loads(Path("results/arena_gate.json").read_text())
    assert (
        gate["status"] == "PASS"
        and gate["timestamp"] < Path("raw/random_dna.pt").stat().st_mtime
    )
    a, b = gate["adam"], gate["passive"]
    assert np.all(np.array(a["mean"][0]) <= 0.5 * np.array(b["mean"][0]))
    assert np.all(
        np.array(a["late"][2]) < 0.7 * np.minimum(b["late"][2], a["early"][2])
    )
    import subprocess

    subprocess.run([sys.executable, "-B", "validate.py"], check=True)
    t.manual_seed(801)
    w, g, mod = t.randn(3, 64, 256)
    h = t.randn(64, 256, 3)
    parity = t.tensor([-1.0, 1.0, 1.0])
    z, r = dna.step(p, w, g, h, mod.sigmoid(), 1.0)
    zz, rr = dna.step(p, -w, -g, h * parity, mod.sigmoid(), 1.0)
    sym = max((zz + z).abs().max().item(), (rr - r * parity).abs().max().item())
    h[..., 0] = 0
    drift = (dna.step(p, w, g * 0, h, mod.sigmoid(), 1.0)[0] - w).abs().max().item()
    assert sym < 1e-6 and drift == 0
    from mechanism import compare

    m = compare()
    pd.testing.assert_frame_equal(m, pd.read_csv("results/mechanism.csv"), atol=1e-13)
    d = m[(m.rule == "evolved") & (m["mod"] == 0.5) & (m.tick >= 32)]
    assert (
        d.pos.mean() < 0 < d.neg.mean()
        and curve.val.min() <= 0.75 * curve.random.iloc[0]
    )
    files = sorted(str(a) for a in Path("raw").glob("*.npz"))
    assert len(files) == 120 and all(
        Path(f).stat().st_mtime_ns > Path("frozen.json").stat().st_mtime_ns
        for f in files
    )
    assert json.loads(Path("results/injection.json").read_text()) == {
        f: digest(f) for f in files
    }
    with mp.get_context("fork").Pool(12) as pool:
        depth = max(pool.map(replay, files, chunksize=1))
    assert depth < 0.026
    check_gradients()
    independent_stats()
    contrasts = pd.read_csv("results/contrasts.csv")

    def wins(rows):
        return (rows.effect > 0) & (rows.p_holm < 0.05) & (rows.w_holm < 0.05)

    c1 = contrasts[contrasts.test.str.endswith(ARMS[1])]
    c4 = contrasts[contrasts.test.str.startswith("s3_")]
    c3 = contrasts[contrasts.test.str.startswith(("noise_", "r2_"))]
    c2 = contrasts.drop(index=c1.index.union(c3.index).union(c4.index))
    assert [len(x) for x in [c1, c2, c3, c4]] == [2, 6, 8, 2]
    e = c2.test.str.endswith(ARMS[2])
    criteria = dict(
        C0=True,
        C1=bool(wins(c1).all()),
        C2=bool(wins(c2[e]).all() and (c2[~e].effect >= 0).all()),
        C3=bool(wins(c3).all()),
        C4=bool(wins(c4).all()),
    )
    lat = pd.read_csv("results/per_seed.csv").p99
    metrics = dict(
        max_run_p99_ms=lat.max(),
        median_run_p99_ms=lat.median(),
        breeding_peak_reserved_bytes=int(curve.reserved.max()),
        dna_fp32_bytes=p.numel() * 4,
    )
    result = dict(
        status="PASS",
        formal=len(files),
        criteria=criteria,
        primary_wins=int(wins(contrasts).sum()),
        substeps=len(files) * 33000,
        initial_ground_m=0,
        max_ground_mm=1000 * depth,
        ecm=test_ecm(),
        torque_counterfactual_max=0.0,
        backward_physics=0,
        sleep_updates=0,
        loser_updates=0,
        holm_tests=18,
        arena_mujoco_imports=0,
        arena_gate="PASS",
        symmetry_max=sym,
        zero_drift=drift,
        dna_sha256=digest("raw/evolved_dna.pt"),
        params=p.numel(),
        **metrics,
    )
    for key, data in [("latency_memory", metrics), ("audit", result)]:
        path = Path("results/" + key + ".json")
        if Path("checksums.sha256").exists():
            assert json.loads(path.read_text()) == data
        else:
            path.write_text(json.dumps(data, indent=2))
    if Path("checksums.sha256").exists():
        hashes = dict(
            line.split("  ", 1)[::-1]
            for line in Path("checksums.sha256").read_text().splitlines()
        )
        assert (
            set(
                files
                + list(cfg["hash"])
                + [
                    "frozen.json",
                    "verify.py",
                    "REPORT.md",
                    "figures/g2_meta_local_dna.png",
                    "results/audit.json",
                ]
            )
            <= hashes.keys()
        )
        for path, value in hashes.items():
            assert digest(path) == value, path
        print("SHA256 verified", len(hashes))
    print(result)


if __name__ == "__main__":
    audit()
