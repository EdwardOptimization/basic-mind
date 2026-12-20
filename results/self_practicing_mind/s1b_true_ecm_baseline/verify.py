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
    if m == 1:
        assert (z["stiff"] == 0.1).all()
    if m in (0, 1, 5):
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


def gpu(files):
    t.cuda.set_per_process_memory_fraction(
        min(1.0, 2.5 * 2**30 / t.cuda.get_device_properties(0).total_memory)
    )
    worst = 0.0
    for file in files:
        with np.load(file) as z:
            y = (
                cost(
                    t.tensor(z["state"], device="cuda"),
                    t.tensor(z["goal"], device="cuda"),
                )
                .cpu()
                .numpy()
            )
            worst = max(worst, float(abs(y - z["error"]).max()))
    assert worst < 1e-12 and t.cuda.max_memory_reserved() <= 2.5 * 2**30
    return dict(
        device=t.cuda.get_device_name(),
        reserved_bytes=t.cuda.max_memory_reserved(),
        max_metric_delta=worst,
    )


def check_gradients():
    for m in (0, 1, 5):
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
        if m == 1:
            assert all(t.equal(c, t.full_like(c, 0.1)) for c in agent.cells[0].c)


def raw_pairs():
    # Reconstruct all preregistered endpoints without using analysis.read/samples.
    from collections import defaultdict

    out = defaultdict(list)
    for b, body in enumerate(BODIES):
        for seed in range(101, 113):
            metrics = {}
            for mode in MODES:
                with np.load(f"raw/{b}_{mode}_{seed}.npz") as z:
                    y, g = z["state"], z["goal"]
                    if b:
                        err = (
                            1
                            - y[:, 0]
                            + 5 * np.abs(y[:, 1] - g[:, 1])
                            + np.linalg.norm(y[:, 2:4] - g[:, 2:4], axis=1)
                        )
                    else:
                        err = np.linalg.norm(y[:, :3] - g, axis=1)
                    probes = z["probe"]

                    def avg(a, n):
                        return err[50 * a : 50 * (a + n)].mean()

                    metrics[mode] = dict(
                        s1=avg(78, 12),
                        noise=avg(90, 15) - avg(78, 12),
                        s3=avg(138, 12),
                        r2=avg(150, 2),
                        forget=probes[1, :, 0].mean() - probes[0, :, 0].mean(),
                    )
                    if mode == 0:
                        u, h, s = z["update"], z["stiff"][:, 0], z["gate"]
                        out[body, "duty"].append(u[:600].mean() - u[3900:4500].mean())
                        out[body, "stiffness"].append(
                            h[4500:5250].mean() - h[3900:4500].mean()
                        )
                        out[body, "recruit"].append(
                            np.count_nonzero((s[5249] < 0.5) & (s[7499] >= 0.5))
                        )
            for test, mode, metric in [("mastery", 5, "s1"), ("injury", 4, "s3")] + [
                (key + "_" + ARMS[m], m, key)
                for m in (1, 3)
                for key in ("noise", "r2", "forget")
            ]:
                out[body, test].append(metrics[mode][metric] - metrics[0][metric])
    return out


def audit():
    cfg = json.loads(Path("frozen.json").read_text())
    locked = Path("analysis.locked.txt")
    assert digest(locked) == cfg["hash"]["analysis.py"]
    assert (
        locked.read_text().replace("gap.c2 - p.c1,", "gap=gap,", 1)
        == Path("analysis.py").read_text()
    )
    assert all(digest(k) == v for k, v in cfg["hash"].items() if k != "analysis.py")
    for name in ("envs_3d.py", "models.py", "run_s1b.py"):
        code = Path(name).read_text()
        assert "qfrc" not in code.replace("d.qfrc_actuator[:] = inject.normal", "")
        assert "actuator_force" not in code and "mj_inverse" not in code
    assert "mj." not in Path("models.py").read_text()
    files = sorted(str(f) for f in Path("raw").glob("*.npz"))
    assert cfg["dev_seeds"] == [1, 2] and cfg["seeds"] == list(range(101, 113))
    assert set(files) == {
        f"raw/{b}_{m}_{s}.npz" for b, m, s in product(range(2), MODES, cfg["seeds"])
    }
    assert len(files) == 120 and {p: digest(p) for p in files} == json.loads(
        Path("results/injection.json").read_text()
    )
    with mp.get_context("fork").Pool(12) as pool:
        maximum = max(pool.map(replay, files, chunksize=1))
    check_gradients()
    assert maximum < 0.026
    from family import requested_family

    ts = tables()
    ts["locked_22"] = ts["contrasts"]
    ts["contrasts"] = requested_family(ts["locked_22"])
    for k, v in ts.items():
        assert Path("results/" + k + ".csv").read_text() == v.to_csv(index=False)
    pairs = raw_pairs()
    assert len(pairs) == 22
    for name, n in [("contrasts", 20), ("locked_22", 22)]:
        c = ts[name]
        assert len(c) == n
        assert set(zip(c.body, c.test)) == {
            k for k in pairs if n == 22 or k[1] != "recruit"
        }
        for field in ["p", "w"]:
            prev = 0
            for i, (_, row) in enumerate(c.sort_values(field).iterrows()):
                prev = min(1, max(prev, (n - i) * row[field]))
                assert prev == row[field + "_holm"]
    for row in c.itertuples():
        d = np.asarray(pairs[row.body, row.test], float)
        assert abs(d.mean() - row.effect) < 1e-13
        assert exact_rank(d) == row.w
        assert len(d) == 12
        np.testing.assert_allclose(
            [row.lo, row.hi],
            d.mean() + np.array([-1, 1]) * 2.200985160082949 * stats.sem(d),
            atol=1e-12,
        )
        if np.ptp(d) == 0:
            assert row.p == float(d[0] == 0)
        else:
            assert abs(stats.ttest_1samp(d, 0).pvalue - row.p) < 1e-12
    return (
        dict(
            runs=120,
            substeps=120 * 8250 * 4,
            initial_depth=0,
            max_depth_m=maximum,
            mujoco=mj.__version__,
            mujoco_backward=0,
            nonfinite=0,
            torque_counterfactual_max=0.0,
            injected_full_runs=120,
            live_prefix_checks=10,
            loser_updates=0,
            sleep_updates=0,
            holm_tests=20,
            locked_enumeration=22,
            family_size_corrected_after_lock=True,
            ecm_limits=test_ecm(),
            status="PASS",
        ),
        files,
        ts["per_seed"],
    )


if __name__ == "__main__":
    assert __debug__
    build = "--build" in sys.argv
    if not build:
        covered = set()
        for line in Path("checksums.sha256").read_text().splitlines():
            h, p = line.split("  ", 1)
            assert digest(p) == h, p
            covered.add(p)
        assert {
            str(p)
            for d in ["raw", "results", "figures"]
            for p in Path(d).glob("*")
            if p.is_file()
        } <= covered
        assert {
            "verify.py",
            "analysis.py",
            "frozen.json",
            "LOCK.md",
            "REPORT.md",
            "analysis.locked.txt",
        } <= covered
    info, files, df = audit()
    if build:
        mem = gpu(files)
        mem.update(
            max_run_p99_ms=df.p99.max(),
            median_run_p99_ms=df.p99.median(),
            timing="net.act only, CPU",
        )
        for k, v in [("audit", info), ("latency_memory", mem)]:
            Path("results/" + k + ".json").write_text(json.dumps(v, indent=2))
    else:
        assert info == json.loads(Path("results/audit.json").read_text())
        assert (
            json.loads(Path("results/latency_memory.json").read_text())[
                "reserved_bytes"
            ]
            <= 2.5 * 2**30
        )
    print(info)
