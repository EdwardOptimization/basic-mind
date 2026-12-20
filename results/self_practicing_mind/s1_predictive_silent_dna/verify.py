import os
from pathlib import Path

for key in ["TMPDIR", "XDG_CACHE_HOME", "TORCHINDUCTOR_CACHE_DIR"]:
    os.environ[key] = str(Path.cwd() / ".cache")
Path(".cache").mkdir(exist_ok=True)
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["CUDA_CACHE_DISABLE"] = "1"
from analysis import *
import ast


def replay(file):
    b, m, s = map(int, Path(file).stem.split("_"))
    with np.load(file) as f:
        z = dict(f)
    assert all(np.isfinite(x).all() for x in z.values())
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
        # Exact two-stage float32 reduction of unchanged per-weight tensors
        w = World(b, s)
        cell = Cell(len(w.sense()), w.n, len(w.g), 1)
        reduced = t.stack([c.mean() for c in cell.c]).mean().item()
        assert np.array_equal(z["stiff"], np.where(st > 0, reduced, 0.1))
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
    for m in (0, 1, 2, 5):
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


def audit():
    cfg = json.loads(Path("frozen.json").read_text())
    assert all(digest(k) == v for k, v in cfg["hash"].items())
    for name in ("envs_3d.py", "models.py", "run_s1.py"):
        code = Path(name).read_text()
        assert "qfrc" not in code.replace("d.qfrc_actuator[:] = inject.normal", "")
        assert "actuator_force" not in code and "mj_inverse" not in code
    assert "mj." not in Path("models.py").read_text()
    files = sorted(str(f) for f in Path("raw").glob("*.npz"))
    assert len(files) == 96 and {p: digest(p) for p in files} == json.loads(
        Path("results/injection.json").read_text()
    )
    with mp.get_context("fork").Pool(12) as pool:
        maximum = max(pool.map(replay, files, chunksize=1))
    check_gradients()
    assert maximum < 0.026
    ts = tables()
    for k, v in ts.items():
        assert Path("results/" + k + ".csv").read_text() == v.to_csv(index=False)
    c = ts["contrasts"]
    assert len(c) == 24
    for field in ["p", "w"]:
        prev = 0
        for i, (_, row) in enumerate(c.sort_values(field).iterrows()):
            prev = min(1, max(prev, (24 - i) * row[field]))
            assert prev == row[field + "_holm"]
    for (_, _, d), row in zip(samples(ts["per_seed"]), c.itertuples()):
        if d.std() > 0:
            assert abs(stats.ttest_1samp(d, 0).pvalue - row.p) < 1e-12
    return (
        dict(
            runs=96,
            substeps=96 * 8250 * 4,
            initial_depth=0,
            max_depth_m=maximum,
            mujoco=mj.__version__,
            mujoco_backward=0,
            nonfinite=0,
            torque_counterfactual_max=0.0,
            injected_full_runs=96,
            live_prefix_checks=12,
            loser_updates=0,
            sleep_updates=0,
            holm_tests=len(c),
            status="PASS",
        ),
        files,
        ts["per_seed"],
    )


if __name__ == "__main__":
    assert __debug__
    build = "--build" in sys.argv
    if not build:
        for line in Path("checksums.sha256").read_text().splitlines():
            h, p = line.split("  ", 1)
            assert digest(p) == h, p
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
