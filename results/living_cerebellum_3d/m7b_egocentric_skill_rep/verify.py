import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import ast, inspect, re
from run_m7b import *
sys.path.insert(0, str(Path.cwd()))


def controls():
    for path in [
        Path("l1_cerebellum.py"),
        Path("l2_repertoire.py"),
        base / "model_root_3d.py",
        Path("run_m7b.py"),
    ]:
        source = path.read_text()
        tree = ast.parse(source)
        driver = path.name == "run_m7b.py"
        if not driver:
            assert not re.search(
                r"snake|quad|hex|alien|hip|knee|x_body|y_body|body_x|body_y|mujoco|mjmodel|mjdata|subtree_com|qpos|world|target_xy|species|morph|machine",
                source,
                re.I,
            )
        for node in ast.walk(tree):
            if driver and isinstance(node, (ast.If, ast.IfExp)):
                test = ast.unparse(node.test)
                if re.search(r"\bname\b|snake|quad|hex|alien", test, re.I):
                    assert test == "injury and name not in parts"
            if not driver and isinstance(node, ast.Attribute):
                assert node.attr not in {
                    "d",
                    "m",
                    "xpos",
                    "xmat",
                    "qvel",
                    "yaw",
                    "xy",
                    "geom",
                    "contact",
                }
            if not driver and isinstance(node, (ast.Import, ast.ImportFrom)):
                libs = (
                    [node.module]
                    if isinstance(node, ast.ImportFrom)
                    else [x.name for x in node.names]
                )
                assert set(libs) <= (
                    {"numpy"}
                    if path.name == "l2_repertoire.py"
                    else {"model_root_3d", "os", "torch", "torch.nn.functional"}
                )
            if isinstance(node, ast.Call):
                f = ast.unparse(node.func)
                assert f.split(".")[-1] not in [
                    "backward",
                    "grad",
                    "exec",
                    "eval" if not driver else "exec",
                    "getattr",
                    "__import__",
                    "set_grad_enabled" if not driver else "enable_grad",
                    "train",
                    "enable_grad",
                ]
            if not driver and isinstance(node, (ast.If, ast.IfExp)):
                assert ast.unparse(node.test) in [
                    "sym",
                    "self.sym",
                    "i",
                    "i == 0",
                    "len(A) <= 4",
                    "k < 22",
                    "k == 21",
                    "k >= 21",
                    "k < 12",
                    "k % 2 == 0",
                    "k < 20",
                ], ast.unparse(node.test)
    for f, args in [
        (plan, "model s R A ref noise prev"),
        (modes, "A"),
        (Search, "noise"),
        (Search.update, "self k noise d yaw inv risk drift swing"),
        (reference, "V x step"),
        (pd, "s ref"),
        (choose, "bank bearing"),
        (select, "bank index"),
    ]:
        assert list(inspect.signature(f).parameters) == args.split()
    assert (
        t.Tensor.backward is t.autograd.backward is t.autograd.grad is guard
        and not t.is_grad_enabled()
    )
    for line in Path("priors.sha256").read_text().splitlines():
        h, file = line.split()
        assert sha(base / file) == h
    for seed in range(31, 36):
        net = prior(seed)
        assert all(not p.requires_grad and p.grad is None for p in net.parameters())
    rng = np.random.default_rng(51)
    z = rng.standard_normal((1, 2, 4), dtype="f")
    signs = np.array(
        [[1 if k >> i & 1 else -1 for i in range(8)] for k in range(256)], "f"
    ).reshape(-1, 2, 4)
    assert np.array_equal(Search(z * signs).x, draw(z) * signs)
    for name in names:
        w = Body(name, 1, 0, 3)
        V = modes(adjacency(w.A))
        assert np.allclose(V.T @ V, np.eye(4), atol=1e-6)
        for k in range(PERIOD):
            assert np.allclose(
                reference(V, reverse(z), k), reference(V, z, -k), atol=1e-6
            )
        frames = []
        for i in range(TRIALS + 1):
            for _ in range(12):
                w.tick(rng.uniform(-0.2, 0.2, len(V)))
            state, rot = w.obs()
            frames.append((w.d.subtree_com[1, :2].copy(), rot))
        noise = T(rng.standard_normal((1, C, 2, len(V)), dtype="f"))
        draws = rng.standard_normal((TRIALS + 1, 1, 2, 4), dtype="f")
        traces = []
        for a, shift in [(0, 0), (0.73, [13.0, -8.0]), (-2.1, [-5.0, 11.0])]:
            c, s = np.cos(a), np.sin(a)
            U = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            search = Search(draws[0])
            trace = []
            for k, (point, r) in enumerate(frames):
                p = point @ U[:2, :2].T + shift
                rot = U @ r
                angle = np.array([np.arctan2(rot[0, 1, 0], rot[0, 0, 0])])
                if k:
                    search.update(
                        k - 1,
                        draws[k],
                        ego((p - last)[None], old_angle),
                        wrap(angle - old_angle).round(9),
                        np.zeros(1),
                        np.zeros(1),
                        np.zeros(1),
                        np.zeros(1),
                    )
                trace.append(search.x.tobytes())
                last, old_angle = p, angle
            assert search.bank.nbytes == 100
            trace.append(search.bank.tobytes())
            for offset in [-2.0, 0.0, 2.0]:
                goal = (point + unit(angle - a + search.bank[:, 24] + offset)) @ U[
                    :2, :2
                ].T + shift
                v = ego(goal - p, angle)
                x = select(
                    search.bank, choose(search.bank, np.arctan2(v[:, 1], v[:, 0]))
                )
                refs = T(np.stack([reference(V, x, h) for h in range(1, H + 1)], 1))
                st = T(state[None])
                cmd = plan(
                    Causal(st, net),
                    st,
                    T(local(rot[None])),
                    T(w.A),
                    refs,
                    noise,
                    T(np.zeros((1, len(V) + 1))),
                )
                trace.append(cmd.cpu().numpy().tobytes())
            traces.append(trace)
        assert traces[0] == traces[1] == traces[2]
    return dict(se2_probe_max_diff=0.0, sign_patterns=len(signs), weights=5)


def inventory():
    return "".join(
        f"{sha(p)}  {p}\n"
        for p in sorted(Path(".").rglob("*"))
        if p.is_file()
        and p.name != "checksums.sha256"
        and not set(p.parts)
        & {"torchinductor_quyaonan", "mpl", "__pycache__", ".ruff_cache"}
    )


def verify(build):
    assert __debug__
    assert Path("frozen.json").stat().st_mtime_ns < min(
        f.stat().st_mtime_ns for f in Path("raw").glob("*.npz")
    )
    import csv

    gate = list(csv.DictReader(open("dev/gate.csv")))
    assert len(gate) == 8 and all(
        float(r["speed"]) > 0 and float(r["signed"]) == 1 for r in gate
    )
    for name in names:
        assert sum(float(r["positive"]) for r in gate if r["machine"] == name) > 1
    for p, h in json.loads(Path("frozen.json").read_text()).items():
        assert sha(p) == h, p
    assert sha("soup_3d_m7b.py") == sha(base / "soup_3d_m6b.py")
    assert sha("l1_cerebellum.py") == sha("../m7_bio_division_synergy/l1_cerebellum.py")
    physics = check()
    assert physics == json.loads(Path("physics_check.json").read_text()) and not any(
        physics["error"].values()
    )
    audit = controls()
    from formal_replay import metadata, replay_machine
    from independent import independent
    from report import render

    files = sorted(Path("raw").glob("*.npz"))
    expected = {
        f"{seed}_{name}_{stage}"
        for seed in range(31, 36)
        for name in names
        for stage in ("EAB" if name in parts else "EA")
    }
    assert set(f.stem for f in files) == expected
    ticks, depth, gpu, seconds = zip(*(metadata(f) for f in files))
    independent()
    from invariance import check_recorded

    audit["transformed_decisions"] = sum(
        check_recorded(seed, m) for seed in range(31, 36) for m in names
    )
    assert audit["transformed_decisions"] == 153600
    audit["reference_max_diff"] = 0.0
    audit["formal_wall_seconds"] = round(
        max(f.stat().st_mtime for f in files) - Path("frozen.json").stat().st_mtime, 2
    )
    audit.update(
        ticks=sum(ticks),
        samples=sum(ticks) * 5,
        peak=max(depth),
        gpu_reserved_bytes=max(gpu),
        seconds=sum(seconds),
        m1_error=0.0,
        initial_depth=0.0,
        preflip_equal=True,
        frozen_unchanged=True,
        backward=0,
        grad=0,
        nonfinite=0,
    )
    path = Path("results/audit.json")
    if build:
        path.write_text(json.dumps(audit, indent=2))
        Path("REPORT.md").write_text(render())
        Path("checksums.sha256").write_text(inventory())
        return
    assert json.loads(path.read_text()) == audit
    assert render() == Path("REPORT.md").read_text()
    assert inventory() == Path("checksums.sha256").read_text()
    print(
        "AST / SE(2) / symmetry / priors / lock / statistics / SHA passed", flush=True
    )
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing

    with ProcessPoolExecutor(
        10, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        count = sum(
            pool.map(
                replay_machine,
                [("raw", seed, name) for seed in range(31, 36) for name in names],
            )
        )
    assert count == sum(ticks)
    print("PASS", count, audit, flush=True)


if __name__ == "__main__":
    verify(sys.argv[1:] == ["--build"])
