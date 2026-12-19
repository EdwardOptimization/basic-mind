import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from soup_3d_m2 import *
from failures import failures
from claiming_3d import claim, vertical
from symcortex_3d import choose, bank
import ast, inspect, copy
from concurrent.futures import ProcessPoolExecutor


def isolate():
    def objects(file):
        return {
            node.name: ast.dump(node)
            for node in ast.parse(file.read_text()).body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef))
        }

    model = objects(checked("models_3d.py"))
    current = objects(Path("l1.py"))
    for obj in [
        "Net",
        "shell",
        "ratio",
        "red",
        "features",
        "edge",
        "advance",
        "mlp",
        "norm",
        "cat",
        "mv",
    ]:
        assert current[obj] == model[obj]
    tree = ast.parse(Path("claiming_3d.py").read_text())
    assert list(inspect.signature(claim).parameters) == ["S", "R", "U"]
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module.startswith("scipy.")
        if isinstance(node, ast.Import):
            assert [a.name for a in node.names] == ["numpy"]
        if isinstance(node, ast.Attribute):
            assert node.attr not in ("name", "A", "xml", "sign_true", "Body")
        if isinstance(node, ast.Name):
            assert node.id not in (
                "Body",
                "name",
                "open",
                "exec",
                "eval",
                "__import__",
                "globals",
            )
    assert np.all(bank[::2, 0] == -bank[1::2, 0]) and np.array_equal(
        bank[::2, 1:], bank[1::2, 1:]
    )


def replay(file):
    seed, m = file.stem.split("_")
    seed = int(seed)
    failures_here = failures(seed, m)
    d = dict(np.load(file))
    flip = m in ["Snake6", "Quad8"]
    labels = ["O", "K", "C", "S", "Z"] + (
        ["KI", "CI", "KF", "CF", "KN", "CN"] if flip else []
    )
    assert list(d["labels"]) == labels
    X, T, U = d["X"], d["trace"], d["motors"]
    assert X.shape == (701, len(labels), 12) and T.shape[:3] == (700, len(labels), 12)
    for x in d.values():
        if x.dtype.kind in "fi":
            assert np.isfinite(x).all()
    for k in ("backward", "grad", "nonfinite"):
        assert d[k] == 0
    assert d["peak"] <= 2.5 * 2**30 and np.all(d["start"] == 0.0)
    probe = bank[d["choices"][:4], 0]
    assert np.all((probe > 0).sum(2) == 6) and np.all((probe > 0).sum(0) == 2)
    rng = np.random.default_rng([seed, 912, zoo.index(m)])
    order = rng.permutation(12) % 2
    if flip:
        hit = d["hit"]
        act = np.mean(abs(T[250:350, 1, :, :, 0]), 0)
        assert np.array_equal(
            [rng.choice(np.argsort(v)[-len(v) // 2 :]) for v in act], hit
        )
        for arr in (T[:350], X[:351], U[:350], d["root_up"][:350]):
            assert arr[:, 5:7].tobytes() == arr[:, 7:9].tobytes()
        H = d["hashes"]
        assert (
            H.shape == (700, 2)
            and np.all(H[:350, 0] == H[:350, 1])
            and np.all(H[350:, 1] == d["anchor"])
        )
        assert (T[349:, 7:9, ..., 2] == T[349, 7:9, ..., 2]).all() and (
            T[:, 9:, ..., 2] == 1
        ).all()
    q = json.loads(checked("physics.json").read_text())["q"]
    for k in range(12):
        b = Body(m, seed, 302, 1000 + k)
        assert b.start == 0 and b.before == d["before"][k]
        idx, p, sign = [d[key][k] for key in ("idx", "p", "sign")]
        rg = np.random.default_rng([seed, 302, k, 901, zoo.index(m)])
        assert (
            np.array_equal(idx, rg.permutation(len(idx)))
            and np.array_equal(p, rg.permutation(len(p)))
            and np.array_equal(sign, rg.choice([-1, 1], len(p)))
        )
        assert np.array_equal((b.A + b.A.T)[idx][:, idx], d["A"][k])
        for result, key in zip(
            claim(d["S"][k], d["R"][k], d["U"][k]), ["P", "L", "C", "K"]
        ):
            assert np.array_equal(result, d[key][k])
        assert np.allclose(vertical(d["S"][k]), d["F"][k])
        # Independent L0 reconstruction in sensor order. CUDA FP32 rounding allowed.
        stim = rg.uniform(-0.12, 0.12, (150, len(idx)))[:, p] * sign
        Z = d["S"][k, :-1]
        val = (
            np.maximum.reduce(
                [abs(Z[:, :, 0]) / 1.04, Z[:, :, 11] / 0.65, abs(Z[:, :, 12]) / 0.94]
            )
            / q
        )
        t = np.clip((val - 0.94) / 0.12, 0, 1)
        t = t * t * (3 - 2 * t)
        np.testing.assert_allclose(
            (1 - t) * stim - t * np.tanh(0.45 * Z[:, :, 0] + 0.5 * Z[:, :, 1]),
            d["U"][k][:, p] * sign,
            atol=3e-6,
        )
        v = np.empty((len(idx), 6))
        for i, u in enumerate(d["U"][k]):
            for j, row in enumerate(v):
                mj.mj_objectVelocity(b.m, b.d, mj.mjtObj.mjOBJ_BODY, j + 2, row, 0)
            assert np.array_equal(
                np.c_[v[:, 5], v[:, :3] / 10][idx], d["S"][k, i, :, 13:]
            )
            s, r = b.step((u[p] * sign)[idx.argsort()])
            assert np.array_equal(s[idx], d["S"][k, i + 1, :, :13]) and np.array_equal(
                r[idx], d["R"][k, i + 1]
            )
        for j, l in enumerate(labels):
            a = copy.deepcopy(b)
            assert a.x == X[0, j, k]
            P, L = (p, sign) if j == 0 else (d["P"][k], d["L"][k])
            cmd = (T[:, j, k, :, 0] * L)[:, P.argsort()][:, p] * sign
            if j >= 5:
                cmd[350:, hit[k]] *= -1
            assert np.array_equal(cmd[:, idx.argsort()], U[:, j, k])
            history = []
            for i, u in enumerate(U[:, j, k]):
                event = next(
                    (v for v in failures_here if v["arm"] == l and v["body"] == k), None
                )
                if event and i + 1 == event["invalid_from"]:
                    try:
                        a.step(u)
                    except AssertionError:
                        assert np.array_equal(
                            a.d.qpos, event["qpos"]
                        ) and np.array_equal(a.d.qvel, event["qvel"])
                        assert np.max(abs(a.d.qpos)) >= 50 or a.d.warning.number.any()
                        break
                    raise AssertionError("guard not reproduced")
                s, r = a.step(u)
                assert a.x == X[i + 1, j, k] and a.d.xmat[1, 8] == d["root_up"][i, j, k]
                z = s[idx]
                val = (
                    np.maximum.reduce(
                        [abs(z[:, 0]) / 1.04, z[:, 11] / 0.65, abs(z[:, 12]) / 0.94]
                    )
                    / q
                )
                assert np.array_equal(val > 1, T[i, j, k, :, 1]) and np.array_equal(
                    z[:, 0], T[i, j, k, :, 3]
                )
                if i % 50 == 49:
                    ch = choose(history, order[k])
                    assert ch == d["choices"][i // 50, j, k]
                    # duplicate the precision of the batched feasibility term
                    penalty = (
                        np.maximum(
                            0,
                            T[i - 49 : i + 1, :, :, :, 1]
                            .reshape(50, -1, len(idx))
                            .mean((0, 2))
                            - 0.08,
                        )
                        ** 2
                    )
                    history.append(
                        (ch, a.x - X[i - 49, j, k] - (300 * penalty)[j * 12 + k])
                    )
            assert a.depth == d["depth"][j * 12 + k]
    return dict(
        file=file.name,
        failures=failures_here,
        peak=int(d["peak"]),
        depth=float(d["depth"].max()),
        lifted=int((d["before"] > 0).sum()),
        flip=flip,
        positive=int((probe[:, np.arange(len(labels)) != 3] > 0).sum()),
        pre=int((X[350, 1] > X[250, 1]).sum()),
        active=int((X[350, 1] > X[0, 1]).sum()),
    )


def audit():
    isolate()
    files = sorted(Path("raw").glob("*.npz"))
    assert len(files) == 25
    with ProcessPoolExecutor(max_workers=4) as pool:
        checks = list(pool.map(replay, files))
    return summarize(checks)


def summarize(checks):
    h = max(z["depth"] for z in checks)
    num = sum(z["positive"] for z in checks)
    return dict(
        batches=checks,
        initial_max=0.0,
        lifted=sum(z["lifted"] for z in checks),
        n=300,
        peak_bytes=max(z["peak"] for z in checks),
        backward=0,
        grad=0,
        nonfinite=0,
        positive=num,
        negative=num,
        balanced=True,
        isolated=True,
        freeze_verified=True,
        depth_mm=h * 1000,
        depth_pass=h < 0.026,
        open_loop=check(),
        q=json.loads(checked("physics.json").read_text())["q"],
    )


if __name__ == "__main__":
    Path("results/audit.json").write_text(json.dumps(audit(), indent=2))
