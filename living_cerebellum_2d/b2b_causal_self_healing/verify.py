from run_b2b import *
import analysis as an
import pandas as pd
from scipy.stats import ttest_rel
from collections import defaultdict
import ast, difflib
from report import render


def byteequal(x, y):
    assert x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes()


def lockcheck():
    cfg = validate()
    assert cfg["suites"] == json.load(open(B2 / "frozen.json"))["suites"]
    assert sha("soup_step.py") == sha(B2 / "soup_step.py")
    old = Path("initial/run_b2b.py").read_text()
    assert (
        old.replace("[16, 0, 2, 4, 8]", "[14, 0, 2, 4, 8]")
        == Path("run_b2b.py").read_text()
    )
    orig = json.load(open("initial/frozen.json"))
    for name in ["LOCK.md", "run_b2b.py"]:
        assert orig["sha"][name] == sha(Path("initial") / name)
        orig["sha"][name] = cfg["sha"][name]
    assert orig == cfg
    for name in (
        "controllers.py",
        "models.py",
        "run_b2b.py",
        "soup_step.py",
        B1 / "soup_env.py",
    ):
        for node in ast.walk(ast.parse(Path(name).read_text())):
            if isinstance(node, ast.Call):
                assert getattr(node.func, "attr", "") not in {
                    "grad",
                    "backward",
                    "enable_grad",
                }
    dev = json.load(open("dev.json"))
    x = np.array(dev["scores"])
    assert x.shape == (4, 4, 16) and np.isfinite(x).all()
    scores = np.array([1, 0.1, 0.05, 1]) @ x.mean(0)
    assert (
        np.allclose(scores, dev["loss"])
        and grid[scores.argmin()] == cfg["params"] == dev["best"]
    )
    for seed in range(31, 36):
        assert (
            round(sum(p.numel() for p in load(seed).parameters()) * 4 / 1024, 2)
            == 48.10
        )
        assert (
            sha(B1 / f"raw/{seed}_NoZ.pt")
            == json.load(open(B2 / "frozen.json"))["sha"][
                str(B1 / f"raw/{seed}_NoZ.pt")
            ]
        )
    e = equivalence()
    assert max(e.values()) == 0
    return e


def audit():
    import check_math

    math_error = check_math.check()
    e = lockcheck()
    peak = count = 0
    by = defaultdict(list)
    for seed, u, n, world in cases():
        count += 1
        path = Path(f"raw/{seed}_{u}_{n}.npz")
        with np.load(path) as pack:
            d = {k: pack[k] for k in pack.files}
        assert d["world"] == world and d["lock"] == sha("frozen.json")
        for a in d.values():
            if a.dtype.kind == "f":
                assert np.isfinite(a).all() and a.dtype == "float32"
        peak = max(peak, int(d["peak"]))
        assert (
            peak < 3e9
            and d["grad"] == d["backward"] == 0
            and not d["freeze"].any()
            and d["freeze"].shape == (240,)
        )
        x, h = d["metrics"], d["diag"]
        assert x.shape == (240, 3, 8, 32, n) and h.shape == (240, 4, 3, 32, n)
        assert np.isin(x[:, 1:], [0, 1]).all() and (x[:, 0] >= 0).all()
        assert (
            abs(h[:, 0]).max() <= 1.5
            and abs(h[:, 1]).max() <= 0.5
            and h[:, 2].min() >= 0
            and h[:, 2].max() <= 1
        )
        for arr in [x, h]:
            byteequal(arr[:120, :, 0], arr[:120, :, 2])
        byteequal(h[120:, :3, 2], np.broadcast_to(h[119, :3, 2], h[120:, :3, 2].shape))
        assert not h[120:, 3, 2].any() and not h[:, 3, 1].any() and h[120:, 3, 0].any()
        # Reconstruct sampling without controller state or logger internals.
        env = SoupEnv(world, n)
        phase = t.rand(32, n, device=D) * 6.283185
        speed = t.rand(32, n, device=D) * 0.055 + 0.045
        target = 1.65 * (phase + speed * t.arange(247, device=D)[:, None, None]).sin()
        byteequal(target.cpu().numpy(), d["targets"])
        byteequal(
            env.it.gi_frame.f_locals["gen"].gi_frame.f_locals["hit"].cpu().numpy(),
            d["hit"],
        )
        env.it.close()
        assert (d["hit"].sum(1) == 1).all()
        byteequal(reference(path, world), d["whole"])
        np.testing.assert_allclose(
            x[:, :2, 3:].mean(-1), d["whole"], atol=2e-6, rtol=1e-6
        )
        window = x[180:] if u in faults else x
        for g, mask in [
            ("all", np.ones_like(d["hit"])),
            ("hit", d["hit"]),
            ("healthy", 1 - d["hit"]),
        ]:
            if u not in faults and g != "all":
                continue
            by[u, g, seed].append(
                np.average(
                    window.astype(float).reshape(len(window), 3, 8, -1),
                    axis=-1,
                    weights=mask.flatten(),
                )
                .mean(0)
                .T
            )
    assert count == len(list(Path("raw").glob("*.npz"))) == 80
    per = (
        pd.read_csv("results/per_seed.csv")
        .set_index(["suite", "group", "seed", "arm"])
        .sort_index()
    )
    for key, v in by.items():
        np.testing.assert_allclose(
            per.loc[key].loc[arms, ["mse", "fire", "current"]],
            np.mean(v, 0),
            atol=1e-12,
        )
    old = pd.read_csv(B2 / "results/per_seed.csv")
    for row in old[old.task == "PostureTrack"].itertuples():
        arm = {"Mod": "B2-Mod", "Prior-RLS": "B2-Prior-RLS"}.get(row.arm, row.arm)
        if arm in arms:
            np.testing.assert_allclose(
                per.loc[
                    (row.suite, "all", row.seed, arm), ["mse", "fire"]
                ].values.astype(float),
                [row.mse, row.fire],
                rtol=1e-6,
                atol=1e-7,
            )
    assert not any(calls.values())
    return dict(
        open_loop=e,
        serial_delta_error=math_error,
        batches=count,
        peak_reserved_bytes=peak,
        backward=0,
        autograd_grad=0,
        nonfinite=0,
        freeze_byte_mismatches=0,
        B2_max_difference=0,
        weights={str(i): sha(B1 / f"raw/{i}_NoZ.pt") for i in range(31, 36)},
        lock=sha("frozen.json"),
        torch=str(t.__version__),
        device=t.cuda.get_device_name(),
    )


def stats():
    frames = an.summarize()
    for k, v in frames.items():
        assert v.to_csv(index=False) == Path(f"results/{k}.csv").read_text()
    per = frames["per_seed"].set_index(["suite", "group", "arm", "seed"]).sort_index()
    tests = frames["contrasts"].sort_values("p")
    assert len(tests) == 95
    adj = 0
    for j, r in enumerate(tests.itertuples()):
        a, b = [
            per.loc[(r.suite, r.group, k), r.metric].values
            for k in [r.candidate, r.reference]
        ]
        res = ttest_rel(b * r.factor, a)
        p = res.pvalue if np.isfinite(res.pvalue) else 1
        adj = max(adj, min(1, p * (len(tests) - j)))
        np.testing.assert_allclose(
            [p, adj, *res.confidence_interval()], [r.p, r.holm, r.lo, r.hi], atol=1e-12
        )


def files():
    return sorted(
        p for p in Path(".").rglob("*") if p.is_file() and str(p) != "checksums.sha256"
    )


if __name__ == "__main__":
    assert __debug__
    stats()
    evidence = audit()
    path = Path("results/audit.json")
    if sys.argv[1:] == ["audit"]:
        path.write_text(json.dumps(evidence, indent=2))
    else:
        assert json.load(open(path)) == evidence
        assert render() == Path("REPORT.md").read_text()
        sums = {
            p: h
            for h, p in (
                line.split("  ", 1)
                for line in Path("checksums.sha256").read_text().splitlines()
            )
        }
        assert sums == {str(p): sha(p) for p in files()}
        print("PASS", len(sums), "files", evidence)
