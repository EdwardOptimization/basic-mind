from evaluate import *
from replay import physics
from ancestry import replay_selection
import ast
import re, multiprocessing as mp
import pandas as pd


def check_source():
    brain = Path("brain.hpp").read_text()
    code = brain + Path("engine.cpp").read_text()
    for pat in [
        r"\b(?:speed|cap|score|best_score|w_best|Gate|backward|gradient|eigh|svd|fopen|open|replay|torch)\b",
        r"%\s*35",
        r"healthy_basis|synergy_stream|mj_inverse",
    ]:
        assert not re.search(pat, code, re.I), pat
    conds = re.findall(r"\bif\s*\(([^)]*)\)", brain)
    assert [re.sub(r"\s", "", s) for s in conds] == [
        "nonlin",
        "rate!=0",
        "!probe&&learn",
    ]
    assert brain.count("?") == 2 and not re.search(
        r"fault|qfrc|torque|goal|mjData|actuator|seed|clock|injur|stage|return_ms",
        brain,
    )
    assert not re.search(
        "if|[?]|max[(]|min[(]",
        brain.split("Delta plastic(")[1].split("struct Brain")[0],
    )
    assert "float p[44]" in brain and "c[40]{}" in brain
    assert not any(k.split(".")[-1] == "synergy_stream" for k in sys.modules)
    for module in ("evaluate.py", "lab.py", "breed.py", "replay.py"):
        tree = ast.parse(Path(module).read_text())
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                assert all(
                    a.name not in {"Gate", "synergy_stream", "common"}
                    for a in node.names
                )
                assert getattr(node, "module", None) not in {"synergy_stream", "common"}
            if isinstance(node, ast.Attribute):
                assert node.attr not in ("svd", "eigh", "backward", "grad")
    assert "progress - baseline" in brain and "std::isfinite(control)" in code
    assert "if (!probe && learn)" in brain
    assert "std::abort()" in code
    from breed import masks

    assert masks == [10] * 10 + [2, 8, 32, 128, 130, 40] and all(
        (m & 160) != 160 for m in masks
    )
    assert (train, valid, dev) == (
        list(range(1, 17)),
        list(range(17, 25)),
        list(range(101, 109)),
    )
    return conds


def objective(y, run):
    v = y[:, 6]
    u = np.sort(v)
    tail = (sum(u[:5]) + 0.6 * u[5]) / 5.6
    pen = (
        400 * np.any(y[:, 1:4] != 0, axis=1).mean()
        + 200 * y[:, 9].mean()
        + 120 * ((y[:, 8] > 200) & (y[:, 9] == 0)).mean()
        + max(0, 450 - y[:, 0].mean())
    )
    loss = np.maximum(0, y[:, 7] - v).mean()
    if run == 1:
        return 0.45 * tail + 0.3 * np.median(v) + 0.25 * v.mean() - 0.4 * loss - pen
    z = v[:10]
    f = np.sort(z)
    return (
        0.3 * (tail + np.median(v) + v.mean() - loss)
        + 0.7
        * (
            (sum(f[:3]) + 0.5 * f[3]) / 3.5
            + np.median(z)
            + z.mean()
            - np.maximum(0, y[:10, 7] - z).mean()
        )
        - pen
    )


def lineage(tag):
    logs = []
    budget = 0
    for run_id in range(1, tag + 1):
        df = pd.read_csv(f"results/dev_evo{run_id}.csv")
        for gen, h in df.groupby("gen"):
            raw = np.load(f"raw/run{run_id}_gen{gen}.npz")
            assert list(h.arm) == ["consol", "noconsol"] and len(h) == 2
            n = len(raw["dna"]) // 2
            budget += n * 16
            scores = np.array([objective(y, run_id) for y in raw["train"]]).reshape(
                2, n
            )
            assert np.allclose(scores, raw["score"], atol=1.0e-5)
            assert np.array_equal(raw["idx"], scores.argmax(1) + [0, n])
            for a, (i, row) in enumerate(h.iterrows()):
                y = raw["train"][raw["idx"][a], :, 6]
                z = raw["valid"][a, :, 6]
                assert np.allclose(
                    [
                        scores[a].max(),
                        y.mean(),
                        np.median(y),
                        z.mean(),
                        np.median(z),
                        sum(z < 10),
                    ],
                    row.iloc[3:9].astype(float),
                )
        logs.append(df)
        path = Path(f"raw/v{run_id}") if run_id < tag else Path("raw")
        for a, name in enumerate(["consol", "noconsol"]):
            assert np.array_equal(
                np.load(path / f"{name}_dna.npz")["dna"], raw["dna"][raw["idx"][a]]
            )
        for fn in ("access", "dev_access"):
            assert json.loads(Path(f"raw/{fn}{run_id}.json").read_text()) == sorted(
                seen
            )
    df = pd.concat(logs, ignore_index=True)
    pd.testing.assert_frame_equal(df, pd.read_csv("results/evolution.csv"))
    last = df[(df.run == tag) & (df.arm == "consol")]
    return budget, float(last.valid_mean.iloc[-1] - last.valid_mean.iloc[0])


def audit(tag):
    conds = check_source()
    budget, gain = lineage(tag)
    raw = np.load(f"raw/dev{tag}.npz")
    x, r = raw["x"], raw["r"]
    dna = params(dev)
    assert set(train).isdisjoint(valid + dev) and set(valid).isdisjoint(dev)
    assert np.array_equal(dev, raw["seeds"]) and np.array_equal(dna, raw["dna"])
    assert dna[0].nbytes == 176 and dna.dtype == np.float32 and np.isfinite(r).all()
    df = pd.read_csv("results/dev_summary.csv")
    assert list(df.arm) == np.repeat(arms, 8).tolist() and list(df.seed) == dev * 5
    assert np.allclose(df[cols], x, atol=1e-7)
    assert np.allclose(
        df[list(extra(r[0]))],
        np.array([list(extra(h).values()) for h in r]),
        equal_nan=True,
        atol=1e-6,
    )
    assert x.shape == (40, 18) and r.shape == (40, 16500, 23)
    assert not r[:, :, 12].any() and (x[:, 15] == 96000).all() and not x[:, 14].any()
    assert not r[:, 13500:15000, 3:7].any() and not r[:, 13500:15000, 10].any()
    assert not np.diff(r[:, 13500:15000, 7:9], axis=1).any()
    assert (
        not r[8:16, :, [5, 6, 8]].any()
        and not r[16:24, :, 7:9].any()
        and not r[32:, :, 7:9].any()
    )
    assert not r[:, :1, 8].any()
    for j, (lo, hi) in enumerate(
        [(0, 1500), (4500, 6000), (12000, 15000), (13500, 15000)]
    ):
        assert np.allclose(
            r[:, lo:hi, 0].mean(1, dtype="d"), x[:, [0, 4, 5, 6][j]], atol=1.0e-4
        )
    for h, y in zip(r, x):
        s = np.r_[0, h[3000:15000, 0].astype("d").cumsum()]
        assert abs((s[1500:] - s[:-1500]).max() / 1500 - y[7]) < 1e-4
        assert h[:1500, 10].sum() == y[1] and h[:1500, 11].sum() == y[2]
        active = (h[:, 2] > 0) | (h[:, 10] != 0) | (h[:, 11] != 0)
        assert sum(active[1500:3000]) == y[3]
        assert (np.flatnonzero(np.r_[True, active[15000:]])[-1]) * 20 == y[8]
    samples = np.random.default_rng(89561).uniform(-3, 3, (100000, 7)).astype("f")
    samples[:, 4] += 2
    odd, zero = engine.symmetry(dna[:2], samples)
    assert max(odd, zero) < 1.0e-6
    with mp.get_context("fork").Pool(8) as pool:
        independent = pool.map(physics, zip(dev * 5, r), chunksize=1)
    diff = max(i[0] for i in independent)
    assert diff < 0.001 and all(
        i[1] == 24000 and i[2] == bool(y[9]) and i[3] == bool(y[10])
        for i, y in zip(independent, x)
    )
    for i, generations in enumerate([10, 12, 14], 1):
        replay_selection(i, generations)
    champions = []
    expected = []
    for j in range(15):
        rawg = np.load(f"raw/run3_gen{j}.npz")
        champions.extend(rawg["dna"][rawg["idx"]])
        expected.extend(rawg["valid"])
    jobs = [(i, j, front, i % 2) for i in range(len(champions)) for j in range(8)]
    recalculated = run(champions, popdata(valid), jobs)[0]
    assert np.array_equal(recalculated.reshape(30, 8, 18), expected)
    data = popdata(dev)
    for shadow in [False, True]:
        y, t = run(dna, data, jobs_for(dev), True, shadow)
        assert (
            np.array_equal(x, y)
            and np.array_equal(r[:, :, :9], t[:, :, :9])
            and np.array_equal(r[:, :, 10:], t[:, :, 10:])
        )
    for a in sorted(seen):
        assert a in (str(WARM), str(ENV))
    main = x[:8]
    live = main[main[:, 9] == 0]
    v = main[:, 6]
    late = main[:, 5]
    values = dict(
        healthy_mean=main[:, 0].mean(),
        healthy_falls=main[:, 10].sum(),
        updates=main[:, 1].sum(),
        healthy_diff=main[:, 2].sum(),
        storm_lives=(main[:, 3] > 0).sum(),
        return_max=live[:, 8].max() if len(live) else 30000,
        return_diff=live[:, 13].sum(),
        max_p99=df.p99_ms[:8].max(),
        valid_gain=gain,
        pure_median=np.median(v),
        pure_mean=v.mean(),
        late_mean=late.mean(),
        pure_ge40=sum(v >= 40),
        vs_explore=(late - x[16:24, 5]).mean(),
        vs_random=(late - x[24:32, 5]).mean(),
        climb=(late - main[:, 4]).mean(),
    )
    limits = [450, 0, 0, 0, 0, 200, 0, 0.2, 25, 60, 75, 80, 6, 35, 30, 20]
    gates = {
        k: {
            "value": float(v),
            "threshold": lim,
            "pass": bool(v < lim if i == 7 else v <= lim if 1 <= i <= 6 else v >= lim),
        }
        for i, ((k, v), lim) in enumerate(zip(values.items(), limits))
    }
    return dict(
        run=tag,
        dev_pass=all(g["pass"] for g in gates.values()),
        gates=gates,
        train_lives_each=budget,
        validation_replayed=240,
        gpu_lineage_replay=True,
        seed_sets=[train, valid, dev],
        formal_lives=0,
        rear_lives=0,
        dna_bytes=176,
        antisymmetry=odd,
        zero_drift=zero,
        samples_each=len(samples),
        cpp_conditions=conds,
        access={k: digest(k) for k in sorted(seen)},
        dev_lives=len(r),
        surviving_consol=len(live),
        dead_checks=int(x[:, 15].sum()),
        max_torque=0,
        torque_counterfactual_and_shadow="bitwise equal except timer",
        independent_replay_max_mm_s=diff,
        versions=[mujoco.__version__, torch.__version__, np.__version__],
        source={
            p: digest(p)
            for p in [
                "brain.hpp",
                "engine.cpp",
                "engine.so",
                "lab.py",
                "evaluate.py",
                "breed.py",
                "replay.py",
                "audit.py",
                "ancestry.py",
            ]
        },
    )


if __name__ == "__main__":
    tag = int(sys.argv[1])
    pd.concat(
        [pd.read_csv(f"results/dev_evo{i}.csv") for i in range(1, tag + 1)]
    ).to_csv("results/evolution.csv", index=False)
    Path("results/dev_summary.csv").write_bytes(
        Path(f"results/dev_summary{tag}.csv").read_bytes()
    )
    a = audit(tag)
    print(json.dumps(a, indent=2))
    Path("results/audit.json").write_text(json.dumps(a, indent=2) + "\n")
