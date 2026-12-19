import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from pathlib import Path
from l2_synergy import Search
from soup_3d_m7 import Body


def same(x, y):
    np.testing.assert_allclose(x, y, rtol=1e-10, atol=1e-10, equal_nan=True)


def independent():
    labels = {
        "A": ["BioDiv-Full", "Random-Synergy-L1", "PD-SameL2", "Zero-Action-Stand"],
        "B": [
            "BioDiv-Full",
            "Frozen-L1-SameSkill",
            "Static-L1-SameSkill",
            "PD-SameSkill",
        ],
    }
    results = {}
    curves = {}
    peaks = []
    diagnostics = (
        pd.read_csv("results/retention.csv").set_index(["seed", "machine"]).sort_index()
    )
    assert len(diagnostics) == 240
    for seed in range(31, 36):
        for m in ["Quad8", "Snake6", "Alien5", "Hex12"]:
            for p in "AB" if m in ("Quad8", "Alien5") else "A":
                d = dict(np.load(f"raw/{seed}_{m}_{p}.npz"))
                peaks.append([d["peak"], d["depth"].max(), d["seconds"]])
                goal = d["goal"].copy()
                start = d["initial"]
                xy = d["xy"]
                # Infer refresh vector from original angle even for inherited goals.
                rng = np.random.default_rng([seed, 7, 77])
                angle = rng.uniform(-np.pi / 4, np.pi / 4, 12)
                step = 2 * np.tile(np.c_[np.cos(angle), np.sin(angle)], (4, 1))
                speed = []
                for end in xy:
                    r = np.sqrt(((end - goal) ** 2).sum(-1))
                    speed.append((np.sqrt(((start - goal) ** 2).sum(-1)) - r) * 50000)
                    goal[r < 0.15] += step[r < 0.15]
                    start = end
                speed = np.asarray(speed)
                same(speed, 50000 * d["progress"])
                s = d["s"]
                inv = s[:, :, 0, 4] >= 0
                z = s[:, :, 1:]
                limit = 1.1162607669830322
                alarm = (
                    (abs(z[..., 0]) / 1.04 > limit)
                    | (z[..., 11] / 0.65 > limit)
                    | (abs(z[..., 12]) / 0.94 > limit)
                )
                if p == "A":
                    post = diagnostics.loc[seed, m].sort_values("body")
                    same(post.body, np.arange(12))
                    same(post.explore_speed, speed[:1200, :12].mean(0))
                    same(post.hold_speed, speed[1200:, :12].mean(0))
                    for r in post.itertuples():
                        a = r.trial_zero_based
                        assert 0 <= a < 30
                        assert np.array_equal(
                            d["slots"][a, 0, r.body], d["slots"][-1, 0, r.body]
                        )
                        same(
                            r.selected_speed,
                            speed[a * 40 : (a + 1) * 40, r.body].mean(),
                        )
                    A = Body(m, seed, 7, 0).A
                    G = A[1:, 1:] + A[1:, 1:].T
                    G += np.outer(A[1:, 0], A[1:, 0])
                    np.fill_diagonal(G, 0)
                    draws = rng.standard_normal((31, 12, 2, 4), dtype="f")
                    for a in (0, 2):
                        search = Search(G, draws[0])
                        for k in range(30):
                            assert np.array_equal(search.x, d["slots"][k, a])
                            ix = np.s_[40 * k : 40 * (k + 1), 12 * a : 12 * (a + 1)]
                            search.update(
                                k,
                                draws[k + 1],
                                d["progress"][ix].sum(0),
                                inv[ix].mean(0),
                                alarm[ix].mean((0, 2)),
                            )
                        assert np.array_equal(search.slot, d["slots"][-1, a])
                for a, arm in enumerate(labels[p]):
                    sl = slice(12 * a, 12 * a + 12)
                    risk = alarm[:, sl]
                    alpha = d["alpha"][:, sl].astype(float)
                    if p == "B":
                        risk = risk[:, range(12), d["j"]]
                        if alpha.size:
                            alpha = alpha[:, range(12), d["j"]]
                    else:
                        risk = risk.mean(-1)
                        if alpha.size:
                            alpha = alpha.mean(-1)
                    if not alpha.size:
                        alpha = np.full(risk.shape, np.nan)
                    values = np.stack([speed[:, sl], inv[:, sl], risk, alpha], -1)
                    key = (p, m, arm)
                    results.setdefault(key, []).append(
                        values[-(500 if p == "A" else 200) :].mean(0).mean(0)
                    )
                    width = 40 if p == "A" else 10
                    for k in range(0, len(values), width):
                        curves.setdefault(
                            key + (k / 50, min(k + width, len(values)) / 50), []
                        ).append(values[k : k + width].mean((0, 1)))
    keys = ["part", "machine", "arm"]
    cols = ["speed", "inverted", "red", "alpha"]

    def compare(name, index, expected):
        tab = pd.read_csv("results/" + name + ".csv").set_index(index)
        assert len(tab) == len(expected) and set(tab.index) == set(expected)
        values = np.array([expected[k] for k in tab.index])
        same(tab[cols[:3]].to_numpy(), values[:, :3])
        # production alpha is reduced in FP32
        np.testing.assert_allclose(tab.alpha, values[:, 3], atol=2e-6, equal_nan=True)

    compare(
        "per_seed",
        keys + ["seed"],
        {k + (i + 31,): x for k, v in results.items() for i, x in enumerate(v)},
    )
    compare("summary", keys, {k: np.mean(v, 0) for k, v in results.items()})
    compare(
        "learning_curves",
        keys + ["start", "end"],
        {k: np.mean(v, 0) for k, v in curves.items()},
    )
    tests = {}
    for (p, m, a), v in results.items():
        if a not in (labels[p][1], labels[p][3 if p == "A" else 2]):
            continue
        for j in [0] if p == "A" else [0, 2]:
            x = np.array(results[p, m, "BioDiv-Full"])[:, j]
            y = np.array(v)[:, j]
            delta = (x - y).mean()
            if np.std(x - y) == 0:
                stat, prob, lo, hi = (
                    (0, 1, 0, 0)
                    if delta == 0
                    else (np.sign(delta) * 1e100, 0, delta, delta)
                )
            else:
                test = ttest_rel(x, y)
                stat, prob = test.statistic, test.pvalue
                lo, hi = test.confidence_interval()
            tests[p, m, a, cols[j]] = [delta, lo, hi, stat, prob]
    table = pd.read_csv("results/contrasts.csv").set_index(
        ["part", "machine", "against", "metric"]
    )
    assert len(table) == len(tests) == 16 and set(table.index) == set(tests)
    adj = 0
    for i, k in enumerate(sorted(tests, key=lambda k: tests[k][-1])):
        adj = max(adj, min(1, (16 - i) * tests[k][-1]))
        row = table.loc[k]
        same(
            row[["delta", "low", "high", "t", "p", "holm"]].to_numpy(float),
            tests[k] + [adj],
        )
        assert row.passed == (
            adj < 0.05 and tests[k][0] * (-1 if k[-1] == "red" else 1) > 0
        )
    peaks = np.asarray(peaks)
    return dict(
        nonfinite=0,
        initial_penetration_mm=0.0,
        peak_mm=peaks[:, 1].max() * 1000,
        peak_reserved_bytes=int(peaks[:, 0].max()),
        slot_bytes=32,
        files=len(peaks),
        tests=len(tests),
        simulation_seconds=float(peaks[:, 2].sum()),
    )
