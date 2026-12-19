from audit import *
from replay import replay
import pandas as pd
from scipy.stats import t as dist
from report import render
from pathlib import Path
import subprocess


def near(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=2e-11)


def independent():
    keys = [
        "vx",
        "red",
        "hit_red",
        "alpha",
        "gate",
        "alarm",
        "update",
        "current",
        "healthy_gate",
        "hit_alarm",
        "healthy_alarm",
        "v_error",
        "r_error",
        "near_zero",
        "negative",
        "x",
    ]

    def read(name):
        df = pd.read_csv("results/" + name + ".csv")
        assert np.isfinite(df.select_dtypes("number")).all().all()
        return df

    curves = read("curves").set_index(["suite", "arm", "tick"]).sort_index()
    seeds = read("per_seed").set_index(["suite", "arm", "seed"]).sort_index()
    sizes = read("by_size").set_index(["suite", "arm", "seed", "n"]).sort_index()
    summary = read("summary").set_index(["suite", "arm"]).sort_index()
    assert [len(v) for v in (curves, seeds, sizes, summary)] == [19200, 160, 350, 32]
    contrasts = read("contrasts")
    assert len(contrasts) == 23
    checks = []
    for j, (s, ns) in enumerate(suites.items()):
        start = 300 if j < 3 else 420
        refs = names if j >= 3 else names[:4] + names[5:]
        arrays = []
        for seed in range(31, 36):
            series = []
            for n in ns:
                with np.load(f"raw/{seed}_{s}_{n}.npz") as z:
                    d = z["data"].astype("float64")
                    if j >= 3:
                        replay(z, n)
                alpha = d[..., 3:4]
                y = np.concatenate(
                    [d, (abs(alpha) < 0.1), (alpha < 0), d[..., :1].cumsum(0)], -1
                )
                y[..., 0] /= 0.02
                y = y.mean(2)
                for a, label in enumerate(refs):
                    near(
                        sizes.loc[(s, label, seed, n), keys].values,
                        y[start:, a].mean(0),
                    )
                series.append(y)
            arrays.append(np.mean(series, axis=0))
        series = np.stack(arrays)
        v = series[:, start:].mean(1)
        for a, label in enumerate(refs):
            near(curves.loc[(s, label), keys].values, series[:, :, a].mean(0))
            near(seeds.loc[(s, label), keys].values, v[:, a])
            near(summary.loc[(s, label), keys].values, v[:, a].mean(0))
        pairs = (
            [
                (0, "zero", 1),
                (0, refs[1], 1),
                (0, refs[-1], 1),
                (0, refs[-2], 1),
                (1, refs[-2], 0.6),
            ]
            if j < 3
            else [
                (k, refs[m], 1)
                for m in [4, 0 if j == 3 else 2]
                for k in [0, 1 if j == 3 else 2]
            ]
        )
        for k, label, scale in pairs:
            x = v[:, 3, k].copy()
            if label != "zero":
                x -= v[:, refs.index(label), k] * scale
            if k:
                x *= -1
            row = contrasts.iloc[len(checks)]
            assert (row.suite, row.reference, row.metric, row.factor) == (
                s,
                label,
                keys[k],
                scale,
            )
            se = np.linalg.norm(x - x.mean()) / np.sqrt(20)
            h = 2.7764451051977987 * se
            p = 2 * dist.cdf(-abs(x.mean()) / se, 4)
            near(
                [row.delta, row.low, row.high, row.p],
                [x.mean(), x.mean() - h, x.mean() + h, p],
            )
            checks.append(p)
    level = 0
    for rank, idx in enumerate(sorted(range(23), key=checks.__getitem__)):
        level = min(1, max(level, (23 - rank) * checks[idx]))
        row = contrasts.iloc[idx]
        near(row.holm, level)
        assert bool(row.passed) == (level < 0.05 and row.delta > 0)
    d = json.load(open("dev.json"))
    a = np.asarray(d["rows"])
    assert a.shape == (8, 4, 4) and np.isfinite(a).all()
    valid = [
        j
        for j in range(4)
        if all(
            v > 0.005 and alarm < 0.1 and gate > 0.98
            for v, r, alarm, gate in a[::2, :, j]
        )
    ]
    best = max(valid, key=lambda j: a[:, 0, j].mean())
    assert d["grid"][best] == d["chosen"] == validate()["chosen"]
    assert not any(d["calls"].values()) and d["peak"] < 3e9
    assert max(equivalence().values()) == 0.0


def files():
    return sorted(
        p for p in Path(".").rglob("*") if p.is_file() and p.name != "checksums.sha256"
    )


if __name__ == "__main__":
    assert __debug__
    assert json.loads(json.dumps(audit())) == json.load(open("results/audit.json"))
    independent()
    assert Path("REPORT.md").read_text() == render()
    listed = [line[66:] for line in Path("checksums.sha256").read_text().splitlines()]
    assert listed == list(map(str, files()))
    subprocess.run(["sha256sum", "--quiet", "-c", "checksums.sha256"], check=True)
    print(
        "PASS",
        len(listed),
        "files, 55 paired batches, 20 frozen comparisons, 23 Holm tests, report and physics",
    )
