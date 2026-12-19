import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import ttest_1samp
from l2_repertoire import Search, PERIOD, WARM, TRIALS


def compare(a, b):
    np.testing.assert_allclose(a, b, atol=1e-9, rtol=1e-9)


def discovery(z, seed):
    from run_m7b import ego, wrap

    rng = np.random.default_rng([seed, 8, 77])
    draws = rng.standard_normal((TRIALS + 1, 12, 2, 4), dtype="f")
    sr = Search(np.tile(draws[0], (2, 1, 1)))
    xy, yaw = z["xy"], z["yaw"]
    for k in range(TRIALS):
        i = k * (WARM + 2 * PERIOD) + WARM - 1
        j = i + PERIOD
        l = j + PERIOD
        st = z["s"][i + 1 : l + 1]
        r = st[:, :, 1:]
        risk = (
            (np.abs(r[..., 0]) / 1.04 > 1.1162607669830322)
            | (r[..., 11] / 0.65 > 1.1162607669830322)
            | (abs(r[..., 12]) / 0.94 > 1.1162607669830322)
        )
        inv = (st[:, :, 0, 4] >= 0).mean(0)
        sr.update(
            k,
            np.tile(draws[k + 1], (2, 1, 1)),
            ego(xy[l] - xy[i], yaw[i]),
            wrap(yaw[l] - yaw[i]).round(9),
            inv,
            risk.mean((0, 2)),
            np.linalg.norm(
                ego(xy[j] - xy[i], yaw[i]) - ego(xy[l] - xy[j], yaw[j]), axis=1
            ),
            abs(wrap(2 * yaw[j] - yaw[l] - yaw[i])).round(9),
        )
    assert np.array_equal(sr.bank, z["bank"])
    compare(sr.metrics, z["metrics"])


def independent():
    folder = Path("results")
    per, summary, skills, c = [
        pd.read_csv(folder / (f + ".csv"))
        for f in ("per_seed", "summary", "skills", "contrasts")
    ]
    assert (len(per), len(summary), len(skills), len(c)) == (140, 28, 480, 20)
    for path in sorted(Path("raw").glob("*.npz")):
        seed, m, p = path.stem.split("_")
        seed = int(seed)
        z = dict(np.load(path))
        if p == "E":
            discovery(z, seed)
            vals = z["metrics"]
            tab = skills[(skills.seed == seed) & (skills.machine == m)]
            compare(
                tab[["go_mm", "phi_deg", "go_yaw", "left_deg", "right_deg"]],
                np.column_stack(
                    [
                        vals[:, 0, 0] * 1000,
                        np.degrees(z["bank"][:, 24]),
                        np.degrees(vals[:, 0, 1]),
                        np.degrees(vals[:, 1, 1]),
                        np.degrees(vals[:, 2, 1]),
                    ]
                ),
            )
            continue
        rows = per[(per.part == p) & (per.seed == seed) & (per.machine == m)]
        for j, row in enumerate(rows.itertuples()):
            sl = np.s_[450 if p == "B" else 0 :, j * 12 : (j + 1) * 12]
            xy = np.concatenate([z["initial"][None], z["xy"]])
            g = z["goal"][sl]
            dist = np.hypot(*(g - xy[1:][sl]).transpose(2, 0, 1))
            close = np.hypot(*(g - xy[:-1][sl]).transpose(2, 0, 1)) - dist
            s = z["s"][sl]
            r = s[:, :, 1:]
            if p == "B":
                r = r[:, np.arange(12), z["fault"]]
            danger = (
                (abs(r[..., 0]) / 1.04 > 1.1162607669830322)
                | (r[..., 11] / 0.65 > 1.1162607669830322)
                | (abs(r[..., 12]) / 0.94 > 1.1162607669830322)
            )
            compare(
                [row.speed, row.captures, row.inversion, row.red],
                [
                    close.mean() * 50000,
                    (dist <= 0.22).sum() / 12,
                    (s[:, :, 0, 4] >= 0).mean(),
                    danger.mean(),
                ],
            )
    for row in summary.itertuples():
        sub = per[
            (per.part == row.part) & (per.arm == row.arm) & (per.machine == row.machine)
        ]
        assert set(sub.seed) == set(range(31, 36))
        compare(
            sub[["speed", "captures", "inversion", "red"]].mean(),
            [row.speed, row.captures, row.inversion, row.red],
        )
    ps = []
    for row in c.itertuples():
        t = per[(per.part == row.part) & (per.machine == row.machine)].pivot(
            index="seed", columns="arm", values=row.metric
        )
        d = t["SkillRep-Full"] - t[row.against]
        test = ttest_1samp(d, 0)
        compare(
            [row.delta, row.low, row.high, row.t, row.p],
            [d.mean(), *test.confidence_interval(), test.statistic, test.pvalue],
        )
        ps.append(test.pvalue)
    for row, p in zip(c.itertuples(), ps):
        corrected = min(1, max(q * sum(r >= q for r in ps) for q in ps if q <= p))
        compare(row.holm, corrected)
        assert row.passed == (
            (corrected < 0.05)
            and (row.delta < 0 if row.metric == "red" else row.delta > 0)
        )
