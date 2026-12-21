"""Compact views of the locked calibration and second-level raw arrays."""

import sys, csv
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats import group
from engine import R, fields, arms, np


def tables():
    c = np.load(R / "calibration.npz")
    cal = []
    for i, (hp, x) in enumerate(zip(c["grid"], c["rows"])):
        q, h = (x[:, :, 2].min(1) > 0).reshape(2, 8).sum(1)
        s, v = x[:, 10:30, 0].sum(1).reshape(2, 8).mean(1)
        cal.append([i, *hp, q, h, s, v, int(i == int(c["winner"]))])
    yield (
        "calibration",
        [
            "index",
            "rate",
            "damping",
            "probe_sd",
            "upright_Q",
            "upright_C",
            "health_Q",
            "health_C",
            "selected",
        ],
        cal,
    )
    x = np.load(R / "life_raw.npz")["rows"].reshape(4, 5, 8, 330, 48)
    trajectory = []
    for i, arm in enumerate(arms):
        for j, f in enumerate(fields[:5]):
            bad = group(j)
            r = x[i, j]
            for start, end in [
                (0, 10),
                (10, 30),
                (30, 60),
                (60, 90),
                (90, 150),
                (150, 210),
                (210, 270),
                (270, 300),
                (300, 330),
            ]:
                w = r[:, start:end]
                g = w[:, :, 20 : 20 + len(bad)].mean(1)
                trajectory.append(
                    [
                        arm,
                        f,
                        start,
                        end,
                        (r[:, :end, 2].min(1) > 0).sum(),
                        w[:, :, 0].mean() * 20,
                        w[:, :, 8].mean() * 1000,
                        (g[:, bad].mean(1) / g[:, ~bad].mean(1)).mean(),
                        w[:, :, 44].mean(),
                        w[:, :, 46].mean(),
                        *w[:, :, 12:20].mean((0, 1)),
                    ]
                )
    yield (
        "windows",
        [
            "arm",
            "field",
            "start_s",
            "end_s",
            "still_up",
            "progress",
            "actual_xy",
            "g_bad_good",
            "w2",
            "bal2",
        ]
        + ["beta_" + str(j) for j in range(8)],
        trajectory,
    )


if __name__ == "__main__":
    for name, head, rows in tables():
        with (R / (name + ".csv")).open("w", newline="") as h:
            w = csv.writer(h)
            w.writerow(head)
            w.writerows(rows)
