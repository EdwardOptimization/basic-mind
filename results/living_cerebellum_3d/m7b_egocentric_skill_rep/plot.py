import os
from pathlib import Path

os.environ["MPLCONFIGDIR"] = str(Path("mpl").resolve())
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from analysis import arms

names = ["Snake6", "Quad8", "Hex12", "Alien5"]
colors = ["#007d78", "#db6738", "#7463a6", "#37618a", "#909599"]
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.labelcolor": "#243341",
        "text.color": "#142c3b",
        "axes.edgecolor": "#bcc4ce",
        "axes.axisbelow": True,
    }
)
fig = plt.figure(figsize=(16, 19))


def label(y, text, labels=()):
    fig.text(0.052, y, text, fontsize=14, weight="bold", va="center")
    if labels:
        fig.legend(
            [Line2D([], [], color=c, lw=3) for c in colors],
            labels,
            bbox_to_anchor=(0.98, y),
            loc="center right",
            frameon=False,
            ncol=len(labels),
        )


def grid(y, h, n):
    return [
        fig.add_axes([0.055 + i * 0.936 / n, y, 0.936 / n - 0.045, h]) for i in range(n)
    ]


fig.text(
    0.05,
    0.968,
    "M7b   /   Egocentric skill discovery and closed-loop navigation",
    fontsize=22,
    weight="bold",
)
fig.text(
    0.05,
    0.947,
    "Frozen L1  •  25 float32 values per repertoire  •  5 seeds × 12 bodies per machine  •  shaded intervals and error bars show ±1 seed SEM",
    fontsize=11,
)
s = pd.read_csv("results/per_seed.csv")
k = pd.read_csv("results/skills.csv")
label(0.914, "A    Selected skills   /   two steady cycles")
for ax, col, title in zip(
    grid(0.787, 0.093, 3),
    ["go_mm", "left_deg", "right_deg"],
    ["GO displacement (mm)", "LEFT yaw (deg)", "RIGHT yaw (deg)"],
):
    t = (
        k[k.controller == "L1"]
        .groupby(["machine", "seed"])[col]
        .mean()
        .unstack()
        .loc[names]
    )
    ax.bar(names, t.mean(axis=1), color=colors[0], yerr=t.sem(axis=1), capsize=3, width=0.58)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.2)
label(
    0.748,
    "B    Top view   /   seed 31, body 0, metres",
    ["Full", "GO only", "Full waypoints"],
)
for ax, m in zip(grid(0.57, 0.145, 4), names):
    with np.load("raw/31_" + m + "_A.npz") as z:
        xy = z["xy"]
        p = z["initial"][0]
        for i, j in enumerate([0, 12]):
            x = xy[:, j] - p
            ax.plot(*x.T, color=colors[i], lw=1.5)
            ax.scatter(*x[-1], s=22, color=colors[i])
        goals = z["goal"][np.r_[True, z["hit"][:-1, 0]], 0] - p
        ax.scatter(*goals.T, marker="*", s=92, color=colors[2])
        for g in goals:
            ax.add_patch(plt.Circle(g, 0.22, fc=colors[2], ec="none", alpha=0.09))
        ax.scatter(0, 0, c="k", s=16, marker="x")
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(m)
        ax.grid(alpha=0.2)
label(
    0.535,
    "C    Navigation   /   20 s",
    ["Full", "GO only", "Random", "PD discovery", "Zero action"],
)
for ax, col, title in zip(
    grid(0.398, 0.103, 3),
    ["speed", "captures", "inversion"],
    ["Closure (mm/s)", "Captures per body", "Inverted time (%)"],
):
    for i, arm in enumerate(arms["A"]):
        t = s[(s.part == "A") & (s.arm == arm)].pivot(
            index="machine", columns="seed", values=col
        ).loc[names] * (100 if col == "inversion" else 1)
        ax.bar(
            np.arange(4) + 0.16 * (i - 2),
            t.mean(axis=1),
            0.15,
            color=colors[i],
            yerr=t.sem(axis=1),
            capsize=1.4,
            error_kw={"elinewidth": 0.65},
        )
    ax.axhline(0, color="#46535a", lw=0.6)
    ax.set_xticks(range(4), names)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.2)
label(
    0.355,
    "D    Polarity flip   /   1 s bins, dashed line at injury",
    ["Full", "Frozen L1", "Static L1", "PD"],
)
for m, y in zip(["Quad8", "Alien5"], [0.214, 0.051]):
    axs = grid(y, 0.106, 3)
    values = []
    for seed in range(31, 36):
        z = dict(np.load(f"raw/{seed}_{m}_B.npz"))
        r = z["s"][:, np.arange(48), 1 + np.tile(z["fault"], 4)]
        red = (
            np.maximum.reduce(
                [abs(r[..., 0]) / 1.04, r[..., 11] / 0.65, abs(r[..., 12]) / 0.94]
            )
            > 1.1162607669830322
        )
        a = z["alpha"][:, np.arange(36), np.tile(z["fault"], 3)]
        values.append(
            [
                v.reshape(14, 50, -1, 12).mean((1, 3))
                for v in (z["progress"] * 50000, red * 100, a)
            ]
        )
    for j, (ax, title) in enumerate(
        zip(
            axs,
            [
                "Closure (mm/s)",
                "Injured node redline (%)",
                "Injured node α  /  PD has no α",
            ],
        )
    ):
        t = np.stack([v[j] for v in values])
        for i in range(t.shape[-1]):
            avg = t[:, :, i].mean(0)
            err = t[:, :, i].std(0, ddof=1) / np.sqrt(5)
            x = np.arange(14) + 0.5
            ax.plot(x, avg, color=colors[i], lw=1.5)
            ax.fill_between(x, avg - err, avg + err, color=colors[i], alpha=0.12)
        ax.set_title(m + "   " + title)
        ax.set_xlabel("Time (s)")
        ax.axvline(4, color="k", ls="--", lw=0.8)
        ax.axvspan(9, 14, color="#788c90", alpha=0.08)
        ax.set_xlim(0, 14)
        ax.grid(alpha=0.2)
fig.savefig("figures/m7b_egocentric_skill_rep.png", dpi=210)
