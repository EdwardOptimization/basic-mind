import os
from pathlib import Path

os.environ["MPLCONFIGDIR"] = str(Path("mpl").resolve())
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from analysis import *

colors = ["#006f77", "#df7944", "#7753ae", "#798898"]
ink = "#172c43"
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.titleweight": "bold",
        "axes.titlecolor": ink,
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.axisbelow": True,
        "grid.color": "#dbe4ea",
        "lines.linewidth": 1.5,
    }
)
fig = plt.figure(figsize=(17, 17), facecolor="white")
cur = pd.read_csv("results/learning_curves.csv").set_index(keys).sort_index()
per = pd.read_csv("results/per_seed.csv").set_index(keys).sort_index()


def legend(p, y):
    handles = [
        Line2D([0], [0], lw=3, color=c, label=a) for c, a in zip(colors, arms[p])
    ]
    fig.legend(
        handles=handles,
        loc="center right",
        bbox_to_anchor=(0.98, y),
        ncol=4,
        frameon=False,
        fontsize=10,
    )


def heading(y, label):
    fig.text(0.043, y, label, fontsize=15, weight="bold", va="center")


def panel(x, y, w, h, title):
    ax = fig.add_axes([x, y, w, h])
    ax.grid(axis="y", lw=0.7)
    ax.set_title(title, loc="left", pad=9, fontsize=11)
    return ax


fig.text(
    0.043,
    0.966,
    "M7    /    Graph harmonics under real contact feedback",
    weight="bold",
    fontsize=23,
)
fig.text(
    0.043,
    0.942,
    "5 paired seeds   ×   12 bodies per machine     •     50 Hz control     •     24 s search + 10 s fixed skill     •     Signed closure in mm/s, higher is better",
    fontsize=12,
)
heading(0.906, "A    Online discovery and retention")
legend("A", 0.906)
for i, name in enumerate(names):
    x = 0.047 + 0.242 * i
    ax = panel(x, 0.753, 0.207, 0.112, name + "   /   closure")
    ax.axvspan(24, 34, color="#e3f2ed")
    ax.axhline(0, lw=0.8, color=ink)
    for a, c in reversed(list(zip(arms["A"], colors))):
        r = cur.loc["A", name, a]
        ax.plot(
            (r.start + r.end) / 2,
            r.speed,
            color=c,
            lw=1.8 if a == arms["A"][0] else 1.1,
        )
    ax.set(xlim=(0, 34), xticks=[0, 8, 16, 24, 34], xlabel="Time (s)")
    ax = panel(x, 0.56, 0.207, 0.136, name + "   /   Full paths (m)")
    paths = []
    for seed in range(31, 36):
        d = np.load(f"raw/{seed}_{name}_A.npz")
        xy = d["xy"][:, :12]
        target = d["goal"][:12].copy()
        step = target - d["initial"][:12]
        for pos in xy[:1200]:
            hit = np.linalg.norm(target - pos, axis=1) < 0.15
            target[hit] += step[hit]
        direction = target - xy[1199]
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        R = np.stack([direction, direction[:, ::-1] * [-1, 1]], 2)
        paths.extend((xy[1199:].transpose(1, 0, 2) - xy[1199, :, None]) @ R)
    paths = np.array(paths)
    ax.axhline(0, color=ink, lw=0.6)
    ax.axvline(0, color=ink, lw=0.6)
    ax.plot(paths[:, :, 0].T, paths[:, :, 1].T, color=colors[0], lw=0.75, alpha=0.24)
    ax.scatter(*paths[:, -1].T, s=5, color=colors[0], alpha=0.5)
    ax.scatter(0, 0, s=17, color=ink, zorder=5)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("Toward hold-start target →")
for j, (metric, unit) in enumerate(
    [
        ("speed", "Hold closure (mm/s)"),
        ("inverted", "Inverted (%)"),
        ("red", "Redline (%)"),
    ]
):
    ax = panel(0.047 + 0.322 * j, 0.402, 0.284, 0.104, unit + "   /   dots = seeds")
    for i, a in enumerate(arms["A"]):
        v = np.array([per.loc[("A", m, a), metric].to_numpy() for m in names]) * (
            1 if j == 0 else 100
        )
        x = np.arange(4) + (i - 1.5) * 0.19
        ax.bar(x, v.mean(1), width=0.17, color=colors[i])
        ax.scatter(
            (x[:, None] + np.linspace(-0.045, 0.045, 5)).ravel(),
            v.ravel(),
            s=6,
            color=ink,
            alpha=0.65,
        )
    ax.axhline(0, color=ink, lw=0.7)
    ax.set(xticks=np.arange(4), xticklabels=names)
heading(0.353, "B    Polarity flip with a fixed 32 B skill")
legend("B", 0.353)
for i, name in enumerate(["Quad8", "Alien5"]):
    for j, (metric, unit) in enumerate(
        [
            ("speed", "closure (mm/s)"),
            ("red", "injured redline (%)"),
            ("alpha", "injured α"),
        ]
    ):
        ax = panel(
            0.047 + 0.322 * j, 0.212 - 0.155 * i, 0.284, 0.1, name + "   /   " + unit
        )
        ax.axvspan(8, 12, color="#e3f2ed")
        ax.axvline(4, ls="--", lw=1, color="#b33836")
        for a, c in reversed(list(zip(arms["B"], colors))):
            r = cur.loc["B", name, a]
            ax.plot(
                (r.start + r.end) / 2,
                r[metric] * (100 if j == 1 else 1),
                color=c,
                lw=1.7 if a == arms["B"][0] else 1.1,
            )
        ax.set(xlim=(0, 12), xticks=[0, 2, 4, 6, 8, 10, 12])
        if i:
            ax.set_xlabel("Time (s)")
fig.text(
    0.047,
    0.012,
    "Green bands = evaluation windows    /    Dashed line = flip at 4 s    /    A bins 0.8 s (last 0.4 s), B bins 0.2 s    /    PD has no α    /    Paths show all 60 bodies per machine",
    fontsize=10,
)
fig.savefig("figures/m7_bio_division_synergy.png", dpi=220)
