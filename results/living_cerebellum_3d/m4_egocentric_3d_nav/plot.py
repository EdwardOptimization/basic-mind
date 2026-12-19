import os
from pathlib import Path

os.environ["MPLCONFIGDIR"] = str(Path(".mpl").resolve())
import numpy as np, pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch


def plot():
    df = pd.read_csv("results/per_seed.csv")
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 11,
            "text.color": "#173141",
            "axes.labelcolor": "#173141",
            "axes.edgecolor": "#9aaeb8",
            "xtick.color": "#405663",
            "ytick.color": "#405663",
        }
    )
    fig = plt.figure(figsize=(16, 14), facecolor="white")
    gs = fig.add_gridspec(
        4,
        4,
        height_ratios=[1.5, 1, 1, 1],
        left=0.06,
        right=0.975,
        top=0.90,
        bottom=0.062,
        wspace=0.48,
        hspace=0.60,
    )
    fig.text(
        0.06,
        0.962,
        "M4    |    Egocentric navigation on changing ground",
        weight="bold",
        size=23,
    )
    fig.text(
        0.06,
        0.933,
        "MuJoCo 4.0.0     /     5 paired seeds × 12 bodies     /     20 s per trial     /     bars show seed means, dots show individual seeds",
        size=12,
    )
    colors = ["#007f80", "#cf7325", "#91a6b4", "#60549b"]
    for col, n in enumerate(["Snake6", "Quad8"]):
        sub = df[df.name == n]
        ax = fig.add_subplot(gs[0, col * 2 : col * 2 + 2])
        traces = []
        act = []
        for seed in range(31, 36):
            x = dict(np.load(f"raw/{seed}_{n}.npz"))
            act.append(x["slots"][:, :12])
            for j in range(12):
                p = x["p"][:, j]
                g = x["target"][:, j]
                v = x["end"][:, j]
                dist = np.linalg.norm(g - v, axis=1)
                traces.append(
                    (
                        (dist <= 0.18).sum(),
                        -dist.min(),
                        seed,
                        j,
                        np.vstack([p, v[-1]]) - p[0],
                        np.unique(g, axis=0) - p[0],
                    )
                )
        hits, _, seed, j, p, g = max(traces, key=lambda a: a[:2])
        for point in g:
            ax.add_patch(Circle(point, 0.18, color="#df8b29", alpha=0.11))
            ax.add_patch(Circle(point, 0.18, ec="#c97916", fill=False, ls="--"))
        ax.scatter(*g.T, marker="+", s=65, c="#c97916")
        ax.plot(*p.T, color=colors[0], lw=1.7)
        ax.scatter(*p[::100].T, s=12, color=colors[0])
        ax.scatter(*p[0], c="#173141", s=44, marker="o", zorder=4)
        ax.scatter(*p[-1], c="#c64a61", s=55, marker="X", zorder=4)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set(xlabel="Ground x (m)", ylabel="Ground y (m)")
        ax.set_title(
            f"{'AB'[col]}    {n}   /   Full example   •   seed {seed}, body {j}, {hits} capture{'' if hits==1 else 's'}"
        )
        ax.grid(alpha=0.18)
        for z, (w, m, title, labels) in enumerate(
            [
                (
                    "A",
                    "speed",
                    "A   ·   closure (mm/s)",
                    ["Full", "Open", "Stand", "PD"],
                ),
                (
                    "A",
                    "inverted",
                    "A   ·   inverted (%)",
                    ["Full", "Open", "Stand", "PD"],
                ),
                (
                    "P4",
                    "speed",
                    "P4   ·   closure (mm/s)",
                    ["Slots", "Frozen", "Work", "Prior"],
                ),
                (
                    "P4",
                    "injured",
                    "P4   ·   injured redline (%)",
                    ["Slots", "Frozen", "Work", "Prior"],
                ),
            ]
        ):
            ax = fig.add_subplot(gs[1 + z // 2, col * 2 + z % 2])
            vals = sub[sub.window == w][m].to_numpy().reshape(5, 4) * (
                1 if m == "speed" else 100
            )
            ax.bar(np.arange(4), vals.mean(0), width=0.68, color=colors, alpha=0.85)
            ax.scatter(
                (np.arange(4) + np.linspace(-0.16, 0.16, 5)[:, None]).ravel(),
                vals.ravel(),
                color="#183348",
                s=15,
                zorder=3,
                edgecolors="white",
                linewidths=0.45,
            )
            ax.axhline(0, color="#899da8", lw=0.7)
            ax.set_xticks(range(4), labels)
            ax.set_title(n + "   /   " + title, fontsize=11)
            if not vals.any():
                ax.set_ylim(-0.05, 1)
                ax.text(1.5, 0.4, "All zero", ha="center")
            ax.grid(axis="y", alpha=0.18)
        v = np.concatenate(act, axis=1)
        ax = fig.add_subplot(gs[3, col * 2])
        ax.imshow(
            v[:, :, 1].T,
            extent=[0, 20, 60, 0],
            aspect="auto",
            interpolation="nearest",
            cmap=ListedColormap(["#dfe7e9", "#007f80", "#cf7325"]),
            vmin=-1,
            vmax=1,
        )
        ax.set(ylabel="Body index", xlabel="Time (s)", xticks=range(0, 21, 5))
        ax.set_title(n + "   /   active slot")
        ax = fig.add_subplot(gs[3, col * 2 + 1])
        ax.step(
            np.arange(1000) / 50,
            v[:, :, 0].mean(1),
            where="post",
            lw=2.4,
            color=colors[0],
        )
        for i in [5, 15]:
            ax.axvspan(i, i + 5, color=colors[1], alpha=0.13)
        ax.set(
            xlabel="Time (s)",
            ylabel="Mean slots",
            xticks=range(0, 21, 5),
            yticks=[0, 1, 2],
            xlim=(0, 20),
            ylim=(-0.08, 2.2),
        )
        ax.set_title(n + "   /   slot growth")
    fig.text(
        0.5,
        0.655,
        "Best capture count, ties by nearest approach    •    dark start, red end, dots every 2 s, dashed capture radius 0.18 m",
        ha="center",
        fontsize=10,
    )
    fig.legend(
        handles=[
            Patch(color=c, label=l)
            for c, l in zip(
                ["#dfe7e9", colors[0], colors[1], "#f9ebdf"],
                ["No active slot", "Slot 0", "Slot 1", "Ice + flip interval"],
            )
        ],
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.003),
    )
    fig.savefig("figures/m4_egocentric_3d_nav.png", dpi=195)


if __name__ == "__main__":
    plot()
