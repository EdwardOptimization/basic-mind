import os
from pathlib import Path

os.environ["MPLCONFIGDIR"] = str(Path(".mpl").resolve())
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from analysis import *
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#a9b5be",
        "axes.labelcolor": "#324354",
        "text.color": "#142d41",
        "xtick.color": "#41586c",
        "ytick.color": "#41586c",
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "axes.axisbelow": True,
        "axes.grid": True,
        "grid.color": "#e4ebf0",
        "grid.linewidth": 0.7,
    }
)
colors = ["#15293e", "#00887c", "#5866c7", "#acb9c4", "#df8738"]


def draw():
    fig = plt.figure(figsize=(16, 13.6))
    grid = fig.add_gridspec(
        4, 6, left=0.062, right=0.979, bottom=0.057, top=0.9, wspace=0.65, hspace=0.63
    )
    fig.text(
        0.062,
        0.961,
        "Living Cerebellum   /   3D blind locomotion",
        fontsize=21,
        weight="bold",
    )
    fig.text(
        0.062,
        0.933,
        "M2     •     5 seeds × 12 bodies per morphology     /     COM displacement     /     50 Hz     /     shaded bands and whiskers show ±1 seed SEM",
        fontsize=11,
    )

    def panel(row, col, n, title, y):
        ax = fig.add_subplot(grid[row, col : col + n])
        ax.set_title(title)
        ax.set_ylabel(y)
        ax.xaxis.grid(False)
        return ax

    cl = pd.read_csv("results/claiming.csv")
    df = pd.read_csv("results/per_seed.csv")
    ax = panel(0, 0, 3, "A    Blind identification after 3 s", "Accuracy or F1")
    for i, (k, name) in enumerate(
        zip(
            ["pairing", "polarity", "K", "C"],
            ["Wiring", "Polarity", "K graph", "C graph"],
        )
    ):
        z = cl.groupby("morph")[k]
        ax.bar(
            np.arange(5) + 0.18 * (i - 1.5),
            z.mean().where(z.count() == 5)[names],
            0.17,
            color=["#233e57", "#d69a42", *colors[1:3]][i],
            label=name,
            yerr=z.sem().where(z.count() == 5)[names],
        )
    ax.set_xticks(range(5), names)
    ax.set_ylim(0, 1.27)
    ax.legend(ncol=4, frameon=False, loc="upper center")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax = panel(
        0,
        3,
        3,
        "B    Balanced probe order   /   K, all morphologies",
        "Displacement (mm)",
    )
    lines = []
    data = {}
    for m in names:
        for s in range(31, 36):
            d = np.load(f"raw/{s}_{m}.npz")
            X = d["X"]
            ids = d["choices"][0, 1]
            for j in [0, 1]:
                v = X[::50, 1][:, ids == j]
                lines.append((s, j, v - v[0]))
            if m in ("Snake6", "Quad8"):
                tr = d["trace"]
                hit = d["hit"]
                for j in [5, 6, 7, 9]:
                    h = tr[:, j, np.arange(12), hit]
                    data[s, m, j] = [
                        np.diff(X[::25, j], axis=0).mean(1) * 2,
                        *[h[:, :, k].reshape(28, -1).mean(1) for k in [1, 2]],
                    ]

    def band(ax, t, V, color, label, ls="-"):
        a = V.mean(0)
        e = V.std(0, ddof=1) / np.sqrt(5)
        ax.fill_between(t, a - e, a + e, color=color, alpha=0.13, lw=0)
        ax.plot(t, a, color=color, label=label, lw=1.9, ls=ls)

    for i in range(2):
        V = (
            np.stack([v.mean(1) for s, j, v in lines if i == j])
            .reshape(5, 5, 15)
            .mean(0)
        )
        band(ax, np.arange(15), V, [colors[1], colors[4]][i], ["+ − + −", "− + − +"][i])
    ax.axvspan(0, 4, color="#eaf1f5", zorder=-1)
    ax.axvline(4, c="#899aaa", ls="--")
    ax.set_xlabel("Walking time (s)")
    ax.legend(frameon=False, loc="best", title="Initial frequency")
    for col, k, title in [
        (0, "early", "C    First half   /   0–7 s"),
        (3, "late", "D    Second half   /   7–14 s"),
    ]:
        ax = panel(1, col, 3, title, "Forward speed (mm/s)")
        ax.axhline(0, color="#83909c", lw=0.8)
        for i, l in enumerate("OKCSZ"):
            z = df[df.arm == l].groupby("morph")[k]
            for pos, m in enumerate(names):
                if z.count()[m] < 5:
                    ax.text(
                        pos + (i - 2) * 0.16,
                        0,
                        "×",
                        color=colors[i],
                        ha="center",
                        weight="bold",
                    )
            ax.bar(
                np.arange(5) + (i - 2) * 0.16,
                z.mean().where(z.count() == 5)[names],
                0.15,
                color=colors[i],
                yerr=z.sem().where(z.count() == 5)[names],
                error_kw=dict(lw=0.9, ecolor="#3d4956", capsize=1.6),
            )
        ax.set_xticks(range(5), names)

    def key(y, cols, names, styles):
        fig.legend(
            [Line2D([], [], lw=3, color=c, ls=ls) for c, ls in zip(cols, styles)],
            names,
            loc="center",
            bbox_to_anchor=(0.52, y),
            frameon=False,
            ncol=len(names),
            fontsize=10,
        )

    key(
        0.709,
        colors,
        ["Oracle", "K · KinCausal", "C · Causal", "Standing", "Zero graph"],
        ["-"] * 5,
    )
    cc = [colors[1], colors[2], "#ca4952", "#93836b"]
    ls = ["-", "-", "--", ":"]
    key(
        0.488,
        cc,
        ["K · adaptive", "C · adaptive", "K · frozen at 7 s", "K · static prior"],
        ls,
    )
    for row, m in enumerate(["Snake6", "Quad8"]):
        for col, (y, title) in enumerate(
            [
                ("mm/s", "COM speed"),
                ("Node-tick rate", "Injured node red line"),
                ("Gain", "Injured node α"),
            ]
        ):
            ax = panel(
                2 + row,
                col * 2,
                2,
                chr(69 + row * 3 + col) + "    " + m + "   /   " + title,
                y,
            )
            ax.axvspan(11, 14, color="#eff3f6", zorder=-1)
            ax.axvline(7, c="#24384b", ls="--", lw=1)
            if col == 1:
                ax.yaxis.set_major_formatter(PercentFormatter(1))
            for i, j in enumerate([5, 6, 7, 9]):
                V = np.array([data[s, m, j][col] for s in range(31, 36)])
                band(ax, np.arange(0.25, 14, 0.5), V, cc[i], None, ls[i])
            ax.set_xlim(0, 14)
            ax.set_xticks([0, 2, 4, 7, 9, 11, 14])
            if row:
                ax.set_xlabel("Time (s)")
    fig.text(
        0.062,
        0.013,
        "Dashed vertical line at 7 s marks a single polarity flip.   Pale band at 11–14 s marks the locked endpoint.   Curves use 0.5 s bins.   Probe signs denote time reversal.   × = incomplete endpoint.",
        fontsize=9,
    )
    fig.savefig("figures/m2_3d_blind_loco.png", dpi=215)


if __name__ == "__main__":
    draw()
