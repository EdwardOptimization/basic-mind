import os
from pathlib import Path

os.environ["MPLCONFIGDIR"] = str(Path(".mpl").resolve())
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, MaxNLocator
from analysis import *


def plot(summary, curves):
    ink = "#142e45"
    mpl.rcParams.update(
        {
            "font.size": 10,
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": "#dfe6ea",
            "axes.axisbelow": True,
            "xtick.color": "#526070",
            "ytick.color": "#526070",
            "text.color": ink,
            "axes.labelcolor": ink,
            "axes.titlecolor": ink,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
        }
    )
    cols = [
        "#006f69",
        "#e08722",
        "#c13c5b",
        "#9aaab7",
        "#40568e",
        "#8850a9",
        "#7349ad",
        "#36363d",
    ]
    fig = plt.figure(figsize=(19, 21), facecolor="white")
    gs = fig.add_gridspec(
        6,
        4,
        left=0.068,
        right=0.98,
        top=0.914,
        bottom=0.062,
        hspace=0.49,
        wspace=0.25,
        height_ratios=[0.96, 1, 1, 1, 1, 1.24],
    )
    fig.text(
        0.065,
        0.968,
        "B2b    /    Can an actuator learn its own sign?",
        weight="bold",
        size=24,
    )
    fig.text(
        0.065,
        0.947,
        "POSTURE TRACK     •     5 paired seeds     /     32 bodies per size     /     20 ms per step     /     equal weight per size",
        size=12,
    )

    def legend(ids, y):
        fig.legend(
            handles=[Line2D([], [], color=cols[i], lw=3, label=arms[i]) for i in ids],
            loc="center right",
            bbox_to_anchor=(0.98, y),
            ncol=len(ids),
            frameon=False,
        )

    legend([0, 1, 2, 3, 4, 6], 0.969)
    tab = summary.set_index(["suite", "group", "arm"]).sort_index()
    for j, (metric, title) in enumerate(
        [
            ("mse", "A    Clean tracking MSE"),
            ("fire", "Clean red-line rate"),
            ("alpha", "Mean gain  α"),
            ("negative", "Negative gain fraction"),
        ]
    ):
        ax = fig.add_subplot(gs[0, j])
        ids = [0, 1, 3, 4, 6] if j < 2 else [0, 1]
        for k, i in enumerate(ids):
            vals = np.array([tab.loc[(u, "all", arms[i]), metric] for u in clean])
            w = 0.8 / len(ids)
            ax.bar(
                np.arange(3) + (k - (len(ids) - 1) / 2) * w,
                vals,
                w * 0.92,
                color=cols[i],
            )
            if j == 3:
                for l, v in enumerate(vals):
                    ax.text(
                        l + (k - 0.5) * w,
                        v,
                        f"{v:.2%}",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                    )
        ax.set_xticks(range(3), clean)
        ax.set_ylim(0, max(0.001, ax.get_ylim()[1] * 1.2))
        if j == 2:
            ax.axhline(1, color=ink, ls=":")
        if j in [1, 3]:
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_title(title, loc="left", weight="bold")
    c = curves.set_index(["suite", "group", "arm", "step"]).sort_index()
    for j, u in enumerate(["PolarityFlip", "JointLock", "SpringSnap", "FrictionJump"]):
        for i, (g, m, label) in enumerate(
            [
                ("all", "mse", "Whole body  /  MSE"),
                ("hit", "mse", "Hit  /  MSE"),
                ("all", "fire", "Whole body  /  red line"),
                ("hit", "fire", "Hit  /  red line"),
                ("hit", "alpha", "Gain  /  α"),
            ]
        ):
            ax = fig.add_subplot(gs[i + 1, j])
            if i == 0:
                ax.set_title(
                    ("B    " if not j else "") + u + ("  *" if j == 3 else ""),
                    weight="bold",
                    loc="left",
                    size=14,
                )
            ax.axvspan(180, 239, color="#eef4f6")
            ax.axvline(120, color=ink, ls="--", lw=1)

            def line(group, k, color, style="-", lw=1.4):
                a = c.loc[(u, group, arms[k]), m]
                ax.plot(a.index, a, color=color, ls=style, lw=lw)

            if i < 4:
                for k in [4, 6, 2, 1, 0]:
                    line(g, k, cols[k], lw=1.55 if k == 0 else 0.95)
                ax.set_ylim(bottom=0)
                if m == "fire":
                    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            else:
                line("healthy", 0, ink, "--", 2)
                line(g, 1, cols[1], lw=2)
                line(g, 0, cols[0], lw=2)
                ax.axvline(169, color="#8998aa", ls=":")
                ax.axhline(0, color="#8998aa", lw=1)
                ax.set_ylim(-1.15, 1.18)
                ax.set_xlabel("Action step")
            if not j:
                ax.set_ylabel(label, weight="bold")
            ax.set_xlim(80, 239)
            ax.set_xticks([80, 120, 160, 200, 239])
            ax.yaxis.set_major_locator(MaxNLocator(5))
    fig.text(
        0.068,
        0.024,
        "Each point is a single step. Dashed vertical = intervention. Shaded = scoring window. Gain panels show hit (teal, amber) and remaining nodes (navy dashed, Probe). Dotted = 1 s.",
        size=11,
    )
    fig.text(
        0.068,
        0.011,
        "* Friction changes globally. Here “hit” is a randomly tagged node. Full trajectories and all eight arms are in curves.csv.",
        size=11,
    )
    fig.savefig("figures/b2b_causal_self_healing.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot(*[pd.read_csv(f"results/{k}.csv") for k in ["summary", "curves"]])
