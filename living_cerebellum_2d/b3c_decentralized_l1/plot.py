import os
from pathlib import Path

os.environ["MPLCONFIGDIR"] = str(Path(".tmp").resolve())
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analysis import *


def plot():
    curves = pd.read_csv(out / "curves.csv")
    size = pd.read_csv(out / "by_size.csv")
    colors = {
        D: "#008075",
        G: "#465cba",
        P: "#d27d16",
        F: "#7856ae",
        N: "#d05743",
        Z: "#008075",
        Q: "#465cba",
        S: "#8a6574",
    }
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": "#becbd6",
            "text.color": "#162941",
            "axes.labelcolor": "#384959",
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 10,
        }
    )
    fig, axes = plt.subplots(4, 3, figsize=(16, 16))
    fig.subplots_adjust(
        top=0.91, hspace=0.57, wspace=0.29, left=0.064, right=0.975, bottom=0.07
    )
    fig.text(
        0.064,
        0.963,
        "B3c   /   Local predictive control across morphologies",
        weight="bold",
        size=22,
    )
    fig.text(
        0.064,
        0.937,
        "Frozen Graph-NoZ     •     64 trajectories × 6 steps per planner     •     5 paired seeds × 24 bodies per size     •     20 ms per tick",
        size=12,
    )
    for ax in axes.flat:
        ax.grid(axis="y", alpha=0.18)
        ax.axhline(0, color="#acb5bd", lw=0.8)
        ax.set_axisbelow(True)
    for j, (col, f, title) in enumerate(
        [
            ("vx", 1000, "A    Forward speed  /  mm s⁻¹"),
            ("red", 100, "B    Reflex redline  /  %"),
        ]
    ):
        ax = axes[0, j]
        for a in [D, G, P]:
            x = (
                size[(size.arm == a) & size.suite.isin(["Scale", "Topo", "InDist"])]
                .groupby("n")[col]
                .agg(["mean", "sem"])
                .loc[[3, 4, 6, 8, 10, 5, 7]]
                * f
            )
            ax.errorbar(
                range(7),
                x["mean"],
                2.77645 * x["sem"],
                label=a,
                color=colors[a],
                marker="o",
                capsize=3,
                lw=2,
            )
        ax.set_xticks(range(7), ["3", "4", "6", "8", "10", "Y5", "Tree7"])
        ax.axvspan(4.5, 6.5, color="#eef3fa", zorder=-2)
        ax.set_title(title)
    axes[0, 0].legend(frameon=False, fontsize=8)

    def draw(ax, suite, arms, col, f, title, window=1):
        for a in arms:
            y = curves[(curves.suite == suite) & (curves.arm == a)][col].reset_index(
                drop=True
            )
            ax.plot(
                y.rolling(window, min_periods=1).mean() * f,
                label=a,
                color=colors[a],
                lw=2,
            )
        ax.set_title(title)
        ax.set_xlim(0, 599)
        ax.set_xticks([0, 150, 300, 450, 599])
        ax.axvline(300, color="#738297", ls="--", lw=1)
        ax.axvspan(420 if F in arms else 300, 599, color="#eff5f6", zorder=-2)

    draw(axes[0, 2], "Scale", [D, G, P], "x", 1000, "C    Scale displacement  /  mm")
    for j, suite in enumerate(["PolarityFlip", "JointLock"]):
        draw(
            axes[1, j],
            suite,
            [D, F, N],
            "vx",
            1000,
            "DE"[j] + "    " + suite + "  /  mm s⁻¹",
            50,
        )
        axes[1, j].legend(frameon=False, fontsize=8)
    for suite, c in [("PolarityFlip", "#008075"), ("JointLock", "#d05743")]:
        a = axes[1, 2]
        a.plot(
            curves[(curves.arm == D) & (curves.suite == suite)].alpha.values,
            color=c,
            label=suite,
            lw=2,
        )
        a.set_title("F    Decent-Full  /  affected gain α")
    a.axvline(300, color="#738297", ls="--")
    a.legend(frameon=False)
    for j, suite in enumerate(["InDist", "Scale", "Topo"]):
        draw(
            axes[2, j],
            suite,
            [Z, Q, S],
            "x",
            1000,
            "GHI"[j] + "    " + suite + "  /  displacement (mm)",
        )
        draw(
            axes[3, j],
            suite,
            [Z, Q, S],
            "phase",
            1,
            "JKL"[j] + "    " + suite + "  /  mean Δφ (rad)",
        )
        axes[3, j].set_xlabel("Tick")
    axes[2, 0].legend(frameon=False, fontsize=8)
    fig.text(
        0.064,
        0.016,
        "A–B   Seed means ± 95% t intervals.     D–E   Trailing 50-tick mean, injury at 300.     G–L   Symmetric search vs standing wave. Phase is a signed arithmetic mean.",
        size=10,
    )
    fig.savefig("figures/b3c_decentralized_l1.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot()
