import os
from pathlib import Path

os.environ["MPLCONFIGDIR"] = str(Path(".mpl").resolve())
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from run_b5 import O, E


def plot():
    detail = pd.read_csv("results/detail.csv")
    curves = pd.read_csv("results/curves.csv")
    j = detail.groupby(detail.arm.str.split("-").str[0]).speed.min().idxmax()
    colors = ["#1262a3", "#d05429"]
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.edgecolor": "#b3c0cb",
            "axes.labelcolor": "#334455",
            "text.color": "#132f43",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6))
    fig.subplots_adjust(
        top=0.82, bottom=0.1, left=0.08, right=0.96, hspace=0.49, wspace=0.24
    )
    fig.text(
        0.08,
        0.929,
        "B5   /   Blind locomotion     •     Dev gate",
        fontsize=20,
        weight="bold",
    )
    fig.text(
        0.08,
        0.88,
        f"No injury   /   seeds 1–2   /   24 bodies per cell   /   {j} selected for display by its worst cell mean",
        color="#546778",
    )
    a, b, c, d = axes.flat
    for ax in axes.flat:
        ax.grid(axis="y", color="#e3e9ed")
        ax.set_axisbelow(True)
    for l, color, offset, label in zip(
        [O, E], colors, [-0.09, 0.09], ["Oracle", "Causal-EndRoot"]
    ):
        r = detail[detail.arm == j + "-" + l].sort_values(["n", "seed"])
        a.errorbar(
            np.arange(4) + offset,
            r.speed,
            yerr=r.speed - r.lower,
            fmt="o",
            color=color,
            capsize=4,
            label=label,
        )
        z = curves[curves.arm == j + "-" + l].groupby("step").mean(numeric_only=True)
        b.plot((z.index + 1) / 50, z.mm, color=color, lw=2)
        c.plot(
            np.arange(12) + 0.5,
            z.speed.to_numpy().reshape(12, 50).mean(1),
            "-o",
            ms=4,
            color=color,
        )
        d.step(
            np.arange(13),
            np.r_[z.positive[::50], z.positive.iloc[-1]] * 100,
            where="post",
            color=color,
            lw=2,
        )
    a.set_xticks(range(4), ["N3 · s1", "N3 · s2", "N4 · s1", "N4 · s2"])
    a.axhline(20, color="#8d4a4a", ls="--")
    a.legend(loc="upper left", frameon=False, ncol=2, bbox_to_anchor=(0, 1.02))
    a.set_ylim(top=a.get_ylim()[1] * 1.22)
    a.set(title="A   Late speed and 95% body intervals", ylabel="mm/s")
    b.set(title="B   Distance since handover", ylabel="mm")
    c.set(title="C   Speed in each planning window", ylabel="mm/s")
    d.set(
        title="D   Positive phase by inferred axis", ylabel="% of bodies", ylim=(0, 100)
    )
    d.axhline(50, ls="--", color="#8899aa")
    for ax in [b, c, d]:
        ax.set(xlabel="Control time (s)", xlim=(0, 12))
        ax.axvspan(0, 2, color="#e9eff3", zorder=-2)
        ax.axvline(1, color="#aebccc", lw=0.8)
    fig.savefig("figures/b5_zero_prior_blind_loco.png", dpi=180)


if __name__ == "__main__":
    plot()
