import os

os.environ["MPLCONFIGDIR"] = os.path.abspath(".mpl")
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9,
        "axes.labelcolor": "#24374c",
        "text.color": "#14273c",
        "axes.edgecolor": "#a7b3bd",
        "ytick.color": "#425368",
        "xtick.color": "#425368",
    }
)
df = pd.read_csv("results/per_seed.csv")
arms = df.arm.unique()
palette = ["#006a76", "#ce6d27", "#ca4064", "#6668ae", "#9a7834", "#748a9f"]
cells = [
    "#203b64",
    "#de793b",
    "#488f76",
    "#9d4683",
    "#00a4bb",
    "#ac891f",
    "#925953",
    "#7651ca",
]
fig, axes = plt.subplots(
    6,
    2,
    figsize=(14, 16),
    gridspec_kw=dict(height_ratios=[1.25, 0.68, 0.83, 0.83, 0.9, 1.15]),
)
fig.subplots_adjust(
    left=0.071, right=0.978, top=0.908, bottom=0.055, wspace=0.19, hspace=0.58
)
fig.text(
    0.07,
    0.971,
    "S1   /   Predictive competition under hardware change",
    fontsize=21,
    weight="bold",
)
fig.text(
    0.07,
    0.948,
    "Continuous 50 Hz control   •   8 paired seeds   •   1 s bins   /   Shading marks noise, injury and return",
    fontsize=11,
)
fig.legend(
    handles=[Line2D([], [], color=c, lw=3, label=a) for c, a in zip(palette, arms)],
    loc="upper left",
    bbox_to_anchor=(0.064, 0.944),
    frameon=False,
    ncol=6,
)


def trace(ax, y, color, lw=1):
    ax.plot(np.arange(165) + 0.5, y.reshape(165, 50).mean(1), c=color, lw=lw)


for b, body in enumerate(df.body.unique()):
    ax = axes[:, b]
    for j, k in enumerate(ax[:5]):
        for l, r, c in [
            (90, 105, "#fae9b9"),
            (105, 150, "#f9dbda"),
            (150, 165, "#c9eee5"),
        ]:
            k.axvspan(l, r, color=c, alpha=0.55, lw=0)
        k.set(xticks=[0, 30, 60, 90, 105, 130, 150, 165], xlim=(0, 165))
        k.grid(axis="y", alpha=0.2)
    for m in reversed(range(6)):
        zs = [np.load(f"raw/{b}_{m}_{s}.npz") for s in range(101, 109)]
        trace(
            ax[0], np.mean([z["error"] for z in zs], 0), palette[m], 2 if not m else 1
        )
        if m != 4:
            trace(
                ax[4],
                np.mean([z["update"] for z in zs], 0),
                palette[m],
                1.8 if not m else 0.9,
            )
    ax[0].set_title(
        body + "   /   " + ["Tip distance (m)", "Posture error"][b],
        loc="left",
        weight="bold",
    )
    ax[1].imshow(
        np.stack([z["winner"] for z in zs]),
        extent=[0, 165, 108.5, 100.5],
        aspect="auto",
        cmap=ListedColormap(cells),
        vmin=0,
        vmax=7,
        interpolation="nearest", zorder=2,
    )
    ax[1].set(yticks=[101, 104, 108], ylabel="Seed")
    ax[1].set_title("PredDNA   /   Winning assembly", loc="left", weight="bold")
    ax[1].legend(
        handles=[
            Line2D([], [], color=c, lw=4, label=str(i)) for i, c in enumerate(cells)
        ],
        loc="lower right",
        bbox_to_anchor=(1, 1.01),
        ncol=8,
        columnspacing=0.8,
        handlelength=0.8,
        frameon=False,
        fontsize=8,
    )
    for j, key, label in [
        (2, "gate", "Structural gate  s"),
        (3, "stiff", "Mean stiffness  c"),
    ]:
        for i in reversed(range(8)):
            trace(ax[j], zs[0][key][:, i], cells[i], 1.6)
        ax[j].set(ylim=(-0.04, 1.05))
        ax[j].set_title(
            "PredDNA   /   " + label + "   ·   seed 101", loc="left", weight="bold"
        )
    ax[2].axhline(0.5, c="grey", ls=":", lw=1)
    ax[4].set_title(
        "Online updates per frame   /   Static frozen at zero",
        loc="left",
        weight="bold",
    )
    ax[4].set_xlabel("Elapsed time (s)")
    a = ax[5]
    sub = df[df.body == body]
    for i, (key, m) in enumerate(
        [("noise", 1), ("noise", 3), ("s3", 4), ("r2", 1), ("r2", 3), ("forget", 3), ("s1", 2)]
    ):
        d = sub[sub.arm == arms[m]][key].values - sub[sub.arm == arms[0]][key].values
        a.scatter(i + np.linspace(-0.14, 0.14, 8), d, color=palette[m], s=18, alpha=0.7)
        a.errorbar(
            i,
            d.mean(),
            yerr=2.364624 * d.std(ddof=1) / np.sqrt(8),
            fmt="D",
            ms=4,
            color="#162f47",
            capsize=4,
        )
    a.axhline(0, color="#8295a9", lw=1)
    a.set_xticks(
        range(7),
        [
            "Noise Δ\nDiss.",
            "Noise Δ\nAdam",
            "Injury\nStatic",
            "Return 2s\nDiss.",
            "Return 2s\nAdam",
            "Probe Δ\nAdam",
            "Practice\n1 head",
        ],
    )
    a.set_title(
        "Comparator − PredDNA   /   paired effects and 95% CI",
        loc="left",
        weight="bold",
    )
fig.text(
    0.07,
    0.011,
    "Positive differences favor PredDNA.  Noise Δ = noise − late practice.  Probe Δ = post-injury − pre-injury on identical healthy trials.  Intervals are unadjusted.",
)
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/s1_predictive_silent_dna.png", dpi=210)
