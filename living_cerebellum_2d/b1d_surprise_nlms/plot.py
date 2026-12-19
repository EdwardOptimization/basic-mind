import os

os.environ["MPLCONFIGDIR"] = os.path.abspath(".mpl")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from analysis import faults, groups

tab = (
    pd.read_csv("results/summary.csv")
    .query("against=='self'")
    .set_index(["suite", "metric", "model"])["mean"]
)
cur = (
    pd.read_csv("results/curves.csv")
    .groupby(["suite", "model", "t"])
    .mean(numeric_only=True)
)
colors = dict(
    Mod="#00796b",
    Logit="#9648ba",
    PriorN="#ed922e",
    PriorR="#3366bb",
    NoZ="#49505e",
    RLS="#cf415b",
    Frozen="#9fabb8",
)
names = [
    "Mod",
    "Logit",
    "B1c NLMS",
    "Prior + RLS",
    "Graph NoZ",
    "Online RLS",
    "Frozen Mod",
]
fig, axes = plt.subplots(5, 3, figsize=(16, 17))
fig.subplots_adjust(
    top=0.91, hspace=0.43, wspace=0.24, bottom=0.04, left=0.07, right=0.98
)
fig.suptitle(
    "B1d    /    Local surprise and logit residuals",
    fontsize=21,
    fontweight="bold",
    y=0.988,
)
for ax in axes.flat:
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
healthy = list(groups)[:3]
for ax, key, label in zip(
    axes[0],
    ["one", "ten", "auc"],
    ["One-step NRMSE", "Ten-step open-loop NRMSE", "Reflex AUROC"],
):
    for j, k in enumerate(list(colors)[:5]):
        vals = [tab[g, key, k] for g in healthy]
        ax.scatter(
            np.arange(3) + (j - 2) * 0.085, vals, color=colors[k], s=46, zorder=4
        )
    ax.set_xticks(range(3), healthy)
    ax.set_title(label, loc="left", weight="bold")
for row, g in zip(axes[1:], faults):
    for ax, key, label in zip(
        row, ["error", "hit_error", "m"], ["All nodes", "Hit nodes", "Surprise gate"]
    ):
        ax.axvspan(100, 115, color="#efb945", alpha=0.14)
        ax.axvline(100, color="gray", lw=0.9, ls=":")
        ax.set_xlim(50, 199)
        ax.set_title(g + "   /   " + label, loc="left", weight="bold")
        if key == "m":
            for col, style in [("m", "--"), ("hit_m", "-")]:
                ax.plot(
                    cur.loc[(g, "Mod"), col],
                    style,
                    color=colors["Mod"],
                    label="All" if col == "m" else "Hit",
                )
            ax.legend(frameon=False)
            ax.set_ylim(bottom=0)
        else:
            for k in reversed(colors):
                if k == "Logit":
                    continue
                ax.plot(
                    cur.loc[(g, k), key],
                    color=colors[k],
                    lw=2 if k == "Mod" else 1,
                    ls="--" if k == "Frozen" else "-",
                )
    row[0].set_ylabel("RMS error")
for ax in axes[-1]:
    ax.set_xlabel("Time step")
fig.legend(
    [plt.Line2D([], [], color=c, lw=3) for c in colors.values()],
    names,
    ncol=7,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.965),
    frameon=False,
)
fig.savefig("figures/b1d_surprise_nlms.png", dpi=150)
