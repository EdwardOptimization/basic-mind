import os
from pathlib import Path

os.environ["MPLCONFIGDIR"] = str(Path(".cache").resolve())
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

s = (
    pd.read_csv("results/summary.csv")
    .set_index(["suite", "model", "metric"])
    .sort_index()
)
c = pd.read_csv("results/curves.csv").groupby(["suite", "model", "t"]).mean()
colors = {
    "Homeo": "#006e72",
    "Persist": "#d75a25",
    "NoZ": "#55429c",
    "RLS": "#7c878f",
    "BP": "#b89747",
}
faults = ["JointLock", "SpringSnap", "PolarityFlip", "FrictionJump"]
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#ccd3d5",
        "font.size": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 9,
        "axes.labelcolor": "#314353",
        "text.color": "#183545",
    }
)
fig, ax = plt.subplots(4, 4, figsize=(18, 14))
fig.subplots_adjust(
    top=0.88, left=0.052, right=0.98, bottom=0.055, wspace=0.28, hspace=0.47
)
fig.text(
    0.052,
    0.958,
    "B1b    /    Persistent local memory in SOUP_V1",
    size=23,
    weight="bold",
)
fig.text(
    0.052,
    0.927,
    "Five training seeds   •   Solid lines update online. Dashed lines freeze at action 100.   •   Shaded band marks actions 100–115.",
    size=12,
)
fig.legend(
    [Line2D([], [], color=color, lw=3) for color in colors.values()],
    colors.keys(),
    ncol=5,
    loc="upper right",
    bbox_to_anchor=(0.98, 0.975),
    frameon=False,
    fontsize=12,
)
for a in ax.flat:
    a.grid(axis="y", color="#e6ebef")
    a.set_axisbelow(True)
for a, m, title in zip(
    ax[0, :3],
    ["one", "ten", "auc"],
    ["One-step NRMSE", "Open-loop NRMSE at step 10", "Reflex AUROC"],
):
    groups = ["InDist", "Scale", "Topo"]
    for j, (k, col) in enumerate(colors.items()):
        rows = s.loc[[(g, k, m) for g in groups]]
        a.errorbar(
            np.arange(3) + 0.13 * (j - 2),
            rows["mean"],
            yerr=rows.hi - rows["mean"],
            fmt="o",
            color=col,
            capsize=3,
        )
    a.set_xticks(range(3), groups)
    a.set_title(title + "  /  95% CI")
    if m == "auc":
        a.axhline(0.85, ls=":", color="grey")
a = ax[0, 3]
for k in ["Homeo", "Persist"]:
    a.plot(c.loc[("Scale", k), "norm"], color=colors[k], lw=2)
a.set_title("Scale  /  mean node ||z||")
a.set_xlabel("Action")
for j, g in enumerate(faults):
    for i, m, title in [
        (1, "error", "all nodes"),
        (2, "hit_error", "hit node" if j < 3 else "sampled node"),
        (3, "gamma", "Homeo gate"),
    ]:
        a = ax[i, j]
        a.set_title(g + "  /  " + title)
        a.axvspan(100, 115, color="#e4edf3")
        a.axvline(100, color="#7994a5", lw=0.8)
        if i < 3:
            for k in ["Persist", "Homeo"]:
                for f in ["Frozen-", ""]:
                    a.plot(
                        c.loc[(g, f + k), m].rolling(5, min_periods=1).mean(),
                        ls="--" if f else "-",
                        lw=1.6,
                        color=colors[k],
                    )
            if not j:
                a.set_ylabel("NRMSE  /  trailing 5 actions")
        else:
            for col, clr in [("gamma", "#006e72"), ("hit_gamma", "#934077")]:
                a.plot(c.loc[(g, "Homeo"), col], label=col, color=clr, lw=1.4)
            if not j:
                a.legend(frameon=False)
            a.set_xlabel("Action")
        a.set_xlim(50, 199)
fig.savefig("figures/b1b_homeostatic_fastz.png", dpi=160)
