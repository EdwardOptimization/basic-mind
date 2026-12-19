import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator
import pandas as pd
import numpy as np
from matplotlib.lines import Line2D
from analysis import faults, models

df = pd.read_csv("results/per_seed.csv")
curves = pd.read_csv("results/curves.csv")
colors = dict(
    Fast="#006c68",
    Frozen="#d04c30",
    NoZ="#8857b4",
    RLS="#ce8500",
    BP="#4c6486",
    Hop1="#47a9ce",
)
labels = dict(
    Fast="Graph + FastZ",
    Frozen="Frozen at fault",
    NoZ="Graph without z",
    RLS="Online RLS",
    BP="Online node BP",
    Hop1="One hop",
)
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#a2adb7",
        "text.color": "#1c3044",
        "axes.labelcolor": "#40566b",
        "xtick.color": "#465870",
        "ytick.color": "#465870",
        "axes.titleweight": "bold",
    }
)
fig, ax = plt.subplots(3, 3, figsize=(17, 12))
fig.subplots_adjust(
    left=0.065, right=0.975, top=0.845, bottom=0.08, wspace=0.28, hspace=0.48
)
fig.text(
    0.064,
    0.944,
    "B1    /    A frozen cerebellum across unfamiliar bodies",
    fontsize=23,
    weight="bold",
)
fig.text(
    0.065,
    0.91,
    "SOUP_V1     •     5 training seeds     /     64 trajectories per body type     /     50 Hz     /     bands and bars show 95% seed intervals",
    fontsize=12,
)
fig.legend(
    handles=[Line2D([], [], color=v, label=labels[k], lw=3) for k, v in colors.items()],
    loc="upper left",
    bbox_to_anchor=(0.06, 0.904),
    ncol=6,
    frameon=False,
)


def title(a, s):
    a.set_title(s, loc="left", pad=12, fontsize=13)
    a.grid(axis="y", alpha=0.22)
    a.set_axisbelow(True)


def band(a, d, k):
    y = d.mean(axis=1).to_numpy()
    e = d.std(axis=1).to_numpy() * 1.241664
    a.plot(d.index, y, color=colors[k], lw=1.55, label=labels[k])
    a.fill_between(d.index, y - e, y + e, color=colors[k], alpha=0.13, lw=0)


names = ["C2", "C3", "C4", "C6", "C8", "C10", "Y", "Limbs"]
for a, metric, s in zip(
    ax[0],
    ["one", "ten", "auc"],
    ["A   One-step NRMSE", "B   Ten-step endpoint NRMSE", "C   Next reflex AUROC"],
):
    title(a, s)
    a.axvspan(-0.4, 2.45, color="#e9eff5", alpha=0.72)
    a.axvspan(5.5, 7.5, color="#e9eff5", alpha=0.72)
    for j, k in enumerate(models):
        d = (
            df[(df.model == k) & (df.metric == metric)]
            .pivot(index="suite", columns="seed", values="value")
            .loc[names]
        )
        x = np.arange(8) + (j - 2) * 0.077
        a.errorbar(
            x, d.mean(axis=1), d.std(axis=1) * 1.241664, fmt="o", ms=4, capsize=2, color=colors[k]
        )
        a.plot(x[:6], d.mean(axis=1).iloc[:6], color=colors[k], alpha=0.72, lw=1.4)
    a.set_xticks(range(8), ["2", "3", "4", "6", "8", "10", "Y5", "Tree7"])
    a.set_xlabel("Chain length                         Branches")
    if metric == "auc":
        a.axhline(0.85, color="#222e40", ls=":", lw=1)
    elif d is not None and a.get_ylim()[1] > 2:
        a.set_yscale("symlog",linthresh=.3)
        a.set_yticks([0,.1,.2,.3,1,2,4],["0",".1",".2",".3","1","2","4"])
for a, f, letter in zip(ax[1:, :2].ravel(), faults, "DEFG"):
    title(a, letter + "   " + f)
    for k in ("Frozen", "Fast"):
        d = curves[(curves.suite == f) & (curves.model == k)].pivot(
            index="t", columns="seed", values="error"
        )
        band(a, d.loc[80:], k)
    a.axvspan(80, 100, color="#e9eff5", alpha=0.75)
    a.axvline(100, color="#58606a", ls="--", lw=1)
    a.axvline(150, color="#58606a", ls=":", lw=1)
    a.set_xlim(80, 199)
    a.set_xlabel("Action step   /   injury at 100")
    a.set_ylabel("One-step NRMSE")
for a, m, s in zip(
    ax[1:, 2],
    ["norm", "wall"],
    ["H   Mean latent norm", "I    Components at the clip limit"],
):
    title(a, s)
    for g, c in zip(
        ["InDist", "Scale", "Topo"] + faults,
        ["#6681a6", "#006c68", "#d04c30", "#9560bc", "#cd9216", "#47a9ce", "#394452"],
    ):
        v = (
            curves[(curves.suite == g) & (curves.model == "Fast")]
            .groupby("t")[m]
            .mean()
        )
        a.plot(v.index, v, color=c, lw=1.6, label=g)
    a.set_xlim(0, 199)
    a.set_xlabel("Action step")
    if m == "norm":
        a.legend(ncol=2, fontsize=8, frameon=False)
    else:
        if a.get_ylim()[1] <= 0.055 and curves[curves.model == "Fast"].wall.max() == 0:
            a.set_ylim(-0.0001, 0.001)
        a.yaxis.set_major_formatter(PercentFormatter(1, decimals=2))
fig.text(
    0.064,
    0.017,
    "A–C   Shading marks small chains and branched trees.     D–G   Curves use the same fault trajectories.     H–I   FastZ only, no smoothing.",
    fontsize=10,
)
fig.savefig("figures/b1_cerebellum_base.png", dpi=180)
