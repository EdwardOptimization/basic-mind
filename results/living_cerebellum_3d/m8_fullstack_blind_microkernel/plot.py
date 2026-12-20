import os
from pathlib import Path

os.environ.update(MPLCONFIGDIR=str(Path(".mpl").resolve()), TMPDIR=os.getcwd())
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
from analysis import names, arms, alarm, files

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#cbd5df",
        "axes.titleweight": "bold",
        "axes.titlepad": 12,
        "axes.labelcolor": "#374f66",
        "text.color": "#142f44",
        "xtick.color": "#445970",
        "ytick.color": "#445970",
    }
)
fig = plt.figure(figsize=(18, 17), facecolor="#f7f9fb")
grid = fig.add_gridspec(
    4,
    12,
    left=0.053,
    right=0.98,
    bottom=0.055,
    top=0.873,
    hspace=0.61,
    wspace=1.2,
    height_ratios=[0.85, 1.45, 0.9, 1.2],
)
colors = ["#007d77", "#df7b37", "#7964bc", "#8897a6"]


def panel(i, j, title, num=3):
    w = 12 // num
    ax = fig.add_subplot(grid[i, j * w : (j + 1) * w])
    ax.set_title(title, loc="left", fontsize=12)
    ax.grid(axis="y", color="#e7edf3")
    ax.set_axisbelow(True)
    return ax


def bars(ax, values, labels, cols):
    for j, (v, label) in enumerate(zip(np.array(values).T, labels)):
        width = 0.8 / len(labels)
        rect = ax.bar(
            np.arange(3) + (j - (len(labels) - 1) / 2) * width,
            v,
            width * 0.92,
            color=cols[j],
            label=label,
        )
        if len(labels) == 1:
            ax.bar_label(rect, fmt="%.1f", padding=3)
    ax.set_xticks(range(3), names)
    ax.axhline(0, c="#9aabba", lw=0.7)
    ax.margins(y=0.22)


read = lambda f: pd.read_csv("results/" + f + ".csv")
c = read("claiming").groupby("name").mean().loc[names]
skills = read("skills").groupby("name").mean().loc[names]
ax = panel(0, 0, "01    Blind claim   /   %")
for i, label in enumerate(["Pairing", "Polarity", "Root F1"]):
    for j, name in enumerate(names):
        ax.text(
            j,
            i,
            f"{100 * c.iloc[j][['pair', 'sign', 'f1'][i]]:.2f}",
            ha="center",
            va="center",
            weight="bold",
            color=colors[0],
        )
ax.set(
    xlim=(-0.5, 2.5),
    ylim=(2.5, -0.5),
    xticks=range(3),
    xticklabels=names,
    yticks=range(3),
    yticklabels=["Pair", "Sign", "F1"],
)
bars(panel(0, 1, "02    Selected GO   /   mm s⁻¹"), skills[["go"]], ["GO"], colors)
ax = panel(0, 2, "Selected turns   /   rad s⁻¹")
bars(ax, skills[["left", "right"]], ["Left", "Right"], colors[1:])
ax.legend(frameon=False, ncol=2, loc="upper right", fontsize=8)
for j, name in enumerate(names):
    ax = panel(1, j, "03    " + name + "   /   horizontal COM (m)")
    v = dict(np.load(f"raw/31_{name}_A.npz"))
    for l in range(2):
        k = 12 * l
        path = np.vstack([v["initial"][k], v["xy"][:, k]]) - v["initial"][k]
        ax.plot(*path.T, c=colors[l], lw=2, label=["Full", "GO only"][l])
        ax.scatter(*path[-1], c=colors[l], s=28)
        for p in np.unique(v["goal"][:, k], axis=0) - v["initial"][k]:
            ax.add_patch(
                plt.Circle(p, 0.22, ec=colors[l], fc="none", ls="--", alpha=0.6)
            )
            ax.scatter(*p, c=colors[l], marker="x")
    ax.scatter(0, 0, c="k", s=24)
    ax.set_aspect("equal", adjustable="datalim")
    ax.autoscale_view()
    ax.legend(loc="best", frameon=False, fontsize=8)
a = read("summary").query("phase=='S3'")
for j, (metric, title) in enumerate(
    zip(
        ["speed", "hits", "inv"],
        [
            "Closing speed   /   mm s⁻¹",
            "Captures   /   body in 20 s",
            "Inverted frames   /   %",
        ],
    )
):
    ax = panel(2, j, title)
    d = a.pivot(index="name", columns="arm", values=metric).loc[
        names, arms["A"]
    ].values * (100 if j == 2 else 1)
    bars(ax, d, arms["A"], colors)
    if not d.any():
        ax.text(0.5, 0.7, "All arms  0.00", ha="center", transform=ax.transAxes)
    if j == 0:
        ax.axhline(15, ls="--", lw=1, c="#2f4257")
series = []
acts = []
ks = []
for seed, name, (_, _, _, z) in files():
    ix = z["fault"]
    al = alarm(z["s"][:, np.arange(48), np.tile(ix, 4) + 1])
    series.append(
        np.stack([al * 100, z["progress"] * 50000])
        .reshape(2, 64, 25, 4, 12)
        .mean((2, 4))
    )
    acts.append(z["active"].T)
    ks.append(z["K"])
y = np.mean(series, axis=0)
axes = [
    panel(3, j, title, 4)
    for j, title in enumerate(
        [
            "04    Injury redline   /   %",
            "Closing   /   mm s⁻¹",
            "Active slot   /   180 bodies",
            "Permanent slots   /   body",
        ]
    )
]
for j, ax in enumerate(axes):
    if j < 2:
        for l in [3, 2, 1, 0]:
            ax.plot(
                np.arange(64) / 2 + 0.25,
                y[j, :, l],
                color=colors[l],
                lw=2 if l == 0 else 1.25,
                ls="--" if l == 1 else "-",
            )
    elif j == 2:
        arr = (
            np.array(acts)
            .reshape(5, 3, 12, 1600)
            .transpose(1, 0, 2, 3)
            .reshape(180, -1)
        )
        ax.imshow(
            arr,
            extent=[0, 32, 180, 0],
            aspect="auto",
            interpolation="nearest",
            cmap=ListedColormap(["#f7b955", "#d3dfeb", "#007d77"]),
            vmin=-1.5,
            vmax=1.5,
        )
        ax.set_yticks([30, 90, 150], names, fontsize=8)
        ax.grid(False)
    else:
        K = np.hstack(ks).mean(1)
        ax.step(np.arange(1600) / 50, K, color=colors[0], lw=2)
        ax.set_ylim(-0.1, max(K) + 0.25)
    for x in [8, 16, 24]:
        ax.axvline(x, c="#8494a3", lw=0.9, ls=":")
    ax.set(xlim=(0, 32), xticks=[0, 8, 16, 24, 32], xlabel="Time since 54 s   /   s")
    for l, key in enumerate(["P1", "P2 flip", "P3", "P4 flip"]):
        ax.text(
            (l + 0.5) / 4, 1.004, key, transform=ax.transAxes, fontsize=8, ha="center"
        )
fig.text(
    0.052,
    0.956,
    "M8    |    Blind embodiment in one continuous 86-second life",
    size=24,
    weight="bold",
)
fig.text(
    0.053,
    0.926,
    "180 bodies     /     5 paired seeds     /     MuJoCo 4.0.0     /     3 s claim     →     30 s discovery + 1 s transition     →     20 s navigation     →     32 s perturbations",
    size=13,
)
fig.text(
    0.053,
    0.902,
    "100 B per skill bank    •    Discovery scores use the selected 0.8 s window    •    Tracks show seed 31, body 0. Black dot = start, circles = capture zones.",
    size=10,
)
for j, s in enumerate(
    [
        "Full  /  Slots",
        "GO only  /  Working",
        "Random  /  Frozen slots",
        "Stand  /  Static",
    ]
):
    fig.text(0.06 + j * 0.23, 0.257, "●  " + s, color=colors[j], weight="bold", size=11)
fig.text(
    0.052,
    0.013,
    "Bottom row pools all bodies in 0.5 s bins. Working and Frozen overlap. Slot map uses 20 ms samples. Pale = normal, amber = unmatched, teal = learned.",
    fontsize=10,
)
fig.savefig("figures/m8_fullstack_blind_microkernel.png", dpi=180)
