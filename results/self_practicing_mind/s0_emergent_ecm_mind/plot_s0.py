import os

os.environ["MPLCONFIGDIR"] = os.path.abspath(".mpl")
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

names = [
    "S0-BioDNA",
    "S0-ProtoMoE",
    "S0-Dissolved",
    "Online-Adam",
    "Static-RMA",
    "No-Imagination",
]
labels = ["BioDNA", "ProtoMoE", "Dissolved", "Adam", "Static RMA", "No imagination"]
colors = ["#007f78", "#ce512a", "#cca038", "#4366ae", "#713e78", "#677480"]
mpl.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#d2d7dd",
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelcolor": "#33455a",
        "text.color": "#142c43",
        "xtick.color": "#43576b",
        "ytick.color": "#43576b",
        "font.size": 10,
        "ytick.major.size": 0,
    }
)
df = pd.read_csv("results/per_seed.csv")
fig = plt.figure(figsize=(16, 13))
grid = fig.add_gridspec(
    4,
    6,
    left=0.055,
    right=0.98,
    top=0.889,
    bottom=0.065,
    hspace=0.65,
    wspace=0.64,
    height_ratios=[1.35, 0.95, 1, 1],
)
fig.text(
    0.055,
    0.958,
    "S0    /    Self-practice across two unfamiliar bodies",
    fontsize=23,
    weight="bold",
)
fig.text(
    0.055,
    0.931,
    "8 paired seeds   •   Lower error is better   •   Bands = unit P10–P90   •   Whiskers = 95% t CI",
    fontsize=11,
)


def panel(row, start, width, title, time=False):
    ax = fig.add_subplot(grid[row, start : start + width])
    ax.set_title(title, pad=10)
    ax.grid(axis="y", color="#e6eaf1")
    ax.set_axisbelow(True)
    if time:
        ax.axvspan(90, 105, color="#f4d787", alpha=0.33)
        ax.axvspan(105, 150, color="#f1d1c7", alpha=0.38)
        ax.axvspan(150, 165, color="#ccede9", alpha=0.48)
        ax.set(
            xlim=(0, 165),
            xticks=[0, 30, 60, 90, 105, 150, 165],
            xlabel="Elapsed time (s)",
        )
    return ax


for b, body in enumerate(["Arm4-3D", "Bot6-3D"]):
    sub = df[df.body == body]
    ax = panel(
        0,
        3 * b,
        3,
        body + "    /    " + ["Tip distance (m)", "Composite error"][b],
        True,
    )
    for pos, label in zip(
        [45, 97.5, 127.5, 157.5], ["Practice", "Noise", "Injury", "Return"]
    ):
        ax.text(
            pos,
            0.97,
            label,
            ha="center",
            va="top",
            transform=ax.get_xaxis_transform(),
            fontsize=9,
        )
    duty = panel(1, 2 * b, 2, body + "    /    Updates (%)", True)
    for j, name in enumerate(names):
        raw = [np.load(f"raw/{b}_{j}_{s}.npz") for s in range(101, 109)]
        tr = np.mean([z["trace"] for z in raw], 0)
        x = np.arange(1.5, 165, 3)
        ax.plot(
            x,
            tr[:, 0].reshape(-1, 150).mean(1),
            color=colors[j],
            label=labels[j],
            lw=2.2 if j < 2 else 1.3,
            zorder=10 - j,
        )
        if j < 2:
            duty.plot(x, 100 * tr[:, 3].reshape(-1, 150).mean(1), color=colors[j])
        if j == 0:
            gates = panel(2, b * 2, 2, body + "    /    BioDNA units", True)
            for idx, col, label in [
                (0, "#007f78", "Stiffness c"),
                (1, "#713e78", "Gate s"),
            ]:
                a = np.concatenate([z["snap"][:, idx] for z in raw], axis=1)
                gates.plot(np.arange(330) / 2, a.mean(1), color=col, label=label)
                gates.fill_between(
                    np.arange(330) / 2,
                    *np.percentile(a, [10, 90], axis=1),
                    color=col,
                    alpha=0.15,
                )
            gates.legend(frameon=False, ncol=2, loc="upper left", fontsize=9)
            gates.set_ylim(0, 1.25)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.17)
    if not b:
        fig.legend(
            *ax.get_legend_handles_labels(),
            loc="upper right",
            bbox_to_anchor=(0.98, 0.966),
            ncol=3,
            frameon=False,
        )
    for idx, m in enumerate(["degradation", "S3", "S4"]):
        if not b:
            bar = panel(
                3,
                idx * 2,
                2,
                ["Noise change from S1", "Injury · last 12 s", "Return · first 2 s"][
                    idx
                ],
            )
        else:
            bar = bars[idx]
        if not b and not idx:
            bars = []
        if not b:
            bars.append(bar)
        z = sub.groupby("arm")[m].agg(["mean", "sem"]).loc[names]
        bar.bar(
            8 * b + np.arange(6),
            z["mean"],
            yerr=z["sem"] * 2.364624,
            color=colors,
            error_kw=dict(lw=1, capsize=2),
        )
        bar.axhline(0, color="#677480", lw=0.6)
        bar.set_xticks([2.5, 10.5], ["Arm (m)", "Bot (score)"])
    if not b:
        lag = panel(1, 4, 2, "Goal − prediction onset (s)")
        pair = panel(2, 4, 2, "ProtoMoE − BioDNA error")
        for a in (lag, pair):
            a.axhline(0, color="#677480", lw=0.7)
    for j in range(2):
        v = sub[sub.arm == names[j]].lag / 50
        lag.bar(
            b * 3 + j, v.mean(), yerr=v.sem() * 2.364624, color=colors[j], capsize=3
        )
    lag.set_xticks([0.5, 3.5], ["Arm", "Bot"])
    for i, m in enumerate(["S1", "S2", "S3", "S4"]):
        z = sub.pivot(index="seed", columns="arm", values=m)
        v = z[names[1]] - z[names[0]]
        pair.errorbar(
            i + b * 5,
            v.mean(),
            yerr=v.sem() * 2.364624,
            fmt="o",
            capsize=3,
            color="#007f78" if v.mean() > 0 else "#ce512a",
        )
    pair.set_xticks(
        [0, 1, 2, 3, 5, 6, 7, 8], ["A1", "A2", "A3", "A4", "B1", "B2", "B3", "B4"]
    )
fig.text(
    0.055,
    0.014,
    "A = Arm (m)     B = Bot (score)     •     S1 and S3 use the last 12 s, S2 the full stage, S4 the first 2 s. Onset is capped at 90 s. Bars follow legend order by column.",
    fontsize=10,
)
fig.savefig("figures/s0_emergent_ecm_mind.png", dpi=180)
