import os

os.environ["MPLCONFIGDIR"] = os.path.abspath(".cache/mpl")
import numpy as np, pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from models import ARMS
from envs_3d import BODIES

mpl.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#9caab4",
        "axes.labelcolor": "#384553",
        "text.color": "#152e43",
        "xtick.color": "#384553",
        "ytick.color": "#384553",
        "axes.titleweight": "bold",
    }
)
fig = plt.figure(figsize=(16, 12), facecolor="#fafbfd")
gs = fig.add_gridspec(
    3,
    12,
    left=0.06,
    right=0.974,
    bottom=0.075,
    top=0.875,
    hspace=0.52,
    wspace=1.45,
    height_ratios=[1, 1, 1.22],
)
colors = ["#007971", "#9f95af", "#cf6518", "#2554a4", "#634265"]
fig.text(
    0.06,
    0.956,
    "G1    /    Does an evolved local update rule transfer to 3D control?",
    fontsize=21,
    weight="bold",
)
fig.text(
    0.06,
    0.920,
    "163 shared parameters    •    250 synthetic ES steps    •    frozen transfer    •    12 paired seeds per body    •    120 continuous lifetimes",
    fontsize=12,
)


def panel(pos, title):
    ax = fig.add_subplot(pos)
    ax.set_title(title, loc="left", pad=11)
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)
    return ax


a = panel(gs[0, :5], "a    Synthetic fitness   /   higher is better")
c = pd.read_csv("results/breeding_curve.csv")
a.plot(c.generation, c.val, color=colors[0], lw=1, label="Held-out bodies")
i = c.val.idxmax()
a.scatter(i, c.val[i], color=colors[2], label=f"Frozen at {i}", zorder=4)
a.axhline(c.val[0], ls=":", color=colors[1], label="Unbred")
a.set_xlabel("Generation")
a.legend(frameon=False, ncol=3, fontsize=9, loc="lower center")
a.set_ylim(c.val.min() - 0.008, c.val.max() + 0.002)
p = pd.read_csv("results/dna_probe.csv")
a = panel(gs[0, 5:9], "b    Local response   /   mod = 0.5")
b = panel(gs[0, 9:], "State trajectory")
for j, label in enumerate(["±100", "+1", "0", "−1"]):
    r = p.iloc[j * 64 : (j + 1) * 64]
    col = colors[[1, 2, 0, 3][j]]
    a.plot(r.tick, r.dw * 1000, c=col, lw=1.3)
    a.text(j * 64 + 31, 0.66, label, ha="center", color=col, weight="bold")
    b.plot(r.h1, r.h2, c=col, lw=1.4)
    b.scatter(r.h1.iloc[-1], r.h2.iloc[-1], color=col, s=22)
a.set(ylim=(-0.9, 0.81), xlabel="Update number", ylabel="Weight step × 1000")
a.axhline(0, lw=0.7, c="gray")
b.set(xlabel="h1", ylabel="h2")
tests = pd.read_csv("results/contrasts.csv")
for bi, body in enumerate(BODIES):
    ax = panel(
        gs[1, bi * 6 : (bi + 1) * 6],
        ("c    " if not bi else "")
        + body
        + "   /   "
        + ["distance (m)", "posture error"][bi],
    )
    for m in [1, 2, 3, 4, 0]:
        y = np.array(
            [
                np.load(f"raw/{bi}_{m}_{s}.npz")["error"].reshape(-1, 75).mean(1)
                for s in range(101, 113)
            ]
        )
        x = np.arange(y.shape[1]) * 1.5 + 0.75
        ax.plot(x, y.mean(0), color=colors[m], lw=2 if not m else 1.2, label=ARMS[m])
        if not m:
            se = y.std(0, ddof=1) / np.sqrt(12)
            ax.fill_between(
                x, y.mean(0) - se, y.mean(0) + se, color=colors[m], alpha=0.13
            )
    ax.set_xlim(0, 165)
    for j, (l, r, name) in enumerate(
        [(0, 90, "Healthy"), (90, 105, "10×"), (105, 150, "Injury"), (150, 165, "Back")]
    ):
        ax.axvspan(l, r, color=colors[j], alpha=0.05)
        ax.text(
            (l + r) / 2,
            0.96,
            name,
            transform=ax.get_xaxis_transform(),
            va="top",
            ha="center",
            fontsize=9,
        )
    ax.set_ylim(0, ax.get_ylim()[1] * 1.14)
    ax.set_xlabel("Time (s)   /   1.5 s bins, bred band ±1 SE")
    if not bi:
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(
            handles[::-1],
            labels[::-1],
            loc="center",
            bbox_to_anchor=(0.51, 0.635),
            ncol=5,
            frameon=False,
        )
    sub = tests[tests.body == body]
    ax = panel(
        gs[2, bi * 6 + 1 : (bi + 1) * 6],
        ("d    " if not bi else "") + body + "   /   paired benefit  →",
    )
    ticks = []
    for j, row in enumerate(sub.itertuples()):
        key, arm = row.test.split("_")
        ticks.append(
            dict(s1="S1", noise="Noise Δ", r2="Return", success="Upright", s3="Injury")[
                key
            ]
            + "  /  "
            + arm.split("-")[-1]
        )
        col = colors[ARMS.index(arm)]
        ax.errorbar(
            row.effect,
            j,
            xerr=row.hi - row.effect,
            fmt="o",
            color=col,
            mfc=col if max(row.w_holm, row.p_holm) < 0.05 else "white",
            capsize=3,
            lw=1.5,
        )
    ax.set_yticks(range(len(ticks)), ticks)
    ax.set_ylim(len(ticks) - 0.4, -0.6)
    ax.axvline(0, color="#485768", ls="--", lw=1)
    ax.set_xlabel(
        "Mean difference  /  " + ["m", "posture units or upright fraction"][bi]
    )
fig.text(
    0.06,
    0.015,
    "Positive favors BredDNA. Bars show marginal 95% paired t intervals. Filled markers pass both global Holm tests (18 contrasts). Noise Δ measures change from late S1.",
    fontsize=10,
)
fig.savefig("figures/g1_evolved_local_dna.png", dpi=220)
