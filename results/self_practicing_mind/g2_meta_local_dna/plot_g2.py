import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

mpl.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#bac6ce",
        "axes.labelcolor": "#263a50",
        "text.color": "#152d42",
        "xtick.color": "#465a71",
        "ytick.color": "#465a71",
        "axes.titleweight": "bold",
    }
)
colors = ["#007766", "#8794ac", "#bc4b23", "#395cc5", "#923f85"]
names = ["MetaDNA", "RandomDNA", "TrueECM", "AdamW", "Static RMA"]
fig = plt.figure(figsize=(16, 11), facecolor="white")
fig.text(
    0.06,
    0.948,
    "G2   /   From a scalar learning rule to 3D control",
    fontsize=22,
    weight="bold",
)
fig.text(
    0.06,
    0.918,
    "229 shared parameters     •     32 synthetic validation bodies     •     12 paired seeds per physical body",
    fontsize=12,
)
fig.legend(
    [Line2D([0], [0], color=c, lw=3) for c in colors],
    names,
    ncol=5,
    loc="upper right",
    bbox_to_anchor=(0.97, 0.976),
    frameon=False,
    columnspacing=1.1,
    handlelength=1.4,
)
grid = fig.add_gridspec(
    3,
    3,
    left=0.065,
    bottom=0.085,
    right=0.974,
    top=0.846,
    height_ratios=[1.12, 1, 1],
    width_ratios=[1, 1, 1],
    hspace=0.62,
    wspace=0.37,
)


def ax(pos, title):
    a = fig.add_subplot(pos)
    a.set_title(title, loc="left", pad=13)
    a.grid(axis="y", color="#e1e8ee", lw=0.7)
    a.set_axisbelow(True)
    return a


v = pd.read_csv("results/breeding_curve.csv")
a = ax(grid[0, 0], "a    Synthetic validation")
for j, k in enumerate(["random", "ecm", "adam"]):
    a.axhline(v[k][0], color=colors[j + 1], lw=1.8, ls="--")
a.plot(v.iteration, v.val, color=colors[0], lw=2.6)
i = v.val.idxmin()
a.scatter(v.iteration[i], v.val[i], s=44, c=colors[0])
a.annotate(
    f"locked at {v.iteration[i]}",
    (v.iteration[i], v.val[i]),
    (-58, 21),
    textcoords="offset points",
)
a.set(xlabel="Outer updates", ylabel="Tracking + prediction MSE", ylim=(0.19, 1.32))
p = pd.read_csv("results/dna_probe.csv")
a = ax(grid[0, 1], "b    Local dynamics after a sign flip")
for mod, c in zip([0, 0.5, 1], ["#8396ab", "#007766", "#e48c2b"]):
    z = p[(p["mod"] == mod) & (p.case == 5)]
    a.plot(z.odd, 1000 * z.dw, ".-", color=c, label=f"mod {mod:g}", lw=1.4, ms=5)
    a.scatter(z.odd.iloc[32], 1000 * z.dw.iloc[32], color=c, marker="D", s=20)
a.legend(
    frameon=False,
    ncol=3,
    fontsize=9,
    loc="upper right",
    columnspacing=0.7,
    handlelength=1.1,
)
a.set(
    xlabel="Signed memory after update  (diamond = flip)",
    ylabel="Weight change  × 10³",
    ylim=(-5.5, 7.4),
)
a = ax(grid[0, 2], "     Alternating and sustained gradients")
for k, c in enumerate(["#8396ab", "#007766", "#e48c2b"]):
    z = p[(p["mod"] == k * 0.5) & (p.tick >= 32)]
    a.bar(
        np.arange(4) + (k - 1) * 0.24,
        [z[z.case == j].dw.abs().mean() * 1000 for j in [1, 2, 0, 6]],
        width=0.22,
        color=c,
    )
a.set_xticks(range(4), ["±1", "+1", "±100", "+100"])
a.set(ylabel="Mean |step|  × 10³", xlabel="Last 32 steps of each 64-step probe")
r = pd.read_csv("results/contrasts.csv")
for b, body in enumerate(["Arm4-3D", "Bot6-3D"]):
    a = ax(
        grid[b + 1, :2],
        ("c    " if not b else "     ") + body + "    /    zero-shot tracking",
    )
    for j, (l, h, title) in enumerate(
        [
            (0, 90, "Healthy"),
            (90, 105, "Noise"),
            (105, 150, "Injury"),
            (150, 165, "Return"),
        ]
    ):
        a.axvspan(
            l, h, color=["#f7fafb", "#fff4df", "#fbecec", "#e1f3ec"][j], zorder=-1
        )
        a.text(
            (l + h) / 2,
            0.96,
            title,
            transform=a.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=9,
        )
    for m in [1, 2, 3, 4, 0]:
        z = (
            np.array(
                [np.load(f"raw/{b}_{m}_{s}.npz")["error"] for s in range(101, 113)]
            )
            .reshape(12, 55, 150)
            .mean(2)
        )
        x = np.arange(55) * 3 + 1.5
        y = z.mean(0)
        if not m:
            e = z.std(0, ddof=1) / np.sqrt(12)
            a.fill_between(x, y - e, y + e, color=colors[m], alpha=0.15)
        a.plot(x, y, color=colors[m], lw=2.4 if not m else 1.4)
    a.set(
        xlim=(0, 165),
        ylim=(0, a.get_ylim()[1] * 1.14),
        ylabel=["Distance (m)", "Posture error"][b],
        xlabel="Time (s)   /   3 s bins, MetaDNA band ±1 SEM",
    )
    a.set_xticks([0, 30, 60, 90, 105, 120, 150, 165])
    a = ax(
        grid[b + 1, 2],
        ("d    " if not b else "     ") + body + "    /    paired 95% CI",
    )
    a.axvline(0, color="#677789", lw=1)
    labels = []
    for j, row in enumerate(r[r.body == body].itertuples()):
        field, rival = row.test.split("_")
        m = ["", "G2-RandomDNA", "Hand-TrueECM", "Hand-AdamW", "Static-RMA"].index(
            rival
        )
        sig = max(row.p_holm, row.w_holm) < 0.05
        a.plot([row.lo, row.hi], [-j] * 2, color=colors[m], lw=2)
        a.plot(
            row.effect, -j, "o", mec=colors[m], mfc=colors[m] if sig else "white", ms=6
        )
        labels.append(
            dict(s1="S1", s3="S3", noise="S2 Δ", success="Upright", r2="S4 2s")[field]
            + "  "
            + names[m]
        )
    a.set_yticks(-np.arange(len(labels)), labels, fontsize=8)
    a.set_xlabel("← Rival better       Native units       MetaDNA better →", fontsize=9)
fig.text(
    0.065,
    0.022,
    "Effects use tracking error, except upright fraction. Filled points pass both two-sided tests after Holm correction across 18 contrasts.",
    fontsize=10,
)
fig.savefig("figures/g2_meta_local_dna.png", dpi=200)
