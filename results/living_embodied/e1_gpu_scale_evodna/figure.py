from audit_data import *
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.axisbelow": True,
        "axes.labelcolor": "#475a6a",
        "xtick.color": "#526476",
        "ytick.color": "#526476",
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "grid.color": "#e4ebf0",
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlepad": 14,
        "axes.titlesize": 13,
    }
)
blue = "#2854a0"
teal = "#00796f"
gold = "#dc7a21"
red = "#ba4439"
grey = "#9eb0c1"
dark = "#162d44"
colors = [teal, blue, gold, grey, "#8659ac"]
data, a = compute()
e = data[arms[0]]
ev = np.genfromtxt("results/primary.csv", delimiter=",", names=True)
fig = plt.figure(figsize=(17, 11), facecolor="#f5f8fa")
gs = fig.add_gridspec(
    2,
    3,
    left=0.055,
    right=0.98,
    top=0.804,
    bottom=0.092,
    height_ratios=[1, 1.05],
    wspace=0.23,
    hspace=0.40,
    width_ratios=[1.02, 1, 0.97],
)
fig.add_artist(
    mpl.patches.Rectangle((0, 0.865), 1, 0.135, transform=fig.transFigure, color=dark)
)
fig.text(
    0.045,
    0.946,
    "E1   /   Can an evolved local synapse sustain movement after failure?",
    fontsize=22,
    color="white",
    weight="bold",
)
state = "PASS" if a["passed"] else "STOP"
fig.text(
    0.046,
    0.897,
    f"QUAD8    •    MuJoCo 4.0    /    224 generations    /    36,864 search lives    /    208 bytes    /    8 paired development seeds    /    {state} AT DEVELOPMENT",
    fontsize=12,
    color="#a6dbd7",
    weight="bold",
)


def panel(cell, title):
    ax = fig.add_subplot(cell)
    ax.set_facecolor("white")
    ax.grid(axis="y")
    ax.set_title(title, color=dark)
    return ax


ax = panel(gs[0, :2], "A    Independent tracking  ·  front knees, seeds 17–24")
x = ev["lives"] / 1000
v = ev["validation_pure"]
ax.plot(x, v, lw=1, color="#92b6c6", label="Center, 8-seed mean")
ax.plot(
    x[9:],
    np.convolve(v, np.ones(10) / 10, "valid"),
    lw=2.6,
    color=blue,
    label="Trailing 10 generations",
)
more = np.genfromtxt("results/continuation.csv", delimiter=",", names=True)
x = more["lives"] / 1000
ax.axvspan(30.72, 36.864, color=gold, alpha=0.09)
ax.text(
    30.9, 0.79, "Restart", color=gold, transform=ax.get_xaxis_transform(), weight="bold"
)
ax.plot(x, more["validation_pure"], lw=1, color="#d9a167")
ax.plot(
    x[9:],
    np.convolve(more["validation_pure"], np.ones(10) / 10, "valid"),
    lw=2.6,
    color=gold,
)
ax.axhline(v[0] + 30, color=red, ls="--", label="Gen 0 + 30")
ax.scatter(
    [x[-1]],
    [a["selected"]],
    s=145,
    c=teal,
    zorder=6,
    marker="D",
    edgecolor="white",
    label="Training winner",
)
ax.annotate(
    f"{a['selected']:.1f}",
    (x[-1], a["selected"]),
    xytext=(8, 4),
    textcoords="offset points",
    color=teal,
    weight="bold",
)
ax.set(
    xlim=(-0.3, 39.8),
    xlabel="PGPE search lives (thousands)   ·   orange shows the feasibility restart",
    ylabel="Pure progress (mm/s)",
)
lo, hi = ax.get_ylim()
ax.set_ylim(min(0, lo), hi + 0.25 * (hi - lo))
ax.legend(ncol=4, loc="upper left", frameon=False, fontsize=9.2)
ax = panel(gs[0, 2], "B    Pure probe  ·  all 8 lives")
r = np.arange(5)
for j, (arm, m) in enumerate(data.items()):
    y = m[:, 6]
    ax.scatter(j + np.linspace(-0.19, 0.19, 8), y, color=colors[j], alpha=0.75, s=33)
    ax.plot([j - 0.27, j + 0.27], [y.mean()] * 2, lw=2.4, color=dark)
    ax.text(
        j,
        y.max() + 8,
        f"{y.mean():.1f}",
        color=dark,
        ha="center",
        fontsize=10,
        weight="bold",
    )
ax.axhline(75, ls="--", lw=1, color=red)
ax.set_xticks(r, ["Evo", "Explore", "Random", "Base", "Hand"])
ax.set_ylabel("mm/s   ·   bars show means")
ax.set_ylim(top=ax.get_ylim()[1] * 1.13)
ax = panel(gs[1, 0], "C    Time since failure  ·  10 s bins")
for j, arm in enumerate(arms):
    _, t = load(arm)
    y = t[:, 3000:15000, 0].reshape(8, 24, 500).mean(2) * 1000
    ax.plot(
        np.arange(5, 240, 10),
        y.mean(0),
        label=arm,
        color=colors[j],
        lw=2.5 if j == 0 else 1.1,
        alpha=1 if j == 0 else 0.8,
        zorder=5 - j,
    )
ax.axvspan(210, 240, color=teal, alpha=0.10)
ax.set(
    xlim=(0, 240),
    xlabel="Seconds  ·  last 30 s without exploration",
    ylabel="Mean progress (mm/s)",
)
ax.set_xticks([0, 60, 120, 180, 240])
ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
lo, hi = ax.get_ylim()
ax.set_ylim(lo, hi + 0.36 * (hi - lo))
ax = panel(gs[1, 1], "D    Paired learning  ·  early to late")
for i, (s, row) in enumerate(zip(seeds, e)):
    c = teal if row[8] >= row[9] else red
    ax.plot([row[9], row[8]], [i, i], color=c, lw=2)
    ax.scatter(row[9], i, facecolor="white", edgecolor=c, s=54, zorder=4)
    ax.scatter(row[8], i, color=c, s=54, zorder=5)
ax.set_yticks(range(8), seeds)
ax.invert_yaxis()
ax.set_xlabel("mm/s   ·   open 30–60 s, filled 180–240 s")
ax.set_ylabel("Development seed")
ax = panel(gs[1, 2], "E    Architecture controls  ·  training")
ab = np.stack(
    [np.load(f"raw/ablation_{n}.npy")[:, 6] for n in ["dense", "stateless", "full"]]
)
ax.plot(np.arange(3), ab, lw=0.9, color=grey, alpha=0.55)
ax.plot(np.arange(3), ab.mean(1), color=teal, lw=3, marker="o", ms=9)
for j, m in enumerate(ab.mean(1)):
    ax.annotate(
        f"{m:.1f}",
        (j, m),
        xytext=(0, 12),
        textcoords="offset points",
        color=teal,
        weight="bold",
        ha="center",
        bbox=dict(facecolor="white", edgecolor="none", pad=1),
    )
ax.set_xticks([0, 1, 2], ["Dense", "No states", "Intact"])
ax.set(
    xlim=(-0.25, 2.25),
    ylabel="Pure progress (mm/s)",
    xlabel="16 paired seeds   ·   same DNA, no retraining",
)
fig.text(
    0.048,
    0.024,
    "E1   /   Phase 2B-1     •     Signed radial progress. Falls retained. Training controls are descriptive. Independent tracking never enters parent selection.",
    color="#4e6579",
    fontsize=10,
)
fig.savefig("figures/e1_gpu_scale_evodna.png", dpi=180)
