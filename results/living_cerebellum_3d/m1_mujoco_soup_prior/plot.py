import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analysis import *

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#bac6ce",
        "text.color": "#142d46",
        "axes.labelcolor": "#142d46",
        "ytick.color": "#435b70",
        "xtick.color": "#435b70",
    }
)
fig, ax = plt.subplots(4, 3, figsize=(16, 15))
fig.subplots_adjust(
    top=0.89, bottom=0.065, hspace=0.58, wspace=0.27, left=0.055, right=0.975
)
fig.text(
    0.055, 0.959, "M1    /    Living Cerebellum in MuJoCo", fontsize=24, weight="bold"
)
fig.text(
    0.055,
    0.93,
    "LOCKED RUN    •    5 paired seeds    /    32 open-loop bodies per morphology    /    16 closed-loop pairs per seed    /    50 Hz",
    fontsize=11,
)
pal = ["#007f73", "#d47c2c", "#586b99", "#8b507b", "#27374a"]
df = pd.read_csv("results/summary.csv").set_index(["phase", "body", "model", "metric"])


def bars(a, title, phase, bodies, models, metric, scale=1):
    X = np.arange(len(bodies))
    w = 0.78 / len(models)
    for i, m in enumerate(models):
        rows = [df.loc[(phase, b, m, metric)] for b in bodies]
        a.bar(
            X + w * (i - (len(models) - 1) / 2),
            [r["mean"] * scale for r in rows],
            w * 0.92,
            color=pal[i],
            label=m,
            yerr=[(r.hi - r["mean"]) * scale for r in rows],
            error_kw=dict(lw=0.9, capsize=2),
        )
    a.set_xticks(X, [b.replace("InDist-3D", "InDist") for b in bodies])
    a.set_title(title, loc="left", weight="bold")


for a in ax.flat:
    a.grid(axis="y", color="#e5ebef")
    a.set_axisbelow(True)
for i, (m, title) in enumerate(
    zip(
        ["n1", "n10", "auc"],
        ["A   One-step NRMSE", "B   Ten-step NRMSE", "C   Next-step reflex AUROC"],
    )
):
    bars(ax[0, i], title, "open", ["InDist-3D"] + zoo[3:], nets, m)
ax[0, 0].legend(
    frameon=False, fontsize=9, ncol=3, bbox_to_anchor=(0, 1.26), loc="lower left"
)
ax[0, 2].set_ylim(0.7, 1)
ax[0, 2].axhline(0.9, color="#435b70", ls=":")
bars(
    ax[1, 0],
    "D   Reversal  /  max absolute change",
    "reverse",
    walk[:2],
    nets[:2],
    "maxdiff",
)
ax[1, 0].text(0.02, 0.91, "SymNorm = 0", transform=ax[1, 0].transAxes, color=pal[0])
bars(ax[1, 1], "E   Posture MSE  /  rad²", "track", walk, [arms[4], arms[1]], "mse")
ax[1, 1].legend(frameon=False, fontsize=8)
a = ax[1, 2]
c = pd.read_csv("results/contrasts.csv")
y = c[(c.gate == 2) & (c.metric == "rate")].relative.values * 100
a.bar(walk, y, color=[pal[0] if i > 0 else pal[1] for i in y], width=0.5)
a.axhline(40, ls=":", color="#435b70")
a.axhline(0, color="#435b70", lw=0.7)
a.set_title("F   Redline reduction vs reflex PD  /  %", loc="left", weight="bold")
for i, n in enumerate(walk[:2]):
    x = np.array([curves(s, n, 1) for s in seeds])
    for j, (label, idx) in enumerate(
        [("hit MSE  /  rad²", 0), ("hit redlines  /  %", 1), ("entry gain α", 3)]
    ):
        a = ax[2 + i, j]
        a.set_title(
            f"{chr(71 + 3 * i + j)}   {n}   /   {label}", loc="left", weight="bold"
        )
        for h, k in enumerate([4, 5, 3][: 2 if j == 2 else 3]):
            v = x[:, :, k, idx].reshape(5, 40, 5).mean(2) * (100 if j == 1 else 1)
            t0 = np.arange(2, 200, 5)
            avg = v.mean(0)
            w = v.std(0, ddof=1) * 2.776 / np.sqrt(5)
            a.plot(t0, avg, color=pal[h], lw=2, label=["Causal", "Frozen", "NoZ"][h])
            a.fill_between(t0, avg - w, avg + w, color=pal[h], alpha=0.1)
        a.axvline(100, color="#435b70", ls="--", lw=1)
        if j == 2:
            a.axhline(0, color="#435b70", ls=":")
        if not j:
            a.legend(frameon=False, fontsize=8, loc="upper left")
        if i:
            a.set_xlabel("Control step")
fig.text(
    0.055,
    0.014,
    "95% t intervals across seeds   •   5-step bins   •   dashed line = polarity flip   •   initial overlap in 9 open-loop snakes, see placement replay in report",
    fontsize=10,
)
fig.savefig("figures/m1_mujoco_3d_cerebellum.png", dpi=185)
