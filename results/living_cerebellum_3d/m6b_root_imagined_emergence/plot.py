import os

os.environ["MPLCONFIGDIR"] = os.getcwd() + "/.mpl"
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from analysis import *

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#aab6c0",
        "text.color": "#15344b",
        "axes.labelcolor": "#15344b",
        "xtick.color": "#455565",
        "ytick.color": "#455565",
    }
)
colors = ["#007c76", "#4673b7", "#e5a12c", "#919baa", "#ba5373", "#8556ac", "#45494e"]
labels = [
    "Root + Causal",
    "Online RLS",
    "Random spline",
    "Stand",
    "Frozen",
    "Static prior",
    "M6 (historical)",
]
fig = plt.figure(figsize=(18, 19))
gs = fig.add_gridspec(
    5,
    4,
    left=0.055,
    right=0.98,
    top=0.904,
    bottom=0.045,
    hspace=0.58,
    wspace=0.34,
    height_ratios=[1, 1, 1, 0.9, 0.9],
)
fig.text(
    0.054,
    0.964,
    "M6b    /    Torso prediction and zero-waveform control",
    fontsize=23,
    weight="bold",
)
fig.text(
    0.055,
    0.944,
    "MuJoCo 4.0   •   5 seeds × 12 bodies per machine   •   400 ms horizon   •   48 candidates × 2 rounds   •   50 Hz",
    fontsize=12,
)
fig.legend(
    [Line2D([], [], color=c, lw=5) for c in colors],
    labels,
    ncol=7,
    loc="center",
    bbox_to_anchor=(0.5, 0.924),
    frameon=False,
)
summary = pd.read_csv("results/summary.csv")
op = pd.read_csv("results/open_loop.csv")
old = pd.read_csv("../m6_imagined_action_emergence/results/summary.csv")


def panel(loc, title):
    ax = fig.add_subplot(loc)
    ax.set_title(title, loc="left", pad=10)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    return ax


for j, h in enumerate([10, 20]):
    ax = panel(gs[0, j], f"{'AB'[j]}   Torso NRMSE  /  {h} steps")
    for a, col in enumerate(["root", "rls"]):
        v = op[op.h == h].groupby("machine")[col].mean().loc[names]
        ax.bar(np.arange(4) + (a - 0.5) * 0.36, v, 0.34, color=colors[a])
    ax.axhline(1, color="k", ls=":", lw=0.8)
    ax.set_xticks(range(4), names)
for j, (col, label, scale, limit) in enumerate(
    [("speed", "Closure (mm/s)", 1, 15), ("inverted", "Inverted (%)", 100, 15)]
):
    ax = panel(gs[0, j + 2], f"{'CD'[j]}   {label}")
    for u, a in enumerate([0, 1, 2, 3, 6]):
        data = old if a == 6 else summary
        arm = "Imagined-MPPI-Full" if a == 6 else arms[a]
        v = (
            data[(data.test == "A") & (data.arm == arm)]
            .set_index("machine")[col]
            .loc[names]
        )
        ax.bar(np.arange(4) + (u - 2) * 0.166, v * scale, 0.157, color=colors[a])
    ax.axhline(limit, color="k", ls=":", lw=0.9)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(4), names)
for j, name in enumerate(names):
    ax = panel(gs[1, j], f"E{j + 1}   {name}  /  ground plane (m)")
    for a in [3, 2, 1, 0]:
        d = np.load(f"raw/31_{name}_A_{a}_20.npz")
        w = Body(name, 31, 6, 0)
        origin = w.d.subtree_com[1, :2].copy()
        path = np.vstack([origin, d["xy"][:, 0]]) - origin
        ax.plot(*path.T, color=colors[a], lw=1.5)
        ax.scatter(*path[-1], s=24, color=colors[a])
    goal = d["target"][0] - origin
    ax.plot([0, *goal[:1]], [0, goal[1]], ls=":", color="grey")
    ax.scatter(*goal, marker="*", s=120, c="#bd3a22")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("Seed 31, body 0   /   star = goal")
    ax = panel(gs[2, j], f"F{j + 1}   {name}  /  motor commands")
    u = np.load(f"raw/31_{name}_A_0_20.npz")["u"][:, 0]
    for k, c in enumerate([0, 1, 2]):
        ax.plot(
            np.arange(200, 400) / 50,
            u[200:400, k],
            lw=1,
            color=colors[c],
            label=f"J{k + 1}",
        )
    ax.set_ylim(-0.65, 0.83)
    ax.legend(loc="upper right", ncol=3, fontsize=8, frameon=False)
    ax.set_xlabel("Time (s)   /   seed 31, body 0")
for row, kind in enumerate(["flip", "lock"]):
    for j, name in enumerate(["Quad8", "Alien5"]):
        aa = [
            panel(
                gs[3 + row, 2 * j + k],
                f"{'GH'[row]}{2 * j + k + 1}   {name}  /  {['PolarityFlip', 'JointLock'][row]}",
            )
            for k in range(2)
        ]
        curves = []
        for seed in range(31, 36):
            d = np.load(f"raw/{seed}_{name}_{kind}_0_20.npz")
            s = d["s"][:, np.arange(36), np.tile(d["j"], 3) + 1]
            alarm = (
                np.maximum.reduce(
                    [abs(s[..., 0]) / 1.04, s[..., 11] / 0.65, abs(s[..., 12]) / 0.94]
                )
                > q
            )
            dist = np.linalg.norm(d["xy"] - d["target"], axis=-1)
            speed = -np.diff(dist, axis=0, prepend=np.full((1, 36), 1.2)) * 50000
            curves.append(
                np.stack([alarm * 100, speed]).reshape(2, 28, 25, 3, 12).mean((2, 4))
            )
        for k, ax in enumerate(aa):
            for i, a in enumerate([0, 4, 5]):
                ax.plot(
                    np.arange(28) / 2 + 0.25,
                    np.mean(curves, 0)[k, :, i],
                    color=colors[a],
                    lw=1.65,
                )
            ax.axvline(6, color="black", ls="--", lw=1)
            ax.axvspan(10, 14, color=colors[0], alpha=0.08)
            ax.set_xlabel("Time (s)   /   0.5 s bins")
            ax.set_ylabel(["Injured joint red (%)", "Closure (mm/s)"][k])
fig.savefig("figures/m6b_root_imagined_emergence.png", dpi=210)
