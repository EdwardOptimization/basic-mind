from l1d_metrics import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#bbc8ce",
        "text.color": "#172e40",
        "axes.labelcolor": "#172e40",
        "axes.titleweight": "bold",
        "axes.titlesize": 13,
        "axes.titlepad": 12,
        "xtick.color": "#425565",
        "ytick.color": "#425565",
    }
)
names = ["StreamDNA", "StreamHand", "ReplayMetaDNA", "Online-Adam", "Frozen"]
colors = ["#00857c", "#3972c4", "#ac518e", "#da6a24", "#586273"]
fig = plt.figure(figsize=(16, 11), facecolor="#fcfdfc")
grid = fig.add_gridspec(
    3,
    4,
    height_ratios=[1.12, 1, 0.85],
    left=0.067,
    right=0.97,
    bottom=0.08,
    top=0.85,
    hspace=0.56,
    wspace=0.55,
)
fig.text(
    0.065,
    0.944,
    "Two front knees offline   /   No sustained gain in pursuit speed",
    fontsize=22,
    weight="bold",
)
fig.text(
    0.066,
    0.91,
    "L1d   •   Quad8-3D   /   50 continuous lifetimes   /   10 paired seeds   /   20 ms motor delay",
    fontsize=11,
)
fig.legend(
    handles=[Line2D([0], [0], c=c, lw=3, label=name) for c, name in zip(colors, names)],
    loc="upper right",
    bbox_to_anchor=(0.98, 0.93),
    frameon=False,
    ncol=5,
)
a = fig.add_subplot(grid[0, 0])
a.set_title("a   Selection on locks", loc="left")
b = pd.read_csv("results/breeding_curve.csv")
a.scatter(b.generation, b.fitness, s=35, color="#adbcc7")
y = b[b.selected == 1]
a.plot(y.generation, y.fitness, "o-", c=colors[0], lw=2)
a.set(
    xticks=range(4),
    xticklabels=range(1, 5),
    xlabel="Generation   /   16 breeding seeds",
    ylabel="Closure (m/s) + 0.2 × upright",
)
ax = fig.add_subplot(grid[0, 1:])
ax.set_title("b   Closure speed   /   5 s bins, mean ± SEM", loc="left")
ax.axhline(0, c="#92a0a8", lw=0.8)
for i, j, label, col in [
    (0, 30, "Healthy", "#ebf5f1"),
    (30, 60, "10× noise", "#f5eee4"),
    (60, 300, "Zero gear + damping 10", "#eef2f7"),
    (300, 330, "Restored", "#ebf5f1"),
]:
    ax.axvspan(i, j, color=col)
    ax.text((i + j) / 2, 620, label, ha="center", size=9)
ax.set(
    xlim=(0, 330),
    ylim=(-125, 680),
    xticks=[0, 30, 60, 120, 180, 240, 300, 330],
    xlabel="Time (s)",
    ylabel="mm/s",
)
traj = fig.add_subplot(grid[1, 0:2])
traj.set_title("c   Pursuit paths   /   seed 101, injury-relative origin", loc="left")
shift = fig.add_subplot(grid[1, 2:])
shift.set_title("Surviving joints   /   late minus early RMS torque", loc="left")
torque = pd.read_csv("results/torque.csv").set_index(["run", "window"])
for k, col in enumerate(colors):
    R = []
    delta = []
    for s in range(101, 111):
        with np.load(f"raw/{k}_{s}.npz") as z:
            R.append(z["r"][:, 0].reshape(-1, 250).mean(1))
            st = z["states"]
            pair = torque.loc[f"{k}_{s}"]
            delta.append(
                (pair.loc["late"] - pair.loc["early"]).values[[0, 2, 4, 5, 6, 7]]
            )
            if s == 101:
                xy = st[3000:15000, :2] - st[2999, :2]
                traj.plot(*xy.T, c=col, lw=1.4)
                traj.scatter(*xy[-1], c=col, s=25)
    mean = np.mean(R, 0)
    err = stats.sem(R, 0)
    t = np.arange(2.5, 330, 5)
    ax.step(t, mean, where="mid", color=col, lw=1.7)
    ax.fill_between(t, mean - err, mean + err, color=col, alpha=0.1, step="mid")
    shift.errorbar(
        np.arange(6) + (k - 2) * 0.13,
        np.mean(delta, 0),
        yerr=stats.sem(delta, 0),
        fmt="o",
        color=col,
        ms=5,
        capsize=2,
    )
traj.set(xlabel="x (m)", ylabel="y (m)")
traj.set_aspect("equal", adjustable="datalim")
shift.set(
    xticks=range(6),
    xticklabels=["Hip 0", "Hip 1", "Hip 2", "Knee 2", "Hip 3", "Knee 3"],
    ylabel="N·m   ± SEM",
)
shift.axhline(0, c="#92a0a8", lw=0.8)
c = pd.read_csv("results/contrasts.csv")
for i, (indices, title) in enumerate(
    [
        ([0, 3, 10, 12], "d   Late speed (mm/s)"),
        ([1, 4, 11, 13], "Late captures"),
        ([2, 5], "Learning climb (mm/s)"),
        ([6, 8, 7, 9], "Return vs Adam (mm/s)"),
    ]
):
    a = fig.add_subplot(grid[2, i])
    a.set_title(title, loc="left")
    a.axvline(0, color="#92a0a8", lw=1)
    for j, idx in enumerate(indices):
        row = c.iloc[idx]
        k = arms.index(row.A)
        label = ["DNA", "Hand", "Replay"][k]
        label += (
            (
                " − "
                + names[arms.index(row.B)].replace("Stream", "").replace("MetaDNA", "")
            )
            if i < 2
            else ("  late − early" if i == 2 else ("  5 s" if j < 2 else "  probe"))
        )
        a.plot([row.lo, row.hi], [j, j], lw=2, color=colors[k])
        a.scatter(row.effect, j, c=colors[k], s=40)
        a.text(0.02, j - 0.24, label, transform=a.get_yaxis_transform(), size=9)
    a.set(ylim=(len(indices) - 0.55, -0.7), yticks=[])
fig.text(
    0.067,
    0.023,
    "Paired mean differences and unadjusted 95% t intervals. Only the four return contrasts pass both tests after global Holm correction. Torque uses the actuator force and transmission moment at every physics step.",
    size=10,
)
fig.savefig("figures/l1d_structural_limb_loss.png", dpi=200)
