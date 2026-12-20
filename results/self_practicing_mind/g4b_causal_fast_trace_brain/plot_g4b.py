import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter1d
from analyze import *

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#b1bcca",
        "text.color": "#172941",
        "axes.labelcolor": "#172941",
        "xtick.color": "#526078",
        "ytick.color": "#526078",
    }
)
colors = ["#007b73", "#cb521d", "#5653b0", "#c18916", "#354761"]
labels = ["CausalFast", "PPOOnlyFast", "NoFastTrace", "RandomBrain", "Passive"]
fig = plt.figure(figsize=(16, 12), facecolor="#fafbfc")
grid = fig.add_gridspec(
    3,
    3,
    height_ratios=[1.24, 1, 1],
    left=0.066,
    right=0.975,
    bottom=0.078,
    top=0.855,
    hspace=0.57,
    wspace=0.22,
)
fig.text(
    0.065,
    0.949,
    "G4b    /    Neural fast traces under shuffled actuation",
    fontsize=24,
    weight="bold",
)
fig.text(
    0.066,
    0.918,
    "40 bodies  •  10 paired seeds  •  50 Hz  •  flip and half gain at 10 s",
    fontsize=12,
)
fig.legend(
    [Line2D([], [], lw=3, color=c) for c in colors],
    labels,
    ncol=5,
    loc="upper right",
    bbox_to_anchor=(0.98, 0.935),
    frameon=False,
)


def title(ax, text):
    ax.set_title(text, loc="left", pad=11, weight="bold", fontsize=12)


def light(ax):
    ax.grid(axis="y", alpha=0.19)


tr = pd.read_csv("results/train_curve.csv")
left = grid[0, 0].subgridspec(2, 1, hspace=0.58)
for j in range(2):
    ax = fig.add_subplot(left[j])
    light(ax)
    if not j:
        title(ax, "a    |    Self-supervision and PPO")
        y = tr[tr.phase == "A"].mse
        ax.set_ylabel("MSE  (ddq / 100)")
        ax.plot(y, color=colors[0])
        ax.set_xlabel("Phase A  •  update")
    else:
        for i in range(3):
            y = tr[(tr.phase == "B") & (tr.arm == ARMS[i])].reward
            ax.plot(
                np.arange(1, len(y) + 1) * 0.0096,
                gaussian_filter1d(y, 4),
                color=colors[i],
            )
        ax.set_xlabel("Phase B  •  PPO steps (millions)")
        ax.set_ylabel("Mean reward")
right = grid[0, 1:].subgridspec(2, 6, wspace=0.13, hspace=0.4)
for j, t in enumerate([3, 15]):
    for i in range(3):
        ax = fig.add_subplot(right[j, 2 * i : 2 * i + 2])
        with np.load(path(max(i - 1, 0), 8, 101)) as z:
            h = np.zeros((8, 8))
            for k, b in enumerate(z["port"]):
                h[list(z["enc"]).index(b), k] = z["sign"][k] * (
                    -0.5 if j and k == z["bad"] else 1
                )
            if i:
                h = z["H"][3 * j]
            lim = [1, 75, 75][i]
            ax.imshow(
                h,
                cmap="RdBu_r",
                vmin=-lim,
                vmax=lim,
                interpolation="nearest",
                aspect="auto",
            )
            ax.axvline(z["bad"], color="black", alpha=0.4, ls=":", lw=1.2)
            if i:
                col = int(z["bad"])
                row = list(z["enc"]).index(z["port"][col])
                ax.text(
                    col,
                    row,
                    f"{h[row, col]:+.1f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.84, pad=0.4),
                )
        ax.set_xticks([])
        ax.set_yticks([])
        if not i:
            ax.set_ylabel(f"{t} s      encoder")
        if not j:
            title(
                ax,
                [
                    "b    |    True signed wiring",
                    "CausalFast   /   H",
                    "PPOOnlyFast   /   H",
                ][i],
            )
        if j:
            ax.set_xlabel("Motor port")
fig.text(
    0.385,
    0.588,
    "Seed 101, 8 DOF    •    dotted = fault port    •    blue − / white 0 / red +    •    scales ±1 (truth), ±75 rad s⁻² (H)",
    fontsize=10,
)
names = ["In-range   /   6 + 8 DOF", "Alien   /   5 DOF", "Spider   /   10 DOF"]
df = pd.read_csv("results/per_seed.csv")
for k, ns in enumerate([[6, 8], [5], [10]]):
    ax = fig.add_subplot(grid[1, k])
    light(ax)
    title(ax, ("c    |    " if k == 0 else "") + names[k])
    for i in [3, 4, 2, 1, 0]:
        y = []
        for s in range(101, 111):
            for n in ns:
                with np.load(path(i, n, s)) as z:
                    y.append(z["score"])
        ax.plot(
            np.arange(1000) / 50,
            gaussian_filter1d(np.mean(y, axis=0), 6),
            color=colors[i],
            lw=2 if i == 0 else 1.45,
            ls="--" if i == 4 else "-",
        )
    ax.axvline(10, ls=":", color="k")
    ax.set(
        xlim=(0, 20),
        ylim=(0, 0.55),
        xlabel="Time (s)",
        xticks=[0, 4, 8, 10, 12, 16, 20],
    )
    if not k:
        ax.set_ylabel("Tracking score")
    ax = fig.add_subplot(grid[2, k])
    title(ax, ("d    |    " if k == 0 else "") + "Paired score difference")
    ax.axvline(0, color="#a7b0bb", lw=1)
    for j, phase in enumerate(["pre", "post"]):
        tab = df[df.suite == SUITES[k]].pivot(index="seed", columns="arm", values=phase)
        for i in range(1, 5):
            y = 4 - i + (0.14 if not j else -0.14)
            delta = tab[ARMS[0]] - tab[ARMS[i]]
            ax.errorbar(
                delta.mean(),
                y,
                xerr=stats.sem(delta) * stats.t.ppf(0.975, 9),
                fmt="o" if not j else "s",
                color=colors[i],
                mfc=colors[i] if not j else "white",
                capsize=3,
            )
    ax.set_yticks(range(4), labels=labels[:0:-1] if k == 0 else [""] * 4)
    ax.set_ylim(-0.5, 3.5)
    ax.set_xlim(-0.16, 0.16)
    ax.set_xticks([-0.15, -0.1, -0.05, 0, 0.05, 0.1, 0.15])
    ax.set_xlabel("CausalFast minus comparison arm")
fig.text(
    0.066,
    0.021,
    "c   Gaussian smoothing σ = 0.12 s.       d   Filled circles 4–10 s, open squares 12–20 s. Marginal 95% paired t intervals. RandomBrain is exploratory outside in-range pre-fault.",
)
fig.savefig("figures/g4b_causal_fast_trace_brain.png", dpi=200)
