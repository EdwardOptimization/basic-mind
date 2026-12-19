import os
from pathlib import Path

os.environ["MPLCONFIGDIR"] = str(Path(".mpl").resolve())
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.ndimage import uniform_filter1d
from analysis import read, arms, np

C = ["#006c72", "#be4d29", "#6957a0", "#939da9"]
bg = ["#e4eef2", "#f8e2cd", "#daeade", "#e8def1"]
mpl.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#bbc2ce",
        "axes.titleweight": "bold",
        "axes.titlepad": 10,
        "text.color": "#162d40",
        "axes.labelcolor": "#344959",
        "xtick.color": "#465963",
        "ytick.color": "#465963",
        "lines.linewidth": 1.6,
    }
)
fig, axes = plt.subplots(5, 2, figsize=(16, 17))
fig.subplots_adjust(
    left=0.068, right=0.956, bottom=0.064, top=0.89, wspace=0.21, hspace=0.55
)
fig.text(0.068, 0.963, "M3    /    Lifelong motor memory", size=26, weight="bold")
fig.text(
    0.068,
    0.937,
    "MuJoCo 4.0.0     •     50 Hz     •     5 paired seeds × 12 bodies per task     •     traces show 200 ms moving means",
    size=12,
)


def shade(ax, L, seq):
    for j, r in enumerate(seq):
        ax.axvspan(j * L, (j + 1) * L, color=bg[r], alpha=0.46, lw=0)
    ax.set_xlim(0, L * len(seq))
    ax.set_xticks(np.arange(len(seq) + 1) * L)


def line(ax, x):
    for j in reversed(range(4)):
        ax.plot(
            np.arange(len(x)) / 50,
            uniform_filter1d(x[:, j], 10, mode="nearest"),
            color=C[j],
            label=arms[j],
            lw=1.9 if j == 0 else 1.2,
            ls=["-", "--", "-.", ":"][j],
        )


def load(task, name):
    records = [read(p) for p in sorted(Path("raw").glob(f"*_{task}_{name}.npz"))]
    v = {
        key: np.stack([r[3][key] for r in records]).mean((0, 4))
        for key in records[0][3]
    }
    K, A = [
        np.concatenate([r[j] for r in records], axis=2).reshape(-1, len(records) * 12)
        for j in (4, 5)
    ]
    return v, K, A


byteaxis = axes[3, 0].twinx()
for col, name in enumerate(["Snake6", "Quad8"]):
    v, K, A = load("A", name)
    for j, m in enumerate(["mse", "red"]):
        ax = axes[j, col]
        shade(ax, 3, [0, 1, 2, 0, 1, 2, 3])
        line(ax, v[m].reshape(-1, 4) * (100 if j else 1))
        ax.set_title(
            name
            + "    /    "
            + ("Tracking MSE   ·   rad²" if not j else "Nodes over threshold   ·   %"),
            loc="left",
        )
        if not j:
            for i, r in enumerate("0120123"):
                ax.text(
                    1.5 + i * 3,
                    0.94,
                    "R" + r,
                    ha="center",
                    va="top",
                    transform=ax.get_xaxis_transform(),
                    weight="bold",
                )
            ax.set_ylim(0, ax.get_ylim()[1] * 1.22)
        else:
            ax.set_xlabel("Lifetime   /   s")
    ax = axes[2, col]
    ax.set_title(name + "    /    Growing first vs return   ·   acute MSE", loc="left")
    for k, color in enumerate(["#c37134", "#3c895c"]):
        for j, ls in enumerate(["--", "-"]):
            y = v["mse"][1 + k + 3 * j, :50, 0]
            ax.plot(
                np.arange(1, 51) * 20,
                uniform_filter1d(y, 4),
                color=color,
                ls=ls,
                label="R" + str(k + 1) + (" return" if j else " first"),
            )
    ax.set_xlabel("Time after switch   /   ms")
    ax.legend(ncol=2, fontsize=8, frameon=False)
    ax = axes[3, 0]
    ax.step(
        np.arange(len(K)) / 50,
        K.mean(1),
        where="post",
        label=name,
        color=C[col],
        ls=["-", "--"][col],
    )
    byteaxis.step(
        np.arange(len(K)) / 50,
        (71608 + K.mean(1) * [9480, 12640][col]) / 1024,
        where="post",
        color=C[col],
        ls=":",
        lw=2,
    )
    if not col:
        ax = axes[3, 1]
        ax.set_title(
            "Snake6    /    Hidden regime (top) and active slot by body", loc="left"
        )
        ax.imshow(
            A.T,
            extent=(0, 21, 0, A.shape[1]),
            aspect="auto",
            interpolation="nearest",
            cmap=ListedColormap(
                ["#22344b", "#bbd1df", "#ea9c53", "#549879", "#976abe"]
            ),
            vmin=-1,
            vmax=3,
        )
        for j, r in enumerate("0120123"):
            ax.fill_between(
                [3 * j, 3 * j + 3], A.shape[1] + 1, A.shape[1] + 11, color=bg[int(r)]
            )
            ax.text(3 * j + 1.5, A.shape[1] + 6, "R" + r, ha="center", va="center")
        ax.set_ylim(0, A.shape[1] + 11)
        ax.set_xlabel(
            "s     /     navy Working    ·    blue 0    ·    orange 1    ·    green 2    ·    violet 3"
        )
ax = axes[3, 0]
ax.set_title("Permanent slots    /    mean K and payload", loc="left")
byteaxis.set_ylim(66, 112)
byteaxis.set_ylabel("Dotted   /   KiB")
ax.set_ylim(-0.12, 3.85)
ax.set_xlabel("Lifetime   /   s")
ax.set_yticks([0, 1, 2, 3])
ax.set_xlim(0, 21)
ax.legend(frameon=False, loc="upper left", ncol=2)

v, _, _ = load("B", "Snake6")
for j, m in enumerate(["speed", "red"]):
    ax = axes[4, j]
    shade(ax, 5, [0, 1, 0, 1])
    line(ax, v[m].reshape(-1, 4) * (100 if j else 1))
    ax.set_title(
        "B   /   Snake6    ·    "
        + ("Injured node over threshold   (%)" if j else "Forward speed   (mm/s)"),
        loc="left",
    )
    ax.set_xlabel(
        "Normal    /    Flip + ice    /    Normal    /    Flip + ice     •     s"
    )
    if not j:
        ax.axhline(0, color="#415472", lw=0.6)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(
    h[::-1],
    l[::-1],
    loc="upper right",
    bbox_to_anchor=(0.96, 0.979),
    ncol=4,
    frameon=False,
)
fig.text(
    0.067,
    0.017,
    "R0   Normal        R1   Two flips        R2   Ice + heavy + weak motors        R3   New flips + damped joint        |        Task B uses one flip + ice. Acute traces use 80 ms smoothing.",
    fontsize=10,
)
fig.savefig("figures/m3_muscle_memory_slots.png", dpi=210)
