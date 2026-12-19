import os
from pathlib import Path

os.environ["MPLCONFIGDIR"] = str(Path(".mpl").resolve())
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap
from analysis import *
from scipy.ndimage import uniform_filter1d

mpl.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": "#334657",
        "axes.titlecolor": "#122f43",
        "axes.edgecolor": "#99aabb",
        "xtick.color": "#476072",
        "ytick.color": "#476072",
    }
)
colors = ["#006f71", "#d46326", "#724da9", "#647b91"]
fig, ax = plt.subplots(
    7,
    2,
    figsize=(16, 21),
    gridspec_kw={"height_ratios": [1, 1, 0.91, 0.91, 0.97, 1.28, 1.05]},
)
fig.subplots_adjust(
    top=0.901, bottom=0.045, left=0.062, right=0.937, wspace=0.26, hspace=0.59
)
fig.text(
    0.061,
    0.968,
    "M3b    /    Kinematic recall across external worlds",
    fontsize=23,
    weight="bold",
    color="#122f43",
)
fig.text(
    0.061,
    0.946,
    "MuJoCo 4.0.0     •     5 paired seeds × 12 bodies     •     50 Hz     •     11-channel prediction error     •     No measured torque in deployment",
    fontsize=12,
    color="#476072",
)
fig.legend(
    [Line2D([], [], lw=2.6, color=c) for c in colors],
    arms,
    ncol=4,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.942),
    frameon=False,
)
time = np.arange(1260) / 50


def phases(a):
    for i, p in enumerate(["Normal", "Heavy", "Ice", "Normal", "Heavy", "Ice", "Flip"]):
        a.axvspan(
            i * 3.6,
            (i + 1) * 3.6,
            color={
                "Normal": "#eef2f4",
                "Heavy": "#fff0dc",
                "Ice": "#e2f4fc",
                "Flip": "#fae5eb",
            }[p],
            zorder=-3,
        )
    a.set_xticks(
        np.arange(7) * 3.6 + 1.8,
        ["1  R0", "2  R1", "3  R2", "4  R0", "5  R1", "6  R2", "7  R3"],
    )
    a.set_xlim(0, 25.2)


def line(a, x, y, c, ls="-", sm=9):
    z = uniform_filter1d(y, sm, axis=1)
    m = z.mean(0)
    e = z.std(0, ddof=1) / np.sqrt(5)
    a.fill_between(x, m - e, m + e, color=c, alpha=0.10, lw=0)
    a.plot(x, m, ls, color=c, lw=1.6)


for col, name in enumerate(names):
    data = [read(name, s) for s in range(31, 36)]

    def pack(k):
        return np.stack([r[k] for r in data])

    sq = np.sqrt(pack("sq").reshape(5, 1260, 4, 12).mean(3))
    mse = pack("mse").reshape(5, 1260, 4, 12).mean(3)
    titles = [
        "One-step prediction",
        "Closed-loop tracking",
        "Heavy payload   /   acute prediction",
        "Ice   /   acute prediction",
        "Permanent slots & memory budget",
        "Hidden regime and slot used for action",
        "Polarity flip   /   tracking recovery",
    ]
    for j, title in enumerate(titles):
        a = ax[j, col]
        a.set_title(
            chr(65 + 2 * j + col) + "    " + name + "    ·    " + title,
            loc="left",
            fontsize=12,
            weight="bold",
            pad=9,
        )
        if j != 5:
            a.grid(axis="y", alpha=0.20)
        if j in [0, 1, 4]:
            phases(a)
    for j, y in enumerate([sq, mse]):
        a = ax[j, col]
        for k in reversed(range(4)):
            line(a, time, y[:, :, k], colors[k])
        a.set_ylabel(["NRMSE", "MSE (rad²)"][j])
    for j in [2, 3]:
        a = ax[j, col]
        for k in [2, 0]:
            for p, ls in [(j - 1, "--"), (j + 2, "-")]:
                line(a, time[:50], sq[:, 180 * p : 180 * p + 50, k], colors[k], ls, 5)
        a.set_ylabel("NRMSE")
        a.set_xlabel(
            "Seconds from switch     /     dashed first exposure, solid return"
        )
        a.set_xlim(0, 1)
    a = ax[4, col]
    k = pack("K")[:, :, :12].mean(2)
    line(a, time, k, colors[0], sm=1)
    a.set_ylim(0, max(4, k.max() + 0.35))
    a.set_ylabel("K excluding prior")
    n = int(name[-1])

    def size(x, n=n):
        return (71608 + (1 + x) * n * 1580 + 40 * (1 + x) + 720 * (7 + x) + 8) / 1024

    sec = a.secondary_yaxis(
        "right",
        functions=(size, lambda y, size=size: (y - size(0)) / (size(1) - size(0))),
    )
    sec.set_ylabel("KiB")
    a = ax[5, col]
    active = pack("active")[:, :, :12].transpose(0, 2, 1).reshape(60, -1)
    # color by phase of creation to align independently numbered slots
    K = pack("K")[:, :, :12].transpose(0, 2, 1).reshape(60, -1)
    mat = np.where(active < 0, 0, 1)
    for h in range(7):
        lo = K[:, 180 * h - 1, None] if h else 0
        mat[(active > lo) & (active <= K[:, 180 * h + 179, None])] = [
            2,
            3,
            4,
            5,
            5,
            5,
            6,
        ][h]
    world = np.repeat([2, 3, 4, 2, 3, 4, 6], 180)
    pal = ["#f4f5f7", "#9cabb8", "#377e69", "#efaa45", "#428ccc", "#8152a5", "#c53354"]
    a.imshow(
        np.vstack([np.tile(world, (6, 1)), mat]),
        aspect="auto",
        cmap=ListedColormap(pal),
        vmin=0,
        vmax=6,
        interpolation="nearest",
    )
    for y in range(6, 66, 12):
        a.axhline(y - 0.5, color="white", lw=1)
    a.set_yticks([2, 11, 23, 35, 47, 59], ["World", "31", "32", "33", "34", "35"])
    a.set_xticks(
        90 + np.arange(7) * 180,
        ["Normal", "Heavy", "Ice", "Normal", "Heavy", "Ice", "Flip"],
    )
    a.legend(
        [Line2D([], [], color=c, lw=6) for c in pal],
        ["Work", "Prior", "P1", "P2", "P3", "P4–6", "P7"],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=7,
        handlelength=1,
        frameon=False,
        fontsize=9,
    )
    a = ax[6, col]
    a.axvspan(2.6, 3.6, color="#ecf1f5")
    for k in reversed(range(4)):
        line(a, time[:180], mse[:, 1080:, k], colors[k])
    a.set_ylabel("MSE (rad²)")
    a.set_xlabel("Seconds after flip     /     shaded final second")
    a.set_xlim(0, 3.6)
fig.text(
    0.062,
    0.012,
    "Mean ± 1 seed SE   •   9-frame moving average (acute 5, K unsmoothed)   •   Each phase lasts 3.6 s   •   Heatmap rows group 12 bodies per seed, colored by slot birth phase",
    color="#476072",
)
fig.savefig("figures/m3b_pure_world_slots.png", dpi=200)
