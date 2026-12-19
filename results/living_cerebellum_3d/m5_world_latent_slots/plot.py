import os
from pathlib import Path

os.environ["MPLCONFIGDIR"] = str(Path(".mpl").resolve())
from analysis import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d
from matplotlib.lines import Line2D

C = ["#006c68", "#dc5626", "#8253a6", "#64748b"]
W = ["#188985", "#b4471b", "#367fc5", "#912479"]
labels = ["Normal", "Heavy", "Ice", "Heavy Ice"]


def main():
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
        }
    )
    fig, axs = plt.subplots(6, 2, figsize=(16, 21))
    fig.subplots_adjust(
        top=0.91, hspace=0.54, wspace=0.23, bottom=0.055, left=0.068, right=0.94
    )
    fig.text(
        0.068,
        0.967,
        "M5   /   World codes under repeated physical shifts",
        fontsize=23,
        weight="bold",
    )
    fig.text(
        0.068,
        0.944,
        "5 independent seeds  ×  12 bodies per morphology    •    50 Hz    •    16 B per stored code    •    F and W overlap by design",
        fontsize=12,
    )
    fig.legend(
        [Line2D([], [], color=c, ls=l, lw=2) for c, l in zip(C, ["-", "-", "--", ":"])],
        arms,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.939),
        frameon=False,
    )
    trace = []
    growth = []
    maps = []
    for col, n in enumerate(names):
        curves = []
        Ks = []
        acts = []
        for seed in seeds:
            f = dict(np.load(f"raw/{seed}_{n}.npz"))
            curves.append(series(f, np.load(f"raw/{seed}_{n}_five.npy")).mean(2))
            Ks.append(f["state"][:, :12, 8].mean(1))
            act = np.vstack([np.full((1, 12), -1), f["state"][:-1, :12, 9]])
            acts.append([(act == k).mean(1) for k in range(-1, 5)])
            if seed == 31:
                x = latent(f)[0][1].reshape(-1, 4)
                center = x.mean(0)
                x -= center
                xy = x @ np.linalg.svd(x, full_matrices=False)[2][:2].T
                ax = axs[4, col]
                for j, idx in enumerate([[0, 3], [1, 4], [2, 5], [6]]):
                    v = xy.reshape(7, 12, 2)[idx].reshape(-1, 2)
                    ax.scatter(
                        *v.T,
                        color=W[j],
                        label=labels[j],
                        s=35,
                        alpha=0.8,
                        marker="os^D"[j],
                    )
                ax.set(
                    title=n + "   /   deployed z · seed 31 · last 50 steps",
                    xlabel="PC 1",
                    ylabel="PC 2",
                )
                slot_ax = axs[5, col]
                state = f["state"][:, :12]
                times, bodies = np.where(np.diff(state[:, :, 8], axis=0, prepend=0) > 0)
                slot_ids = state[times, bodies, 8].astype(int) - 1
                codes = state[times, bodies, 10:30].reshape(-1, 5, 4)[
                    np.arange(len(times)), slot_ids
                ]
                coords = (codes - center) @ np.linalg.svd(x, full_matrices=False)[2][
                    :2
                ].T
                born = np.array([0, 1, 2, 0, 1, 2, 3])[times // 180]
                for j in range(4):
                    slot_ax.scatter(
                        *coords[born == j].T,
                        color=W[j],
                        s=46,
                        alpha=0.8,
                        marker="os^D"[j],
                    )
                slot_ax.set(
                    title=n
                    + f"   /   permanent codes by world at write · seed 31 · n={len(times)}",
                    xlabel="PC 1",
                    ylabel="PC 2",
                )
        data = np.mean(curves, 0)
        trace.append(data)
        growth.append(Ks)
        maps.append(acts)
        for r, m in enumerate([0, 2]):
            ax = axs[r, col]
            for i in [3, 1, 2, 0]:
                y = uniform_filter1d(data[:, i, m].reshape(7, 180), 9, axis=1).flatten()
                ax.plot(
                    np.arange(1260) / 50,
                    y ** (0.5 if r == 0 else 1),
                    color=C[i],
                    lw=1.5,
                    ls=["-", "-", "--", ":"][i],
                )
            ax.set_title(n + ["   /   one-step NRMSE", "   /   tracking MSE (rad²)"][r])
    for col, (first, repeat) in enumerate([(1, 4), (2, 5)]):
        ax = axs[2, col]
        for i in [3, 1, 2, 0]:
            for j in [first, repeat]:
                y = (
                    np.mean(trace, 0)[j * 180 : j * 180 + 50, i, 0]
                    .reshape(10, 5)
                    .mean(1)
                    ** 0.5
                )
                ax.plot(
                    np.arange(10) * 0.1 + 0.05,
                    y,
                    color=C[i],
                    ls=["-", "-", "--", ":"][i],
                    alpha=0.32 if j == first else 1,
                    marker="." if j == repeat else None,
                )
        ax.set(
            title=labels[col + 1] + "   /   first (pale) vs return (dots) · pooled",
            xlabel="Time since switch (s)",
            ylabel="One-step NRMSE",
        )
    a, b = axs[3]
    for v, n, c in zip(growth, names, C):
        a.plot(np.arange(1260) / 50, np.mean(v, 0), label=n, color=c, lw=2)
    a.legend(frameon=False, loc="lower right")
    a.set(
        title="Permanent codes   /   mean count and payload",
        ylabel="Slots",
        ylim=(0, 5.2),
    )
    a.secondary_yaxis(
        "right", functions=(lambda x: x * 16, lambda x: x / 16)
    ).set_ylabel("Bytes")
    image = b.imshow(
        np.mean(maps, (0, 1)),
        aspect="auto",
        extent=[0, 25.2, 5.5, -0.5],
        cmap="magma",
        vmin=0,
        vmax=1,
    )
    b.set_yticks(range(6), ["Work", "1", "2", "3", "4", "5"])
    b.set_title("Active source   /   share of bodies · pooled")
    fig.colorbar(image, ax=b, pad=0.015)
    for ax in [*axs[:2].flat, a, b]:
        for i, j in enumerate([0, 1, 2, 0, 1, 2, 3]):
            if ax != b:
                ax.axvspan(i * 3.6, (i + 1) * 3.6, color=W[j], alpha=0.065)
            ax.axvline(i * 3.6, color="grey", lw=0.6)
        ax.set_xticks(np.arange(7) * 3.6 + 1.8, ["N", "H", "I", "N", "H", "I", "HI"])
        ax.set(xlim=(0, 25.2), xlabel="World sequence  ·  3.6 s per phase")
    fig.legend(
        *axs[4, 0].get_legend_handles_labels(),
        loc="lower center",
        ncol=4,
        frameon=False,
    )
    fig.savefig("figures/m5_world_latent_slots.png", dpi=190)


if __name__ == "__main__":
    main()
