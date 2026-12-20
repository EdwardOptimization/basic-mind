import os

os.environ["MPLCONFIGDIR"] = os.path.abspath("cache")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from analyze import *


def plot():
    colors = ["#006b67", "#de6730", "#5269a1", "#995887", "#687479"]
    names = ["FullCausal", "JointOnly", "NoFastTrace", "RandomBrain", "Passive"]
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#acb5bf",
            "font.size": 10,
            "axes.titleweight": "bold",
            "text.color": "#173148",
        }
    )
    fig = plt.figure(figsize=(16, 13))
    grid = fig.add_gridspec(
        4,
        3,
        left=0.095,
        right=0.97,
        top=0.89,
        bottom=0.06,
        hspace=0.58,
        wspace=0.31,
        height_ratios=[1, 1, 1, 1.38],
    )
    fig.text(
        0.06,
        0.959,
        "G4c   /   Joint and torso fast traces under blind wiring",
        size=21,
        weight="bold",
    )
    fig.legend(
        [Line2D([], [], color=c, lw=3) for c in colors],
        names,
        ncol=5,
        loc="upper left",
        bbox_to_anchor=(0.055, 0.947),
        frameon=False,
    )
    train = pd.read_csv("results/train_curve.csv")
    for k, (label, col) in enumerate(
        zip(
            [
                "A    Joint prediction   ·   MSE",
                "Torso prediction   ·   MSE",
                "PPO   ·   mean reward",
            ],
            ["joint", "body", "reward"],
        )
    ):
        ax = fig.add_subplot(grid[0, k])
        for i in range(3):
            df = train[
                (train.arm == ARMS[i])
                & (train.phase == ("B" if k == 2 else "validation"))
            ]
            ax.plot(df.iteration, df[col], color=colors[i], lw=2, ls="--" if i else "-")
        ax.set_title(label, loc="left")
        ax.set_xlabel("Iteration")
        ax.grid(axis="y", alpha=0.2)
    z = dict(np.load(path(0, 8, 101)))
    bad = int(z["bad"])
    mounts = model(800101, 8).body_pos[2::2, :2]
    sides = ["FLBR"[int(np.round(np.arctan2(y, x) * 2 / np.pi)) % 4] for x, y in mounts]
    labels = [
        (str(i) if i != bad else f"[{i}]") + "\n" + sides[j // 2]
        for i, j in enumerate(z["port"])
    ]
    for k, tick in enumerate([0, 1, 3]):
        axes = grid[1, k].subgridspec(1, 2, wspace=0.48)
        for j, key in enumerate(["H", "Hbody"]):
            ax = fig.add_subplot(axes[0, j])
            h = z[key][tick]
            vmax = abs(z[key]).max()
            ax.imshow(h, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
            ax.set_xticks(
                range(8),
                labels,
                fontsize=8,
            )
            ax.set_yticks(
                range(len(h)),
                ["ωx", "ωy", "ωz", "vx", "vy", "vz"] if j else range(8),
                fontsize=8,
            )
            ax.set_title(
                ("B    " if not k and not j else "")
                + f"{TICKS[tick] / 50:g}s   "
                + ("joint" if not j else "torso"),
                loc="left",
            )
    fig.text(
        0.06,
        0.497,
        "Seed 101   /   8 DOF    ·    Ports with F,L,B,R mount directions. Brackets mark fault. Blue = negative, red = positive. Shared scale across time per trace.",
        size=10,
    )
    c = pd.read_csv("results/contrasts.csv")
    for k, ns in enumerate([[6, 8], [5], [10]]):
        ax = fig.add_subplot(grid[2, k])
        ax.set_title(("C    " if not k else "") + SUITES[k], loc="left")
        for i in reversed(range(5)):
            y = np.mean(
                [
                    np.load(path(i, n, s))["score"]
                    for n in ns
                    for s in locked()["seeds"]
                ],
                0,
            )
            ax.plot(
                np.arange(40) * 0.5 + 0.25,
                y.reshape(40, 25).mean(1),
                color=colors[i],
                lw=2 if i == 0 else 1.2,
            )
        ax.axvline(10, ls=":", color="k")
        ax.set(xlim=(0, 20), ylim=(0, 0.65), xlabel="Time (s)", ylabel="Tracking")
        ax = fig.add_subplot(grid[3, k])
        ax.axvline(0, color="#acb5bf")
        labels = []
        for y, r in enumerate(c[c.suite == SUITES[k]].itertuples()):
            i = ARMS.index(r.baseline)
            labels.append(r.window + "  " + names[i])
            ax.plot([r.lo, r.hi], [y, y], color=colors[i], lw=2)
            ax.plot(
                r.effect,
                y,
                "o",
                mec=colors[i],
                mfc=colors[i] if r.win else "white",
                ms=7,
            )
        ax.set_yticks(range(len(labels)), labels, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(min(-0.02, c.lo.min() - 0.01), c.hi.max() + 0.01)
        ax.set_title(("D    " if not k else "") + "FullCausal − baseline", loc="left")
        ax.set_xlabel("Paired difference   ·   95% CI")
    fig.text(
        0.06,
        0.012,
        "Pre 4–10 s    /    Post 12–20 s    ·    n = 10 paired seeds    ·    Filled markers pass both Holm tests. Intervals are unadjusted.",
    )
    fig.savefig("figures/g4c_body_causal_fast_trace.png", dpi=190)


if __name__ == "__main__":
    plot()
