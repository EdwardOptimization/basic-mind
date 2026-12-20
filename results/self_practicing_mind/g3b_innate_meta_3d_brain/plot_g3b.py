import os

os.environ["MPLCONFIGDIR"] = os.getcwd() + "/.mpl"
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import pandas as pd
from eval_g3b import *

colors = ["#006d77", "#d57827", "#9b76b5", "#527cad", "#535963"]
labels = ["InnateFast", "NoFastTrace", "RandomBrain", "Online-Scratch", "Passive"]
names = ["Held out 6 + 8", "Alien 5", "Spider 10"]
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#c8ced2",
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "text.color": "#192938",
        "axes.labelcolor": "#293947",
        "xtick.color": "#536372",
        "ytick.color": "#536372",
    }
)


def trace():
    rows = []
    for seed, n, i in tasks():
        if i:
            continue
        with np.load(path(seed, n, i)) as z:
            w = z["enc"][:, None] == z["port"][None, :]
            bad = int(z["bad"])
            for t in [499, 999]:
                f = z["F"][t, :, :, 0]
                signs = z["sign"].copy()
                if t == 999:
                    signs[bad] *= -1
                rows.append(
                    [
                        seed,
                        n,
                        t,
                        abs(f[w]).mean(),
                        abs(f[~w]).mean(),
                        np.mean(np.sign(f[w]) == (w * signs)[w]),
                        f[w[:, bad], bad].item(),
                        signs[bad],
                    ]
                )
    df = pd.DataFrame(
        rows, columns="seed dof tick on off sign_match fault_edge truth".split()
    )
    df.to_csv("results/trace.csv", index=False)
    print(df.groupby("tick").mean())
    print(
        "edge flips",
        np.mean(
            np.sign(df.fault_edge.values[::2]) != np.sign(df.fault_edge.values[1::2])
        ),
    )


def plot():
    tr = pd.read_csv("results/train_curve.csv")
    c = pd.read_csv("results/contrasts.csv")
    fig = plt.figure(figsize=(16, 12), facecolor="white")
    fig.text(
        0.055,
        0.954,
        "Can a frozen controller adapt to an unfamiliar body?",
        fontsize=22,
        weight="bold",
    )
    fig.text(
        0.055,
        0.923,
        "G3b   /   40 bodies   •   10 paired seeds   •   50 Hz   •   shuffled motor ports and independent polarity reversals",
        fontsize=12,
    )
    fig.legend(
        [Line2D([], [], color=color, lw=3) for color in colors],
        labels,
        loc="upper right",
        bbox_to_anchor=(0.96, 0.91),
        ncol=5,
        frameon=False,
    )
    grid = fig.add_gridspec(
        3,
        3,
        left=0.06,
        right=0.96,
        top=0.85,
        bottom=0.08,
        wspace=0.24,
        hspace=0.53,
        height_ratios=[0.95, 1, 1.12],
    )
    ax = fig.add_subplot(grid[0, 0])
    for i, key in enumerate(FILES[:2]):
        a = tr[tr.arm == key]
        ax.plot(a.steps / 1e6, a.mean_score, color=colors[i], alpha=0.2, lw=1)
        ax.plot(
            a.steps / 1e6,
            a.mean_score.rolling(8, min_periods=2).mean(),
            color=colors[i],
            lw=2,
        )
    ax.set(
        title="a    Offline PPO",
        xlabel="Training steps (millions)",
        ylabel="Mean training score",
    )
    ax.grid(axis="y", alpha=0.25)
    curves = {}
    for s, n, i in tasks():
        k = 0 if n in (6, 8) else 1 if n == 5 else 2
        with np.load(path(s, n, i)) as z:
            curves.setdefault((k, i), []).append(z["reward"].reshape(40, 25).mean(1))
    for k in range(3):
        ax = fig.add_subplot(grid[1, k])
        for i in reversed(range(5)):
            a = np.array(curves[k, i]).reshape(10, -1, 40).mean(1)
            ax.plot(
                np.arange(40) * 0.5 + 0.25,
                a.mean(0),
                color=colors[i],
                lw=1.9 if not i else 1.3,
                ls="--" if i in [1, 4] else "-",
            )
        ax.axvline(10, color="#a83243", ls=":", lw=1.6)
        ax.set(
            title=("b    " if k == 0 else "") + names[k],
            xlim=(0, 20),
            xticks=[0, 5, 10, 15, 20],
            xlabel="Seconds   /   fault at 10 s",
            ylim=(0, 1),
        )
        ax.grid(axis="y", alpha=0.2)
        if k == 0:
            ax.set_ylabel("Tracking score  /  0.5 s bins")
        ax = fig.add_subplot(grid[2, k])
        sub = c[c.suite == SUITES[k]].copy()
        sub["order"] = [
            ARMS.index(a) + 5 * (b == "post") for a, b in zip(sub.comparator, sub.phase)
        ]
        for y, (_, row) in enumerate(sub.sort_values("order").iterrows()):
            i = ARMS.index(row.comparator)
            ax.plot([row.low, row.high], [y, y], color=colors[i], lw=2)
            ax.plot(
                row.delta,
                y,
                "o" if row.phase == "pre" else "s",
                mec=colors[i],
                mfc=colors[i] if row.win else "white",
                ms=7,
            )
        ax.set_yticks(
            range(len(sub)),
            [
                ("4–10" if a == "pre" else "10–20")
                for a in sub.sort_values("order").phase
            ],
        )
        ax.invert_yaxis()
        ax.axvline(0, lw=1, color="#8796a1")
        ax.set(
            title=("d    " if k == 0 else "") + names[k],
            xlabel="InnateFast minus comparator",
        )
        ax.grid(axis="x", alpha=0.2)
    with np.load(path(101, 5, 0)) as z:
        axes = grid[0, 1:].subgridspec(1, 4, wspace=0.38)
        w = (z["enc"][:, None] == z["port"][None, :]) * z["sign"]
        bad = int(z["bad"])
        inj = w.copy()
        inj[:, bad] *= -0.5
        for k, (data, title) in enumerate(
            zip(
                [w, z["F"][499, :, :, 0], z["F"][999, :, :, 0], inj],
                ["c    Wiring", "Trace 9.98 s", "Trace 19.98 s", "After fault"],
            )
        ):
            ax = fig.add_subplot(axes[k])
            ax.imshow(data, cmap="RdBu_r", vmin=-1, vmax=1)
            ax.set(title=title, xticks=[], yticks=[])
            ax.add_patch(
                Rectangle((bad - 0.45, -0.45), 0.9, 4.9, fill=False, ec="#e3ab17", lw=2)
            )
            if not k:
                ax.set_ylabel("Encoders")
            ax.set_xlabel("Motor ports")
    fig.text(
        0.39,
        0.625,
        "Alien 5  /  seed 101   •   trace channel 0   •   blue −1, white 0, red +1   •   gold marks the faulted port",
        fontsize=10,
    )
    fig.text(
        0.06,
        0.022,
        "d    Paired means with unadjusted 95% t intervals. Row labels give seconds. Filled symbols denote wins after global Holm correction.",
        fontsize=11,
    )
    fig.savefig("figures/g3b_innate_meta_3d_brain.png", dpi=195)


if __name__ == "__main__":
    trace()
    plot()
