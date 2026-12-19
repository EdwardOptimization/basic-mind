import os
from pathlib import Path

os.environ["MPLCONFIGDIR"] = str(Path(".mpl").resolve())
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from analysis import *

palette = ["#087d73", "#7257bc", "#d6722b", "#98a4b1", "#bf4363"]
mpl.rcParams.update(
    {
        "font.size": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#ccd3dc",
        "text.color": "#18354a",
        "axes.labelcolor": "#394c61",
        "xtick.color": "#455b70",
        "ytick.color": "#455b70",
    }
)


def plot():
    fig, axes = plt.subplots(5, 2, figsize=(14, 18))
    fig.subplots_adjust(
        left=0.075, bottom=0.045, right=0.98, top=0.9, hspace=0.56, wspace=0.22
    )
    fig.text(
        0.075,
        0.965,
        "B7    /    Graph oscillators in branched bodies",
        fontsize=22,
        weight="bold",
    )
    fig.text(
        0.075,
        0.943,
        "Frozen SymNorm-Chain   •   5 paired seeds × 24 bodies   •   mean across seeds   •   error bars show unadjusted 95% t intervals",
        fontsize=11,
    )
    fig.legend(
        [Line2D([], [], color=c, lw=3) for c in palette],
        arms,
        loc="upper left",
        bbox_to_anchor=(0.066, 0.937),
        ncol=5,
        frameon=False,
    )
    for ax in axes.flat:
        ax.grid(axis="y", color="#e7ebf0")
        ax.set_axisbelow(True)
    tab = pd.read_csv("results/per_seed.csv")
    cur = pd.read_csv("results/curves.csv")
    for j, (key, title, ylabel) in enumerate(
        [
            ("v", "A    Forward speed  /  last 6 s", "mm/s"),
            ("red", "B    Reflex red line  /  last 6 s", "node-steps (%)"),
        ]
    ):
        ax = axes[0, j]
        for k, arm in enumerate(arms[:4]):
            x = np.array(
                [
                    tab[(tab.arm == arm) & (tab.label == label)][key]
                    for label in labels[:5]
                ]
            ) * (100 if j else 1)
            ax.bar(
                np.arange(5) + 0.19 * (k - 1.5),
                x.mean(1),
                0.175,
                color=palette[k],
                yerr=x.std(1, ddof=1) * 2.776445 / np.sqrt(5),
                error_kw=dict(ecolor="#263b50", capsize=2, lw=1),
            )
        ax.set_xticks(range(5), labels[:5])
        ax.set(title=title, ylabel=ylabel)
        ax.axhline(0, color="#526277", lw=0.7)
    for row, label in enumerate(labels[3:], 1):
        ax, bx = axes[row]
        inj = row >= 3
        x = np.arange(1, 1001) * 0.02
        for k in reversed(range(5 if inj else 4)):
            df = cur[(cur.arm == arms[k]) & (cur.label == label)]
            y = df.v.rolling(50).mean() if inj else df.x
            ax.plot(x, y, color=palette[k], lw=2 if not k else 1.35)
            if inj:
                if k != 2:
                    bx.step(
                        x,
                        df.a_hit,
                        color=palette[k],
                        lw=2 if not k else 1.45,
                        where="pre",
                    )
        ax.set(
            title=f"{chr(65 + 2 * row)}    {label}  /  "
            + ("trailing 1 s speed" if inj else "displacement"),
            ylabel="mm/s" if inj else "mm",
            xlabel="time (s)",
            xlim=(0, 20),
        )
        ax.axvspan(15 if inj else 14, 20, color="#e9f6f5", zorder=-2)
        if inj:
            bx.set(
                title=f"{chr(66 + 2 * row)}    {label}  /  locked node amplitude",
                ylabel="rad",
                xlabel="time (s)",
                xlim=(0, 20),
            )
            for a in [ax, bx]:
                a.axvline(10, color="#902d48", ls="--", lw=1)
        else:
            sub = [2, 3, 4, 5] if row == 1 else [3, 4, 5, 6]
            for k in range(2):
                phase = np.concatenate(
                    [
                        np.load(f"raw/{s}_{label}.npz")["phase"][700:, k][
                            :, :, sub
                        ].astype(float)
                        for s in seeds
                    ],
                    axis=1,
                )
                spread = (1 - abs(np.exp(1j * phase).mean(2))).mean(0)
                bx.hist(
                    spread,
                    np.linspace(0, 1, 21),
                    color=palette[k],
                    alpha=0.78,
                    label=f"{arms[k]}   {spread.mean():.3f}",
                )
            bx.set(
                title=f"{chr(66 + 2 * row)}    {label}  /  same-level phase dispersion",
                ylabel="bodies",
                xlabel="mean circular variance over last 6 s",
                xlim=(0, 1),
            )
            bx.legend(frameon=False)
    fig.savefig("figures/b7_graph_cpg_l2.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot()
