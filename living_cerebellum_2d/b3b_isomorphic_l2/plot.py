import os
from pathlib import Path

os.environ["MPLCONFIGDIR"] = str(Path("figures/.mpl").resolve())
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as lines
from analysis import *
from matplotlib.ticker import MaxNLocator

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelcolor": "#33445c",
        "text.color": "#142b43",
        "xtick.color": "#41556c",
        "ytick.color": "#41556c",
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.titlepad": 11,
    }
)
colors = ["#8570b9", "#367ab8", "#da882e", "#017f76", "#bd4364", "#50637b", "#aaadae"]
labels = [
    "Static NoZ",
    "Single L1",
    "No interrupt",
    "Full",
    "Frozen",
    "Reflex PD",
    "Babble",
]


def decorate(ax, title):
    ax.set_title(title, fontsize=12)
    ax.grid(axis="y", color="#dae2e9", lw=0.7)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.axhline(0, color="#adb9c6", lw=0.85, zorder=0)


def draw():
    fig = plt.figure(figsize=(17, 19), facecolor="#f9fbfd")
    gs = fig.add_gridspec(
        5,
        6,
        left=0.055,
        right=0.974,
        top=0.861,
        bottom=0.065,
        hspace=0.49,
        wspace=0.69,
        height_ratios=[1.1, 1, 1, 1, 1],
    )
    fig.text(
        0.055,
        0.955,
        "B3b    /    Predictive gait control under injury",
        fontsize=23,
        weight="bold",
    )
    fig.text(
        0.056,
        0.926,
        "Living Cerebellum     •     5 paired seeds     /     24 bodies per size and seed     /     20 ms per tick     /     positive displacement = forward",
        fontsize=12,
    )
    order = [3, 1, 6, 5, 0, 2, 4]
    handles = [
        lines.Line2D([0], [0], color=colors[j], lw=3, label=labels[j]) for j in order
    ]
    fig.legend(
        handles=handles,
        ncol=7,
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0.05, 0.918),
        fontsize=11,
    )
    size = pd.read_csv(out / "by_size.csv")
    c = pd.read_csv(out / "curves.csv")
    for k, (metric, title, scale) in enumerate(
        [
            ("vx", "A     Forward velocity  /  mm s⁻¹", 1000),
            ("red", "B     All-node red lines  /  %", 100),
        ]
    ):
        ax = fig.add_subplot(gs[0, k * 3 : k * 3 + 3])
        decorate(ax, title)
        ns = [3, 4, 6, 8, 10, 5, 7]
        for u, j in enumerate(order[:-1]):
            d = size[(size.arm == arms[j]) & size.suite.isin(list(suites)[:3])].groupby(
                "n"
            )[metric]
            x = np.arange(7) + (u - 2.5) * 0.136
            ax.errorbar(
                x,
                d.mean().loc[ns] * scale,
                yerr=d.sem().loc[ns] * 2.776445 * scale,
                fmt="o",
                ms=5.2,
                color=colors[j],
                lw=1.15,
                capsize=1.7,
            )
        ax.set_xticks(range(7), ["N3", "N4", "N6", "N8", "N10", "Y5", "Tree7"])
        ax.axvspan(1.5, 4.5, color="#f1f5f8", zorder=-2)

    def panel(row, col, s, m, indices, title, scale=1):
        ax = fig.add_subplot(gs[row, col * 2 : col * 2 + 2])
        decorate(ax, title)
        ax.axvspan(8.4, 12, color="#e6f3f2", zorder=-1)
        ax.axvline(6, color="#8a4656", ls="--", lw=1.2)
        ax.set_xlim(0, 12)
        ax.set_xticks([0, 3, 6, 8.4, 12], ["0", "3", "6", "8.4", "12 s"])
        for j in indices:
            subset = c[(c.suite == s) & (c.arm == arms[j])]
            y = subset[m] * scale
            x = (subset.tick + 1) / 50
            if m == "alarm":
                y = y.cumsum()
            if m in ["vx", "red", "hit_red"]:
                ax.plot(x, y, lw=0.6, color=colors[j], alpha=0.18)
                y = y.rolling(20, min_periods=1).mean()
            ax.plot(x, y, lw=2.2 if j == 3 else 1.65, color=colors[j])
        if m == "gate":
            ax.plot(
                x, subset.healthy_gate, ls="--", color=colors[3], label="Full healthy"
            )
            ax.legend(frameon=False, fontsize=9, loc="lower left")
        ax.autoscale(axis="y")
        if m == "gate":
            ax.set_ylim(0.97, 1.002)

    for row, s in enumerate(list(suites)[3:], 1):
        refs = [4, 0 if row == 1 else 2, 3]
        for col, (m, title, f) in enumerate(
            [
                ("x", "COM travel  /  mm", 1000),
                ("vx", "Velocity  /  mm s⁻¹", 1000),
                (
                    "red" if row == 1 else "hit_red",
                    "All red  /  %" if row == 1 else "Hit red  /  %",
                    100,
                ),
            ]
        ):
            panel(
                row,
                col,
                s,
                m,
                refs,
                chr(67 + (row - 1) * 3 + col)
                + "     "
                + ("Flip" if row == 1 else "Lock")
                + "   ·   "
                + title,
                f,
            )
    panel(3, 0, "JointLock", "alarm", [4, 2, 3], "I     Lock   ·   interrupts per body")
    panel(3, 1, "JointLock", "gate", [4, 2, 3], "J     Lock   ·   hit amplitude gate")
    panel(3, 2, "PolarityFlip", "alpha", [4, 2, 3], "K     Flip   ·   hit gain α")
    for k, (metric, title, factor) in enumerate(
        [
            ("hit_alarm", "L     Full   ·   alarms per node", 1),
            ("v_error", "M     L2 velocity MAE  /  mm s⁻¹", 1000),
            ("r_error", "N     L2 red MAE  /  pp", 100),
        ]
    ):
        ax = fig.add_subplot(gs[4, 2 * k : 2 * k + 2])
        decorate(ax, title)
        for suite, color in zip(list(suites)[3:], ["#3b6294", "#a15a2b"]):
            d = c[(c.suite == suite) & (c.arm == arms[3])]
            label = suite.replace("Polarity", "").replace("Joint", "")
            if k:
                d = d[d["update"] > 0]
                ax.plot(
                    (d.tick + 1) / 50,
                    d[metric] * factor,
                    "o-",
                    ms=4,
                    color=color,
                    label=label,
                )
            else:
                ax.plot(
                    (d.tick + 1) / 50,
                    d.hit_alarm.cumsum(),
                    color=color,
                    label=label + " hit",
                )
                ax.plot(
                    (d.tick + 1) / 50,
                    d.healthy_alarm.cumsum(),
                    ls="--",
                    color=color,
                    label=label + " healthy",
                )
        ax.axvline(6, ls="--", color="#8a4656")
        ax.set_xticks([0, 3, 6, 9, 12], ["0", "3", "6", "9", "12 s"])
        ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.text(
        0.055,
        0.023,
        "A–B   Final 6 s, means and pointwise 95% seed intervals.     C–K   Dashed line = injury. Shading = scoring. Faint traces = raw ticks, bold velocity and red = trailing 0.4 s.",
        fontsize=10.5,
    )
    fig.savefig("figures/b3b_isomorphic_l2.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    draw()
