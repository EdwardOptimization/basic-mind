import os

os.environ["MPLCONFIGDIR"] = os.path.abspath(".mpl")
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from analysis import *

colors = ["#73808b", "#0067a3", "#00a69b", "#ad84bf", "#d05031", "#e79919"]
labels = [
    "PD",
    "Direct ReID",
    "ReID + slots",
    "Frozen MPC",
    "Causal MPC",
    "Causal + slots",
]


def draw():
    df = pd.read_csv("results/per_seed.csv").query("body=='All'")
    cc = pd.read_csv("results/contrasts.csv").query("body=='All' and task==1")
    curves = np.load("results/curves.npz")
    mpl.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#bcc7d1",
            "text.color": "#142e42",
            "axes.titleweight": "bold",
        }
    )
    f, axes = plt.subplots(
        7,
        3,
        figsize=(16, 20),
        gridspec_kw=dict(height_ratios=[1.15, 1, 1, 1, 1.4, 1, 1]),
    )
    f.subplots_adjust(
        top=0.905, bottom=0.045, left=0.075, right=0.98, hspace=0.56, wspace=0.24
    )
    f.suptitle(
        "M9   /   Actuator faults under three sensing conditions",
        y=0.987,
        fontsize=23,
        fontweight="bold",
    )
    f.legend(
        [Line2D([], [], color=c, lw=4) for c in colors],
        [f"C{i + 1}  {l}" for i, l in enumerate(labels)],
        ncol=6,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        frameon=False,
    )
    for j, title in enumerate(
        [
            "A1    Ideal torque",
            "A2    Noisy delayed current",
            "A3    No torque + action lag",
        ]
    ):
        a = j + 1
        ax = axes[:, j]
        ax[0].set_title(title, fontsize=15, pad=18)
        for k in range(2):
            q = ax[k]
            for i in [4, 12]:
                q.axvspan(i, i + 4, color="#fae7db")
            z = np.concatenate([curves[f"1_{a}_{g}"][k] for g in (1, 4)], -1)
            for h, y in enumerate(z.T):
                q.plot(
                    np.arange(80) * 0.2 + 0.09,
                    y.reshape(80, 10).mean(1) * (100 if k else 1),
                    lw=1.65,
                    color=colors[h],
                )
            q.set_xticks([0, 4, 8, 12, 16])
            q.set_xlim(0, 16)
            if k == 0:
                for h in range(4):
                    q.text(
                        (h + 0.5) / 4,
                        0.94,
                        "P" + str(h + 1),
                        ha="center",
                        va="top",
                        transform=q.transAxes,
                    )
            else:
                q.set_xlabel("Time (s)")
        for k, m, task in [
            (2, "heal", 1),
            (3, "acute", 1),
            (5, "P2_speed", 2),
            (6, "P4_inv", 2),
        ]:
            q = ax[k]
            for h, color in enumerate(colors):
                v = df[(df.a == a) & (df.task == task) & (df.c == h + 1)][m].values * (
                    100 if k == 6 else 1
                )
                q.bar(h, v.mean(), color=color, alpha=0.72, width=0.67)
                q.scatter(
                    h + np.linspace(-0.22, 0.22, 20),
                    v,
                    s=9,
                    c="#132a3e",
                    alpha=0.55,
                    edgecolors="none",
                )
            q.axhline(0, lw=0.7, color="gray")
            q.set_xticks(range(6), [f"C{c}" for c in range(1, 7)])
        q = ax[4]
        q.axvline(0, color="#8e959e", ls="--")
        tags = []
        for h, (m, i, l) in enumerate(
            [
                (m, i, l)
                for m in ["heal", "acute"]
                for i, l in [(5, 2), (6, 3), (3, 2), (6, 5)]
            ]
        ):
            v = cc[(cc.a == a) & (cc.metric == m) & (cc.i == i) & (cc.j == l)].iloc[0]
            q.plot([v.lo, v.hi], [h, h], color=colors[i - 1], lw=2)
            q.scatter(v["mean"], h, color=colors[i - 1])
            tags.append(f"P{2 if h < 4 else 4}  C{i}−C{l}")
        q.set_yticks(range(8), tags, fontsize=8)
        q.invert_yaxis()
        q.set_xlabel("Paired MSE difference (95% CI)")
    for k, label in enumerate(
        [
            "Tracking MSE (rad²)",
            "Injured red line (%)",
            "P2 late MSE (rad²)",
            "P4 acute MSE (rad²)",
            "Tracking contrasts",
            "Travel P2 (m/s)",
            "Travel P4 inverted (%)",
        ]
    ):
        axes[k, 0].set_ylabel(label, fontweight="bold")
        if k != 4:
            lo, hi = np.array([q.get_ylim() for q in axes[k]]).T
            for q in axes[k]:
                q.set_ylim(lo.min(), hi.max() * 1.12)
                q.grid(axis="y", alpha=0.18)
    f.text(
        0.5,
        0.012,
        "20 paired seeds   /   dots show seed means   /   shaded intervals mark compound faults   /   curves use 200 ms bins",
        ha="center",
    )
    f.savefig("figures/m9_causal_attribution.png", dpi=220)


if __name__ == "__main__":
    draw()
