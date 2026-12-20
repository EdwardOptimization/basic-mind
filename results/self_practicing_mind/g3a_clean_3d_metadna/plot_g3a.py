import os

os.environ["MPLCONFIGDIR"] = os.path.abspath(".cache/mpl")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from analyze import *

plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": "#182b42",
        "axes.labelcolor": "#233b55",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#c6ced8",
        "xtick.color": "#516173",
        "ytick.color": "#516173",
    }
)
colors = ["#00786d", "#ac5383", "#2761b5", "#df7721", "#7651aa", "#555e67"]
names = ["MetaDNA", "RandomDNA", "AdamW", "TrueECM", "Static-RMA", "Passive"]
fig = plt.figure(figsize=(15, 12))
gs = fig.add_gridspec(
    3,
    2,
    left=0.123,
    right=0.978,
    bottom=0.09,
    top=0.875,
    wspace=0.40,
    hspace=0.51,
    height_ratios=[1, 0.69, 1.5],
)
fig.text(
    0.057,
    0.955,
    "G3a    |    Frozen local updates in continuous 3D control",
    weight="bold",
    size=21,
)
fig.text(
    0.057,
    0.926,
    "10 paired seeds    /    50 Hz    /    916-byte MetaDNA    /    No test-time search",
    size=12,
)
fig.text(
    0.972,
    0.952,
    "AUDIT FAILED    •    RandomDNA nonfinite in 20/20 runs",
    color="#a22f41",
    ha="right",
    weight="bold",
)
fig.legend(
    handles=[
        Line2D([], [], lw=3, color=c, label=n, ls="--" if j == 5 else "-")
        for j, (c, n) in enumerate(zip(colors, names))
    ],
    loc="upper right",
    bbox_to_anchor=(0.985, 0.944),
    ncol=6,
    frameon=False,
    columnspacing=1,
    fontsize=9,
)
df = pd.read_csv("results/per_seed.csv")
tests = pd.read_csv("results/contrasts.csv")
for b in range(2):
    ax = fig.add_subplot(gs[0, b])
    ax.set_title(
        [
            "A    Arm4   /   tip distance (m)",
            "B    Bot6   /   normalized tracking error",
        ][b],
        loc="left",
        weight="bold",
        pad=20,
    )
    for j, (l, h, label) in enumerate(
        zip(
            [0, 180, 220, 300],
            [180, 220, 300, 360],
            ["S1   Healthy", "S2 Noise", "S3 Injury", "S4 Return"],
        )
    ):
        ax.axvspan(l, h, color=["#f4f7fa", "#dbeafa", "#f9e8df", "#e1f1ec"][j])
        ax.text(
            (l + h) / 2,
            1.018,
            label,
            ha="center",
            transform=ax.get_xaxis_transform(),
            size=8,
        )
    for k in [1, 5, 4, 3, 2, 0]:
        traces = np.stack([extract(s, b, k)[0] for s in range(101, 111)])
        limit = df[(df.arm == A[k]) & (df.body == B[b])].valid_ticks.min() // 200
        y = traces.mean(0).reshape(-1, 200).mean(1)[:limit]
        x = 2 + 4 * np.arange(len(y))
        ax.plot(
            x, y, color=colors[k], lw=2 if not k else 1.45, ls="--" if k == 5 else "-"
        )
        if k == 1:
            ax.scatter(x[-1], y[-1], marker="X", color=colors[1], s=65, zorder=9)
    ax.set(
        xlim=(0, 360),
        xticks=[0, 60, 120, 180, 220, 260, 300, 360],
        xlabel="Elapsed time (s)",
    )
    ax.set_ylim(bottom=0)
    ax = fig.add_subplot(gs[1, b])
    ax.set_title(
        [
            "C    Arm4   /   reaching within 8 cm (%)",
            "D    Bot6   /   time upright (%)",
        ][b],
        loc="left",
        weight="bold",
    )
    for k, a in enumerate(A):
        sub = df[(df.arm == a) & (df.body == B[b])]
        for j in range(1, 5):
            x = j + (k - 2.5) * 0.137
            if sub[f"valid_S{j}"].all():
                val = sub[("U" if b else "hit") + str(j)].mean() * 100
                ax.bar(x, val, width=0.126, color=colors[k])
            else:
                ax.text(x, 3, "×", ha="center", color=colors[1], size=14)
    ax.set(
        xticks=[1, 2, 3, 4],
        xticklabels=["S1", "S2", "S3", "S4"],
        ylim=(0, 105),
        yticks=[0, 25, 50, 75, 100],
    )
    ax.grid(axis="y", alpha=0.15)
    ax = fig.add_subplot(gs[2, b])
    ax.set_title(
        [
            "E    Arm4   /   paired advantage (m)",
            "F    Bot6   /   paired advantage (normalized)",
        ][b],
        loc="left",
        weight="bold",
        pad=12,
    )
    view = tests[tests.body == B[b]].iloc[[0, 1, 2, 3, 4, 5, 6, 9, 7, 8]]
    labels = []
    ax.axvline(0, c="#8996a6", lw=1)
    for i, (_, r) in enumerate(view.iterrows()):
        tag = {"S1": "S1", "S3": "S3", "noise": "S2 Δ", "return20": "S4 20s"}[r.metric]
        label = (
            tag
            + "   "
            + ("Adam vs " if i == 0 else "vs ")
            + names[A.index(r.reference)]
        )
        labels.append(label)
        if i % 2 == 0:
            ax.axhspan(i - 0.45, i + 0.45, color="#f2f5f8", zorder=-1)
        if not r.valid:
            ax.text(0, i, "   invalid control", va="center", color=colors[1])
            continue
        c = colors[2 if i == 0 else 0]
        ax.errorbar(
            r.effect,
            i,
            xerr=r.hi - r.effect,
            fmt="o",
            color=c,
            mfc=c if r.win else "white",
            mew=1.6,
            capsize=3,
            lw=1.6,
        )
    ax.set(
        yticks=range(10),
        yticklabels=labels,
        ylim=(9.6, -0.6),
        xlabel="Comparator minus subject error   →   favors subject",
    )
    ax.grid(axis="x", alpha=0.15)
fig.text(
    0.06,
    0.034,
    "4 s bins. × marks lost coverage after the first nonfinite action. Paired effects use MetaDNA unless specified. Bars show nominal 95% t intervals. Filled points pass global Holm.",
    size=10,
)
fig.savefig("figures/g3a_clean_3d_metadna.png", dpi=210)
