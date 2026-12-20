from verify import *
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 11,
        "axes.facecolor": "#ffffff",
        "text.color": "#142e41",
        "axes.labelcolor": "#41546a",
        "xtick.color": "#41546a",
        "ytick.color": "#41546a",
        "axes.edgecolor": "#bac9d0",
        "axes.titleweight": "bold",
    }
)
ink = "#102d46"
teal = "#007d75"
orange = "#cd5a29"
navy = "#3869aa"
colors = [teal, orange, "#8b6497", "#7e8c99", navy]
fig = plt.figure(figsize=(17, 12), facecolor="#f4f7f8")
gs = fig.add_gridspec(
    3,
    3,
    top=0.885,
    bottom=0.085,
    left=0.064,
    right=0.968,
    wspace=0.27,
    hspace=0.50,
    height_ratios=[1.05, 1, 1],
)


def panel(pos, t):
    ax = fig.add_subplot(pos)
    ax.set_title(t, loc="left", fontsize=13, pad=11)
    ax.grid(axis="y", color="#e6edef")
    ax.set_axisbelow(True)
    return ax


fig.text(0.063, 0.947, "L1g   /   StreamDNA", fontsize=26, weight="bold", color=ink)
fig.text(
    0.064,
    0.917,
    "QUAD8     /     50 Hz continuous control     /     81 evolved FP32 values     /     development seeds 101–104",
    fontsize=12,
)
fig.text(
    0.966,
    0.944,
    "DEV STOP    ·    FORMAL SEALED",
    ha="right",
    weight="bold",
    fontsize=15,
    color=orange,
)
a = panel(gs[0, 0], "A    Evolution  /  validation 13–16")
for k, c in zip("bcd", ["#b3bdc6", "#9780b1", teal]):
    y = [float(v["val_pure"]) for v in records(f"results/evolution_{k}.csv")]
    a.plot(
        y,
        lw=2 if k == "d" else 1.15,
        label=k.upper(),
        color=c,
        marker="o" if k == "d" else None,
        ms=3,
    )
a.legend(ncol=3, loc="upper left", frameon=False)
a.set(
    xlabel="Generation",
    ylabel="Noise-off speed (mm/s)",
    ylim=(-30, 110),
    xticks=range(0, 21, 5),
)
a.axhline(0, color=ink, lw=0.7)
rows = records("results/summary.csv")


def vals(k):
    return np.array([float(x[k]) for x in rows]).reshape(5, 4)


def load_tracks(k):
    return np.stack(
        [
            np.load("raw/" + ("d20_" if k != 4 else "") + f"{names[k]}_{s}.npy")
            for s in range(101, 105)
        ]
    )


tracks = load_tracks(0)
a = panel(gs[0, 1:], "B    Continuous life  /  5 s means across all four seeds")
for i, r in enumerate(
    [
        (0, 30, "Healthy"),
        (30, 60, "Storm"),
        (60, 270, "Front knees disabled"),
        (270, 300, "Probe"),
        (300, 330, "Return"),
    ]
):
    l, h, label = r
    a.axvspan(
        l, h, color=["#e7f1f0", "#f8e5d8", "#eef2f6", "#d4eae5", "#e7f1f0"][i], lw=0
    )
    a.text((l + h) / 2, 603, label, ha="center", fontsize=9)
for k, label in [(1, "Explore-Frozen"), (4, "HandRef"), (0, "StreamDNA")]:
    z = tracks if k == 0 else load_tracks(k)
    a.plot(
        np.arange(2.5, 330, 5),
        z[:, :, 0].reshape(4, 66, 250).mean((0, 2)),
        label=label,
        color=colors[k],
        lw=2 if k == 0 else 1.3,
    )
a.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.88), frameon=False)
a.set(
    xlim=(0, 330),
    ylim=(-160, 690),
    xlabel="Life time (s)",
    ylabel="Closing speed (mm/s)",
    xticks=range(0, 331, 30),
)
labels = ["DNA", "Explore", "Random", "Base", "HandRef"]
for j, (metric, title, lim) in enumerate(
    [
        ("late", "C    Paired late speeds", 85),
        ("pure", "D    Noise off  /  weights fixed", 70),
        ("pcap", "E    Captures during probe", None),
    ]
):
    a = panel(gs[1, j], title)
    data = vals(metric)
    a.plot(data, color="#9cabb8", alpha=0.6, lw=0.75)
    for i, y in enumerate(data):
        a.scatter([i] * 4, y, s=28, color=colors[i], zorder=3)
        a.plot([i - 0.24, i + 0.24], [y.mean()] * 2, color=ink, lw=2.5)
    a.set_xticks(range(5), labels, fontsize=9)
    a.set_ylabel("Captures / 30 s" if not lim else "mm/s")
    if lim:
        a.axhline(lim, ls="--", lw=1, color=orange)
    else:
        a.yaxis.set_major_locator(MaxNLocator(integer=True))
    a.margins(y=0.14)
a = panel(gs[2, 0], "F    Learning after impact")
for s, y in enumerate(
    np.array([vals(m)[0] for m in ["initial", "early", "noisy", "pure"]]).T
):
    a.plot(y, "o-", label=str(s + 101), ms=4, color=[teal, navy, orange, "#926399"][s])
a.legend(ncol=2, frameon=False, fontsize=9)
a.set_xticks(range(4), ["0–20", "30–60", "180–210", "210–240"], fontsize=10)
a.set(xlabel="Seconds since injury", ylabel="mm/s")
a.margins(y=0.24)
a = panel(gs[2, 1], "G    Continuous modulation")
for j, l, c in [
    (3, "Expression", teal),
    (6, "OU amplitude", orange),
    (5, "Surprise", navy),
]:
    a.plot(
        np.arange(0.5, 330),
        tracks[:, :, j].reshape(4, 330, 50).mean((0, 2)),
        label=l,
        color=c,
        lw=1.6,
    )
a.legend(loc="center", frameon=True, fontsize=9)
a.set(
    xlabel="Life time (s)",
    xlim=(0, 330),
    ylabel="Mean signal",
    xticks=[0, 60, 120, 180, 240, 300],
)
a = panel(gs[2, 2], "H    Unseen rear knees")
a.axis("off")
a.text(0.02, 0.79, "SEALED", color=orange, fontsize=23, weight="bold")
a.text(0.02, 0.57, "0 / 48 formal lives", fontsize=17, weight="bold")
a.text(
    0.02,
    0.12,
    "Development gate failed.\nOnly actuator invariants were tested\nwith open-loop control sequences.\nNo generalization estimate.",
    linespacing=1.6,
)
fig.text(
    0.064,
    0.021,
    "C–E   Lines pair the same seed. Dark ticks mark means. Dashed lines show DNA thresholds. Late = 180–240 s after injury, including the 210–240 s probe.",
    fontsize=11,
)
fig.savefig("figures/l1g_crutchfree_stream_dna.png", dpi=190)
