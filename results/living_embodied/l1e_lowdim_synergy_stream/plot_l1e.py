from stats import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#bac4cd",
        "font.size": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 12,
        "text.color": "#182f45",
        "axes.labelcolor": "#314961",
        "axes.titlecolor": "#182f45",
    }
)
colors = ["#1263ad", "#00816b", "#d17613", "#a74887", "#525b66"]
names = ["DNA", "Hand", "Dense", "Explore", "Base"]
fig = plt.figure(figsize=(16, 12))
g = fig.add_gridspec(
    3,
    4,
    left=0.095,
    right=0.976,
    bottom=0.077,
    top=0.862,
    wspace=0.46,
    hspace=0.59,
    height_ratios=[1, 1, 1.18],
)
fig.text(
    0.065,
    0.95,
    "L1e   /   A feasible gait, an uncertain learning advantage",
    fontsize=22,
    weight="bold",
)
fig.text(
    0.066,
    0.92,
    "Irreversible front-knee loss    •    40 healthy-derived parameters vs 1,032 dense weights    •    10 paired lifetimes per arm    •    0 of 16 contrasts pass global Holm",
    fontsize=12,
)
a = fig.add_subplot(g[0, 0])
b = fig.add_subplot(g[0, 1])
c = fig.add_subplot(g[0, 2:])
d = fig.add_subplot(g[1, :2])
e = fig.add_subplot(g[1, 2])
f = fig.add_subplot(g[1, 3])
oracle = json.load(open(R / "subspace_oracle.json"))
a.plot(
    np.arange(1, 13),
    np.maximum.accumulate([np.min(h["long"], axis=1).max() for h in oracle["history"]]),
    "o-",
    color=colors[1],
)
a.axhline(150, color="grey", ls="--")
a.set(
    title="a   Dev oracle",
    ylabel="Best minimum (mm/s)",
    xlabel="Generation",
    ylim=(0, 185),
)
br = pd.read_csv(R / "breeding_curve.csv")
b.scatter(br["round"] + 1, br.score, color="#b4c2cf")
b.plot(range(1, 5), br[br.selected == 1].score, "o-", color=colors[0])
b.set(
    title="Shared DNA selection",
    xlabel="Round  ·  new seeds each round",
    ylabel="Closure (m/s) + 0.2 upright",
    xticks=range(1, 5),
)
for k in (4, 3, 2, 0, 1):
    logs = []
    profiles = []
    for s in range(101, 111):
        with np.load(f"raw/{s}_{k}.npz") as z:
            logs.append(z["log"][:, 0])
            if k < 2:
                profiles.append(np.sqrt((z["weights"] ** 2).mean(1)))
            if s == 103:
                xy = z["sub"][3000:15000, -1, :2]
                xy -= xy[0].copy()
                e.plot(*xy.T, color=colors[k], lw=1.2)
    y = np.mean(logs, 0) * 1000
    c.plot(
        np.arange(2.5, 330, 5),
        y.reshape(-1, 250).mean(1),
        color=colors[k],
        label=names[k],
        lw=1.7,
    )
    d.plot(
        np.arange(65, 300, 10),
        y[3000:15000].reshape(-1, 500).mean(1),
        color=colors[k],
        lw=2,
    )
    if k < 2:
        f.plot(
            np.arange(3000, 15000) / 50,
            np.mean(profiles, 0)[3000:15000],
            color=colors[k],
            label=names[k],
        )
c.set(
    title="b   Continuous pursuit  /  5 s bins",
    xlim=(0, 330),
    xlabel="Lifetime (s)",
    ylabel="Closure (mm/s)",
    xticks=[0, 30, 60, 120, 180, 240, 300, 330],
)
c.axvspan(30, 60, color="#dae4f8", alpha=0.5)
c.axvspan(60, 300, color="#f6eadd", alpha=0.55)
c.text(45, 300, "Noise", rotation=90, ha="center")
c.legend(ncol=3, frameon=False, loc="upper center")
d.set(
    title="Injury window  /  10 s bins, all seeds",
    ylabel="Closure (mm/s)",
    xlabel="Lifetime (s)",
    xlim=(60, 300),
)
for lo, hi in [(60, 80), (240, 300)]:
    d.axvspan(lo, hi, color="#e0f1ea")
e.set(
    title="c   Injury paths  /  seed 103",
    xlabel="Relative x (m)",
    ylabel="Relative y (m)",
    aspect="equal",
)
f.set(title="Plastic weight RMS", xlabel="Lifetime (s)", ylabel="Mean across seeds")
f.legend(frameon=False)
effects = pd.read_csv(R / "contrasts.csv")
for j in range(2):
    ax = fig.add_subplot(g[2, 2 * j : 2 * j + 2])
    ax.axvline(0, color="grey", ls="--")
    subset = effects[effects.metric.isin(["late_v", "climb"] if j == 0 else ["late_c"])]
    labels = []
    for i, r in enumerate(subset.itertuples()):
        k = arms.index(r.arm)
        labels.append(
            names[k] + " − " + (names[arms.index(r.vs)] if r.vs in arms else "early")
        )
        ax.errorbar(
            r.effect, i, xerr=r.high - r.effect, fmt="o", color=colors[k], capsize=4
        )
    ax.set(
        yticks=range(len(labels)),
        yticklabels=labels,
        ylim=(len(labels) - 0.5, -0.5),
        title=[
            "d   Late closure and climb  /  mm/s",
            "Late captures  /  count per 60 s",
        ][j],
        xlabel="Paired mean difference with unadjusted 95% t interval",
    )
for ax in fig.axes:
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)
fig.savefig(
    "figures/l1e_lowdim_synergy_stream.png",
    dpi=210,
    bbox_inches="tight",
    pad_inches=0.22,
)
