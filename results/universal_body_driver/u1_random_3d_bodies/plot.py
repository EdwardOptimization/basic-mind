import os

os.environ["MPLCONFIGDIR"] = os.path.abspath(".mpl")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from run_u1 import np, mj, drop

navy = "#173149"
teal = "#00847f"
red = "#cb5338"
gray = "#8394a2"
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": navy,
        "axes.labelcolor": navy,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#a0afb9",
        "xtick.color": navy,
        "ytick.color": navy,
    }
)
fig = plt.figure(figsize=(19, 15), facecolor="#f6f8fa")
g = fig.add_gridspec(
    5,
    8,
    height_ratios=[1, 1.65, 1.65, 1.65, 1.8],
    left=0.05,
    right=0.978,
    top=0.91,
    bottom=0.052,
    wspace=0.66,
    hspace=0.62,
)
fig.text(
    0.048,
    0.958,
    "U1    /    Blind control of unfamiliar 3D bodies",
    size=24,
    weight="bold",
)
fig.text(
    0.049,
    0.933,
    "RANDMORPH   •   24 bodies     /     144 motors     /     3 s claiming + 50.4 s discovery     /     30 s pursuit",
    size=12,
)
fig.text(
    0.97,
    0.952,
    "15 of 24 reached a target     |     2 of 24 self-righted",
    ha="right",
    color=teal,
    size=16,
    weight="bold",
)
df = pd.read_csv("results/randmorph_24.csv").set_index("seed")
raw = {i: dict(np.load(f"raw/Rand{i}.npz")) for i in df.index}
ids = [1001, 1002, 1004, 1005, 1006, 1008, 1010, 1017]
for j, i in enumerate(ids):
    ax = fig.add_subplot(g[0, j])
    m = mj.MjModel.from_xml_path(f"raw/Rand{i}.xml")
    d = drop(m)
    for h in range(1, m.ngeom):
        points = (
            d.geom_xpos[h]
            + np.array([[-1], [1]])
            * m.geom_size[h, 1]
            * d.geom_xmat[h].reshape(3, 3)[:, 2]
        )
        xy = points @ np.array([[0.85, 0.32], [-0.45, 0.62], [0, 0.85]])
        ax.plot(
            *xy.T,
            lw=13 if h == 1 else 5,
            solid_capstyle="round",
            color=navy if h == 1 else teal,
        )
        if h > 1:
            ax.scatter(*xy[0], s=16, color="#f7b955", zorder=5)
    ax.axis("equal")
    ax.axis("off")
    ax.set_title(f"{i}  /  {m.nu} DOF", fontsize=10)
    ax = fig.add_subplot(g[1 + j // 4, 2 * (j % 4) : 2 * (j % 4) + 2])
    x = raw[i]["full"]
    xy = x[:, :2] - x[0, :2]
    target = x[:, 3:5] - x[0, :2]
    idx = np.flatnonzero(x[:, 12])
    ax.plot(*xy.T, color=navy, lw=1.5)
    ax.scatter(*xy[0], s=38, color=teal, zorder=4)
    for k, t in enumerate(idx):
        ax.add_patch(plt.Circle(target[t], 0.25, facecolor=teal, alpha=0.16))
        ax.text(
            *target[t],
            str(k + 1),
            ha="center",
            va="center",
            fontsize=9,
            color=teal,
            weight="bold",
        )
    ax.scatter(*target[-1], marker="x", c=red, s=55)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.2)
    ax.set_title(
        f"{i}    {len(idx)} hits    /    {df.loc[i, 'speed']:.1f} mm/s", size=11
    )
fig.text(
    0.05,
    0.417,
    "Top view in metres    •    teal dot = start    /    numbered discs = captured in order    /    orange cross = last target    /    selected paths include a miss",
    size=10,
)
for j, (field, title) in enumerate(
    [
        ("speed", "Closure speed    /    mm/s"),
        ("hits", "Targets captured    /    count"),
    ]
):
    ax = fig.add_subplot(g[3, 4 * j : 4 * j + 4])
    ax.bar(range(24), df[field], color=np.where(df.hits > 0, teal, red))
    ax.set_xticks(range(24), [str(i)[-2:] for i in df.index], fontsize=8)
    ax.axhline(0, color=navy, lw=0.8)
    if not j:
        ax.axhline(30, color=gray, ls="--", lw=1)
    ax.set_title(title + "      •      seed 10xx", fontsize=12)
for j, (k, b, title) in enumerate(
    [
        ("right", "resume", "Inverted release    /    upright cosine"),
        ("flip", "frozen", "Reversal × 0.45    /    closure (m)"),
        ("lock", "old", "Joint lock    /    closure (m)"),
    ]
):
    ax = fig.add_subplot(g[4, [slice(0, 3), slice(3, 6), slice(6, 8)][j]])
    if j == 0:
        for h, c, label in [
            (1005, teal, "1005"),
            (1017, navy, "1017"),
            (1001, red, "1001"),
        ]:
            ax.plot(np.arange(750) / 50, raw[h][k][:, 5], lw=1.1, label=label, color=c)
        ax.axhline(0.5, color=gray, ls="--")
    else:
        for arm, c in [(k, teal), (b, red)]:
            y = np.stack([np.cumsum(d[arm][:, 11]) for d in raw.values()])
            mean = y.mean(0)
            err = y.std(0, ddof=1) / np.sqrt(24)
            t = np.arange(1, 901) / 50
            ax.plot(
                t,
                mean,
                color=c,
                label="Full" if arm == k else ("Frozen" if j == 1 else "No readapt"),
            )
            ax.fill_between(t, mean - err, mean + err, color=c, alpha=0.12)
        ax.axvline(6, color=gray, ls="--")
    ax.set_title(title, fontsize=11, pad=24)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1),
        ncol=3,
        frameon=False,
        fontsize=8,
        borderaxespad=0,
    )
    ax.set_xlabel("Time (s)")
    ax.grid(alpha=0.15)
fig.text(
    0.977,
    0.009,
    "Fault curves show 24-body means ± 1 SE. Dashed vertical marks injury.",
    ha="right",
    size=9,
)
fig.savefig("figures/u1_universal_driver.png", dpi=170)
