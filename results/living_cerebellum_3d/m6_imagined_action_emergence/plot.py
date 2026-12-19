import os

os.environ.update(MPLCONFIGDIR=os.path.abspath("mpl"), MPLBACKEND="Agg")
import matplotlib.pyplot as plt
from analysis import *
from matplotlib.lines import Line2D
from scipy.ndimage import uniform_filter1d

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlepad": 10,
        "axes.edgecolor": "#98a4b0",
        "text.color": "#162942",
        "axes.labelcolor": "#334960",
        "axes.titlecolor": "#162942",
        "xtick.color": "#486074",
        "ytick.color": "#486074",
    }
)
colors = ["#007d79", "#6d56b0", "#dc8438", "#9eabb7", "#be4772", "#5277a8"]
fig = plt.figure(figsize=(17, 19))
gs = fig.add_gridspec(
    5,
    12,
    left=0.065,
    right=0.978,
    top=0.885,
    bottom=0.066,
    hspace=0.58,
    wspace=1.15,
    height_ratios=[1.32, 1, 1.43, 1, 1],
)
fig.text(
    0.065,
    0.962,
    "M6   /   Can imagined physics drive an unfamiliar body?",
    fontsize=23,
    weight="bold",
)
fig.text(
    0.065,
    0.94,
    "MuJoCo 4.0.0    •    50 Hz    •    12-step neural horizon    •    5 paired seeds × 12 bodies per morphology",
    fontsize=12,
)
fig.legend(
    handles=[
        Line2D([], [], color=c, lw=4, label=l)
        for c, l in zip(
            colors,
            [
                "Full",
                "RLS",
                "Random spline",
                "Stand",
                "Frozen fast state",
                "Static prior",
            ],
        )
    ],
    ncol=6,
    loc="center right",
    bbox_to_anchor=(0.975, 0.925),
    frameon=False,
)
df = pd.read_csv("results/per_seed.csv")
for i, name in enumerate(names):
    ax = fig.add_subplot(gs[0, 3 * i : 3 * i + 3])
    for k in [3, 2, 1, 0]:
        d = np.load(f"raw/31_{name}_A_{k}_12.npz")
        origin = Body(name, 31, 6, 0).d.subtree_com[1, :2].copy()
        xy = (d["xy"][:, 0] - origin) * 1000
        ax.plot(*xy.T, color=colors[k], lw=1.6)
        ax.scatter(*xy[-1], color=colors[k], s=20)
    ax.scatter(0, 0, color="k", s=14)
    ax.set_aspect("equal", adjustable="datalim")
    ax.autoscale_view()
    ax.set_title(f"{chr(65 + i)}   {name}  /  mm")
    ax.grid(alpha=0.15)
    direction = (d["target"][0] - origin) / 1.2
    ax.annotate(
        "",
        xy=0.81 + 0.14 * direction,
        xytext=(0.81, 0.81),
        xycoords="axes fraction",
        arrowprops=dict(arrowstyle="->", lw=2, color="black"),
    )
    ax.text(0.04, 0.94, "31 · body 0", va="top", transform=ax.transAxes, fontsize=9)
for i, m in enumerate(["speed", "inverted"]):
    ax = fig.add_subplot(gs[1, i * 6 : i * 6 + 6])
    ax.set_title(
        ["E   Target closure  /  mm s⁻¹", "F   Inverted trunk  /  %"][i]
        + "     ·     dots are seed means"
    )
    for k in range(4):
        x = np.arange(4) + (k - 1.5) * 0.19
        v = np.array(
            [
                df[(df.arm == arms[k]) & (df.machine == name) & (df.test == "A")][
                    m
                ].values
                for name in names
            ]
        ) * (100 if i else 1)
        ax.bar(x, v.mean(1), 0.17, color=colors[k], alpha=0.78)
        ax.scatter(
            (x[:, None] + np.linspace(-0.045, 0.045, 5)).flatten(),
            v.flatten(),
            s=8,
            color="#182c3e",
        )
    ax.axhline(0, color="#8291a3", lw=0.7)
    ax.set_xticks(range(4), names)
for i, name in enumerate(names):
    pair = gs[2, i * 3 : i * 3 + 3].subgridspec(
        2, 1, hspace=0.28, height_ratios=[1, 0.68]
    )
    ax = fig.add_subplot(pair[0])
    u = np.load(f"raw/31_{name}_A_0_12.npz")["u"][:, 0]
    ax.imshow(
        u.T,
        cmap="RdBu_r",
        vmin=-0.8,
        vmax=0.8,
        aspect="auto",
        interpolation="nearest",
        extent=(0, 12, len(u.T) - 0.5, -0.5),
    )
    ax.set_title(f"{chr(71 + i)}   {name}  /  Full command")
    ax.set_ylabel("Joint")
    ax.tick_params(axis="x", labelbottom=False)
    line = fig.add_subplot(pair[1])
    for k in range(2):
        line.plot(np.arange(100) / 50 + 4, u[200:300, k], lw=1.25, color=colors[k])
    line.set(xlim=(4, 6), ylim=(-1, 1), xlabel="Joints 0 and 1  /  time (s)")
for r, kind in enumerate(["flip", "lock"]):
    values = []
    for name in ["Quad8", "Alien5"]:
        for seed in range(31, 36):
            d = dict(np.load(f"raw/{seed}_{name}_{kind}_0_12.npz"))
            dist = np.linalg.norm(d["target"] - d["xy"], axis=-1)
            speed = -50000 * np.diff(dist, axis=0, prepend=np.full((1, 36), 1.2))
            idx = (slice(None), np.arange(36), np.tile(d["j"], 3))
            s = d["s"][idx]
            alarm = (
                np.maximum.reduce(
                    [abs(s[..., 0]) / 1.04, s[..., 11] / 0.65, abs(s[..., 12]) / 0.94]
                )
                > q
            )
            values.append(
                np.stack([speed, alarm * 100, d["alpha"][idx]])
                .reshape(3, 700, 3, 12)
                .mean(-1)
            )
    for col, metric in enumerate(
        ["Closure (mm/s)", "Injured joint red (%)", "Injured joint α"]
    ):
        ax = fig.add_subplot(gs[3 + r, col * 4 : col * 4 + 4])
        ax.set_title(f"{chr(75 + r * 3 + col)}   {kind.upper()}   /   {metric}")
        ax.axvspan(10, 14, color="#edf2f6")
        ax.axvline(6, color="#202e3e", ls="--", lw=1)
        for j, k in enumerate([0, 4, 5]):
            y = np.mean(values, 0)[col, :, j]
            ax.plot(
                np.arange(1, 701) / 50,
                uniform_filter1d(y, 25) if col < 2 else y,
                color=colors[k],
                lw=1.5,
            )
        ax.set_xlim(0, 14)
        ax.set_xlabel("Time (s)")
fig.text(
    0.065,
    0.014,
    "A–D   COM paths relative to start, arrows show target bearing.    G–J   Seed 31, body 0, blue −0.8 to red +0.8.    K–P   Both machines pooled, 0.5 s smoothing except α, shaded test window.",
    fontsize=10,
)
fig.savefig("figures/m6_imagined_action_emergence.png", dpi=205)
