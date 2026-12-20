from lab import *
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json
from matplotlib.ticker import MaxNLocator

a = json.loads(Path("results/audit.json").read_text())
assert not a["dev_pass"]
run_id = a["run"]
df = pd.read_csv("results/dev_summary.csv")
ev = pd.read_csv("results/evolution.csv")
r = np.load(f"raw/dev{run_id}.npz")["r"].reshape(5, 8, 16500, 23)
colors = ["#007b71", "#b55821", "#536895", "#925589", "#687a81"]
names = ["Consol", "NoConsol", "Explore-Frozen", "RandomDNA", "Frozen-Base"]
ink = "#192d41"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#b9c4ce",
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 12,
        "axes.axisbelow": True,
        "axes.grid": True,
        "grid.color": "#e3e8ed",
    }
)
fig, ax = plt.subplots(3, 3, figsize=(18, 13))
fig.subplots_adjust(
    left=0.06, right=0.976, top=0.869, bottom=0.098, hspace=0.49, wspace=0.265
)
fig.text(
    0.06,
    0.95,
    "L1i    |    Can a slow synaptic state prevent washout?",
    size=24,
    weight="bold",
)
fig.text(
    0.06,
    0.916,
    "DEVELOPMENT ONLY     /     8 paired seeds per arm     /     front knees     /     50 Hz     /     330 s per life",
    size=12,
)
fig.text(
    0.976, 0.946, "PRE-GATE FAILED", ha="right", color="#b44030", size=15, weight="bold"
)
fig.text(0.976, 0.917, "Formal and rear-knee tests remain sealed", ha="right", size=11)
for i, nm in enumerate(["consol", "noconsol"]):
    for tag in range(1, run_id + 1):
        y = ev[(ev.run == tag) & (ev.arm == nm)]
        x = np.arange(len(y)) + len(ev[(ev.run < tag) & (ev.arm == nm)])
        for k, col in enumerate(["fitness", "valid_mean"]):
            b = ax[0, k]
            b.plot(
                x, y[col], color=colors[i], lw=2, label=names[i] if tag == 1 else None
            )
            if k:
                b.plot(x, y.valid_median, ls=":", lw=1.4, color=colors[i])
            if tag > 1 and i == 0:
                b.axvline(x[0] - 0.5, ls="--", lw=1, color="#71849b")
for k, title in enumerate(
    ["A    Selection fitness by search", "B    Held-out tracking, seeds 17–24"]
):
    b = ax[0, k]
    b.set_title(title)
    b.set_xlabel("Generation index including restarts")
    b.legend(loc="lower right", fontsize=9, frameon=False, ncol=2)
ax[0, 1].set_ylabel("Pure mm/s   •   mean / dotted median")
ax[0, 0].set_ylabel("Training score (objective revised after R1)")
b = ax[0, 2]
b.set_title("C    Pure speed, all seeds retained")
b.axhspan(min(-10, df.pure_v.min() - 6), 10, color="#f9ede7")
b.axhline(60, c=ink, ls="--", lw=1)
for i, z in enumerate(df.pure_v.to_numpy().reshape(5, 8)):
    b.scatter(i + np.linspace(-0.16, 0.16, 8), z, color=colors[i], s=30)
    b.hlines(np.median(z), i - 0.32, i + 0.32, colors=ink, lw=2.4)
b.set_xticks(range(5), ["C", "NC", "EF", "R", "FB"])
b.set_ylabel("mm/s    •    bar = median")


def series(b, i, k, start, end, sec, scale=1, ls="-", label=None, band=False):
    z = r[i, :, start * 50 : end * 50, k].reshape(8, -1, 50 * sec).mean(2) * scale
    t = np.arange(start, end, sec) + sec / 2
    b.plot(t, z.mean(0), color=colors[i], ls=ls, lw=1.9, label=label or names[i])
    if band:
        b.fill_between(
            t, *np.percentile(z, [25, 75], axis=0), alpha=0.15, color=colors[i]
        )


def shades(b):
    b.axvspan(30, 60, color="#e2ebf3")
    b.axvspan(270, 300, color="#f9ede7")
    b.set_xlabel("Life time (s)")


b = ax[1, 0]
b.set_title("D    Continuous life • 5 s bins")
shades(b)
for i in [2, 1, 0]:
    series(b, i, 0, 0, 330, 5, band=i == 0)
b.set_ylabel("Progress (mm/s)")
b.legend(frameon=False, fontsize=9)
b = ax[1, 1]
b.set_title("E    Front injury • Consol trajectories")
for z in r[0, :, 3000:15000, 0].reshape(8, 48, 250).mean(2):
    b.plot(np.arange(2.5, 240, 5), z, c=colors[0], alpha=0.25, lw=0.9)
b.plot(
    np.arange(2.5, 240, 5),
    r[0, :, 3000:15000, 0].reshape(8, 48, 250).mean((0, 2)),
    color=ink,
    lw=2,
)
b.axvspan(210, 240, color="#f9ede7")
b.set_xlabel("Time since injury (s)")
b.set_ylabel("Progress (mm/s)")
b = ax[1, 2]
b.set_title("F    Effective OU amplitude")
shades(b)
for i in [0, 1]:
    series(b, i, 3, 0, 330, 3, band=True)
b.set_ylabel("Sigma   •   mean and IQR")
b.legend(frameon=False)
b = ax[2, 0]
b.set_title("G    Fast and slow dynamics • Consol")
shades(b)
for i, (k, label) in enumerate([(4, "Learning"), (5, "Consolidation"), (6, "Pull")]):
    series(b, 0, k, 0, 330, 3, 1000, label=label)
    b.lines[-1].set_color(colors[i])
b.legend(frameon=False, ncol=3, fontsize=8)
b.set_ylabel("Effective rate × 1000")
b = ax[2, 1]
b.set_title("H    Peak to pure • individual lives")
for i in [0, 1]:
    y = df.iloc[8 * i : 8 * i + 8]
    b.scatter(y.peak_30s_v, y.pure_v, color=colors[i], label=names[i], s=46)
b.axhline(0, ls="--", lw=1, c=ink)
b.set_xlabel("Best rolling 30 s (mm/s)")
b.set_ylabel("Pure (mm/s)")
b.legend(frameon=False)
b = ax[2, 2]
b.set_title("I    Development margins • descriptive")
keys = [
    "valid_gain",
    "pure_median",
    "pure_mean",
    "late_mean",
    "vs_explore",
    "vs_random",
    "climb",
]
z = [a["gates"][k]["value"] - a["gates"][k]["threshold"] for k in keys]
b.barh(range(7), z, color=[colors[0] if v >= 0 else "#c35e45" for v in z])
b.axvline(0, c=ink, lw=1)
b.set_yticks(
    range(7),
    ["Valid gain", "Median", "Pure", "Late", "vs EF", "vs R", "Climb"],
    fontsize=9,
)
b.invert_yaxis()
b.set_xlabel("Observed minus threshold (mm/s)")
fig.text(
    0.06,
    0.024,
    "C = Consol     NC = NoConsol     EF = Explore-Frozen     R = RandomDNA     FB = Frozen-Base      |      Blue = sensor storm     Peach = pure probe (D–G)      |      No formal effect estimates or p-values.",
    size=11,
)
fig.savefig("figures/l1i_consolidation_stream_dna.png", dpi=185)
