import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analysis import *
from io import BytesIO

names = {
    "PriorN": "Prior+NLMS",
    "PriorR": "Prior+RLS",
    "FrozenN": "Frozen-NLMS",
    "FrozenR": "Frozen-RLS",
    "NoZ": "Graph-NoZ",
    "RLS": "Online-RLS",
    "BP": "Online-Node-BP",
    "Homeo": "B1b Homeo",
    "Identity": "Identity",
}
colors = dict(
    zip(
        names,
        [
            "#007c74",
            "#bd4e14",
            "#4baea5",
            "#e29e60",
            "#383553",
            "#4878c2",
            "#9f94b6",
            "#ac5685",
            "#888888",
        ],
    )
)


def draw():
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "axes.titlelocation": "left",
            "axes.titleweight": "bold",
            "axes.titlepad": 10,
        }
    )
    s = pd.read_csv("results/summary.csv")
    v = s[s.against == "self"].set_index(["suite", "model", "metric"])
    c = (
        pd.read_csv("results/curves.csv")
        .groupby(["suite", "model", "t"])
        .mean()
        .reset_index()
        .set_index(["suite", "model"])
        .sort_index()
    )
    fig, ax = plt.subplots(4, 4, figsize=(19, 14))
    fig.subplots_adjust(
        left=0.045, right=0.985, top=0.875, bottom=0.06, wspace=0.26, hspace=0.46
    )
    fig.text(
        0.045,
        0.95,
        "B1c    /    Frozen graph prior + local residual memory",
        fontsize=22,
        weight="bold",
    )
    for a in ax.flat:
        a.grid(axis="y", color="#e3e8ed")
        a.set_axisbelow(True)
        a.tick_params(length=0, pad=5)
    for a, m, title in zip(
        ax[0],
        ["one", "ten", "auc", "f1"],
        ["1-step NRMSE", "10-step open loop", "Reflex AUROC", "Reflex F1"],
    ):
        gs = ["InDist", "Scale", "Topo"]
        for j, k in enumerate(["NoZ", "RLS", "BP", "Homeo"] + arms):
            y = v.loc[[(g, k, m) for g in gs]]
            a.bar(
                np.arange(3) + (j - 2.5) * 0.135,
                y["mean"],
                0.127,
                yerr=y.hi - y["mean"],
                color=colors[k],
                label=names[k],
                error_kw={"lw": 1},
            )
        a.set_xticks(range(3), gs)
        a.set_title(title)
        if m == "auc":
            a.axhline(0.85, ls=":", color="black")
            a.set_ylim(0.45, 1.03)
    for j, g in enumerate(faults):
        for i, metric in enumerate(["error", "hit_error"], 1):
            a = ax[i, j]
            for k in ["NoZ", "RLS", "FrozenN", "FrozenR"] + arms:
                y = c.loc[g, k][metric].iloc[80:200]
                a.plot(
                    np.arange(80, 200),
                    y,
                    color=colors[k],
                    ls="--" if k.startswith("Frozen") else "-",
                    lw=1.6 if k in arms else 1,
                    label=names[k],
                )
            for x in [100, 150]:
                a.axvline(x, ls=":", color="#888888")
            a.set_title(g + ("   /   all" if i == 1 else "   /   hit"))
    for a, g in zip(ax[3], ["InDist", "Scale", "Topo", "PolarityFlip"]):
        for k in arms:
            for m in ["norm", "p99"]:
                a.plot(
                    np.arange(201),
                    c.loc[g, k][m],
                    color=colors[k],
                    ls="-" if m == "norm" else ":",
                )
        a.set_title(g + "   /   W Frobenius")
    handles = dict()
    for a in [ax[0, 0], ax[1, 0]]:
        for h, l in zip(*a.get_legend_handles_labels()):
            handles[l] = h
    fig.legend(
        handles.values(),
        handles.keys(),
        loc="upper left",
        bbox_to_anchor=(0.04, 0.932),
        ncol=8,
        frameon=False,
    )
    fig.text(
        0.045,
        0.015,
        "Bars: seed means and 95% CI.    Injury traces: single-step NRMSE by action time, markers at injury and +50.    Memory: mean (solid), p99 (dotted).",
    )
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=145)
    plt.close(fig)
    return buf.getvalue()


path = Path("figures/b1c_residual_fastweights.png")
if __name__ == "__main__":
    path.write_bytes(draw())
