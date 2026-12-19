from analysis import *
import os

os.environ["MPLCONFIGDIR"] = str(Path(".mpl").resolve())
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def draw(out, target):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#ccd6dd",
            "axes.labelcolor": "#405168",
            "text.color": "#162e48",
            "xtick.color": "#405168",
            "ytick.color": "#405168",
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 12,
        }
    )
    fig, axs = plt.subplots(3, 2, figsize=(15, 13))
    fig.subplots_adjust(
        left=0.075, right=0.97, wspace=0.23, hspace=0.49, top=0.87, bottom=0.075
    )
    fig.text(
        0.075,
        0.955,
        "B5    /    Locomotion from symmetric phase probes",
        size=22,
        weight="bold",
    )
    fig.text(
        0.075,
        0.924,
        "Five paired seeds    •    24 bodies per size and seed    •    3 s of identification precede the control clock    •    Error bars show 95% seed intervals",
        color="#4d6178",
        size=11,
    )
    colors = dict(
        zip(
            [O, I, E, L, A, F, N],
            [
                "#214aa4",
                "#008475",
                "#d85422",
                "#91459f",
                "#af8526",
                "#505567",
                "#9ba9bd",
            ],
        )
    )
    names = dict(
        zip(
            colors,
            ["Oracle", "KinCausal", "EndRoot", "B4Root", "B3c", "Standing", "NoGraph"],
        )
    )
    x = np.arange(7)
    ns = [3, 4, 6, 8, 10, 5, 7]
    a, b, c, d, e, f = axs.flat
    for ax in axs.flat:
        ax.grid(axis="y", color="#e6ebf1")
        ax.set_axisbelow(True)
    for ax in (a, d):
        ax.set_xticks(x, ["3", "4", "6", "8", "10", "Y5", "Tree7"])
        ax.set_xlim(-0.5, 6.5)
        ax.axvspan(4.5, 6.5, color="#f1f3fa", zorder=-2)
        ax.axvline(1.5, color="#bec9d6", ls=":")
    for ax in (a, e, f):
        ax.axhline(0, color="#8492a5", lw=0.9)
    for ax in (b, c, e, f):
        ax.set_xlim(0, 12)
        ax.set_xticks(range(0, 13, 2))
        ax.set_xlabel("Control time (s)")
    for ax in (b, c):
        ax.axvspan(0, 2, color="#f9ead7")
        ax.axvline(2, color="#b68441", ls=":")
    a.set_title("A    Late speed by body size   /   6–12 s")
    b.set_title("B    Displacement   /   chains, split by first probe")
    c.set_title("C    Positive phase fraction   /   chains")
    d.set_title("D    Inferred tree F1   /   EndRoot and B4Root")
    e.set_title("E    Polarity flip   /   N = 4 and 6, 0.5 s bins")
    f.set_title("F    Late advantage over frozen   /   8.4–12 s")
    sizes = out["by_size"].query("part=='A'")
    for j, arm in enumerate(colors):
        r = sizes[sizes.arm == arm].set_index("n").loc[ns]
        a.errorbar(
            x + (j - 3) * 0.105,
            r.speed,
            [r.speed - r.speed_lo, r.speed_hi - r.speed],
            fmt="o",
            ms=4,
            capsize=2,
            lw=1.1,
            color=colors[arm],
            label=names[arm],
        )
        if arm in [E, L]:
            d.plot(
                x, r.directed, "o-", color=colors[arm], label=names[arm] + " directed"
            )
            if arm == E:
                d.plot(
                    x, r.undirected, "s--", color="#364765", label="Shared undirected"
                )
    a.set_ylabel("mm/s")
    b.set_ylabel("mm")
    e.set_ylabel("mm/s")
    a.legend(
        ncol=7,
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(-0.03, 1.12),
        fontsize=9,
        columnspacing=0.7,
        handletextpad=0.1,
    )
    curves = out["curves"]
    chain = curves[curves.suite.isin(["InDist", "Scale"])]
    times = np.arange(601) / 50
    for arm in (O, I, E):
        y = chain[chain.arm == arm].groupby("tick").phase_positive.mean()
        c.step(
            times,
            np.r_[y, y.iloc[-1]],
            where="post",
            c=colors[arm],
            label=names[arm],
            lw=2,
        )
        for frozen in (False, True):
            key = ("Frozen-" if frozen else "") + arm
            y = (
                curves[(curves.part == "B") & (curves.arm == key)]
                .groupby("tick")
                .speed.mean()
            )
            e.plot(
                np.arange(0.25, 12, 0.5),
                y.to_numpy().reshape(24, 25).mean(1),
                ls="--" if frozen else "-",
                color=colors[arm],
                lw=1.5 if frozen else 2.2,
                label=names[arm] + (" frozen" if frozen else ""),
            )
    for j, arm in [(0, O), (2, E)]:
        paths = []
        for s, p, n, _ in cfg["cases"]:
            if p != "A" or n in (5, 7):
                continue
            with np.load(f"raw/{s}_{p}_{n}.npz") as z:
                v = z["data"][:, j, :, 0].astype(float)
                sg = z["plans"][0, j, :, 2]
                paths.append([v[:, sg > 0].mean(1), v[:, sg < 0].mean(1)])
        for k, y in enumerate(np.mean(paths, 0)):
            b.plot(
                times,
                np.r_[0, y.cumsum() / 50],
                color=colors[arm],
                ls=["-", "--"][k],
                lw=2,
                label=names[arm] + [" (+ first)", " (− first)"][k],
            )
    for ax in (c, d):
        ax.set_ylim(-0.03, 1.05)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    e.axvline(6, color="#53627a", ls=":")
    e.axvspan(8.4, 12, color="#def2ef", zorder=-2)
    for ax in (b, c, d, e):
        if ax is e:
            ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=8, columnspacing=.7)
            continue
        ax.legend(frameon=False, ncol=2 if ax in (e, b) else 1, fontsize=9)
    f.clear()
    f.set_title("F    Late advantage over frozen   /   8.4–12 s")
    f.grid(axis="y", color="#e6ebf1")
    f.axhline(0, color="#8492a5")
    z = (
        out["per_seed"]
        .query("part=='B'")
        .pivot(index="seed", columns="arm", values="speed")
    )
    for j, arm in enumerate((O, I, E)):
        y = z[arm] - z["Frozen-" + arm]
        m, l, h, _ = interval(y)
        f.scatter(j + np.linspace(-0.19, 0.19, 5), y, c=colors[arm], alpha=0.5, s=35)
        f.errorbar(
            j, m, [[m - l], [h - m]], fmt="D", capsize=6, color=colors[arm], lw=2
        )
    f.set_xticks(range(3), ["Oracle (descriptive)", "KinCausal", "EndRoot"])
    f.set_xlim(-0.5, 2.5)
    f.set_ylabel("Paired difference (mm/s)")
    fig.text(
        0.075,
        0.022,
        "Shading marks the two forced probes (B, C) and the scored post-injury window (E). Dots in F represent seeds. See contrasts.csv for global Holm tests.",
        color="#51617a",
    )
    fig.savefig(target, format="png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    draw(tables(), "figures/b5_formal_zero_prior_blind.png")
