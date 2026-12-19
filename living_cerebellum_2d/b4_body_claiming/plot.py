import os

os.environ["MPLCONFIGDIR"] = os.path.abspath("figures")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analysis import *

colors = dict(
    zip(
        [O, Ca, Ki, N, W, R, Os, Fc, Fk],
        [
            "#273447",
            "#dc6a2b",
            "#008977",
            "#8772be",
            "#bd3e68",
            "#949da9",
            "#764819",
            "#dc6a2b",
            "#008977",
        ],
    )
)


def draw(tables):
    fig, axes = plt.subplots(3, 3, figsize=(16, 11), layout="constrained")
    fig.suptitle(
        "B4    /    Body claiming after 150 interventions",
        fontsize=20,
        fontweight="bold",
    )
    for ax, title in zip(
        axes.flat,
        [
            "A   Motor pairing",
            "B   Undirected F1",
            "C   Directed F1",
            "D   Tracking MSE (rad²)",
            "E   Redline (%)",
            "F   Shuffled + sign   /   MSE (rad²)",
            "G   Crawl   /   late speed (mm/s)",
            "H   Scale   /   speed (mm/s)",
            "I   Second flip   /   speed (mm/s)",
        ],
    ):
        ax.set_title(title, loc="left", fontweight="bold")
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)

    def lines(ax, task, col, ns, labels, factor=1):
        df = tables["by_size"]
        for j, l in enumerate(labels):
            y = df[(df.task == task) & (df.arm == l)].set_index("n").loc[ns, col]
            ax.plot(
                range(len(ns)),
                y * factor,
                color=colors[l],
                marker="os^Dv*P"[j],
                ms=7 - j * 0.4,
                ls=["-", "--", "-.", ":", "-", "--", "-."][j],
                label=l,
            )
        ax.set_xticks(
            range(len(ns)), [{5: "Y5", 7: "Tree7"}.get(n, str(n)) for n in ns]
        )

    for ax, col in zip(axes[0], ["pair_acc", "undir_F1", "dir_F1"]):
        lines(ax, "PostureTrack", col, panels["PostureTrack"], [Ca, Ki, W])
        ax.set_ylim(-0.04, 1.06)
    axes[0, 0].legend(fontsize=8)
    for ax, col, f in zip(axes[1], ["mse", "red", "mse"], [1, 100, 1]):
        task = "Shuffled+Sign" if ax == axes[1, 2] else "PostureTrack"
        lines(ax, task, col, panels[task], arms(task), f)
    axes[1, 2].legend(fontsize=7, ncol=2)
    lines(axes[2, 0], "Crawl", "speed", panels["Crawl"], arms("Crawl"))
    axes[2, 0].legend(fontsize=7, ncol=2)
    for ax, suite, labels in [
        (axes[2, 1], "Scale", arms("Crawl")),
        (axes[2, 2], "Damage", [Ca, Ki, Fc, Fk]),
    ]:
        cv = tables["curves"]
        for l in labels:
            x = cv[
                (cv.suite == suite)
                & (cv.arm == l)
                & cv.task.isin(["Crawl", "PolarityFlip"])
            ]
            y = x.groupby(x.step // 30).speed.mean()
            ax.plot(
                y.index * 30 + 15,
                y,
                color=colors[l],
                ls="--" if l in (Fc, Fk) else "-",
                label=l,
            )
        ax.axhline(0, lw=0.7, color="gray")
        ax.set_xlabel("Control step   /   30-step bins")
    axes[2, 2].axvline(300, ls=":", color="black")
    axes[2, 2].legend(fontsize=7, ncol=2)
    fig.savefig("figures/b4_body_claiming.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    draw(compute())
