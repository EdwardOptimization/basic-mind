import os
from pathlib import Path

os.environ["MPLCONFIGDIR"] = str(Path(".mpl").resolve())
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
import numpy as np

colors = {
    "Mod": "#007c77",
    "Logit": "#e08014",
    "Frozen-Mod": "#823495",
    "Prior-RLS": "#2960af",
    "Pure-Reflex": "#202832",
    "Online-RLS": "#b63745",
    "NoZ-MPC": "#77889a",
    "NoZ-1StepGrad": "#859427",
    "NoReflex-PD": "#de526d",
}
clean = ["InDist", "Scale", "Topo"]


def draw(s, c):
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.19,
            "axes.axisbelow": True,
        }
    )
    fig, axs = plt.subplots(6, 4, figsize=(19, 21))
    fig.subplots_adjust(
        top=0.91, bottom=0.04, left=0.055, right=0.98, hspace=0.52, wspace=0.33
    )
    fig.text(
        0.05,
        0.969,
        "B2   /   Reflex and predictive control",
        fontsize=24,
        weight="bold",
    )
    fig.text(
        0.05,
        0.946,
        "SOUP_V1     •     five paired seeds     /     bars show seed means and 95% t intervals     /     curves show every 20 ms step",
        fontsize=12,
    )
    fig.legend(
        handles=[Line2D([], [], color=v, lw=3, label=k) for k, v in colors.items()],
        ncol=9,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        frameon=False,
    )
    for j, b in enumerate(clean):
        ax = axs[0, j]
        for a, color in colors.items():
            if a in ["NoReflex-PD", "Frozen-Mod"]:
                continue
            r = s.loc["PostureTrack", b, a]
            ax.errorbar(
                r.mse,
                100 * r.fire,
                xerr=r.mse_hi - r.mse,
                yerr=100 * (r.fire_hi - r.fire),
                fmt="o",
                color=color,
                capsize=2,
            )
        ax.set(title="PostureTrack  /  " + b, xlabel="Angle MSE", ylabel="Red line (%)")

    def bars(ax, task, b, metric, names, title, label):
        z = s.loc[task, b].loc[names]
        x = np.arange(len(z))
        ax.bar(
            x,
            z[metric],
            color=[colors[a] for a in names],
            yerr=z[metric + "_hi"] - z[metric],
            capsize=3,
        )
        ax.set(
            xticks=x,
            xticklabels=[
                {
                    "Pure-Reflex": "PD" if task == "PostureTrack" else "Wave",
                    "NoReflex-PD": "Off",
                    "Online-RLS": "RLS",
                    "Prior-RLS": "P+R",
                    "NoZ-MPC": "MPC",
                    "NoZ-1StepGrad": "Grad",
                }.get(a, a)
                for a in names
            ],
            title=title,
            ylabel=label,
        )
        ax.tick_params(axis="x", labelsize=8)

    for j, b in enumerate(clean):
        bars(
            axs[1, j],
            "LocoVel",
            b,
            "vx",
            [a for a in colors if a not in ["Frozen-Mod", "NoReflex-PD"]],
            "LocoVel  /  " + b,
            "COM velocity (target +0.35)",
        )
        axs[1, j].axhline(0, color="black", lw=0.7)
    for j, b in enumerate(clean):
        r = s.loc["PostureTrack", b]
        for k, m in enumerate(["current", "angle"]):
            ax = axs[k, 3]
            for sign, a in [(-1, "Pure-Reflex"), (1, "NoReflex-PD")]:
                ax.bar(
                    j + 0.18 * sign,
                    r.loc[a, m],
                    0.34,
                    color=colors[a],
                    yerr=r.loc[a, m + "_hi"] - r.loc[a, m],
                    capsize=3,
                )
            ax.set(
                title="Safety  /  " + m,
                xticks=range(3),
                xticklabels=clean,
                ylabel="Excess integral (s)",
            )
    for i, b in enumerate(["JointLock", "PolarityFlip", "SpringSnap", "FrictionJump"]):
        for j, (task, m) in enumerate(
            [
                ("PostureTrack", "mse"),
                ("PostureTrack", "fire"),
                ("LocoVel", "mse"),
                ("LocoVel", "fire"),
            ]
        ):
            ax = axs[i + 2, j]
            for a in ["NoZ-MPC", "Prior-RLS", "Frozen-Mod", "Logit", "Mod"]:
                z = c.loc[task, b, a]
                ax.plot(
                    z.step,
                    z[m] * (100 if m == "fire" else 1),
                    color=colors[a],
                    lw=1.1,
                    ls="--" if a == "Frozen-Mod" else "-",
                )
            ax.axvline(120, color="#202832", ls=":", lw=1)
            ax.axvspan(180, 239, color="#dce5ed", alpha=0.5)
            ax.set(
                title=b + " / " + task,
                ylabel="Red line (%)" if m == "fire" else "MSE",
                xticks=[0, 60, 120, 180, 239],
                xlim=(0, 239),
            )
            if i == 3:
                ax.set_xlabel("Step")
    fig.savefig("figures/b2_reflex_cerebellum_loop.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    draw(
        *[
            pd.read_csv("results/" + name + ".csv")
            .set_index(["task", "suite", "arm"])
            .sort_index()
            for name in ["summary", "curves"]
        ]
    )
