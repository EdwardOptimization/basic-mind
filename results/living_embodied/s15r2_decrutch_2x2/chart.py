import runtime
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from pathlib import Path
import csv, json, numpy as np
from pipeline import arms, directions
from audit_math import read


def chart():
    font = "/mnt/c/Windows/Fonts/msyh.ttc"
    fm.fontManager.addfont(font)
    family = fm.FontProperties(fname=font).get_name()
    ink = "#142D42"
    muted = "#546B7B"
    grid = "#DDE6EA"
    colors = ["#175C92", "#C04F20", "#259991", "#87529D", "#E99C55", "#B595CA"]
    mpl.rcParams.update(
        {
            "font.family": family,
            "font.size": 11,
            "text.color": ink,
            "axes.labelcolor": muted,
            "xtick.color": muted,
            "ytick.color": muted,
            "axes.unicode_minus": False,
            "axes.edgecolor": grid,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "axes.titlepad": 13,
            "lines.solid_capstyle": "round",
        }
    )
    summary = json.loads(Path("results/summary.json").read_text())["arms"]
    fig, axes = plt.subplots(2, 3, figsize=(16.9, 9.65))
    fig.subplots_adjust(
        left=0.064, right=0.977, top=0.784, bottom=0.118, wspace=0.31, hspace=0.53
    )
    fig.text(
        0.052,
        0.928,
        "S1.5-R2    |    去掉图谱控制与训练逆境后，哪些能力保留下来？",
        fontsize=22,
        weight="bold",
    )
    fig.text(
        0.052,
        0.88,
        "配对盲测   /   32 个种子 × 5 个受灾场地     ·     270 秒快照纯读     ·     原生 MuJoCo 4.2.0 双精度",
        color=muted,
        fontsize=12,
    )
    labels = [
        "A   图谱 · 逆境",
        "B   自门控 · 逆境",
        "C   图谱 · 温室",
        "D   自门控 · 温室",
        "B−   伤后冻结",
        "D−   伤后冻结",
    ]
    fig.legend(
        [
            Line2D([0], [0], color=c, lw=3, ls="-" if i < 4 else "--")
            for i, c in enumerate(colors)
        ],
        labels,
        loc="upper left",
        bbox_to_anchor=(0.045, 0.863),
        frameon=False,
        ncol=6,
        columnspacing=2.5,
    )
    short = ["A", "B", "C", "D", "B−", "D−"]

    def decorate(ax, title):
        ax.set_title(title, loc="left")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=grid, lw=0.75)
        ax.tick_params(axis="both", pad=6)

    a, b, c, d, e, f = axes.flat
    decorate(a, "a    进化中的平均适应度")
    rows = read("evolution")
    for i, name in enumerate(arms[:4]):
        y = np.array([float(z["mean"]) for z in rows if z["arm"] == name]).reshape(
            60, 2
        )
        x = np.arange(1, 61)
        a.fill_between(x, y.min(1), y.max(1), color=colors[i], alpha=0.10)
        a.plot(x, y.mean(1), color=colors[i], lw=1.9)
    a.set(
        xlim=(1, 60),
        xticks=[1, 15, 30, 45, 60],
        xlabel="代数   /   色带为两次重复的范围",
        ylabel="2U + 2K",
    )
    curves = read("curves")
    for ax, k, title, ylabel in [
        (b, "rho_cmd", "b    实际指令跟踪保真度", "保真度 EMA"),
        (c, "var", "c    探索方差随生命时间变化", "通道平均方差"),
    ]:
        decorate(ax, title)
        ax.axvspan(20, 40, color="#E5A235", alpha=0.19)
        ax.axvspan(60, 300, color="#546B7B", alpha=0.065)
        for i, name in enumerate(arms[:4]):
            y = np.array([float(z[k]) for z in curves if z["arm"] == name])
            ax.plot(
                np.arange(3, 331, 6), y.reshape(-1, 6).mean(1), color=colors[i], lw=1.65
            )
        if k == "var":
            ax.set_yscale("log")
            ax.set_ylabel(ylabel + "（对数）")
        else:
            ax.set_ylim(bottom=0)
            ax.set_ylabel(ylabel)
        ax.set(
            xlim=(0, 330),
            xticks=[0, 60, 120, 180, 240, 300],
            xlabel="生命时间（秒）  /  每 6 秒平均",
        )
    data = np.array(
        [
            [summary[name]["directions"][z]["hit"] * 100 for z in directions]
            for name in arms
        ]
    )
    d.set_title("d    逐方向严格召回命中率（%）", loc="left")
    d.imshow(
        data,
        cmap=LinearSegmentedColormap.from_list("rate", ["#F2F6F9", "#0A6285"]),
        aspect="auto",
        vmin=0,
        vmax=max(0.625, data.max()),
    )
    for i, j in np.ndindex(data.shape):
        d.text(
            j,
            i,
            f"{data[i, j]:.1f}" if data[i, j] else "0",
            color="white" if data[i, j] > data.max() * 0.55 else ink,
            ha="center",
            va="center",
        )
    d.set_xticks(range(6), ["前", "后", "左", "右", "左旋", "右旋"])
    d.set_yticks(range(6), short)
    d.set_xlabel("每格 160 次指令")
    d.axvline(3.5, color="white", lw=2)
    decorate(e, "e    零样本航点进度")
    rows = read("paired_seeds")
    for i, name in enumerate(arms):
        yy = np.array([float(z["waypoint_mm_s"]) for z in rows if z["arm"] == name])
        e.scatter(
            i + np.linspace(-0.15, 0.15, 32),
            yy,
            s=11,
            c=colors[i],
            alpha=0.46,
            edgecolors="none",
        )
        e.plot([i - 0.23, i + 0.23], [yy.mean()] * 2, color=ink, lw=2.7)
    e.set_xticks(range(6), short)
    e.set(ylabel="毫米 / 秒", xlabel="点为种子五场均值，横线为总均值")
    e.axhline(0, lw=0.7, color=muted)
    decorate(f, "f    静息与伤后唤醒")
    for i, name in enumerate(arms):
        y = summary[name]["median"]
        vals = [y["quiet_ratio"], y["wake_ratio"]]
        f.plot([i - 0.13, i + 0.13], vals, lw=1.8, color=colors[i])
        f.scatter(i - 0.13, vals[0], color=colors[i], s=60)
        f.scatter(i + 0.13, vals[1], color=colors[i], s=57, marker="D", zorder=3)
    f.axhline(1, color=muted, ls="--", lw=1)
    f.set_xticks(range(6), short)
    f.set_ylabel("配对种子中位比值")
    if f.get_ylim()[1] > 4:
        f.set_yscale("log")
    f.legend(
        [Line2D([0], [0], marker=m, ls="", color=muted) for m in ["o", "D"]],
        ["静息 I/P", "唤醒 W/P"],
        frameon=False,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.11),
    )
    fig.text(
        0.052,
        0.032,
        "橙色区为风暴，灰色区为受伤。I、P、W 分别为 0–10、50–60、60–70 秒的探索方差。图谱组与自门控组的训练掌握度定义不同。",
        color=muted,
        fontsize=11,
    )
    fig.savefig("figures/s15r2_decrutch_2x2.png", dpi=185, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    chart()
