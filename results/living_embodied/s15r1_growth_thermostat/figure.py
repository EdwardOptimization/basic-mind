import os
from pathlib import Path

os.environ["MPLCONFIGDIR"] = str(Path("tmp").resolve())
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from blind import *


def draw():
    s = json.load(open("results/summary.json"))
    data = np.load("raw/blind.npz")
    m = seed_metrics(**data)
    ev = list(csv.DictReader(open("results/evolution.csv")))
    logs = data["logs"]
    k = logs[..., 4] * logs[..., 5]
    ink = "#162D43"
    gray = "#556B7D"
    colors = ["#66758A", "#007A86", "#CA5429", "#8053A6", "#B28406"]
    names = [
        "A   固定 1.0",
        "B   固定 0.8413",
        "C   演化阈值",
        "D   开环 20/80",
        "E   冻结 " + s["best"] + " 突触",
    ]
    mpl.rcParams.update(
        {
            "font.family": "Noto Serif CJK SC",
            "font.size": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#B7C4CD",
            "axes.labelcolor": gray,
            "text.color": ink,
            "xtick.color": gray,
            "ytick.color": gray,
            "axes.unicode_minus": False,
            "axes.titlepad": 14,
            "axes.titlesize": 13,
            "axes.titlelocation": "left",
            "axes.grid": True,
            "grid.color": "#E7EDF0",
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.major.pad": 6,
            "ytick.major.pad": 6,
        }
    )
    fig, axs = plt.subplots(2, 3, figsize=(16, 9.1))
    fig.subplots_adjust(
        left=0.065, right=0.972, bottom=0.133, top=0.772, hspace=0.56, wspace=0.33
    )
    fig.text(
        0.045, 0.937, "成长调温器  |  从自主练习到指令迁移", size=22, weight="bold"
    )
    fig.text(
        0.952,
        0.94,
        "S1.5-R1     /     32 配对种子  ·  5 个场地",
        ha="right",
        size=12,
        color=gray,
    )
    fig.legend(
        [
            Line2D([], [], color=c, lw=3, ls="--" if j == 4 else "-")
            for j, c in enumerate(colors)
        ],
        names,
        loc="upper left",
        bbox_to_anchor=(0.041, 0.913),
        frameon=False,
        ncol=5,
        columnspacing=3,
        fontsize=11,
    )

    def trainseries(field, a, r):
        return np.array(
            [
                float(row[field])
                for row in ev
                if row["arm"] == a and int(row["rep"]) == r
            ]
        )

    ax = axs[0, 0]
    ax.set_title("01   训练中的已知体积 K")
    for i, a in enumerate("ABCD"):
        z = np.mean([trainseries("K", a, r) for r in [0, 1]], axis=0)
        ax.plot(
            range(5, 141),
            np.convolve(z, np.ones(5) / 5, "valid"),
            lw=2,
            color=colors[i],
        )
    ax.set(
        xlim=(0, 140),
        xticks=[0, 35, 70, 105, 140],
        xlabel="代数  ·  两次重复，5 代滑动平均",
        ylim=(0, None),
    )
    ax = axs[0, 1]
    ax.set_title("02   演化臂的阈值轨迹")
    ax.axhline(0.841344746, color=colors[1], lw=1.5, ls=":")
    ax.text(3, 0.858, "0.8413", color=colors[1], va="bottom")
    for i in range(2):
        z = trainseries("mean_star", "C", i)
        ax.plot(
            np.arange(1, 141),
            z,
            label="重复 " + str(i),
            lw=2,
            color=colors[2],
            ls=["-", "--"][i],
        )
        ax.scatter(140, z[-1], color=colors[2], s=28, clip_on=False)
    ax.legend(frameon=False, ncol=2, loc="lower left", fontsize=9)
    ax.set(
        ylim=(0.18, 0.99),
        xlim=(0, 140),
        xticks=[0, 35, 70, 105, 140],
        xlabel="代数  ·  各代均值 DNA",
    )
    ax = axs[0, 2]
    ax.set_title("03   盲测生命中的 K")
    ax.axvspan(20, 40, color="#FBE1CA", lw=0)
    ax.axvspan(60, 300, color="#E8F3F7", lw=0)
    for i in range(5):
        ax.plot(
            np.arange(1, 331),
            k[:, i].mean((0, 1)),
            color=colors[i],
            lw=1.6,
            ls="--" if i == 4 else "-",
        )
    ax.set(
        xlim=(0, 330),
        xticks=[0, 60, 150, 240, 300, 330],
        xlabel="秒  ·  橙底为风暴，蓝底为受伤期",
        ylim=(0, None),
    )
    ax = axs[1, 0]
    ax.set_title("04   探索方差比值")
    ax.axhline(1, color=ink, ls=":", lw=1.25)
    for j, metric in enumerate(["quiet", "wake"]):
        q = np.percentile(m[metric], [25, 50, 75], axis=0)
        for i, c in enumerate(colors):
            ax.errorbar(
                i + 0.16 * (2 * j - 1),
                q[1, i],
                yerr=[[q[1, i] - q[0, i]], [q[2, i] - q[1, i]]],
                marker=["o", "s"][j],
                color=c,
                markersize=6,
                mfc=c if j == 0 else "white",
                lw=1.5,
                capsize=3,
            )
    ax.set(
        xlim=(-0.55, 4.55),
        xticks=range(5),
        xticklabels=list("ABCDE"),
        xlabel="实心圆为静息比，空心方块为唤醒比",
    )
    ax.set_yticks([.4, .8, 1., 1.4, 1.8, 2.2])
    ax.set_ylim(.38, 2.32)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:g}"))
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    ax = axs[1, 1]
    ax.set_title("05   六向纯读召回")
    r = data["rec"]
    cos = r[..., 4].mean((0, 2))
    hits = r[..., 6].mean((0, 2))
    ax.grid(False)
    cmap = LinearSegmentedColormap.from_list(
        "cosine", ["#DC865E", "#F6F7F5", "#50A4AA"]
    )
    ax.imshow(cos, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    for i, j in np.ndindex(5, 6):
        ax.text(
            j,
            i,
            f"{cos[i, j]:+.2f}\n{100 * hits[i, j]:.1f}%",
            ha="center",
            va="center",
            fontsize=8,
            color=ink,
        )
    ax.set(
        xticks=range(6),
        xticklabels=["前", "后", "左", "右", "左旋", "右旋"],
        yticks=range(5),
        yticklabels=list("ABCDE"),
        xlabel="上行为余弦，下行为严格命中率",
    )
    ax = axs[1, 2]
    ax.set_title("06   零样本航点追逐")
    ax.axvline(0, color=gray, lw=0.8)
    for i, c in enumerate(colors):
        x = m["mm_s"][:, i]
        mu = x.mean()
        se = x.std(ddof=1) / np.sqrt(len(x))
        ax.errorbar(mu, i, xerr=se, lw=2, color=c, marker="o", capsize=3)
        ax.text(
            1.0,
            i,
            f"{100 * m['passed'][:, i].mean():.1f}%",
            va="center",
            ha="right",
            transform=ax.get_yaxis_transform(),
            color=c,
            fontsize=10,
        )
    left, right = ax.get_xlim()
    ax.grid(False, axis="y")
    ax.set_xticks([0, 10, 20, 30])
    ax.set_xlim(left, right + 0.28 * (right - left))
    ax.set(
        yticks=range(5),
        yticklabels=list("ABCDE"),
        ylim=(4.55, -0.55),
        xlabel="平均进度 (mm/s)  ·  右列为过关率",
    )
    fig.text(
        0.045,
        0.038,
        "图 04 为种子中位数及四分位区间，分母取伤前平静期 50–60 秒。图 06 为种子均值 ± 1 标准误，过关须全程正立且平均进度达到 40 mm/s。",
        fontsize=10.5,
        color=gray,
    )
    fig.savefig("figures/s15r1_growth_thermostat.png", dpi=190, facecolor="white")


if __name__ == "__main__":
    draw()
