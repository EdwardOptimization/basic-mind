"""Six-panel display of measured native outcomes. No fitted curves."""

import runtime
import json
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from pathlib import Path

font = "/home/quyaonan/.local/share/fonts/NotoSerifCJKsc-Regular.otf"
fm.fontManager.addfont(font)
ink = "#162C43"
muted = "#435D70"
grid = "#D8E2EA"
ca, cb, cc, gray = "#2161A0", "#008371", "#C45122", "#687588"
mpl.rcParams.update(
    {
        "font.family": ["DejaVu Sans", fm.FontProperties(fname=font).get_name()],
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": grid,
        "text.color": ink,
        "axes.labelcolor": muted,
        "xtick.color": muted,
        "ytick.color": muted,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.axisbelow": True,
        "grid.color": grid,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "axes.unicode_minus": True,
    }
)
s = json.loads(Path("results/summary.json").read_text())["groups"]
fig, axs = plt.subplots(2, 3, figsize=(16.4, 9.5))
fig.subplots_adjust(
    left=0.059, right=0.972, top=0.748, bottom=0.157, wspace=0.31, hspace=0.83
)


def txt(x, y, msg, sz, c=ink, **kw):
    fig.text(x, y, msg, fontsize=sz, color=c, **kw)


def rule(y):
    fig.add_artist(
        Line2D([0.038, 0.972], [y, y], lw=1, color=grid, transform=fig.transFigure)
    )


txt(0.038, 0.942, "S1.5–R9b    /    原生双精度盲考", 13, cb, weight="bold")
txt(
    0.972,
    0.942,
    "32 个配对种子    ×    5 个对抗场景    ×    9 组",
    12,
    muted,
    ha="right",
)
txt(
    0.038,
    0.878,
    "B 降低了活动成本，导航保留未获证实。C 在低频下平均远离航点。",
    22,
    weight="bold",
)
rule(0.848)


def panel(i, title, sub):
    ax = axs.flat[i]
    ax.text(
        -0.063,
        1.245,
        chr(65 + i),
        fontsize=14,
        weight="bold",
        color=cb,
        transform=ax.transAxes,
    )
    ax.text(0.026, 1.245, title, fontsize=14, weight="bold", transform=ax.transAxes)
    ax.text(-0.063, 1.095, sub, fontsize=10.4, color=muted, transform=ax.transAxes)
    ax.grid(axis="y")
    ax.tick_params(pad=6, labelsize=10)
    return ax


ax = panel(0, "50 Hz 航点通过率", "五场均值与未见形态 Hex12 单场，均为描述值")
for i, (g, c) in enumerate(zip("AB", [ca, cb])):
    x = np.arange(2) + (i - 0.5) * 0.35
    y = [s[g][m] * 100 for m in ["waypoint_pass", "Hex12_pass"]]
    bars = ax.bar(x, y, width=0.31, color=c)
    ax.bar_label(bars, fmt="%.2f%%", padding=4, color=c, fontsize=11, weight="bold")
    for a, v in zip(x, y):
        ax.text(a, v / 2, g, ha="center", va="center", color="white", weight="bold")
ax.set(
    xticks=[0, 1],
    xticklabels=["五场合计  /  160", "Hex12  /  32"],
    ylim=(0, 43),
    yticks=[0, 10, 20, 30, 40],
)
ax.yaxis.set_major_formatter(PercentFormatter(100, 0))
ax = panel(1, "活动 ATP 下降 26.2%", "每拍活动成本分解，未计固定基耗 0.70")
bottom = np.zeros(2)
for m, f, col, lab in [
    ("col", 1, "#405978", "神经柱活动"),
    ("remodel", 40, "#C05130", "重塑"),
    ("dither", 12, "#68BEB0", "扰动"),
]:
    y = np.array([s[g][m] * f for g in "AB"])
    ax.bar([0, 1], y, bottom=bottom, color=col, width=0.50, label=lab)
    bottom += y
for i, v in enumerate(bottom):
    ax.text(i, v + 0.012, f"{v:.3f}", ha="center", weight="bold")
ax.set(
    xticks=[0, 1],
    xticklabels=["A", "B"],
    ylim=(0, 0.55),
    yticks=[0, 0.1, 0.2, 0.3, 0.4],
    xlim=(-0.67, 1.67),
)
ax.legend(loc="upper center", ncol=3, fontsize=10, columnspacing=1.3, handlelength=1.1)
ax = panel(2, "受伤后 B 的探索增幅更大", "探索方差 σ² × 10³，每 10 秒均值，横轴为秒")
r = np.load("raw/records.npy", mmap_mode="r")
ax.axvspan(60, 300, color="#EAF1F6", zorder=-1)
for i, (g, c) in enumerate(zip("AB", [ca, cb])):
    v = r[i, ..., 7].mean((0, 1)).reshape(-1, 10).mean(1) * 1000
    ax.stairs(v, np.arange(0, 331, 10), baseline=None, color=c, lw=2)
    ax.text(
        105,
        [6.74, 9.95][i],
        f"{g}   唤醒比 {s[g]['wake_ratio']:.2f}×",
        color=c,
        weight="bold",
    )
ax.text(180, 2.6, "损伤期", ha="center", color=muted)
ax.set(
    xlim=(0, 330),
    xticks=[0, 60, 150, 240, 300],
    ylim=(2, 11.4),
    yticks=[2, 4, 6, 8, 10],
)
ax = panel(3, "比较频率降低后的通过率", "动作始终为 50 Hz，只有外部误差比较变稀疏")
for g, c in zip("ABC", [ca, cb, cc]):
    z = [s[g + k]["waypoint_pass"] * 100 for k in ("", "-5Hz")]
    ax.plot([0, 1], z, "o-", lw=2.3, ms=7, color=c)
    ax.text(
        -0.06,
        z[0],
        f"{g}  {z[0]:.1f}%",
        color=c,
        ha="right",
        va="center",
        weight="bold",
    )
    ax.text(
        1.06,
        dict(A=2.05, B=-1.65, C=5.75)[g],
        f"{g}  {z[1]:.2f}%",
        color=c,
        va="center",
        fontsize=10.5,
        weight="bold",
    )
ax.set(
    xticks=[0, 1],
    xticklabels=["50 Hz", "5 Hz"],
    xlim=(-0.5, 1.51),
    ylim=(-4, 39),
    yticks=[0, 10, 20, 30],
)
ax.yaxis.set_major_formatter(PercentFormatter(100, 0))
ax = panel(4, "5 Hz 航点净进度", "每点为一个种子的五场均值，横线为组均值 (mm/s)")
P = np.load("raw/probe.npy")
labels = ["A", "B", "C", "C 停塑"]
for j, (g, c) in enumerate(
    zip(["A-5Hz", "B-5Hz", "C-5Hz", "C-5Hz-NoPlastic"], [ca, cb, cc, gray])
):
    y = P[5 + j, ..., 42].mean(-1)
    x = j + np.random.default_rng(95 + j).uniform(-0.21, 0.21, 32)
    ax.scatter(x, y, s=16, alpha=0.5, color=c, linewidths=0)
    ax.hlines(y.mean(), j - 0.32, j + 0.32, color=c, lw=2.8)
    ax.text(j, 26, f"{y.mean():+.1f}", color=c, ha="center", weight="bold")
ax.axhline(0, color=muted, ls="--", lw=0.9, zorder=0)
ax.set(
    xticks=range(4),
    xticklabels=labels,
    ylim=(-90, 37),
    yticks=[-80, -60, -40, -20, 0, 20],
)
ax = panel(5, "盲拍贡献的 TD 份额", "5 Hz 下，90% 的拍次没有外部误差信号")
y = [
    s[g]["blind_td_share"] * 100 for g in ["A-5Hz", "B-5Hz", "C-5Hz", "C-5Hz-NoPlastic"]
]
bars = ax.bar(range(4), y, color=[ca, cb, cc, gray], width=0.57)
ax.bar_label(bars, fmt="%.2f%%", padding=4, weight="bold")
ax.set(xticks=range(4), xticklabels=labels, ylim=(0, 8.2), yticks=[0, 2, 4, 6, 8])
ax.yaxis.set_major_formatter(PercentFormatter(100, 0))
rule(0.091)
txt(
    0.038,
    0.057,
    "A   密集训练，无 ATP 惩罚       B   密集训练，含基础 ATP 成本       C   稀疏训练，无 ATP 惩罚       停塑   从 60 秒起冻结突触和价值参数",
    11,
)
txt(
    0.038,
    0.024,
    "航点通过要求全程直立且净进度 ≥ 40 mm/s。唤醒比为伤后与伤前各 10 秒的探索方差比。74 项双侧配对检验统一做 Holm 校正，详见报告。",
    10.5,
    muted,
)
fig.savefig("figures/s15r9b_basal_atp_blind.png", dpi=300, facecolor="white")
fig.savefig("tmp/preview.png", dpi=90, facecolor="white")
