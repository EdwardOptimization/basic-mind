import json
import numpy as np
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import font_manager
from matplotlib.lines import Line2D
from run import arms, tests

d = json.loads(Path("results/summary.json").read_text())
font = "/home/quyaonan/.local/share/fonts/NotoSerifCJKsc-Regular.otf"
font_manager.fontManager.addfont(font)
ink = "#18324A"
grey = "#587184"
teal = "#007F78"
red = "#C04E2F"
blue = "#4066B5"
bg = "#F6F8FA"
colors = [ink, teal, blue, red, "#947130", "#647987", "#8795A4", "#BCC7D0"]
short = ["00", "10", "01", "11", "错列", "E3", "禁写", "冻结"]
plt.rcParams.update(
    {
        "font.family": font_manager.FontProperties(fname=font).get_name(),
        "font.size": 12,
        "text.color": ink,
        "axes.labelcolor": grey,
        "xtick.color": grey,
        "ytick.color": grey,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.unicode_minus": False,
    }
)
fig, panels = plt.subplots(2, 3, figsize=(19, 11), facecolor=bg)
fig.subplots_adjust(
    left=0.067, right=0.98, top=0.81, bottom=0.105, wspace=0.29, hspace=0.42
)
fig.text(0.054, 0.934, "F3    /    冻结 J18r1 上的可控性聚焦与多步 TD", size=25)
fig.text(
    0.054,
    0.881,
    "四场配对盲考   ·   每场 32 颗种子   ·   合开 61 / 128，原版 64 / 128   ·   100 项检验经 Holm 校正后均未显著",
    color=grey,
    size=14,
)
fig.legend(
    [Line2D([0], [0], color=c, lw=3) for c in colors[:5]],
    ["00 原版", "10 聚焦", "01 价值", "11 合开", "错列"],
    loc="upper right",
    bbox_to_anchor=(0.98, 0.964),
    ncol=5,
    frameon=False,
    fontsize=12,
    handlelength=1.5,
    columnspacing=1.4,
)


def panel(ax, title, grid=True):
    ax.set_title(title, loc="left", pad=14, size=15)
    ax.tick_params(length=0, pad=6)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis="y", color="#E4EBF0")


G = {(r["test"], r["arm"]): r for r in d["groups"]}
A, B, C, D, E, F = panels.flat
panel(A, "A    末次纯读成功数  /  32", False)
m = np.array([[G[t, a]["success"] for t in tests] for a in arms])
A.imshow(
    m,
    cmap=LinearSegmentedColormap.from_list("c", ["#F1F5F8", "#A4D9D1", "#00675F"]),
    vmin=0,
    vmax=32,
    aspect="auto",
)
for i, j in np.ndindex(m.shape):
    A.text(
        j,
        i,
        str(m[i, j]),
        ha="center",
        va="center",
        color="white" if m[i, j] >= 22 else ink,
    )
A.set_xticks(range(4), ["后膝", "mask 40", "前膝", "增益"])
A.set_yticks(range(8), short)
panel(B, "B    后膝成功数随经历变化  /  32")
panel(C, "C    后膝记忆增益 P−Z  /  mm/s")
for i, a in enumerate(arms[:5]):
    x = [r for r in d["curve"] if r["arm"] == a]
    for ax, q in [(B, "success"), (C, "PZ")]:
        ax.plot(
            [r["sec"] for r in x],
            [r[q] for r in x],
            color=colors[i],
            marker="osD^v"[i],
            ms=6,
            lw=2.3,
            ls="--" if i == 4 else "-",
        )
for ax in (B, C):
    ax.set_xticks([30, 60, 90, 150, 210])
    ax.set_xlabel("伤后经历  /  s")
B.set_yticks([0, 4, 8, 12, 16, 20])
B.set_ylim(0, 22)
C.axhline(0, color=grey, lw=0.8)
panel(D, "D    成功率的析因效应  /  百分点")
for j, scope in enumerate(["all", "rear", "crawler"]):
    records = [
        r
        for r in d["contrasts"]
        if r["scope"] == scope
        and r["metric"] == "ok"
        and r["effect"] in ["J", "V", "JxV"]
    ]
    D.bar(
        np.arange(3) + (j - 1) * 0.245,
        [r["estimate"] * 100 for r in records],
        0.225,
        color=[ink, teal, "#E29D53"][j],
        label=["四场", "后膝", "mask 40"][j],
    )
D.axhline(0, color=ink, lw=0.8)
D.set_xticks(range(3), ["J 主效应", "V 主效应", "交互"])
D.set_ylim(-21, 11)
D.legend(ncol=3, frameon=False, fontsize=10, loc="upper right", columnspacing=0.9)
panel(E, "E    死通道与活通道的平均权重比")
for j, i in enumerate([1, 3, 4]):
    v = [
        next(
            r["ratio"]
            for r in d["diagnostics"]
            if r["arm"] == arms[i] and r["window"] == 240 and r["test"] == t
        )
        for t in tests[:3]
    ]
    bar = E.bar(np.arange(3) + (j - 1) * 0.25, v, 0.233, color=colors[i])
    E.bar_label(bar, fmt="%.2f", padding=4, fontsize=10)
E.set_ylim(0, 1.28)
E.set_xticks(range(3), ["后膝", "mask 40", "前膝"])
E.axhline(1, color=grey, ls="--", lw=1)
panel(F, "F    最慢单生命活动拍 p99  /  ms", False)
v = [r["p99"] for r in d["safety"][:-1]]
bar = F.barh(range(7), v, color=colors[:7], height=0.58)
F.bar_label(bar, fmt="%.3f", padding=5, fontsize=11)
F.axvline(0.2, color=red, ls="--", lw=1.4)
F.set_yticks(range(7), short[:-1])
F.invert_yaxis()
F.set_xlim(0, 0.21)
F.set_xticks([0, 0.05, 0.1, 0.15, 0.2])
fig.text(
    0.054,
    0.025,
    "错列仅置换聚焦权重。禁写保留探索，冻结仅运行 PPO，无活动拍。四个析因臂在同一风暴种子均误开 37 拍，合开臂增益修复最慢 660 ms。",
    color=grey,
    fontsize=12,
)
fig.savefig("figures/f3_route_b_subspace_and_vtd.png", dpi=200)
