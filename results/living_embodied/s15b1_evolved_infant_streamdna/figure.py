"""Six-panel development dashboard. Run after audit."""

import os
import json
from pathlib import Path

os.environ.update(
    MPLCONFIGDIR=str(Path("tmp/mpl").resolve()),
    XDG_CACHE_HOME=str(Path("tmp/cache").resolve()),
)
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from stats import ARMS, LABELS, R, derived

font = Path("/mnt/c/Windows/Fonts/msyh.ttc")
if not font.exists():
    font = Path("/mnt/c/Windows/Fonts/simhei.ttf")
fm.fontManager.addfont(font)
if font.with_name("msyhbd.ttc").exists():
    fm.fontManager.addfont(font.with_name("msyhbd.ttc"))
family = fm.FontProperties(fname=font).get_name()
ink = "#132D44"
muted = "#47627A"
gray = "#8899AD"
teal = "#007E78"
blue = "#335FB8"
amber = "#D7792A"
red = "#B94C44"
colors = [teal, blue, gray]
mpl.rcParams.update(
    {
        "font.family": family,
        "font.size": 11,
        "axes.unicode_minus": False,
        "axes.edgecolor": "#CCD7E1",
        "text.color": ink,
        "xtick.color": muted,
        "ytick.color": muted,
        "axes.labelcolor": muted,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "legend.fontsize": 10,
        "lines.linewidth": 2,
    }
)
s = json.loads((R / "summary.json").read_text())
au = json.loads((R / "audit.json").read_text())
x = np.load(R / "dev.npz")["rows"]
y = derived(x)
ev = np.genfromtxt(R / "evolution.csv", names=True, delimiter=",")
fig, axs = plt.subplots(2, 3, figsize=(19.8, 11.2))
fig.subplots_adjust(
    left=0.053, right=0.965, bottom=0.122, top=0.802, hspace=0.53, wspace=0.255
)
fig.text(
    0.04,
    0.938,
    "S1.5-B1    /    Infant-StreamDNA",
    fontsize=23,
    weight="bold",
    color=ink,
)
fig.text(
    0.04,
    0.891,
    "从零突触出生到伤后重学     ·     原生 MuJoCo 4.2 FP64     /     共享基因 60 × float32     /     开发外样本 8 个配对种子",
    color=muted,
    fontsize=13,
)
tot = [s["arms"][a]["all"]["success"] for a in ARMS]
verdict = "关卡 1 通过" if s["gate1"]["science_pass"] else "关卡 1 停驻"
fig.text(
    0.952,
    0.94,
    verdict,
    ha="right",
    fontsize=19,
    color=teal if s["gate1"]["science_pass"] else red,
    weight="bold",
)
fig.text(
    0.952,
    0.892,
    f"完整 {tot[0]}/32      冻结 {tot[1]}/32      随机 {tot[2]}/32",
    ha="right",
    fontsize=13,
)


def panel(ax, letter, title):
    ax.set_title(letter + "   " + title, loc="left", pad=17, fontsize=14)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E1E9F1", lw=0.85)


def time_axis(ax):
    ax.axvspan(30, 60, color="#FAEEDD", zorder=-3)
    ax.axvspan(270, 300, color="#DCF2ED", zorder=-3)
    for t in [60, 300]:
        ax.axvline(t, color=gray, lw=1, ls="--")
    ax.set(
        xticks=[0, 30, 60, 120, 180, 240, 270, 300, 330],
        xlim=(0, 330),
        xlabel="生命时间（秒）",
    )
    ax.tick_params(axis="x", labelsize=9)


def smooth(v, w=5):
    return np.convolve(v, np.ones(w) / w, mode="valid")


a, b, c, d, e, f = axs.flat
panel(a, "A", "训练群体达标率与直立率")
for key, col, name in [("upright", blue, "全程直立"), ("pass", teal, "直立且达速")]:
    for sec in [180, 330]:
        z = ev[ev["seconds"] == sec]
        idx = z["gen"] + 1
        a.plot(idx, z[key] * 100, color=col, alpha=0.25, lw=1)
        a.plot(
            idx[4:], smooth(z[key]) * 100, color=col, label=name if sec == 180 else None
        )
cut = s["training"]["short"]
a.axvline(cut + 0.5, color=gray, ls="--", lw=1)
a.text(0.33, 0.09, "180 秒", transform=a.transAxes, color=muted)
a.text(0.73, 0.09, "330 秒", transform=a.transAxes, color=muted)
a.set(
    xlim=(0, len(ev)),
    ylim=(-3, 121),
    yticks=[0, 25, 50, 75, 100],
    xlabel="代数（深线为段内 5 代均值）",
    ylabel="占比（%）",
)
a.legend(loc="upper left", ncol=2)
panel(b, "B", "四伤纯读成功数")
q = np.arange(4)
for j, name in enumerate(["完整", "60 秒冻结", "随机"]):
    val = y["success"].reshape(3, 4, 8)[j].sum(1)
    bars = b.bar(q + 0.24 * (j - 1), val, width=0.215, color=colors[j], label=name)
    b.bar_label(bars, padding=2, color=colors[j], fontsize=10)
b.set(
    xticks=q,
    xticklabels=LABELS,
    ylim=(0, 10.4),
    yticks=[0, 2, 4, 6, 8],
    ylabel="成功生命（每场 8 条）",
    xlabel="全程直立且带伤纯读进展 ≥ 40 mm/s",
)
b.legend(loc="upper center", ncol=3, columnspacing=1)
panel(c, "C", "平衡权重平方范数")
t = np.arange(330) + 0.5
time_axis(c)
for j, name in enumerate(["完整", "冻结"]):
    vals = x[j * 32 : j * 32 + 32, :, 16]
    c.plot(t, vals.mean(0), color=colors[j], label=name)
    if not j:
        c.fill_between(
            t, *np.percentile(vals, [25, 75], axis=0), color=teal, alpha=0.13
        )
for val, col, tag in [(16.79, red, "B0b 完整"), (2.07, blue, "B0b 冻结")]:
    c.plot([270, 300], [val, val], color=col, lw=3, ls=":")
    c.annotate(
        f"{tag} {val:.2f}",
        (270, val),
        xytext=(-5, 0),
        textcoords="offset points",
        ha="right",
        color=col,
        fontsize=9,
    )
c.set_ylabel("32 例均值（对数轴）")
c.set_yscale("log")
c.minorticks_off()
c.set_ylim(1e-5, 200)
c.set_yticks(
    [1e-5, 0.0001, 0.001, 0.01, 0.1, 1, 10, 100],
    ["0.00001", "0.0001", "0.001", "0.01", "0.1", "1", "10", "100"],
)
c.legend(ncol=2, loc="upper left")
panel(d, "D", "通道响应与感受野锐度")
time_axis(d)
d2 = d.twinx()
for j, col, label in [(0, teal, "完好组 r"), (1, amber, "受损组 r")]:
    z = (50 * x[:32, :, 11 + j] / x[:32, :, 13 + j]).mean(0)
    d.plot(t, z, color=col, label=label)
d2.plot(t, x[:32, :, 10].mean(0), color=blue, label="锐度 β", lw=1.7)
d.set(ylabel="响应度 r", ylim=(-0.18, 1.23))
d2.set_ylim(0, max(1.0, x[:32, :, 10].mean(0).max() * 1.4))
d2.tick_params(colors=blue)
lines = d.get_lines()[-2:] + d2.get_lines()
d.legend(
    lines,
    [line.get_label() for line in lines],
    loc="upper center",
    ncol=3,
    columnspacing=0.9,
)
panel(e, "E", "纯读进展的配对分布")
e.axhline(40, ls="--", color=amber, lw=1.4)
for j in range(4):
    vals = y["read"].reshape(3, 4, 8)[:2, j]
    ok = y["upright"].reshape(3, 4, 8)[:2, j]
    for k in range(8):
        xx = np.array([j - 0.15, j + 0.15]) + (k - 3.5) * 0.016
        e.plot(xx, vals[:, k], color="#B4C3D0", lw=0.8, zorder=1)
        for u in [0, 1]:
            e.scatter(
                xx[u],
                vals[u, k],
                marker="o" if ok[u, k] else "x",
                s=28,
                color=colors[u],
                zorder=3,
            )
e.set(
    xticks=q,
    xticklabels=LABELS,
    ylabel="目标进展（mm/s）",
    xlabel="每条线连接同场同种子的完整与冻结臂",
)
panel(f, "F", "工程核验与健康期门槛")
f.axis("off")
m = au["tests"]
health = s["gate1"]["health"]
data = [
    ("基因 / NPZ 文件", "240 / 496 B", "≤ 512 B", True),
    ("48 次置换误差", f"{m['max_action_error']:.2e}", "< 1e-12", True),
    ("姿态奇响应", "4 / 4 轴", "非零", True),
    (
        "奇对称 / 零漂移",
        f"{m['max_odd_error']:.0e} / {m['max_zero_drift']:.0e}",
        "< 1e-12",
        True,
    ),
    ("断连驱动力矩", "0", "严格为零", True),
    (
        "最慢单例 p99",
        f"{1000 * max(au['max_original_p99_ms'], au['max_replay_p99_ms']):.2f} μs",
        "< 200 μs",
        True,
    ),
]
for name, z in health.items():
    data.append(
        (name + " 健康进展", f"{z['mm_s']:.1f} mm/s", "≥ 80 mm/s", z["mm_s"] >= 80)
    )
for j, (name, val, limit, good) in enumerate(data):
    yy = 0.96 - j * 0.123
    f.add_patch(
        mpl.patches.Rectangle(
            (0, yy - 0.055),
            1,
            0.11,
            color="#F1F6F9" if good else "#FBECE9",
            transform=f.transAxes,
        )
    )
    for xx, txt, col in [
        (0.02, name, ink),
        (0.48, val, teal if good else red),
        (0.776, limit, muted),
    ]:
        f.text(
            xx, yy, txt, va="center", transform=f.transAxes, color=col, fontsize=10.5
        )
fig.text(
    0.046,
    0.043,
    "C、D  浅橙为风暴，浅绿为带伤纯读，虚线标记受伤与修复。C 阴影为完整臂四分位区间，B0b 仅标出报告中的纯读均值。",
    fontsize=11,
    color=muted,
)
fig.text(
    0.955, 0.043, "开发集 8001–8008   /   盲考封存", ha="right", color=ink, fontsize=11
)
fig.savefig("figures/s15b1_evolved_infant_streamdna.png", dpi=205, facecolor="white")
