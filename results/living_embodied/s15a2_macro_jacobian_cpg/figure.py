import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
os.environ.update(
    MPLCONFIGDIR=str(Path("tmp/mpl").resolve()),
    XDG_CACHE_HOME=str(Path("tmp").resolve()),
)
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from stats import *
from macro_check import test_macro

mpl.rcParams.update(
    {
        "font.family": ["DejaVu Sans", "Noto Serif CJK SC"],
        "axes.unicode_minus": False,
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#c5d0dc",
        "xtick.color": "#384f62",
        "ytick.color": "#384f62",
        "text.color": "#122f43",
        "axes.labelcolor": "#384f62",
        "legend.frameon": False,
        "axes.titlepad": 13,
    }
)
navy = "#153550"
sea = "#007e79"
rust = "#c05028"
blue = "#3971b7"
gold = "#ce8f1c"
a = np.load(P / "dev.npz")
z = json.loads((P / "summary.json").read_text())
r = a["rows"].reshape(5, 5, 8, 330, 12)
d = list(csv.DictReader(open(P / "diagnostics.csv")))
f, axs = plt.subplots(2, 3, figsize=(18.5, 10.9))
f.subplots_adjust(
    top=0.803, bottom=0.112, left=0.06, right=0.973, hspace=0.48, wspace=0.31
)
f.text(
    0.04,
    0.941,
    "完整臂比双冻多成功 9 例，健康推进和四场总分仍未达标",
    fontsize=25,
    weight="bold",
    color=navy,
)
f.text(
    0.041,
    0.89,
    "S1.5-A2    /    开发集 8001–8008     ·     5 臂 × 5 伤场 × 8 种子     ·     MuJoCo 4.2.0     ·     纯读 270–300 秒",
    fontsize=13,
    color="#476172",
)
f.text(
    0.96,
    0.936,
    "关卡 1 止步    13 / 32",
    color="white",
    ha="right",
    fontsize=15,
    bbox=dict(facecolor=rust, edgecolor="none", pad=9),
)


def title(ax, t):
    ax.set_title(t, fontweight="bold", loc="left", fontsize=14)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e3ebef", lw=0.8)


ax = axs[0, 0]
title(ax, "A   健康窗内的目标进展")
for i, j in enumerate([0, 3]):
    v = r[0, j, :, 10:30, 0].mean(1)
    ax.scatter(i + np.linspace(-0.19, 0.19, 8), v, c=blue if i else sea, s=40)
    ax.plot([i - 0.33, i + 0.33], [v.mean()] * 2, c=navy, lw=2.5)
    ax.text(i + 0.35, v.mean(), f"{v.mean():.1f}", va="center", fontsize=11)
ax.axhline(80, ls="--", color=rust)
ax.text(-0.44, 85, "放行线 80", color=rust)
ax.set(
    xlim=(-0.52, 1.78),
    ylim=(-62, 105),
    xticks=[0, 1],
    xticklabels=["Quad8", "Crawler6"],
    ylabel="10–30 秒均速（mm/s）",
)
ax = axs[0, 1]
title(ax, "B   四场成功数和 95% 区间")
for i, k in enumerate(arms):
    q = z["arms"][k]["core"]
    l, h = np.array(q["ci95"]) * 32
    ax.barh(i, q["success"], height=0.52, color=sea if i == 0 else "#9eb4c9")
    ax.plot([l, h], [i, i], color=navy, lw=1.35, marker="|", markersize=8)
    ax.text(h + 0.7, i, str(q["success"]), va="center", weight="bold")
ax.axvline(24, color=rust, ls="--")
ax.text(23.4, 4.15, "24", color=rust, ha="right")
ax.set(
    yticks=np.arange(5),
    yticklabels=["完整", "冻结 J", "冻结宏观", "双冻", "错列 J"],
    xlim=(-0.5, 26),
    xticks=[0, 4, 8, 12, 16, 20, 24],
    xlabel="成功例数（共 32 例）",
)
ax.invert_yaxis()
ax = axs[0, 2]
title(ax, "C   每格为成功例数 / 8")
ax.grid(False)
v = np.array([[z["arms"][k][s]["success"] for s in scenes] for k in arms])
ax.imshow(
    v,
    vmin=0,
    vmax=7,
    cmap=LinearSegmentedColormap.from_list("heat", ["#f2f6f7", "#8ed0c5", "#005b59"]),
    aspect="auto",
)
for i, j in np.ndindex(v.shape):
    ax.text(
        j,
        i,
        str(v[i, j]),
        ha="center",
        va="center",
        color="white" if v[i, j] >= 5 else navy,
        fontsize=14,
    )
ax.axvline(3.5, color=rust, ls="--")
ax.set(
    xticks=range(5),
    xticklabels=["前膝", "后膝", "衰减", "掩码40", "32*"],
    yticks=range(5),
    yticklabels=["完整", "冻结 J", "冻结宏观", "双冻", "错列 J"],
)


def series(ax, keys):
    t = a["ts"]
    ax.axvspan(30, 60, color="#e9eff4")
    ax.axvspan(270, 300, color="#fbe5d8")
    for k, l, c in keys:
        y = [
            np.mean(
                [
                    float(q[k])
                    for q in d
                    if int(q["t"]) == x and q["scene"] in ["front", "rear", "mask40"]
                ]
            )
            for x in t
        ]
        ax.plot(t, y, marker=".", ms=5, lw=1.65, label=l, color=c)
    ax.set(xlim=(0, 330), xticks=[0, 60, 120, 180, 240, 300], xlabel="生命时间（秒）")
    ax.legend(ncol=2, fontsize=10, loc="upper center")


ax = axs[1, 0]
title(ax, "D   局部雅可比与有限差分的一致性")
series(ax, [("cos_raw", "纯 RLS", blue), ("cos_J", "限幅 RLS", sea)])
ax.set(ylim=(0.2, 0.68), ylabel="矩阵余弦")
ax = axs[1, 1]
title(ax, "E   微观与宏观可控度")
series(
    ax,
    [
        ("D_body", "D（限幅 J）", sea),
        ("D_H", "D（H）", blue),
        ("E_macro", "宏观 E", gold),
    ],
)
ax.set(ylim=(0, 23), ylabel="对数体积（bit）")
ax = axs[1, 2]
title(ax, "F   双后膝的纯读前速预测")
b = [q for q in test_macro(a) if q["scene"] == "rear"]
ax.plot([-180, 360], [-180, 360], ls="--", c="#9caebe", lw=1)
ax.axhline(0, lw=0.8, color=navy)
ax.axvline(0, lw=0.8, color=navy)
for q in b:
    x, y = q["predicted_vx"] * 1000, q["measured_vx"] * 1000
    ax.scatter(x, y, s=53, c=rust if q["progress"] < 0 else sea)
    if q["seed"] in [8004, 8005, 8006]:
        ax.annotate(
            str(q["seed"]),
            (x, y),
            xytext=(7, 5),
            textcoords="offset points",
            color=rust,
        )
ax.set(
    xlabel="模型预测的机体系前速（mm/s）",
    ylabel="实测机体系前速（mm/s）",
    xlim=(-145, 350),
    ylim=(-100, 365),
)
ax.text(0.04, 0.045, "橙色表示远离目标", transform=ax.transAxes, color=rust)
f.text(
    0.041,
    0.032,
    "* 掩码 32 仅作诊断。B 按种子整组重采样。D、E 取双前膝、双后膝和掩码 40 共 24 条完整臂轨迹均值，浅蓝为风暴，浅橙为纯读。",
    fontsize=11,
    color="#476172",
)
f.savefig("figures/s15a2_macro_jacobian_cpg.png", dpi=205)
f.savefig("tmp/preview.png", dpi=74)
