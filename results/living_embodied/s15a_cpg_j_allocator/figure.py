import json, csv
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from pathlib import Path

R = Path("results")
q = json.loads((R / "summary.json").read_text())
a = json.loads((R / "audit.json").read_text())
z = np.load(R / "dev.npz")
x = z["raw"]
diag = list(csv.DictReader((R / "diagnostics.csv").open()))
ink = "#142e46"
teal = "#007c77"
gold = "#bf561b"
grey = "#51687c"
blue = "#4164ae"
light = "#dce6ea"
mpl.rcParams.update(
    {
        "font.family": ["DejaVu Sans", "Noto Serif CJK SC"],
        "font.size": 12,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": light,
        "axes.labelcolor": grey,
        "axes.titlecolor": ink,
        "text.color": ink,
        "xtick.color": grey,
        "ytick.color": grey,
        "axes.axisbelow": True,
        "axes.unicode_minus": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)
fig = plt.figure(figsize=(19.5, 11.5), facecolor="#f4f8fa")
fig.text(
    0.046,
    0.934,
    "S1.5-A    |    拆除冻结 PPO 后，在线重辨识带来了多少收益？",
    size=25,
    weight="bold",
)
fig.text(
    0.047,
    0.886,
    "开发集 8001–8008     /     纯读目标进展 ≥ 40 mm/s 且全生命直立     /     四场 20/32，较冻结多 1 例，放行要求多 4 例",
    size=15,
    color=grey,
)
fig.text(
    0.958, 0.935, "关卡 1   ·   止步", size=16, ha="right", color=gold, weight="bold"
)


def panel(i, title):
    col = i % 3
    row = i // 3
    l = 0.035 + 0.318 * col
    b = 0.492 - 0.387 * row
    fig.add_artist(
        mpl.patches.FancyBboxPatch(
            (l, b),
            0.296,
            0.345,
            boxstyle="round,pad=.006,rounding_size=.009",
            facecolor="white",
            edgecolor=light,
            zorder=-1,
            transform=fig.transFigure,
        )
    )
    fig.text(
        l + 0.012, b + 0.308, chr(65 + i) + "    " + title, fontsize=15, weight="bold"
    )
    return l, b


def note(l, b, txt):
    fig.text(l + 0.012, b + 0.014, txt, color=grey, fontsize=10.8)


l, b = panel(0, "健康步态与局部辨识")
ax = fig.add_axes([l + 0.043, b + 0.086, 0.235, 0.181])
for k, (label, c) in enumerate(zip(["Quad8", "Crawler6"], [teal, blue])):
    h = x[k * 24 : k * 24 + 8, 10:30, 0].sum(1)
    ax.scatter(np.linspace(k - 0.16, k + 0.16, 8), h, s=35, alpha=0.62, color=c)
    ax.hlines(h.mean(), k - 0.26, k + 0.26, color=c, lw=3)
    ax.text(k, 209, f"{h.mean():.1f}   ·   8/8 直立", ha="center", color=c, fontsize=11)
ax.set(
    xticks=[0, 1],
    xticklabels=["Quad8", "Crawler6"],
    xlim=(-0.55, 1.55),
    ylim=(0, 235),
    ylabel="目标进展 (mm/s)",
)
ax.axhline(80, ls="--", c=gold, lw=1.3)
ax.grid(axis="y", color=light)


def av(key, t, tests=("front", "rear", "mask40")):
    return np.mean(
        [float(r[key]) for r in diag if int(r["sec"]) == t and r["test"] in tests]
    )


note(
    l,
    b,
    "10–30 s 各 8 个种子。4 s 的 J 余弦均值 %.2f。" % av("cos", 4, ("front", "mask40")),
)
l, b = panel(1, "四场成功率与 95% 区间")
ax = fig.add_axes([l + 0.064, b + 0.09, 0.201, 0.185])
for i, t in enumerate(q["core_order"]):
    info = q["arms"]["S15-Full"]["tests"][t]
    k = info["ok"]
    ax.hlines(i, *info["wilson95"], lw=3, color=light)
    ax.scatter(k / 8, i, s=85, zorder=4, color=teal)
    ax.text(1.06, i, str(k) + "/8", va="center", fontsize=11)
ax.set(
    yticks=range(4),
    yticklabels=["双前膝", "双后膝", "增益衰减", "掩码 40"],
    ylim=(3.5, -0.5),
    xlim=(0, 1.23),
    xticks=[0, 0.25, 0.5, 0.75, 1],
)
ax.xaxis.set_major_formatter(PercentFormatter(1))
ax.grid(axis="x", color=light)
note(l, b, "Full 逐场 Wilson 区间。J18r1、E3 未启封。")
l, b = panel(2, "消融对照与配对差异")
ax = fig.add_axes([l + 0.075, b + 0.09, 0.198, 0.185])
for i, (v, c) in enumerate(zip(a["core"], [teal, blue, grey, grey])):
    ax.barh(i, v, height=0.52, color=c)
    ax.text(v + 0.6, i, f"{v}/32", va="center", size=11)
ax.set(
    yticks=range(4),
    yticklabels=["Full", "FrozenJ", "ShuffledJ", "NoMacro"],
    xlim=(0, 32),
    xticks=[0, 8, 16, 24, 32],
    ylim=(3.55, -0.55),
)
ax.axvline(20, c=gold, lw=1.3, ls="--")
ax.grid(axis="x", color=light)
note(l, b, "对 FrozenJ 配对独赢 5 例、独输 4 例。")
l, b = panel(3, "辅助伤场与封存边界")
for i, (key, val, color) in enumerate(
    [
        ("Crawler6 掩码 32", "1/8 通过", teal),
        ("加入捕获条件", "0/8 通过", grey),
        ("未见 Hex12", "未开考", gold),
        ("连续 A → B → A", "未开考", gold),
    ]
):
    y = b + 0.249 - 0.057 * i
    fig.text(l + 0.014, y, key, fontsize=13)
    fig.text(l + 0.278, y, val, fontsize=13, color=color, ha="right")
note(l, b, "掩码 32 不计入四场。未开考项没有估计值。")
l, b = panel(4, "断连列衰减与修复")
ax = fig.add_axes([l + 0.039, b + 0.09, 0.214, 0.181])
ax2 = ax.twinx()
ts = z["times"] // 50
ax.axvspan(60, 300, color="#f8f1e9")
for axis, key, c, style in [(ax, "D", teal, "-"), (ax2, "ratio", gold, "--")]:
    axis.plot(ts, [av(key, t) for t in ts], style, color=c, lw=2, marker=".", ms=5)
    axis.tick_params(axis="y", colors=c)
ax.set(xlim=(0, 330), ylim=(9, 15), xticks=[0, 60, 150, 240, 300])
ax2.set(ylim=(0, 1.3), yticks=[0, 0.5, 1])
ax.text(0, 1.05, "D (bit)", color=teal, transform=ax.transAxes)
ax2.text(1, 1.05, "断连列 / 其余列", ha="right", color=gold, transform=ax2.transAxes)
note(l, b, "三场断连均值。横轴为秒，底色为损伤期。")
l, b = panel(5, "物理与工程审计")
for i, (key, val) in enumerate(
    [
        ("置换最大误差", "0  /  48 组"),
        ("断连子步力矩", "0  /  10,752,000 次"),
        ("最慢生命的 p99", f"{1000 * a['p99_max_ms']:.2f} µs"),
        ("原生回放一致", "160 / 160"),
        ("纯读学习与探针", "0 次"),
    ]
):
    y = b + 0.251 - 0.045 * i
    fig.text(l + 0.013, y, key, fontsize=12.5)
    fig.text(l + 0.278, y, val, ha="right", color=teal, fontsize=12.5)
note(l, b, "控制器预算 200 µs。工程通过，科学门未过。")
fig.text(
    0.039,
    0.043,
    "MuJoCo 4.2.0 FP64    /    50 Hz    /    330 s 连续生命    /    同种子跨场重复，开发结果仅作描述。24 项探索性检验的最小 Holm 校正 p = 0.1875。",
    fontsize=12.5,
    color=grey,
)
fig.savefig("figures/s15a_cpg_j_allocator.png", dpi=210)
