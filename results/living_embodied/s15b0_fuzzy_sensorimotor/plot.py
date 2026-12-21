from pathlib import Path
import os

base = Path(__file__).resolve().parent
os.chdir(base)
os.environ["MPLCONFIGDIR"] = str(base / ".work/mpl")
os.environ["XDG_CACHE_HOME"] = str(base / ".work/cache")
os.environ["MPLBACKEND"] = "Agg"
import json, numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Rectangle, FancyBboxPatch

font = Path.home() / ".local/share/fonts/NotoSerifCJKsc-Regular.otf"
fm.fontManager.addfont(font)
cn = fm.FontProperties(fname=font).get_name()
ink = "#132f44"
slate = "#48647b"
light = "#dfe8ee"
teal = "#087e80"
red = "#bb4a29"
pale = "#f0f4f7"
colors = ["#bf472b", "#d48c18", "#007d76", "#335ea3"]
names = ["前膝", "后膝", "增益", "掩码 40"]
plt.rcParams.update(
    {
        "font.family": ["DejaVu Sans", cn],
        "font.size": 11,
        "text.color": ink,
        "axes.labelcolor": slate,
        "xtick.color": slate,
        "ytick.color": slate,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": light,
        "axes.unicode_minus": False,
    }
)
r = np.load("results/oracle_raw.npz")["blocks"]
a = json.loads(Path("results/audit.json").read_text())
progress = r[:, :, 0].sum(1) / 1.5
up = r[:, :, 2].min(1) > 0
success = up & (progress >= 40)
xy = r[:, :, 8].mean(1) * 1000
fig = plt.figure(figsize=(18, 11.5), facecolor=pale)


def txt(x, y, s, sz, color=ink, **kw):
    fig.text(x, y, s, fontsize=sz, color=color, va="center", **kw)


txt(0.035, 0.945, "双膝断连时，短程推进未能维持 30 秒直立", 25, weight="bold")
txt(
    0.035,
    0.897,
    "S1.5-B0   /   阶段 1.5      ·      神谕固定读出      ·      开发种子 8001–8008      ·      每场共用一组权重",
    13,
    slate,
)
txt(0.964, 0.948, "18 / 32", 30, red, weight="bold", ha="right")
txt(0.964, 0.899, "门槛 26 / 32    ·    止步于 Part 0", 13, red, ha="right")


def panel(i, title, sub):
    x = 0.026 + (i % 3) * 0.318
    y = 0.479 - (i // 3) * 0.406
    w = 0.308
    h = 0.38
    fig.add_artist(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            transform=fig.transFigure,
            boxstyle="round,pad=0.002,rounding_size=.009",
            fc="white",
            ec="none",
            zorder=-10,
        )
    )
    txt(x + 0.014, y + h - 0.034, chr(65 + i), 15, teal, weight="bold")
    txt(x + 0.035, y + h - 0.034, title, 15, weight="bold")
    txt(x + 0.014, y + h - 0.069, sub, 10.8, slate)
    return lambda l, b, width, height: fig.add_axes(
        [x + l * w, y + b * h, width * w, height * h]
    )


p = panel(0, "四伤神谕与健康对照", "每格一例。通过需全程直立且目标进展 ≥40 mm/s")
ax = p(0.176, 0.123, 0.79, 0.61)
ax.set_xlim(-0.1, 9.25)
ax.set_ylim(6.15, -0.85)
ax.axis("off")
for i in range(6):
    y = i + 0.25 * (i >= 4)
    ax.text(
        -0.12,
        y + 0.43,
        (names + ["健康 Q", "健康 C"])[i],
        ha="right",
        va="center",
        size=10,
    )
    for j in range(8):
        k = i * 8 + j
        col = teal if success[k] else ("#e6ae86" if progress[k] >= 40 else "#e7ebef")
        ax.add_patch(Rectangle((j + 0.08, y), 0.86, 0.85, color=col, lw=0))
        if not up[k]:
            ax.text(
                j + 0.51, y + 0.39, "×", ha="center", va="center", color=ink, size=13
            )
        if not i:
            ax.text(
                j + 0.51,
                -0.4,
                f"{j + 1:02d}",
                ha="center",
                va="center",
                size=10,
                color=slate,
            )
    ax.text(
        8.15,
        y + 0.42,
        f"{sum(success[i * 8 : i * 8 + 8])}/8",
        size=11,
        weight="bold",
        va="center",
    )
ax = p(0.04, 0.032, 0.93, 0.06)
ax.axis("off")
for x, c, t in [
    (0, teal, "通过"),
    (0.23, "#e6ae86", "达速但翻倒"),
    (0.62, "#e7ebef", "未达速  × 翻倒"),
]:
    ax.add_patch(Rectangle((x, 0.2), 0.044, 0.64, color=c, lw=0))
    ax.text(x + 0.06, 0.52, t, va="center", size=10)
p = panel(1, "四臂消融未启动", "Part 0 未过线，婴儿生命数为 0。空缺不计作失败")
ax = p(0.045, 0.225, 0.91, 0.48)
ax.set_xlim(-1.8, 4)
ax.set_ylim(4, -0.7)
ax.axis("off")
for j, name in enumerate(names):
    ax.text(j + 0.5, -0.34, name, ha="center", va="center", size=10)
for i, name in enumerate(["Full", "NoRefine", "NoFeelGate", "NoPlastic"]):
    ax.text(-0.12, i + 0.47, name, ha="right", va="center", size=10.5)
    for j in range(4):
        ax.add_patch(Rectangle((j + 0.02, i + 0.04), 0.96, 0.91, fc=pale))
        ax.text(
            j + 0.5, i + 0.48, "—", ha="center", va="center", size=15, color="#8a9dad"
        )
ax = p(0.05, 0.054, 0.9, 0.115)
ax.axis("off")
ax.text(0, 0.7, "未测项包括伤后学习、健康与风暴表现，", size=11, color=slate)
ax.text(0, 0.03, "以及各组件对成功率的独立影响。", size=11, color=slate)


def chart(ax):
    ax.tick_params(length=0, pad=6, labelsize=10)
    ax.grid(axis="y", color=light, lw=0.8)
    ax.set_axisbelow(True)


p = panel(2, "感受野锐度 β 保持冻结", "仅显示入选神谕的常数。由粗到细的变化尚未检验")
ax = p(0.12, 0.21, 0.73, 0.51)
chart(ax)
ax.set(
    xlim=(0, 30),
    ylim=(0.45, 2.85),
    xticks=[0, 10, 20, 30],
    yticks=[0.5, 1, 1.5, 2, 2.5],
)
for i in range(4):
    v = r[8 * i, :, 12]
    ax.plot(np.arange(30) + 0.5, v, color=colors[i], lw=2)
    ax.text(
        30.6,
        v[0] + [0, 0, 0.07, -0.075][i],
        f"{v[0]:.2f}",
        color=colors[i],
        size=10,
        va="center",
    )
ax.set_xlabel("纯读时间（秒）", size=10, labelpad=4)
ax = p(0.06, 0.023, 0.91, 0.055)
ax.axis("off")
for i, name in enumerate(names):
    ax.text(0.245 * i, 0.47, "● " + name, color=colors[i], size=10, va="center")
p = panel(3, "有效感受度与直立保持", "坏 / 好通道 g 比值固定为 1，无法检验在线分离")
ax = p(0.14, 0.60, 0.79, 0.115)
chart(ax)
for i in range(4):
    a1 = r[8 * i, :, 20 : 20 + (6 if i == 3 else 8)]
    bad = np.array([(10, 160, 170, 40)[i] >> j & 1 for j in range(a1.shape[1])], bool)
    ax.plot(
        np.arange(30) + 0.5,
        a1[:, bad].mean(1) / a1[:, ~bad].mean(1),
        lw=1.7,
        color=slate,
    )
ax.set(yticks=[1], xticks=[], ylim=(0.8, 1.2), xlim=(0, 30))
ax.text(1, 1.07, "g 比值  ·  四场重合", color=slate, size=10)
ax = p(0.14, 0.17, 0.79, 0.32)
chart(ax)
for j in range(4):
    alive = np.cumprod(r[8 * j : 8 * j + 8, :, 2] > 0, axis=1).sum(0)
    ax.step(
        range(31),
        np.r_[8, alive],
        where="post",
        lw=2,
        color=colors[j],
        ls="--" if j in (1, 3) else "-",
        clip_on=False,
    )
ax.set(xlim=(0, 30), ylim=(0, 8.25), yticks=[0, 4, 8], xticks=[0, 10, 20, 30])
ax.text(0, 1.12, "始终直立的例数", transform=ax.transAxes, size=10, color=slate)
ax.set_xlabel("纯读时间（秒）", size=10, labelpad=4)
ax.text(29, 6.45, "增益、掩码 40", ha="right", size=9, color=teal)
ax.text(28, 2.3, "前膝、后膝", ha="right", size=9, color=red)
p = panel(4, "水平速率与目标进展", "四伤共 32 例。圆点为直立，叉号为翻倒，虚线为达速线")
ax = p(0.16, 0.21, 0.78, 0.53)
chart(ax)
for i in range(32):
    ax.scatter(
        xy[i],
        progress[i],
        marker="o" if up[i] else "x",
        color=colors[i // 8],
        s=44,
        lw=1.5,
        alpha=0.86,
    )
ax.axhline(40, ls="--", lw=1, color=slate)
ax.set(
    xlim=(0, 490),
    ylim=(-15, 260),
    xticks=[0, 100, 200, 300, 400],
    yticks=[0, 40, 100, 150, 200, 250],
)
ax.set_xlabel("实际水平速率（mm/s）", size=10)
ax.set_ylabel("目标进展（mm/s）", size=10)
ax = p(0.06, 0.023, 0.91, 0.055)
ax.axis("off")
for i, name in enumerate(names):
    ax.text(0.245 * i, 0.47, "● " + name, color=colors[i], size=10, va="center")
p = panel(
    5, "安全、延迟与独立回放", "MuJoCo 4.2.0   ·   CPU   ·   单拍 p99 限值 200 μs"
)
ax = p(0.045, 0.068, 0.91, 0.67)
ax.axis("off")
for i, (label, value) in enumerate(
    [
        ("断连子步零力矩", "288,000 / 288,000"),
        ("随机置换最大误差（48 组）", f"{a['permutation_max_abs']:.2e}"),
        ("神谕只读最慢 p99", f"{1000 * a['oracle_p99_max_ms']:.2f} μs"),
        ("合成输入含更新最慢 p99", f"{1000 * a['synthetic_full_p99_max_ms']:.2f} μs"),
        ("原生逐位回放", "48 / 48"),
        ("加捕获条件后的四伤成功数", "18 / 32"),
    ]
):
    y = 1 - (i + 0.5) / 6
    ax.text(0.01, y, label, va="center", size=10.8, transform=ax.transAxes)
    ax.text(
        0.99,
        y,
        value,
        va="center",
        ha="right",
        color=teal if i < 5 else red,
        weight="bold",
        size=11.5,
        transform=ax.transAxes,
    )
    ax.plot([0, 1], [1 - (i + 1) / 6] * 2, color=light, lw=0.8, transform=ax.transAxes)
txt(
    0.032,
    0.033,
    "Q = Quad8     C = Crawler6      /      01–08 为种子尾号。神谕在同一开发集筛选和评价，结果仅说明本次搜索找到的表现。",
    11,
    slate,
)
fig.savefig("figures/s15b0_fuzzy_sensorimotor.png", dpi=210)
