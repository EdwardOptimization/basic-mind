from pathlib import Path
import os, sys, json

root = Path(__file__).resolve().parent
os.chdir(root)
sys.path.insert(0, str(root))
os.environ["MPLCONFIGDIR"] = str(root / ".mpl")
os.environ["XDG_CACHE_HOME"] = str(root / ".cache")
from engine import R, arms, fields, np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import font_manager

font = Path.home() / ".local/share/fonts/NotoSerifCJKsc-Regular.otf"
font_manager.fontManager.addfont(font)
navy = "#142d44"
muted = "#4b6477"
teal = "#00837c"
red = "#c44931"
blue = "#3658aa"
gold = "#bd791e"
colors = [red, gold, blue, teal]
labels = ["Full", "NoRefine", "NoFeelGate", "NoPlastic"]
mpl.rcParams.update(
    {
        "font.family": ["DejaVu Sans", "Noto Serif CJK SC"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#bfd0da",
        "axes.labelcolor": muted,
        "text.color": navy,
        "xtick.color": muted,
        "ytick.color": muted,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.unicode_minus": False,
        "font.size": 11,
        "legend.frameon": False,
        "lines.linewidth": 2.3,
    }
)
s = json.loads((R / "summary.json").read_text())
a = s["infants"]
o = s["oracle"]
raw = (
    np.load(R / "life_raw.npz")["rows"]
    .reshape(4, 5, 8, 330, 48)[:, :4]
    .reshape(4, 32, 330, 48)
)
fig, ax = plt.subplots(2, 3, figsize=(18, 10.6))
fig.subplots_adjust(
    left=0.064, right=0.974, top=0.819, bottom=0.115, wspace=0.32, hspace=0.57
)
fig.text(
    0.052,
    0.936,
    "固定读出通过四伤体检，零初值在线学习仍难保持直立",
    fontsize=24,
    weight="bold",
)
fig.text(
    0.053,
    0.886,
    "S1.5-B0b     /     开发种子 8001–8008     /     神谕 32/32     ·     婴儿 Full 1/32     ·     伤后冻结突触 8/32",
    fontsize=14,
    color=muted,
)


def title(p, x, sub):
    p.text(0, 1.16, x, transform=p.transAxes, fontsize=14, weight="bold")
    p.text(0, 1.045, sub, transform=p.transAxes, fontsize=10.5, color=muted)
    p.set_axisbelow(True)
    p.grid(axis="y", color="#e4ebef")


def timeline(p):
    for lo, hi, c in [(30, 60, gold), (270, 300, teal)]:
        p.axvspan(lo, hi, color=c, alpha=0.09)
    p.set_xlim(0, 330)
    p.set_xticks([0, 60, 120, 180, 240, 300, 330])
    p.set_xlabel("生命时间（秒）")


p = ax[0, 0]
title(p, "A   神谕可行性", "30 秒目标进展（mm/s） · 点为各种子，横杠为均值")
z = np.load(R / "oracle_raw.npz")["rows"].reshape(6, 8, 30, 48)[:, :, :, 0].mean(2) * 20
for j, v in enumerate(z):
    c = teal if j < 4 else blue
    p.scatter(j + np.linspace(-0.15, 0.15, 8), v, color=c, s=26, alpha=0.64)
    p.hlines(v.mean(), j - 0.27, j + 0.27, color=navy, lw=2.5)
    p.text(j, 251, "8/8", ha="center", color=c, weight="bold")
p.set_xticks(range(6), ["前膝", "后膝", "增益", "断40", "健Q", "健C"])
p.set_ylim(0, 277)
p.axhline(40, color=red, linestyle="--", lw=1.4)
p.text(5.35, 14, "门槛 40", ha="right", color=red, fontsize=10)
p = ax[0, 1]
title(p, "B   婴儿四臂通过数", "每格 8 例 · 右列为核心合计，断 32 仅辅助")
p.grid(False)
m = np.array([[a[k][f]["ok"] for f in fields[:5]] for k in arms])
p.imshow(
    m,
    cmap=LinearSegmentedColormap.from_list("ice", ["#eef3f6", "#68b6ad", "#006c67"]),
    vmin=0,
    vmax=3,
    aspect="auto",
)
for i in range(4):
    for j in range(5):
        p.text(
            j,
            i,
            str(m[i, j]),
            ha="center",
            va="center",
            color="white" if m[i, j] >= 2 else navy,
            fontsize=15,
        )
    p.text(
        5.25,
        i,
        str(m[i, :4].sum()) + "/32",
        ha="center",
        va="center",
        weight="bold",
        color=colors[i],
        fontsize=13,
    )
p.set_xlim(-0.5, 5.96)
p.set_yticks(range(4), labels)
p.set_xticks([0, 1, 2, 3, 4, 5.25], ["前膝", "后膝", "增益", "断40", "断32", "核心"])
p.axvline(3.5, color="white", lw=4)
p = ax[0, 2]
title(p, "C   两体健康进展", "10–30 秒均值（mm/s） · 每个身体按种子去重")
for j, (c, f) in enumerate([(blue, "front10"), (teal, "mask40")]):
    bars = p.bar(
        np.arange(4) + 0.35 * (j - 0.5),
        [a[k][f]["healthy"] for k in arms],
        width=0.33,
        color=c,
        label=["Quad8", "Crawler6"][j],
    )
    p.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
p.set_xticks(range(4), ["Full", "无细化", "无竞争", "冻突触"])
p.set_ylim(0, 135)
p.axhline(80, color=red, ls="--", lw=1.5)
p.legend(ncol=2, loc="upper right", fontsize=10)
p = ax[1, 0]
title(p, "D   从出生至当秒从未翻倒", "核心四伤合计（例） · 首次失稳后不再计入")
for j, x in enumerate(raw):
    u = np.r_[32, (np.minimum.accumulate(x[:, :, 2], axis=1) > 0).sum(0)]
    p.step(range(331), u, where="post", color=colors[j], label=labels[j])
timeline(p)
p.set_ylim(-0.5, 34)
p.set_yticks([0, 8, 16, 24, 32])
p.legend(
    loc="lower left", fontsize=9, ncol=2, bbox_to_anchor=(0, -0.40), columnspacing=1
)
p = ax[1, 1]
title(p, "E   感受野锐度 β", "八原型与 32 例均值 · 颜色同 D")
for j, x in enumerate(raw):
    p.plot(np.arange(330) + 0.5, x[:, :, 12:20].mean((0, 2)), color=colors[j])
timeline(p)
p.set_ylim(0, 2.05)
p = ax[1, 2]
title(p, "F   启用组件的配对得失", "相同伤场和种子 · Full 相对各消融的独有成功数")
for j, k in enumerate(arms[1:]):
    d = s["full_minus"][k]["core"]
    lo = -d["losses"]
    hi = d["wins"]
    p.barh(2 - j, lo, color=red, height=0.48)
    p.barh(2 - j, hi, color=teal, height=0.48)
    p.text(lo - 0.24, 2 - j, str(lo), ha="right", va="center", color=red)
    p.text(hi + 0.2, 2 - j, "+" + str(hi), va="center", color=teal)
    p.text(4.6, 2 - j, "净 %+d" % d["net"], ha="right", va="center", weight="bold")
p.axvline(0, color=navy, lw=1)
p.set_xlim(-9.4, 5)
p.set_yticks([0, 1, 2], ["④ 塑性", "③ 竞争", "① 细化"])
p.set_xticks([-8, -6, -4, -2, 0, 2, 4])
p.set_xlabel("左侧为 Full 失去的例数，右侧为新增例数")
fig.text(
    0.39,
    0.026,
    "浅黄为风暴，浅绿为纯读。成功要求全程直立且评测窗进展 ≥40 mm/s。② E/I 核无独立消融。",
    fontsize=11,
    color=muted,
)
fig.savefig("figures/s15b0b_posture_fuzzy_sensorimotor.png", dpi=200)
