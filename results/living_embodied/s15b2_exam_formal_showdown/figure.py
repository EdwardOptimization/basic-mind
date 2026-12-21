from analysis import *
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import font_manager

font_manager.fontManager.addfont(
    "/home/quyaonan/.local/share/fonts/NotoSerifCJKsc-Regular.otf"
)
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

mpl.rcParams.update(
    {
        "font.family": ["DejaVu Sans", "Noto Serif CJK SC"],
        "font.size": 11,
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#ccd5db",
        "text.color": "#162d41",
        "axes.labelcolor": "#354f63",
        "xtick.color": "#354f63",
        "ytick.color": "#354f63",
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)
names = ["StreamDNA", "NoPlastic", "Random", "J18r1", "E3"]
colors = ["#007f76", "#c38211", "#8592a4", "#476aba", "#b54b67"]
S = json.loads((R / "summary.json").read_text())["blind"]
audit = json.loads((R / "audit.json").read_text())
get = unpack(loadrows("blind_per_seed") + loadrows("aba_per_seed"), False)
fig, axs = plt.subplots(3, 2, figsize=(18, 15))
fig.subplots_adjust(
    left=0.066, right=0.978, top=0.856, bottom=0.084, hspace=0.54, wspace=0.23
)
fig.text(
    0.055,
    0.95,
    "阶段 1.5    /    240 B 演化婴儿的伤后适应与跨形态盲考",
    size=23,
    weight="bold",
)
fig.text(
    0.055,
    0.917,
    "S1.5-B2-Exam     •     rep1_mean_142     /     32 颗配对种子     /     7 场 × 5 臂     /     1,120 条完整生命",
    size=13,
    color="#405b70",
)
fig.legend(
    [Line2D([], [], color=c, marker="o", lw=2) for c in colors],
    names,
    loc="upper right",
    bbox_to_anchor=(0.984, 0.978),
    ncol=5,
    frameon=False,
    columnspacing=1.1,
    fontsize=12,
)
fig.text(
    0.974,
    0.917,
    "四核心 125/128     ·     六足 22/32     ·     未晋级",
    ha="right",
    color="#a3353e",
    size=13,
)
for ax, title in zip(
    axs.flat,
    [
        "A    四核心成功数与同颗四通",
        "B    单伤纯读速度分布  /  mm/s",
        "C    六足 Hex12 零样本迁移  /  mask 170",
        "D    连续故障的三次克隆纯读  /  mm/s",
        "E    四核心平均目标进展  /  mm/s",
        "F    每臂最慢一条生命的控制 p99  /  ms",
    ],
):
    ax.set_title(title, loc="left", pad=15, fontsize=15, color="#15364d")
    ax.set_axisbelow(True)
    ax.grid(axis="y", lw=0.65, color="#dce4eb")
ax = axs[0, 0]
for i, (a, c) in enumerate(zip(arms, colors)):
    d = S[a]["core"]
    k = d["success"]["k"]
    ax.bar(i, k, width=0.55, color=c)
    ax.text(i, k + 3, f"{k} / {d['strict']['k']}", ha="center", size=11)
    ax.text(i, -27, f"{d['all4_success']['k']}/32", ha="center", size=11, color=c)
ax.axhline(103, ls="--", lw=1, color="#82655a")
ax.text(4.45, 107, "门槛 103", ha="right", color="#82655a")
ax.set(xticks=range(5), xticklabels=names, ylim=(0, 146), yticks=[0, 32, 64, 96, 128])
ax.text(-0.48, -27, "四通", ha="right", size=10)
ax.text(
    0.98, 0.92, "柱顶为主 / 严（满分 128）", ha="right", transform=ax.transAxes, size=10
)
ax = axs[0, 1]
rng = np.random.default_rng(41)
for j, f in enumerate(fields[:6]):
    for i, (a, c) in enumerate(zip(arms, colors)):
        x = j + (i - 2) * 0.16
        y = get(f, a, "read")
        ax.scatter(
            x + rng.uniform(-0.045, 0.045, len(y)),
            y,
            s=7,
            c=c,
            alpha=0.4,
            edgecolors="none",
        )
        q, m, h = np.percentile(y, [25, 50, 75])
        ax.plot([x, x], [q, h], lw=4, color=c)
        ax.plot([x - 0.055, x + 0.055], [m, m], lw=1.5, color="#183745")
ax.axhline(40, ls="--", color="#82655a", lw=0.9)
ax.set(
    xticks=range(6),
    xticklabels=["前膝", "后膝", "增益", "断 40", "断 32", "六足"],
    xlim=(-0.55, 5.55),
)
ax.text(
    0.98,
    0.96,
    "点为单颗，粗线为四分位距，横线为中位数",
    ha="right",
    va="top",
    transform=ax.transAxes,
    size=10,
)
ax.margins(y=0.15)
ax = axs[1, 0]
for i, (a, c) in enumerate(zip(arms, colors)):
    d = S[a]["Hex12"]
    k = d["success"]["k"]
    l, h = np.array(d["success"]["wilson95"]) * 32
    ax.bar(i, k, 0.48, color=c, alpha=0.85)
    ax.errorbar(i, k, yerr=[[k - l], [h - k]], color="#123146", capsize=5)
    ax.text(i, h + 0.8, f"{k} / {d['strict']['k']}", ha="center")
    ax.text(i, -5.8, f"{d['read']['mean']:.1f}", ha="center", color=c)
ax.text(-0.48, -5.8, "mm/s", ha="right", size=10)
ax.axhline(24, ls="--", color="#82655a", lw=1)
ax.set(ylim=(0, 34), yticks=[0, 8, 16, 24, 32], xticks=range(5), xticklabels=names)
ax.text(
    0.02,
    0.945,
    "主 / 严成功数 · Wilson 95% 区间 · 虚线 24",
    transform=ax.transAxes,
    size=10,
)
ax = axs[1, 1]
for i, (a, c) in enumerate(zip(arms, colors)):
    d = S[a]["ABA"]
    v = [d[k + "_read"] for k in ["A1", "B", "A2"]]
    y = np.array([k["mean"] for k in v])
    x = np.arange(3) + (i - 2) * 0.037
    ax.errorbar(
        x,
        y,
        yerr=abs(np.array([k["cluster95"] for k in v]).T - y),
        color=c,
        lw=2,
        marker="o",
        capsize=3,
    )
    r = d["retention_success"]
    ax.text(
        0.78,
        0.78 - 0.13 * i,
        f"{names[i]}   {r['k']}/{r['n']}" if r["n"] else "Random   —",
        color=c,
        transform=ax.transAxes,
        size=10,
    )
ax.text(0.78, 0.91, "同颗 A2 | A1", transform=ax.transAxes, size=10)
ax.set(
    xlim=(-0.22, 2.96),
    xticks=range(3),
    xticklabels=["A1 前膝 · 240 s", "B 后膝 · 450 s", "A2 前膝 · 480 s"],
)
ax.axhline(40, ls="--", color="#82655a", lw=0.9, xmax=0.73)
ax = axs[2, 0]
curves = np.load(R / "curves.npy")
for start, end, label in [
    (0, 30, "出生起步"),
    (30, 60, "风暴"),
    (60, 270, "伤后在线"),
    (270, 300, "纯读"),
    (300, 330, "修复"),
]:
    if start in (30, 270):
        ax.axvspan(start, end, color="#e4edf3")
    ax.text((start + end) / 2, 289, label, ha="center", size=10)
    for i in [0, 1, 2]:
        idx = 330 if start == 270 else start
        v = curves[i, :, idx : idx + end - start].reshape(32, -1, 5).mean(2)
        xx = np.arange(start, end, 5) + 2.5
        ax.plot(xx, v.mean(0), color=colors[i], lw=2)
        if not i:
            lo, hi = np.quantile(v[samples(32)].mean(1), [0.025, 0.975], axis=0)
            ax.fill_between(xx, lo, hi, alpha=0.14, color=colors[i])
ax.set(
    xlim=(0, 330),
    ylim=(-45, 318),
    xticks=[0, 30, 60, 120, 180, 240, 270, 300, 330],
    xlabel="时间（秒）  ·  三婴儿臂，5 秒分箱，阴影为主臂 95% 区间",
)
ax = axs[2, 1]
for i, (a, c) in enumerate(zip(arms, colors)):
    p = audit["timing"][a]["p99_ms"]
    ax.barh(4 - i, p, height=0.45, color=c)
    ax.text(p + 0.004, 4 - i, f"{p:.4f}", va="center", color=c)
ax.axvline(0.2, color="#a3353e", ls="--", lw=1.3)
ax.set(
    xlim=(0, 0.21),
    yticks=range(5),
    yticklabels=names[::-1],
    ylim=(-0.6, 4.6),
    xticks=[0, 0.05, 0.10, 0.15, 0.20],
)
ax.text(0.54, 0.83, "断连驱动力矩", transform=ax.transAxes, size=12)
ax.text(0.54, 0.68, "0.0  N·m", transform=ax.transAxes, size=18, color=colors[0])
ax.text(
    0.54,
    0.52,
    f"{audit['disconnected_checks']:,} 次子步核查",
    transform=ax.transAxes,
    size=10,
)
ax.text(0.54, 0.32, "置换最大误差  3.61 × 10⁻¹⁶", transform=ax.transAxes, size=10)
ax.text(0.54, 0.18, "奇对称残差与零漂移均为 0", transform=ax.transAxes, size=10)
fig.text(
    0.055,
    0.018,
    "主口径要求主线与克隆均直立，纯读均速 ≥40 mm/s。严口径另要求捕获。纯读取克隆，修复取原主线。D、E 的区间按种子聚类重采样。",
    size=11,
    color="#405b70",
)
fig.savefig("figures/s15b2_exam_formal_showdown.png", dpi=210)
