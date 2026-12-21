import env
import numpy as np
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from analysis import arms, fields, features, table, R, load

font = Path.home() / ".local/share/fonts/NotoSerifCJKsc-Regular.otf"
font_manager.fontManager.addfont(font)
ink = "#162F43"
sub = "#526A7F"
grid = "#DCE6ED"
coral = "#C24E30"
sea = "#087F7C"
blue = "#376DA5"
gold = "#BB752F"
plt.rcParams.update(
    {
        "font.family": ["DejaVu Sans", "Noto Serif CJK SC"],
        "font.size": 11,
        "axes.unicode_minus": False,
        "text.color": ink,
        "axes.labelcolor": sub,
        "ytick.color": sub,
        "xtick.color": sub,
        "axes.axisbelow": True,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        **{"axes.spines." + x: False for x in ["left", "right", "top", "bottom"]},
    }
)
cmap = LinearSegmentedColormap.from_list(
    "ocean", ["#F1F5F7", "#BBE4DD", "#4BB2A8", "#117E80", "#0D435B"]
)
fire = LinearSegmentedColormap.from_list(
    "heat", ["#F5F4EF", "#F8CF95", "#E48849", "#A73B2E"]
)
palette = [blue, gold, sea, coral, "#82769D"]
labels = ["A 固定 21", "B 全开", "C 无成本", "C-ATP", "ATP 冻结"]
bodies = ["Quad8", "Crawler6", "Hex12"]
summary = json.loads((R / "summary.json").read_text())
audit = json.loads((R / "audit.json").read_text())
data = load()
fig = plt.figure(figsize=(21, 17), facecolor="#EDF3F6")
fig.text(0.034, 0.957, "突触维持成本与自主稀疏化", size=27, weight="bold")
fig.text(
    0.966,
    0.961,
    "S1.5-C3     /     StreamDNA     •     264 B     /     λ = 45.0",
    ha="right",
    size=16,
    color=sea,
    weight="bold",
)
core = [summary["blind"][a]["core"]["count"] for a in arms]
fig.text(
    0.035,
    0.927,
    "四核心通过数（128 次）      "
    + "      ·      ".join(f"{name}   {v}" for name, v in zip(labels, core)),
    size=14,
    color=sub,
)


def panel(x, y, w, h, letter, title, note):
    fig.add_artist(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.003,rounding_size=0.007",
            transform=fig.transFigure,
            fc="white",
            ec="none",
            zorder=-1,
        )
    )
    fig.text(x + 0.013, y + h - 0.025, letter, weight="bold", color=sea, size=16)
    fig.text(x + 0.034, y + h - 0.025, title, size=15, weight="bold")
    fig.text(x + 0.013, y + h - 0.045, note, size=10.8, color=sub)
    return lambda l, b, r, t: fig.add_axes(
        [x + l * w, y + b * h, (r - l) * w, (t - b) * h]
    )


A = panel(
    0.03,
    0.632,
    0.457,
    0.276,
    "A",
    "两次独立演化",
    "上图为群体平均含成本分，细线为代内最高分。下图为每通道活跃数。",
)
ev = table("evolution.csv")
for i in range(2):
    ax = A(0.088, 0.45 if i == 0 else 0.106, 0.968, 0.80 if i == 0 else 0.362)
    ax.axvspan(99.5, 200, color="#F0F6FA")
    ax.set_xlim(0, 199)
    ax.grid(axis="y", color=grid)
    for rep, col in enumerate([blue, coral]):
        get = lambda k: np.array([float(r[k]) for r in ev if int(r["rep"]) == rep])
        if not i:
            ax.plot(get("best"), c=col, alpha=0.45, lw=0.9)
        ax.plot(
            get("mean" if not i else "active_at_read"),
            color=col,
            lw=1.65,
            label="rep " + str(rep),
        )
    if not i:
        ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=10)
        ax.axhline(190, ls=":", color=sub, zorder=0)
        ax.set_xticks([])
        ax.set_ylabel("选择分")
    else:
        ax.set(
            ylim=(-1.8, 37),
            yticks=[0, 21, 36],
            xticks=[0, 50, 100, 150, 199],
            ylabel="条 / 通道",
        )
        ax.axhline(21, ls=":", color=sub)
        for x, s in [(49, "180 s  ·  150 s 采样"), (149, "330 s  ·  270 s 采样")]:
            ax.text(
                x,
                28,
                s,
                ha="center",
                size=10,
                color=sub,
                bbox=dict(fc="white", ec="none", alpha=0.8, pad=1),
            )
        ax.text(1, -0.31, "代", transform=ax.transAxes, ha="right", fontsize=10)
B = panel(
    0.507,
    0.632,
    0.463,
    0.276,
    "B",
    "七场盲考  /  每格 32 个同种子样本",
    "前四列为四核心。最后一列须三次读出全部通过，冻结臂从 60 s 停止突触更新。",
)
ax = B(0.142, 0.14, 0.97, 0.78)
m = np.array([[data[a][f][0].sum() for f in fields] for a in arms])
ax.imshow(m, cmap=cmap, vmin=0, vmax=32, aspect="auto")
for (i, j), v in np.ndenumerate(m):
    ax.text(
        j,
        i,
        str(v),
        ha="center",
        va="center",
        size=16,
        color="white" if v > 20 else ink,
        weight="bold" if i == 3 else "normal",
    )
for y in [2.5, 3.5]:
    ax.axhline(y, color=coral, lw=2)
ax.axvline(3.5, color="white", lw=3)
ax.set_xticks(
    range(7), ["前膝", "后膝", "增益", "爬行 40", "爬行 32", "Hex12", "A→B→A"]
)
ax.set_yticks(range(5), labels)
ax.get_yticklabels()[3].set_color(coral)
C = panel(
    0.03,
    0.33,
    0.36,
    0.277,
    "C",
    "跨损伤与未见形态  /  纯读速度",
    "每点一颗种子，横线为中位数。虚线为 40 mm/s，通过还须保持直立。",
)
allv = np.concatenate([data[a][f][1] for a in arms for f in ["ABA", "Hex12"]])
for i, f in enumerate(["ABA", "Hex12"]):
    ax = C(0.11 + i * 0.46, 0.18, 0.51 + i * 0.46, 0.72)
    ax.grid(axis="y", color=grid)
    ax.axhline(40, c=coral, lw=1.2, ls="--")
    for j, a in enumerate(arms):
        v = data[a][f][1]
        ax.scatter(
            j + np.random.default_rng(7).uniform(-0.25, 0.25, len(v)),
            v,
            s=14,
            alpha=0.64,
            color=palette[j],
            lw=0,
        )
        ax.plot([j - 0.34, j + 0.34], [np.median(v)] * 2, c=ink, lw=2)
    ax.set_xticks(range(5), ["A", "B", "C", "ATP", "冻结"])
    ax.set_ylim(min(-15, allv.min() - 12), max(65, allv.max() + 12))
    ax.set_title(["A→B→A  三段最慢", "Hex12  零样本"][i], size=11.5, pad=8)
    if not i:
        ax.set_ylabel("mm/s")
    else:
        ax.set_yticklabels([])
D = panel(
    0.41,
    0.33,
    0.56,
    0.277,
    "D",
    "270 s 突触 X 光  /  36 维候选池",
    "每种身体上行为 C 无成本，下行为 C-ATP。频率与有效权重均含关闭槽，权重使用平方根色阶。",
)
detail = table("synapse_xray.csv")
for idx, (key, cm, name) in enumerate(
    [("frequency", cmap, "活跃频率"), ("mean_abs_mw", fire, "平均 |m·w|")]
):
    z = np.array(
        [
            [
                float(r[key])
                for r in detail
                if r["seconds"] == "270" and r["arm"] == a and r["body"] == b
            ]
            for b in bodies
            for a in arms[2:4]
        ]
    )
    ax = D(0.126, 0.51 if not idx else 0.20, 0.868, 0.795 if not idx else 0.485)
    im = ax.imshow(
        z,
        aspect="auto",
        cmap=cm,
        norm=PowerNorm(
            0.5 if idx else 1, vmin=0, vmax=max(z.max(), 1e-9) if idx else 1
        ),
    )
    ax.set_yticks([0.5, 2.5, 4.5], bodies)
    for x in [15.5, 29.5, 32.5]:
        ax.axvline(x, c="white", lw=1.6)
    for y in [1.5, 3.5]:
        ax.axhline(y, c="white", lw=1.8)
    if not idx:
        ax.set_xticks([])
    else:
        ax.set_xticks(range(36), features, fontsize=9, rotation=70, ha="right")
    cax = D(0.895, 0.54 if not idx else 0.23, 0.906, 0.753 if not idx else 0.44)
    cb = fig.colorbar(
        im, cax=cax, ticks=[0, im.norm.vmax / 4, im.norm.vmax] if idx else [0, 0.5, 1]
    )
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=9)
    cb.ax.set_title(name, fontsize=9, pad=6, loc="left")
E = panel(
    0.03,
    0.039,
    0.534,
    0.266,
    "E",
    "断连关节与完好关节  /  相对 60 s 的活跃数变化",
    "五个断连场等权。浅色带表示 60–300 s 断连期，实线为断连组，虚线为完好组。两图纵轴相同。",
)
local = table("joint_pruning.csv")
for j, a in enumerate(arms[2:4]):
    ax = E(0.078 + 0.486 * j, 0.15, 0.476 + 0.486 * j, 0.691)
    ax.axvspan(60, 300, color="#EDF3F6")
    ax.grid(axis="y", color=grid)
    xx = np.arange(0, 331, 30)
    for hit, color in [(1, coral), (0, sea)]:
        y = np.array(
            [
                np.mean(
                    [
                        float(r["M_active"])
                        for r in local
                        if r["arm"] == a
                        and int(r["seconds"]) == t
                        and int(r["disconnected_group"]) == hit
                    ]
                )
                for t in xx
            ]
        )
        ax.plot(
            xx[2:],
            y[2:] - y[2],
            color=color,
            ls="-" if hit else "--",
            lw=2,
            marker="o" if hit else "s",
            markersize=4,
            markerfacecolor="white" if not hit else color,
        )
    ax.set_title(labels[2 + j], size=12)
    ax.set_ylim(-1.8,1.8)
    if j: ax.text(.5,.67,"两组均从未开门",ha="center",color=sub,transform=ax.transAxes)
    ax.set(xticks=[60, 120, 180, 240, 300, 330], xlim=(54, 336))
    ax.set_xlabel("生命时间（s）", size=10)
    if not j:
        ax.set_ylabel("变化量（条）")
F = panel(
    0.584,
    0.039,
    0.386,
    0.266,
    "F",
    "工程审计  /  CPU 32 线程",
    "计时范围为控制器单拍，含主生命及只读克隆。全部断连检查覆盖每个物理子步。",
)
ax = F(0.19, 0.365, 0.93, 0.78)
ms = [audit["p99_ms_by_arm"][a] for a in arms]
ax.barh(range(5), ms, color=palette, height=0.55)
for i, v in enumerate(ms):
    ax.text(v + 0.004, i, f"{v:.4f} ms", va="center", size=10)
ax.axvline(0.2, color=coral, ls="--")
ax.set(
    xlim=(0, 0.22),
    xticks=[0, 0.05, 0.1, 0.15, 0.2],
    yticks=range(5),
    yticklabels=labels,
)
ax.invert_yaxis()
ax.set_xlabel("各臂最慢单例 p99（ms）", size=10)
fig.text(
    0.602,
    0.079,
    f"断连力矩最大值  0.0    /    {audit['total_disconnected_checks']:,} 次检查",
    size=12,
    color=sea,
    weight="bold",
)
fig.text(
    0.602,
    0.057,
    "旧臂逐位回放  672 / 672     ·     置换  48 组 / 冠军     ·     单元测试  10 万组 / 冠军",
    size=10.5,
    color=sub,
)
fig.savefig(
    "figures/s15c3_atp_sparse_synaptogenesis.png",
    dpi=200,
    facecolor=fig.get_facecolor(),
)
