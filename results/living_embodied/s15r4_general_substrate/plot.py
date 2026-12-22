import runtime
import json, csv
from pathlib import Path
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

font = Path("/home/quyaonan/.local/share/fonts/NotoSerifCJKsc-Regular.otf")
font_manager.fontManager.addfont(font)
ink = "#183246"
teal = "#007b78"
amber = "#bf581b"
colors = ["#476a88", "#2c8877", "#bc651d", "#734fa0"]
mpl.rcParams.update(
    {
        "font.family": font_manager.FontProperties(fname=font).get_name(),
        "font.size": 11,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.edgecolor": "#b2c3cc",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.unicode_minus": False,
        "legend.frameon": False,
    }
)


def load(s):
    return json.loads(Path("results/" + s + ".json").read_text())


q = load("summary")
audit = load("audit")
s = q["arms"]
fig, axes = plt.subplots(2, 3, figsize=(18, 10.8))
fig.subplots_adjust(
    left=0.056, right=0.971, bottom=0.117, top=0.826, wspace=0.31, hspace=0.56
)
fig.text(
    0.048, 0.944, "S1.5-R4    |    共享动力学与相对感知", fontsize=24, weight="bold"
)
fig.text(
    0.048,
    0.89,
    "A   原型振荡器    /    B   原型振荡器 + 相对感知    /    C   通用循环核    /    D   通用循环核 + 相对感知            32 个配对种子   ·   5 场盲测   ·   270 秒纯读副本",
    fontsize=13,
)
letters = "ABCD"


def title(ax, t):
    ax.set_title(t, loc="left", fontsize=14, pad=15, weight="bold", color=ink)


def grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce7ed", lw=0.8)


x = np.arange(4)
ax = axes[0, 0]
title(ax, "01   六向召回与旋转")
z = np.array([s[a]["direction_cos"] for a in letters])
mx = max(0.03, abs(z).max())
ax.imshow(z, vmin=-mx, vmax=mx, cmap="RdBu", aspect="auto")
ax.set_xticks(range(6), ["前", "后", "左", "右", "左旋", "右旋"])
ax.set_yticks(x, [f"{a}   {s[a]['hit6']:.1%}" for a in letters])
for i, j in np.ndindex(4, 6):
    ax.text(
        j,
        i,
        f"{z[i, j]:.2f}",
        ha="center",
        va="center",
        fontsize=10,
        color="white" if abs(z[i, j]) > 0.53 * mx else ink,
    )
ax.set_xlabel("行标为六向命中率，色块为方向余弦", labelpad=9)
ax.axvline(3.5, color="white", lw=2)
ax = axes[0, 1]
title(ax, "02   前进 → 停稳 → 后退")
grid(ax)
v = [s[a]["hold_err"] for a in letters]
ax.bar(x, v, color=colors, width=0.56)
ax.set_ylim(0, max(v) * 1.22)
for i, h in enumerate(v):
    ax.text(i, h + max(v) * 0.02, f"{h:.1f}", ha="center")
ax.set_xticks(
    x, [f"{a}\n{s[a]['forward_cos']:.2f} / {s[a]['backward_cos']:.2f}" for a in letters]
)
ax.set_ylabel("停稳段残速（mm/s，越低越好）")
ax.set_xlabel("柱下为前进 / 后退余弦")
ax = axes[0, 2]
title(ax, "03   零样本航点追踪")
grid(ax)
top = max(s[a][k] for k in ["waypoint_pass", "Hex12_pass"] for a in letters)
ax.set_ylim(0, max(0.08, top * 1.32))
for pos, k, c, l in [
    (-0.19, "waypoint_pass", teal, "五场"),
    (0.19, "Hex12_pass", amber, "Hex12"),
]:
    v = [s[a][k] for a in letters]
    ax.bar(x + pos, v, width=0.35, color=c, label=l)
    for i, h in enumerate(v):
        ax.text(
            i + pos, h + 0.018 * ax.get_ylim()[1], f"{h:.1%}", fontsize=9, ha="center"
        )
ax.set_ylabel("直立且推进 ≥ 40 mm/s 的比例")
ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1))
ax.set_xticks(x, [f"{a}\n{s[a]['waypoint_mm_s']: .2f}" for a in letters])
ax.set_xlabel("柱下为五场平均推进（mm/s）")
ax.legend(ncol=2, loc="upper left")
ax = axes[1, 0]
title(ax, "04   循环权重与原点雅可比谱")
ax.add_patch(Circle((0, 0), 1, fill=False, color="#879fae", linestyle="--"))
ax.axhline(0, color="#b2c3cc", lw=0.7)
ax.axvline(0, color="#b2c3cc", lw=0.7)
for i, a in enumerate("CD"):
    for k, marker in [("W", "o"), ("J", "x")]:
        mat = np.array(q["eigen"][a][k]["values"])
        ax.scatter(
            *mat[:, :2].T,
            s=44,
            marker=marker,
            color=colors[i + 2],
            label=f"{a}  {k}",
            zorder=3,
        )
ax.set_aspect("equal", adjustable="datalim")
ax.legend(ncol=2, fontsize=9, loc="upper left", handletextpad=0.3, columnspacing=0.7)
ax.set_ylabel("虚部")
ax.set_xlabel("实部    |    虚线为单位圆")
ax = axes[1, 1]
title(ax, "05   各关节速度突触权重")
grid(ax)
xr = list(csv.DictReader(open("results/w_dq_xray.csv")))
groups = [(a, k) for a in "BD" for k in ["live", "broken"]]
ax.axhline(0, color=ink, lw=0.8)
for pos, k, c, label in [
    (-0.18, "w60", teal, "60 秒"),
    (0.18, "w270", amber, "270 秒"),
]:
    data = [
        [float(r[k]) for r in xr if r["arm"] == a and r["status270"] == g]
        for a, g in groups
    ]
    ax.boxplot(
        data,
        positions=x + pos,
        widths=0.30,
        patch_artist=True,
        showfliers=False,
        boxprops=dict(facecolor=c, edgecolor=c),
        medianprops=dict(color="white", lw=2),
        whiskerprops=dict(color=c),
        capprops=dict(color=c),
        manage_ticks=False,
    )
    ax.plot([], [], color=c, lw=6, label=label)
ax.set_xlim(-0.6, 3.6)
ax.margins(y=0.20)
ax.legend(ncol=2, loc="upper left", fontsize=10)
ax.set_xticks(x, ["B 完好", "B 断路", "D 完好", "D 断路"])
ax.set_xlabel("按伤后状态配对，省略减益关节与离群点")
ax = axes[1, 2]
title(ax, "06   工程核验与统计范围")
ax.axis("off")
peak = max(
    audit[k][t]
    for k in ["selection", "blind"]
    for t in ["p99_ms", "first_verified_replay_p99_ms"]
)
err = max(
    v["parity"]
    for k in ["pre", "champion", "unpaired"]
    for v in audit[k]["arms"].values()
)
for i, (name, value) in enumerate(
    [
        (
            "原检查 / 同输入复查",
            audit["engineering"] + " / " + audit["paired_engineering"],
        ),
        ("GPU 进化", f"{audit['training']['lives']:,} 次生命"),
        ("原生回放", "1,024 选拔 + 960 盲测"),
        ("逐拍动作最大差", f"{err:.2e}"),
        ("最慢控制拍 p99", f"{peak:.4f} ms"),
        ("断路最大扭矩", "0"),
        ("全局 Holm 显著项", f"{audit['holm_rejections']} / 100"),
    ]
):
    y = 0.965 - i * 0.143
    ax.text(0.01, y, name, va="center", transform=ax.transAxes)
    ax.text(
        0.99,
        y,
        value,
        ha="right",
        va="center",
        color=amber if i == 0 else teal,
        weight="bold",
        transform=ax.transAxes,
    )
    ax.plot(
        [0.01, 0.99],
        [y - 0.065, y - 0.065],
        transform=ax.transAxes,
        color="#dce7ed",
        lw=0.8,
    )
fig.text(
    0.05,
    0.027,
    "条件推断仅针对冻结冠军。复根可提示振荡模态，单凭线性谱无法确认极限环。负速度权重也需结合闭环响应解释。",
    fontsize=11,
    color="#486578",
)
fig.savefig("figures/s15r4_general_substrate.png", dpi=180)
