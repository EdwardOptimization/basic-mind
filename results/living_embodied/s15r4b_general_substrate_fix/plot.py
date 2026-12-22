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

s = q["arms"]
fig, axes = plt.subplots(2, 3, figsize=(18, 10.8))
fig.subplots_adjust(
    left=0.056, right=0.971, bottom=0.117, top=0.826, wspace=0.31, hspace=0.56
)
fig.text(
    0.048, 0.944, "S1.5-R4b    |    通用循环动力学与相对感知", fontsize=24, weight="bold"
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
for r in ("0","1"):
    mat=np.array(q["eigen"]["gen0"][r]["J"]["values"])
    ax.scatter(*mat[:,:2].T,marker=".",color="#8298a3",s=36,label="初始 J" if r=="0" else None)
ax.set_aspect("equal", adjustable="datalim")
ax.legend(ncol=5, fontsize=8, loc="lower center", bbox_to_anchor=(0.5,-.02), handletextpad=.1, columnspacing=.5)
ax.margins(y=.25)
ax.set_ylabel("虚部")
ax.set_xlabel("实部    |    虚线为单位圆")
ax = axes[1, 1]
title(ax, "05   各关节速度突触权重")
grid(ax)
xr = list(csv.DictReader(open("results/w_dq_xray.csv")))
groups = [(a, k) for a in "BD" for k in ["live", "broken", "weakened"]]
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
        positions=np.arange(6) + pos,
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
ax.set_xlim(-0.6, 5.6)
ax.margins(y=0.20)
ax.legend(ncol=2, loc="upper left", fontsize=10)
ax.set_xticks(np.arange(6), ["B 完好", "B 断路", "B 减益", "D 完好", "D 断路", "D 减益"],fontsize=10)
ax.set_xlabel("按伤后状态配对，箱体为四分位距，隐藏离群点")
ax = axes[1, 2]
title(ax, "06   伤后可塑性与冻结对照")
grid(ax)
for j, (metric,label) in enumerate([("hit6","六向命中"),("waypoint_pass","航点过关"),("switch_hit","前后均命中")]):
    for i,(a,col) in enumerate([("A",colors[0]),("D",colors[3])]):
        for off,key,alpha in [(-.08,a,1.),(.08,a+"-NoPlastic",.35)]:
            ax.bar(j+.38*(i-.5)+off,100*s[key][metric],width=.15,color=col,alpha=alpha,
                   label=(a if alpha==1 else a+" 冻结") if not j else None)
ax.set_xticks(range(3),["六向命中","航点过关","前后均命中"])
ax.set_ylabel("五场比例（%）")
ax.set_ylim(0,max(1,ax.get_ylim()[1]*1.27))
ax.legend(ncol=2,loc="upper left",fontsize=9)
ax.set_xlabel("冻结组在 60 秒后保持突触五态不变")
fig.text(
    0.05,
    0.027,
    f"全局 Holm 校正后 {q['holm']['rejections']} / 100 项显著。推断限于已选冠军。谱图中 W 为循环权重，J 为零输入原点雅可比。线性谱无法单独确认极限环。",
    fontsize=11,
    color="#486578",
)
fig.savefig("figures/s15r4b_general_substrate_fix.png", dpi=240)
