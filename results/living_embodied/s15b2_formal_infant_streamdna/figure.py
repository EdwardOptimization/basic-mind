"""Six-panel scientific summary from audited records. No simulation."""

import os, json, csv
from pathlib import Path

os.environ.update(
    MPLCONFIGDIR=str(Path("tmp/mpl").resolve()),
    XDG_CACHE_HOME=str(Path("tmp/cache").resolve()),
    TMPDIR=str(Path("tmp").resolve()),
)
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.ticker import PercentFormatter

from matplotlib.patches import FancyBboxPatch
from stats import ARMS, FIELDS, R

for filename in ("msyh", "msyhbd"):
    font = Path("/mnt/c/Windows/Fonts") / (filename + ".ttc")
    fm.fontManager.addfont(font)
navy = "#112C44"
teal = "#007F76"
blue = "#3464B3"
rust = "#B75227"
red = "#AD3736"
gray = "#687E92"
faint = "#DDE7EC"
colors = [teal, blue, "#94A6B6", "#BC622B", "#7356A3"]
mpl.rcParams.update(
    {
        "font.family": fm.FontProperties(fname=font).get_name(),
        "font.size": 11,
        "axes.unicode_minus": False,
        "text.color": navy,
        "axes.labelcolor": gray,
        "xtick.color": gray,
        "ytick.color": gray,
        "axes.edgecolor": faint,
        "axes.spines.left": False,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "legend.frameon": False,
        "legend.fontsize": 10,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "lines.linewidth": 2.2,
    }
)
s = json.loads((R / "summary.json").read_text())
audit = json.loads((R / "audit.json").read_text())
ev = np.genfromtxt(R / "evolution.csv", names=True, delimiter=",")
sel = list(csv.DictReader((R / "selection.csv").open()))
fig = plt.figure(figsize=(19.6, 11.4), facecolor="#F2F6F8")
grid = fig.add_gridspec(
    2, 3, left=0.053, right=0.969, top=0.815, bottom=0.123, wspace=0.235, hspace=0.49
)
axs = [fig.add_subplot(item) for item in grid]
for i, ax in enumerate(axs):
    x, y, w, h = ax.get_position().bounds
    fig.add_artist(
        FancyBboxPatch(
            (x - 0.034, y - 0.062),
            w + 0.051,
            h + 0.122,
            boxstyle="round,pad=0.002,rounding_size=0.012",
            fc="white",
            ec="#E1EAF0",
            lw=0.9,
            transform=fig.transFigure,
            zorder=-1,
        )
    )
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E8EFF3", linewidth=0.85)


def title(i, head, note):
    ax = axs[i]
    ax.text(
        -0.078,
        1.126,
        chr(65 + i),
        fontsize=14,
        color=teal,
        weight="bold",
        transform=ax.transAxes,
    )
    ax.text(-0.002, 1.126, head, fontsize=14, weight="bold", transform=ax.transAxes)
    ax.text(-0.078, 1.044, note, fontsize=10.2, color=gray, transform=ax.transAxes)


def legend(ax, **kwargs):
    ax.legend(
        ncol=kwargs.pop("ncol", 2), handlelength=1.45, columnspacing=1.1, **kwargs
    )


def curve(ax, key, rep, color, label, ls="-"):
    y = ev[key][ev["rep"] == rep]
    ax.plot(
        np.arange(3, 201, 5), y.reshape(40, 5).mean(1), ls, color=color, label=label
    )


def evolution():
    title(0, "两组独立演化", "训练群体成功率，每 5 代平均 · 竖线处从 180 s 切至 330 s")
    a = axs[0]
    for r in (0, 1):
        curve(a, "pass", r, colors[r], f"rep{r}")
    a.set(
        xlim=(0, 200), ylim=(-0.02, 1.06), xlabel="代数", xticks=[0, 50, 100, 150, 200]
    )
    a.axvline(100, c=gray, ls=":", lw=1.3)
    a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    legend(a, loc="upper left")


def selection(i):
    title(i, "终选的双体健康线", "每点为一个候选 · 双体均速须进入右上区域，另验直立")
    a = axs[i]
    q, c = ([float(z[k]) for z in sel] for k in ("quad_health", "crawler_health"))
    hi = max(110, max(q) * 1.13, max(c) * 1.13)
    lo = min(0, min(q) - 4, min(c) - 4)
    a.fill_between([80, hi], 80, hi, color="#DAF1EB", alpha=0.8)
    for r in (0, 1):
        sl = slice(12 * r, 12 * (r + 1))
        a.scatter(
            q[sl],
            c[sl],
            s=58,
            color=colors[r],
            alpha=0.8,
            edgecolors="white",
            lw=0.9,
            marker=["o", "D"][r],
            label=f"rep{r}",
        )
    for j, z in enumerate(sel):
        if int(z["selected"]):
            a.scatter(
                q[j],
                c[j],
                marker="*",
                s=300,
                color=rust,
                edgecolors="white",
                zorder=5,
                label="冻结",
            )
    a.axhline(80, c=gray, lw=1, ls="--")
    a.axvline(80, c=gray, lw=1, ls="--")
    a.set(
        xlim=(lo, hi),
        ylim=(lo, hi),
        xlabel="Quad8 进展（mm/s）",
        ylabel="Crawler6 进展（mm/s）",
    )
    legend(a, loc="upper left", ncol=3)


def bars(i, pack, arms, n):
    title(i, "四核心伤场成功率", f"每场 {n} 颗种子 · 全程直立且纯读目标进展 ≥ 40 mm/s")
    a = axs[i]
    w = 0.8 / len(arms)
    for j, name in enumerate(arms):
        y = [pack[name][f]["success"] / n for f in FIELDS]
        rect = a.bar(
            np.arange(4) + w * (j - (len(arms) - 1) / 2),
            y,
            w * 0.9,
            color=colors[j],
            label=["完整", "冻结", "随机", "J18r1", "E3"][j],
        )
        a.bar_label(
            rect,
            labels=[str(round(z * n)) for z in y],
            padding=2,
            fontsize=9.5,
            color=colors[j],
        )
    a.set(
        ylim=(0, 1.28),
        xticks=np.arange(4),
        xticklabels=["双前膝", "双后膝", "膝增益", "断连 40"],
        yticks=[0, 0.25, 0.5, 0.75, 1.0],
    )
    a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    legend(a, loc="upper center", ncol=len(arms))


def response(i):
    title(i, "权重与通道响应", "开发集完整臂 · 突触 RMS 用左轴，响应度用右轴")
    a = axs[i]
    x = np.load(R / "dev.npz")["rows"][:32]
    n = np.repeat([8, 8, 8, 6], 8)[:, None]
    rms = np.sqrt(x[:, :, 15:17].sum(2) / (n * 21)).mean(0)
    a.plot(np.arange(330), rms, color=teal, label="权重 RMS")
    b = a.twinx()
    for j, label, color in [(0, "完好", blue), (1, "干预", rust)]:
        b.plot(
            (x[:, :, 11 + j] * 50 / x[:, :, 13 + j]).mean(0),
            color=color,
            label=label,
            lw=1.6,
        )
    a.axvspan(270, 300, color=faint, alpha=0.6)
    a.axvline(60, c=gray, lw=1, ls=":")
    a.set(
        xlim=(0, 330),
        ylim=(0, 1.38 * rms.max()),
        xticks=[0, 60, 120, 180, 240, 300],
        xlabel="生命时间（s） · 阴影为纯读期",
    )
    b.set_ylim(-0.15, 1.3)
    a.legend(
        handles=a.lines[:1] + b.lines[:2],
        ncol=3,
        loc="upper left",
        columnspacing=1.0,
        handlelength=1.25,
    )


def safety(i):
    title(i, "安全与延迟审计", "MuJoCo 4.2.0 · FP64 动力学 · CPU / OpenMP")
    a = axs[i]
    a.axis("off")
    if "tests" in audit:
        tests = [audit["tests"]]
        latency = max(
            audit["max_original_p99_ms"],
            audit["max_replay_p99_ms"],
            audit.get("blind_replay_max_p99_ms", 0),
        )
    else:
        tests = list(audit["tests_on_last_centers"].values())
        latency = audit["selection_replay_p99_max_ms"]
    vals = [
        ("基因净载荷", "240 B"),
        ("断连力矩最大绝对值", "0.0"),
        ("48 组置换最大误差", f"{max(t['max_action_error'] for t in tests):.2e}"),
        ("四轴姿态响应", "4 / 4"),
        ("10 万组奇对称误差与零漂移", "0.0 / 0.0"),
        ("最慢单例 p99", f"{latency * 1000:.2f} μs  /  200 μs"),
    ]
    for k, (label, value) in enumerate(vals):
        y = 0.92 - 0.165 * k
        a.text(-0.04, y, label, va="center", transform=a.transAxes, fontsize=12)
        a.text(
            0.995,
            y,
            value,
            ha="right",
            va="center",
            transform=a.transAxes,
            weight="bold",
            color=teal,
            fontsize=12,
        )
        a.plot(
            [-0.04, 1],
            [y - 0.078, y - 0.078],
            transform=a.transAxes,
            lw=1,
            color=faint,
            clip_on=False,
        )


def health(i):
    title(i, "开发集健康进展", "每点一颗种子 · 横线为均值，虚线为 80 mm/s 门槛")
    a = axs[i]
    x = np.load(R / "dev.npz")["rows"]
    a.axhline(80, c=rust, lw=1.6, ls="--")
    for j, idx in enumerate((0, 24)):
        y = x[idx : idx + 8, 10:30, 0].mean(1) * 20
        a.scatter(j + np.linspace(-0.17, 0.17, 8), y, color=colors[j], alpha=0.7, s=60)
        a.plot([j - 0.25, j + 0.25], [y.mean()] * 2, c=navy)
        a.text(j + 0.27, y.mean(), f"{y.mean():.1f}", va="center", weight="bold")
    a.set(
        xticks=[0, 1],
        xticklabels=["Quad8", "Crawler6"],
        xlim=(-0.48, 1.55),
        ylabel="目标进展（mm/s）",
        xlabel="10–30 s · 每体 8 颗，含翻倒",
    )


def no_selection():
    selection(1)
    title(2, "健康期的两种身体", "每 5 代平均 · 实线为 Quad8，点线为 Crawler6")
    a = axs[2]
    for r in (0, 1):
        curve(a, "quad_health", r, colors[r], f"rep{r}")
        curve(a, "crawler_health", r, colors[r], "_crawler", ls=":")
    a.axhline(80, c=rust, lw=1.4, ls="--")
    a.set(ylim=(-12,101), xlim=(0, 200), xlabel="代数", ylabel="目标进展（mm/s）")
    legend(a, loc="upper left")
    title(3, "终选的逐场成功率", "每组 12 个候选 × 8 颗验证种子 · 仅描述候选池")
    a = axs[3]
    z = np.load(R / "selection.npz")["c"].reshape(2, 12, 4, 8, 10)
    for r in (0, 1):
        y = z[r, :, :, :, 8].mean((0, 2))
        rect = a.bar(
            np.arange(4) + (r - 0.5) * 0.36,
            y,
            width=0.32,
            color=colors[r],
            label=f"rep{r}",
        )
        a.bar_label(rect, labels=[f"{v:.0%}" for v in y], padding=2)
    a.set(
        ylim=(0, 1.25),
        xticks=np.arange(4),
        xticklabels=["双前膝", "双后膝", "膝增益", "断连 40"],
        yticks=[0, 0.25, 0.5, 0.75, 1],
    )
    a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    legend(a, loc="upper center")
    title(4, "权重与通道响应", "终选 768 条生命均值 · 左轴为权重 RMS，右轴为响应度")
    data = np.genfromtxt(R / "selection_dynamics.csv", names=True, delimiter=",")
    a = axs[4]
    b = a.twinx()

    def pooled(key):
        return data[key].reshape(2, 330).mean(0)

    a.plot(pooled("rms"), color=teal, label="权重 RMS")
    for k, label, c in [("intact", "完好", blue), ("affected", "干预", rust)]:
        b.plot(pooled(k), color=c, label=label, lw=1.6)
    a.axvspan(270, 300, color=faint, alpha=0.6)
    a.axvline(60, c=gray, lw=1, ls=":")
    a.set(
        xlim=(0, 330),
        ylim=(0, 1.33 * pooled("rms").max()),
        xticks=[0, 60, 120, 180, 240, 300],
        xlabel="生命时间（s） · 阴影为纯读期",
    )
    b.set_ylim(-0.1, max(0.65, pooled("intact").max() * 1.42))
    a.legend(
        handles=a.lines[:1] + b.lines[:2],
        ncol=3,
        loc="upper left",
        columnspacing=1.0,
        handlelength=1.25,
    )


evolution()
safety(5)
if not s["training"]["winner"]:
    no_selection()
    headline = "两组演化均未找到通过双体硬筛的候选"
    detail = "终选停止    /    24 名候选，768 条验证生命    /    未冻结冠军，开发集与正式盲考均封存"
    foot = (
        "工程探针使用两组末代中心，计时取终选回放。未开启的开发与盲考不计为失败样本。"
    )
elif not s["blind_opened"]:
    selection(2)
    bars(1, s["dev"], ARMS, 8)
    health(3)
    response(4)
    k = s["dev"][ARMS[0]]["core_pooled"]["success"]
    headline = f"开发集四场通过 {k}/32，关卡 1 未全部达标"
    detail = f"冻结 {s['training']['winner']}    /    {s['training']['discovered']} 组发现合格候选    /    24 名候选，768 条验证生命，96 条开发生命"
    foot = "历史冠军、未见六足与连续故障保持封存。健康进展与纯读进展分别计分，纯读期禁止慢更新。"
else:
    from formal_figure import render

    headline, detail, foot = render(globals())
fig.text(
    0.021,
    0.961,
    "S1.5-B2    /    Infant-StreamDNA",
    color=teal,
    fontsize=16,
    weight="bold",
)
fig.text(0.021, 0.920, headline, fontsize=23, weight="bold")
fig.text(0.022, 0.887, detail, fontsize=12, color=gray)
fig.text(0.978, 0.959, "具身智能  /  双体均衡选拔", fontsize=12, ha="right", color=gray)
fig.text(0.021, 0.026, foot, fontsize=11, color=gray)
fig.savefig("figures/s15b2_formal_infant_streamdna.png", dpi=200)
