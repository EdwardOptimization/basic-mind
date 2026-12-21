import env
import json
from analysis import R, arms, features, table
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib import font_manager
from pathlib import Path

font = Path.home() / ".local/share/fonts/NotoSerifCJKsc-Regular.otf"
if font.exists():
    font_manager.fontManager.addfont(font)
ink = "#172D42"
muted = "#536D80"
grid = "#DCE6ED"
palette = ["#2568A4", "#C66525", "#008579", "#89749E"]
plt.rcParams.update(
    {
        "font.family": ["DejaVu Sans", "Noto Serif CJK SC"],
        "font.size": 11,
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "xtick.color": muted,
        "ytick.color": muted,
        "text.color": ink,
        "axes.labelcolor": muted,
        "axes.axisbelow": True,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)


def title(ax, i, txt):
    ax.set_title(i + "   " + txt, loc="left", fontsize=15, color=ink, pad=15)
    ax.grid(axis="y", color=grid, lw=0.8)


def main():
    summary = json.loads((R / "summary.json").read_text())
    data = summary["blind"]
    audit = json.loads((R / "audit.json").read_text())
    fig = plt.figure(figsize=(18, 14), facecolor="white")
    gs = fig.add_gridspec(
        3,
        2,
        left=0.065,
        right=0.958,
        top=0.876,
        bottom=0.092,
        hspace=0.52,
        wspace=0.23,
        height_ratios=[1, 1, 1.03],
    )
    ax = [fig.add_subplot(gs[i, j]) for i in range(3) for j in range(2)]
    fig.text(0.063, 0.955, "感受器适应与自主突触发生", fontsize=25)
    fig.text(
        0.064,
        0.924,
        "S1.5-C2   /   每臂 51,200 条训练生命    ·    32 颗盲种配对    ·    纯读克隆冻结慢变量",
        fontsize=13,
        color=muted,
    )
    handles = [Line2D([], [], lw=6, color=c) for c in palette]
    fig.legend(
        handles,
        ["A  固定 21", "B  全开 AGC", "C  自主 AGC", "C  伤后冻结"],
        loc="upper right",
        bbox_to_anchor=(0.962, 0.978),
        frameon=False,
        ncol=4,
        handlelength=1.1,
        columnspacing=1.45,
        fontsize=12,
    )
    a, b, c, d, e, f = ax
    title(a, "01", "等预算演化  /  每代群体均分")
    ev = table("evolution.csv")
    for i in range(3):
        for rep in (0, 1):
            y = np.array(
                [
                    float(r["mean"])
                    for r in ev
                    if int(r["arm_id"]) == i and int(r["rep"]) == rep
                ]
            )
            for h in [0, 100]:
                a.plot(
                    np.arange(h + 3, h + 99),
                    np.convolve(y[h : h + 100], np.ones(5) / 5, "valid"),
                    lw=1.8,
                    ls="--" if rep else "-",
                    alpha=0.88,
                    color=palette[i],
                )
    a.axvline(100.5, color=muted, lw=1, ls="--")
    a.set(
        xlim=(1, 200),
        xticks=[1, 50, 100, 150, 200],
        xlabel="代次    ·    5 代均值    ·    实线 rep0，虚线 rep1",
    )
    for u, s in [(0.22, "180 s"), (0.72, "330 s")]:
        a.text(
            u,
            0.94,
            s,
            ha="center",
            va="top",
            transform=a.transAxes,
            color=muted,
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"),
        )

    def grouped(ax, keys, labels):
        x = np.arange(len(keys))
        for i, arm in enumerate(arms):
            items = [data[arm][k] for k in keys]
            bars = ax.bar(
                x + (i - 1.5) * 0.19,
                [r["count"] * 100 / r["n"] for r in items],
                width=0.166,
                color=palette[i],
            )
            for bar, r in zip(bars, items):
                if not r["count"]:
                    ax.plot(
                        [bar.get_x(), bar.get_x() + bar.get_width()],
                        [0, 0],
                        color=palette[i],
                        lw=3,
                        clip_on=False,
                        solid_capstyle="butt",
                    )
            ax.bar_label(
                bars, labels=[str(r["count"]) for r in items], padding=3, fontsize=10
            )
        ax.set(
            ylim=(0, 114),
            yticks=[0, 25, 50, 75, 100],
            xticks=x,
            xticklabels=labels,
            ylabel="通过率（%）",
        )

    title(b, "02", "四核心与同种四通  /  柱顶为通过数")
    grouped(b, ["core", "all4"], ["四场合计  /  128", "同种子全部通过  /  32"])
    title(c, "03", "单伤克隆与连续故障  /  各场 32 颗盲种")
    grouped(
        c,
        ["front10", "rear160", "gain03", "mask40", "mask32", "Hex12", "ABA"],
        ["前膝", "后膝", "低增益", "爬行40", "爬行32", "六足", "三段全通"],
    )
    for lab in c.texts:
        lab.set_fontsize(8)
    title(d, "04", "出生后 5 秒  /  分组最大 RMS 除以节律平均 RMS")
    rms = table("agc_rms.csv")
    for i, arm in enumerate("BC"):
        for k, n in enumerate([8, 6, 12]):
            rows = [
                r
                for r in rms
                if r["split"] == "blind" and r["arm"] == arm and int(r["channels"]) == n
            ]
            y = 5 - 3 * i - k
            raw, agc = [
                max(float(r[key]) for r in rows)
                for key in ("raw_relative", "agc_relative")
            ]
            d.plot([agc, raw], [y, y], lw=2, color=grid)
            d.scatter(
                raw, y, facecolors="white", edgecolors=palette[1 + i], s=60, zorder=4
            )
            d.scatter(agc, y, color=palette[1 + i], s=60, zorder=4)
            for val in (agc, raw):
                d.annotate(
                    f"{val:.2f}",
                    (val, y),
                    xytext=(9, -4),
                    textcoords="offset points",
                    fontsize=10,
                )
    ratios = [
        float(r["agc_ratio"])
        for r in table("agc_per_seed.csv")
        if r["split"] == "blind" and r["arm"] == "C"
    ]
    d.set(
        yticks=range(6),
        yticklabels=["C  六足", "C  爬行", "C  四足", "B  六足", "B  爬行", "B  四足"],
        ylim=(-0.6, 5.6),
        xlabel=f"空心为原值，实心为 AGC    ·    逐种子计算时 C 有 {sum(v >= 3 for v in ratios)}/{len(ratios)} 组比值 ≥ 3",
    )
    d.axvline(3, ls="--", lw=1, color=muted)
    d.set_xlim(0, d.get_xlim()[1] * 1.12)
    title(e, "05", "C 自主突触  /  曾长出与活跃的通道占比")
    e.grid(False)
    bodies = ["Quad8", "Crawler6", "Hex12"]
    x = table("retention_330.csv")
    mat = np.array(
        [
            [float(r[key]) for r in x if r["body"] == body]
            for body in bodies
            for key in ("ever_frequency", "freq_270", "freq_330")
        ]
    )
    cm = LinearSegmentedColormap.from_list(
        "density", ["#EFF4F8", "#9DDBCB", "#29958C", "#084660"]
    )
    im = e.imshow(mat, aspect="auto", vmin=0.85, vmax=1, cmap=cm)
    e.set(
        yticks=range(9),
        yticklabels=[
            f"{name}  {lab}" for name in bodies for lab in ("曾开", "270 s", "330 s")
        ],
        xticks=range(36),
        xticklabels=[str(i) for i in range(16)]
        + [
            "up",
            "gx",
            "gy",
            "gz",
            "ωx",
            "ωy",
            "ωz",
            "vx",
            "vy",
            "vz",
            "z",
            "cos",
            "sin",
            "dist",
            "q",
            "dq",
            "u",
            "Q",
            "|Q|",
            "V",
        ],
    )
    for y in [2.5, 5.5]:
        e.axhline(y, color="white", lw=2)
    e.tick_params(axis="y", labelsize=9)
    e.tick_params(axis="x", labelsize=9, rotation=90)
    for boundary in [15.5, 29.5, 32.5]:
        e.axvline(boundary, color="white", lw=2)
    cb = fig.colorbar(
        im,
        ax=e,
        orientation="horizontal",
        aspect=48,
        pad=0.27,
        fraction=0.065,
        ticks=[0.85, 0.90, 0.95, 1],
    )
    cb.outline.set_visible(False)
    cb.set_ticklabels(["85%", "90%", "95%", "100%"])
    title(f, "06", "C 每通道活跃数  /  候选上限 36")
    f.axvspan(60, 300, color="#E8F1F5", alpha=0.75)
    for body, col, mark in zip(
        bodies, ["#174C72", "#008579", "#CA772E"], ["o", "s", "^"]
    ):
        rows = [r for r in summary["structure"] if r["body"] == body]
        f.plot(
            [r["seconds"] for r in rows],
            [r["M_active"] for r in rows],
            label=body,
            marker=mark,
            lw=2,
            color=col,
            ms=4,
        )
    f.set(
        ylim=(-0.03 * max(0.01, f.get_ylim()[1]), 1.20 * max(0.01, f.get_ylim()[1])),
        xticks=[0, 30, 60, 120, 180, 240, 270, 300, 330],
        xlim=(-4, 335),
    )
    f.axhline(36, lw=0.8, ls=":", color=muted)
    f.set_yticks([0, 10, 20, 30, 36])
    f.legend(frameon=False, ncol=3, loc="upper left", fontsize=10)
    f.set_xlabel(
        f"生命时间（s）   ·   最慢单例 p99 {audit['max_p99_ms']:.4f} ms   ·   断连力矩 0"
    )
    fig.text(
        0.065,
        0.031,
        "活跃定义为 m > 0。热图从左至右依次为振荡、躯干与目标、本地和群体本体感受。阴影为伤期，300 s 修复。冻结臂从 60 s 起固定 C 的全部突触状态。",
        color=muted,
        fontsize=11,
    )
    fig.savefig("figures/s15c2_agc_abc_synaptogenesis.png", dpi=210)


if __name__ == "__main__":
    main()
