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
    fig.text(0.063, 0.955, "固定 21 条突触在本轮领先", fontsize=25)
    fig.text(
        0.064,
        0.924,
        "S1.5-C   /   每臂 25,600 条训练生命    ·    32 颗盲种配对    ·    纯读克隆不更新",
        fontsize=13,
        color=muted,
    )
    handles = [Line2D([], [], lw=6, color=c) for c in palette]
    fig.legend(
        handles,
        ["A  固定 21", "B  全开 36", "C  自主 36", "C  伤后冻结"],
        loc="upper right",
        bbox_to_anchor=(0.962, 0.978),
        frameon=False,
        ncol=4,
        handlelength=1.1,
        columnspacing=1.45,
        fontsize=12,
    )
    a, b, c, d, e, f = ax
    title(a, "01", "等预算演化  /  每代综合分")
    ev = table("evolution.csv")
    for i in range(3):
        y = np.array([float(r["mean"]) for r in ev if int(r["arm_id"]) == i])
        a.plot(np.arange(1, 201), y, color=palette[i], alpha=0.24, lw=1)
        for h in [0, 100]:
            a.plot(
                np.arange(h + 3, h + 99),
                np.convolve(y[h : h + 100], np.ones(5) / 5, "valid"),
                lw=2,
                color=palette[i],
            )
    a.axvline(100.5, color=muted, lw=1, ls="--")
    a.set(
        xlim=(1, 200),
        xticks=[1, 50, 100, 150, 200],
        xlabel="代次    ·    浅线为原值，深线为 5 代均值",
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

    title(b, "02", "四核心与同颗四通  /  柱顶为通过数")
    grouped(b, ["core", "all4"], ["四场合计  /  128", "同种子全部通过  /  32"])
    title(c, "03", "健康风暴与陌生身体  /  虚线为参考线")
    # Two physically distinct axes inside one panel.
    c.set_axis_off()
    for j, (key, lab, thr) in enumerate(
        [
            ("storm", "Crawler6 风暴均速（mm/s）", 80),
            ("Hex12", "Hex12 通过数（共 32）", 24),
        ]
    ):
        z = c.inset_axes([0.05 + j * 0.52, 0, 0.425, 1])
        values = [data[arm][key]["mean" if j == 0 else "count"] for arm in arms]
        z.grid(axis="y", color=grid)
        z.axhline(thr, ls="--", lw=1, color=muted)
        bars = z.bar(range(4), values, color=palette, width=0.66)
        z.bar_label(
            bars,
            labels=[f"{v:.1f}" if abs(v) > 0.1 else f"{v:.3f}" for v in values]
            if not j
            else [str(v) for v in values],
            padding=3,
        )
        z.set(
            xticks=range(4),
            xticklabels=["A", "B", "C", "冻结"],
            xlabel=lab,
            ylim=(
                -13 if not j else 0,
                max(thr, max(values)) * 1.22 if not j else 36,
            ),
        )
    title(d, "04", "连续多故障  /  分段与三通（各 32）")
    grouped(
        d,
        ["ABA_A1", "ABA_B", "ABA_A2", "ABA"],
        ["前膝 A₁", "后膝 B", "再伤 A₂", "三段全通"],
    )
    title(e, "05", "C 自主突触  /  生命第 270 s 的活跃频率")
    e.grid(False)
    bodies = ["Quad8", "Crawler6", "Hex12"]
    x = table("synapse_xray.csv")
    mat = np.array(
        [
            [
                float(r["frequency"])
                for r in x
                if r["body"] == body and r["seconds"] == "270"
            ]
            for body in bodies
        ]
    )
    cm = LinearSegmentedColormap.from_list(
        "density", ["#EFF4F8", "#9DDBCB", "#29958C", "#084660"]
    )
    im = e.imshow(mat, aspect="auto", vmin=0, vmax=0.012, cmap=cm)
    e.set(
        yticks=range(3),
        yticklabels=bodies,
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
        ticks=[0, 0.003, 0.006, 0.009, 0.012],
    )
    cb.outline.set_visible(False)
    cb.set_ticklabels(["0%", "0.3%", "0.6%", "0.9%", "1.2%"])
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
        ylim=(-0.005, 0.22),
        yticks=[0, 0.05, 0.10, 0.15, 0.20],
        xticks=[0, 30, 60, 120, 180, 240, 270, 300, 330],
        xlim=(-4, 335),
    )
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
    fig.savefig("figures/s15c_abc_synaptogenesis.png", dpi=210)


if __name__ == "__main__":
    main()
