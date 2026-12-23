from analysis import *
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager as fm, ticker

font = "/mnt/c/Windows/Fonts/msyh.ttc"
fm.fontManager.addfont(font)
plt.rcParams.update(
    {
        "font.family": fm.FontProperties(fname=font).get_name(),
        "font.size": 10,
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#bccad5",
        "xtick.color": "#40566A",
        "ytick.color": "#40566A",
        "axes.labelcolor": "#40566A",
        "text.color": "#172F43",
    }
)
colors = ["#007D75", "#D37D24", "#5963B4"]
labels = ["A  同构", "B  平坦时间常数", "C  无门控"]
bl = ["Quad8", "Crawler6", "Hex12*"]
data = read()


def get(b, c, i, j=0):
    return data[b, c][i * 3 : i * 3 + 3, :, j].mean(1)


def build():
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.9))
    fig.subplots_adjust(
        left=0.07, right=0.98, top=0.82, bottom=0.13, wspace=0.29, hspace=0.48
    )
    fig.text(
        0.048,
        0.935,
        "S3-B0   |   同构皮层的延迟执行、静默与形态迁移",
        fontsize=20,
        weight="bold",
    )
    fig.text(
        0.05,
        0.891,
        "原生 MuJoCo  FP64   /   9 个冻结基因组   /   每具身体 32 个配对世界   /   * Hex12 在选冠后首次使用",
        fontsize=11,
        color="#496076",
    )
    for ax, title in zip(
        axs.flat,
        [
            "A    2.5 秒后的有向进度",
            "B    延迟延长至 4.5 秒",
            "C    静默期控制强度",
            "D    陌生码后的安静比例",
            "E    同一 DNA 改变皮层宽度",
            "F    同构臂的时间常数梯度",
        ],
    ):
        ax.set_title(title, loc="left", fontsize=13, pad=11)
        ax.grid(axis="y", color="#e2e9ed", lw=0.8)
        ax.set_axisbelow(True)
    for ax, c, j, label, sc in zip(
        axs.flat,
        ["N64", "long", "N64", "N64"],
        [0, 0, 1, 2],
        ["K  × 1,000", "K  × 1,000", "控制 RMS", "通过率（%）"],
        [1000, 1000, 1, 100],
    ):
        for i in range(3):
            x = np.arange(3) + (i - 1) * 0.24
            ys = np.array([get(b, c, i, j) for b in all_bodies]) * sc
            ax.bar(
                x, ys.mean(1), width=0.20, color=colors[i], alpha=0.75, label=labels[i]
            )
            for k in range(3):
                ax.scatter(
                    x + 0.045 * (k - 1),
                    ys[:, k],
                    color=colors[i],
                    s=19,
                    edgecolor="white",
                    linewidth=0.6,
                    zorder=4,
                )
        ax.set_xticks(range(3), bl)
        ax.set_ylabel(label)
        ax.axhline(0, color="#788997", lw=0.8)
        if j == 2:
            ax.set_ylim(0, 106)
        if j == 1:
            ax.set_ylim(bottom=0)
    ax = axs[1, 1]
    for i in range(3):
        for bb, style in [(bodies, "-"), (["hex"], "--")]:
            vals = [np.mean([get(b, c, i) for b in bb]) * 1000 for c in cases[:3]]
            ax.plot(
                [0, 1, 2],
                vals,
                style,
                color=colors[i],
                marker="o" if style == "-" else "s",
                ms=4,
            )
    ax.set_xticks([0, 1, 2], [32, 64, 128])
    ax.set_ylabel("K  × 1,000")
    ax.set_xlabel("实线为两训练体均值，虚线为 Hex12")
    ax.axhline(0, color="#788997", lw=0.8)
    ax = axs[1, 2]
    for i, d in enumerate(champions()[:3]):
        r = np.zeros(92)
        lib.profile(p(d), 0, p(r))
        ax.plot(
            np.linspace(0, 1, 64),
            0.02 / r[:64],
            color=["#007D75", "#3B77AB", "#A05070"][i],
            lw=2,
            label=names[i],
        )
    ax.set_yscale("log")
    ax.legend(frameon=False, fontsize=9)
    ax.set_xlabel("皮层坐标")
    ax.set_ylabel("名义时间常数  0.02 / α（秒）")
    handles, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        lab,
        ncol=3,
        loc="upper right",
        bbox_to_anchor=(0.985, 0.955),
        frameon=False,
    )
    fig.text(
        0.05,
        0.035,
        "A–D  柱为三条进化线均值，点为单个冠军的世界均值。K 等权混合平移与偏航。陌生码安静按整个 Go 窗口 RMS < 0.05 判定。",
        color="#496076",
    )
    fig.savefig("figures/s3b0_isomorphic_streamblock_3d.png", dpi=240)


if __name__ == "__main__":
    build()
