"""Chinese engineering report and four-panel figure, built exclusively from measured evidence."""

import runtime
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from benchmark import SIZES

names = ["Quad8 前膝 10", "Quad8 后膝 160", "Quad8 奇膝增益 ×0.30", "Crawler6 断 40"]
labels = ["Front 10", "Rear 160", "Gain 0.30", "Crawl 40"]
blue = "#1465a8"
green = "#00876c"
dark = "#17364e"
amber = "#dc762f"
grey = "#8298ab"


def figure(s):
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": dark,
            "axes.labelcolor": dark,
            "axes.titleweight": "bold",
            "axes.titlecolor": dark,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#b8cad3",
            "xtick.color": dark,
            "ytick.color": dark,
            "legend.frameon": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6))
    fig.subplots_adjust(
        top=0.86, bottom=0.10, hspace=0.50, wspace=0.24, left=0.08, right=0.97
    )
    fig.text(
        0.08,
        0.948,
        "Infant-StreamDNA   /   RTX 5080 engineering certification",
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.08,
        0.906,
        "MuJoCo Warp 4.2.0    ·    Fixed-21 plasticity    ·    330 s lives    ·    4 arenas × 8 development seeds",
        fontsize=11,
    )
    for ax in axes.flat:
        ax.grid(axis="y", color="#e4edf1")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
    a, b, c, d = axes.flat
    a.set_title("A    Full-brain simulation throughput", loc="left", pad=15)
    for body, color in [("quad", blue), ("crawler", green)]:
        for mode, style in [("A", "-o"), ("B", "--s")]:
            y = [
                r["msps"]
                for r in s["throughput"]
                if r["body"] == body and r["mode"] == mode
            ]
            a.plot(
                range(5),
                y,
                style,
                color=color,
                label=body.title() + " " + mode,
                ms=5,
                lw=1.7,
            )
    a.axhline(3.33, color=amber, ls=":", lw=2, label="32-core ref.")
    a.set_xticks(range(5), [f"{i:,}" for i in SIZES])
    a.set_xlabel("Concurrent worlds")
    a.set_ylabel("Million substeps / s")
    a.set_ylim(bottom=0)
    a.legend(ncol=2, fontsize=8.5, loc="upper left")
    b.set_title("B    Frozen B2 champion  /  pure read", loc="left", pad=15)
    x = np.arange(4)
    for ofs, key, title, col in [
        (-0.18, "gpu", "GPU", blue),
        (0.18, "cpp", "Native FP64", green),
    ]:
        r = s["replay"][key]
        b.bar(
            x + ofs,
            [i["pure_mm_s"] for i in r["arenas"]],
            0.34,
            color=col,
            label=f"{title}   {r['total']['passed']}/32",
        )
    b.set_xticks(x, labels)
    b.set_ylabel("Progress (mm/s)")
    b.legend(loc="upper center", ncol=2)
    b.set_ylim(top=b.get_ylim()[1] * 1.2)
    c.set_title(
        "C    Mirrored PGPE  /  256 candidates per generation", loc="left", pad=15
    )
    scores = np.load("raw/train.npz")["scores"]
    c.plot(range(1, 201), scores.max(1), color=grey, lw=1.2, label="Generation best")
    c.plot(range(1, 201), scores.mean(1), color=blue, lw=2, label="Population mean")
    c.set_xlabel("Generation")
    c.set_ylabel("Training fitness")
    c.set_xlim(1, 200)
    c.legend(loc="best", fontsize=9)
    d.set_title("D    GPU-evolved DNA  /  native FP64 cold test", loc="left", pad=15)
    for ofs, key, title, col in [
        (-0.18, "full", "Full", green),
        (0.18, "no_plastic", "NoPlastic", amber),
    ]:
        r = s["dev"][key]
        bars = d.bar(
            x + ofs,
            [i["passed"] for i in r["arenas"]],
            0.34,
            color=col,
            label=f"{title}   {r['total']['passed']}/32",
        )
        d.bar_label(bars, padding=3, color=col, weight="bold")
    d.set_xticks(x, labels)
    d.set_ylim(0, 10.8)
    d.set_yticks(range(0, 9, 2))
    d.set_ylabel("Successful lives (out of 8)")
    d.legend(ncol=2, loc="upper center")
    fig.text(
        0.08,
        0.022,
        "Success requires remaining upright and at least 40 mm/s in pure read.  Validation health screen: "
        + ("passed" if s["training"]["passes_B2_health"] else "failed")
        + ".",
        fontsize=9,
        color=dark,
    )
    fig.savefig("figures/s15_gpu_engine_cert.png", dpi=180)
    plt.close(fig)


def generate(s, a):
    figure(s)
    r = s["replay"]
    t = s["training"]
    v = s["validation"]
    ma = a["math"]
    tr = a["training"]
    full = s["dev"]["full"]
    ctrl = s["dev"]["no_plastic"]
    cases = list(ma["streams"].values())
    lines = []
    add = lines.append

    def pair(x, y, X, Y):
        add(f"|场地|{X} 成功|直立|mm/s|{Y} 成功|直立|mm/s|")
        add("|---|---:|---:|---:|---:|---:|---:|")

        def cell(w):
            return f"{w['passed']}/{w['lives']}|{w['upright']}/{w['lives']}|{w['pure_mm_s']:.2f}"

        for k, name in enumerate(names):
            add(f"|{name}|{cell(x['arenas'][k])}|{cell(y['arenas'][k])}|")
        add(f"|合计|{cell(x['total'])}|{cell(y['total'])}|\n")

    add("# S1.5 GPU 引擎工程与冷迁移认证\n")
    add(
        f"RTX 5080 · MuJoCo / mujoco_warp 4.2.0 · Warp 1.20.1。开发集仅 8001–8008。独立验证最高分 **{t['winner']}**，原 B2 健康硬筛**{'通过' if t['passes_B2_health'] else '未通过'}**。原生 FP64 冷测成功 **{full['total']['passed']}/32**，NoPlastic **{ctrl['total']['passed']}/32**。工程复核与健康资格分别报告。\n"
    )
    add("![实测四联图](figures/s15_gpu_engine_cert.png)\n")
    add("## 1　数学与物理对照\n")
    add(
        f"两体各用合成流与原生观测流逐拍对照 500 拍，FP32 对 C++ FP64 动作最大绝对差 {max(i['action'] for i in cases):.4g}，突触 w、s1、s2、e、lag 合并最大差 {max(max(i['synapse']) for i in cases):.4g}。每流 48 个非恒等置换，最大动作差 {max(i['perm'] for i in cases):.4g}。四轴姿态直接特征正向响应 0.25、0.25、0.05、0.05，镜像残差 0。10 万组同一核独立求值，奇对称和零漂移残差均为 0。把正负两式写在同一线程时曾测得 8.35×10⁻⁸，故精确零结论限定于同一编译表达式。\n"
    )
    add(
        f"逐子步检查断连广义力矩，前膝、后膝、Crawler 各 768,000 次，最大绝对值 0。增益场无断连，另测 60、300 秒边界及实际输出，最大力矩误差 {max(i['actuator_max_error'] for i in a['diagnostics']['fields'].values()):.3g}。每世界 njmax=48，全批 naconmax=12×世界数。训练两体 nacon 峰值 {tr['max_nacon_by_body']}，nefc 峰值 {tr['max_nefc_by_body']}。训练共 {tr['torque_checks']:,} 次断连检查，非零及容量溢出均为 0。{tr['solver_limit_lives']} 条训练生命出现求解迭代上限提示，保留 XML 的 12 次设置。\n"
    )
    add("### 原 B2 冻结冠军 rep1_mean_142\n")
    add(
        "全程每拍末 up > 0 且 270–300 秒纯读均速 ≥40 mm/s 算成功。第 13499 拍起冻结慢更新与探索，300 秒恢复。均速包含翻倒样本。\n"
    )
    pair(r["gpu"], r["cpp"], "GPU", "FP64")
    diff = r["difference"]
    add(
        f"成对成功不一致 {diff['pass_disagreement']}/32，纯读速度配对 MAE {diff['paired_speed_MAE']:.2f} mm/s。闭环接触次序和精度会影响轨迹，不能推断逐拍物理一致。为捕捉明显回归，复核脚本另外要求原冠军两端各成功 ≥24/32、各场均速 ≥40 mm/s 且两端总体均速差 <40 mm/s。这是本次工程检查，未做统计等效性检验。另跑原生 Exam 口径，在 270 秒克隆并纯读 30 秒，主线继续学习。四场克隆均速依次为 "
        + "、".join(f"{x:.2f}" for x in r["cpp_clone_supplement"]["pure_mm_s"])
        + " mm/s。\n"
    )
    add("## 2　完整脑核吞吐\n")
    add(
        "每个配置先真实运行 3000 拍，覆盖风暴。计时从损伤生效起连续 3 段各 500 拍，含 4 子步、全脑、噪声、逐子步审计与同步。每项列 M 子步/s、相对给定 3.33 M/s 的倍数、设备已用 MiB。显存取 CUDA 总量减可用量的同步点最大读数，包含上下文，不代表瞬时分配峰值。\n"
    )
    add("|世界数|Quad A|Quad B|Crawler A|Crawler B|\n|---:|---:|---:|---:|---:|")
    for w in SIZES:
        add(
            f"|{w}|"
            + "|".join(
                f"{i['msps']:.3f} / {i['speedup']:.2f}× / {i['vram_MiB']:.0f}"
                for i in s["throughput"]
                if i["worlds"] == w
            )
            + "|"
        )
    add(
        "\n16384 均可容纳。相对 8192 的吞吐变化按表列顺序为 "
        + "、".join(
            f"{(b['msps'] / a1['msps'] - 1) * 100:+.1f}%"
            for a1, b in zip(s["throughput"][3::5], s["throughput"][4::5])
        )
        + "。\n"
    )
    add("## 3　从零进化与跨后端冷测\n")
    add(
        f"均值 0、标准差 1，搜索种子 151012。每代 128 镜像对，各候选四场各一条，排种 8201 + (代 + 5×场) mod 16。两个 XML 分流 768 + 256 个世界。200 代均为 330 秒，计 {t['lives']:,} 条训练生命、{t['substeps']:,} 子步。有效训练墙钟 {t['wall_s'] / 60:.2f} 分钟，含初始化及代间更新。第 3 代因迭代告警被误归为容量错误而重跑，有效时间不计中断尝试与重启间隔。计入该代的 1024 条废弃样本，共实际模拟 205824 条训练生命。训练早期与小型 GPU 审计有短暂重叠，吞吐测试单独进行。按首次启动到最终训练检查点计（含重试）{t['clock']['elapsed_training_s'] / 60:.2f} 分钟，至冻结共 {t['clock']['elapsed_through_freeze_s'] / 60:.2f} 分钟。验证另加 384 条，{t['validation_wall_s']:.2f} 秒。\n"
    )
    add(
        f"按长程 8 个等距均值和 4 个最佳互异抽样，在 8217–8224 无条件取综合分最高者。{t['eligible_count']}/12 通过原健康筛选。入选者 Quad/Crawler 健康速度 {t['health_by_body'][0]:.2f}/{t['health_by_body'][1]:.2f} mm/s，前 60 秒直立 {int(t['upright60_by_body'][0])}/8、{int(t['upright60_by_body'][1])}/8。门槛为两体各 ≥80 mm/s 且 ≥7/8。初版误沿身体轴汇总合格标记，已按每候选独立复算。该修正未改变分数与入选基因。按原脚本取前膝场代表 Quad 健康值。GPU 三个 Quad 场的伤前轨迹有差异，综合分仍取三场均值。\n"
    )
    add("|验证指标|GPU|原生 FP64|GPU − FP64|\n|---|---:|---:|---:|")
    add(
        f"|综合分|{v['gpu']['score']:.4f}|{v['cpp']['score']:.4f}|{v['difference']['score_gpu_minus_native']:+.4f}|\n"
    )
    add(
        "原生开发集每条生命从零突触出生，NoPlastic 从第 3000 拍起冻结突触、双隐态、迹与 lag。\n"
    )
    pair(full, ctrl, "Full", "NoPlastic")
    add("## 实现与复核边界\n")
    add(
        f"每拍一个 CUDA Graph，预生成 B2 随机流一次上传，拍内无主机数组传输。FP32 共享上下文核后，通道核融合 21 突触读出与可塑更新。Mode B 采用题定 y6/0.80、立方原型、中心协方差与 Cholesky。中心体积、ρ、K 对独立复算最大差 {a['diagnostics']['atlas']['centered_volume_rho_K_max_error']:.3g}。沿用 R0 的 0.6/0.4 掌握度更新，限 Practice，Frontier 不改 q。直立秒可入库，新中心立即重选并重计 6 秒。calm 关闭风暴放大与损伤，保留基础噪声和风力。Mode B 仅做机制和吞吐验证。\n"
    )
    add(
        "在本目录使用项目 gpu_physics 的 Python，设置 OMP_NUM_THREADS、OPENBLAS_NUM_THREADS、MKL_NUM_THREADS 均为 1。运行 `python3 -B verify.py` 重做数学、切换、GPU 回放及原生冷测，复算已归档的全部 PGPE 更新和吞吐计数，再运行 `sha256sum -c checksums.sha256`。GPU 长程重放按配对差异报告，原生逐行要求精确复现。\n"
    )
    (runtime.ROOT / "REPORT.md").write_text("\n".join(lines))
