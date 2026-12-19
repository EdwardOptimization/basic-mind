from analysis import *


def render():
    a = json.load(open("results/audit.json"))
    s = pd.read_csv(out / "summary.csv").set_index(["suite", "arm"])
    c = pd.read_csv(out / "contrasts.csv")
    curve = pd.read_csv(out / "curves.csv").set_index(["suite", "arm", "tick"])
    lines = ["# B3b｜慢尺度预测、节点中断与创伤续爬", ""]
    add = lines.append
    main = arms[3]
    counts = c.groupby("suite").passed.all()
    groups = [all(counts[list(suites)[:3]]), counts.PolarityFlip, counts.JointLock]
    add(
        f"**三项联合判据通过 {sum(groups)}/3，预注册方向检验通过 {c.passed.sum()}/{len(c)}。** 每个判据要求所列对照和测试套件同时达标。"
    )
    for title, ok in zip(["跨形态爬行", "反相自救", "锁死续爬"], groups):
        add(f"- {title}　{'通过' if ok else '未通过'}")
    add("")
    for suite in suites:
        z = s.loc[suite]
        f = z.loc[main]
        if suite in list(suites)[:3]:
            pdv = z.loc[arms[5]]
            add(
                f"- {suite}　Full 净速度 {1000 * f.vx:+.3f} mm/s，Single {1000 * z.loc[arms[1]].vx:+.3f}，Babble {1000 * z.loc[arms[6]].vx:+.3f}，反射 PD {1000 * pdv.vx:+.3f}，差值 {1000 * (f.vx - pdv.vx):+.3f}。相对 PD 的全身红线降幅为 {100 * (1 - f.red / pdv.red):.2f}%。"
            )
        else:
            other = arms[0 if suite == "PolarityFlip" else 2]
            m = "red" if suite == "PolarityFlip" else "hit_red"
            add(
                f"- {suite}　Full 相对 Frozen、{other} 的速度差分别为 "
                + "、".join(
                    f"{1000 * (f.vx - z.loc[j].vx):+.3f}" for j in [arms[4], other]
                )
                + " mm/s，"
                + ("全身" if m == "red" else "命中节点")
                + "红线差为 "
                + "、".join(
                    f"{100 * (f[m] - z.loc[j, m]):+.3f}" for j in [arms[4], other]
                )
                + " 个百分点。"
            )
    last = max(
        curve.loc[(suite, main)].query("alarm > 0").index.max()
        for suite in list(suites)[:3]
    )
    add("\n## 怎样读这组结果\n")
    add(
        f"无伤推进与报警时序分开看。三套均速都为正，但相对零的检验均未通过全局校正。即使只将相对 Pure 的速度差作为描述项，结论也不变。红线降幅的点估计都超过四成，只有 Scale 的降幅过门。无伤中断全部集中在起步至第 {last} 拍，此后没有持续误报。"
    )
    add(
        "\n反相后，Full 对 Frozen 和静态 NoZ 的速度优势均通过校正，全身红线对 NoZ 反而更高。无中断臂也恢复了正向推进，结合入口 α 变负，快校准是可能的解释。现有对照无法把收益单独归给入口校准、输出残差或慢层。"
    )
    add(
        "\n锁死后，命中节点报警稀少，平均门值接近全开。相对无中断臂，Full 的命中红线和电流越线点估计均略高，速度略低。这里没有看到门控帮助续爬的证据。上行只检测持续异常，局部间歇越线可能达不到触发条件。"
    )
    add("\n![跨形态与创伤逐拍诊断](figures/b3b_isomorphic_l2.png)")
    add("\n## 开发门控与解释边界\n")
    dev = json.load(open("dev.json"))
    a0 = np.array(dev["rows"])[::2, :, dev["grid"].index(dev["chosen"])]
    w, r, u, safe, pen, cur, ridge, bad, high = dev["chosen"]
    add(
        f"开发无伤四格后半程均速 {1000 * a0[:, 0].min():.2f} 至 {1000 * a0[:, 0].max():.2f} mm/s，各格每身平均中断最多 {a0[:, 2].max():.3f} 次，逐拍平均门最低 {a0[:, 3].min():.4f}。四组只在 dev 1、2 联扫，合格者按含 train 的均速选定。"
    )
    add(
        f"\n每 {w} 拍用 11 维 RLS 预测速度与红线，岭系数 {ridge}，128 个候选，好奇心系数 {cur}。预测红线超过 {safe:.0%} 才有系数 {pen} 的二次惩罚。软约束不能保证实际安全。所有 L2 小脑臂共用固定下行权重 {r}/{u}。沿用 B3 开发探针给出的起波和局部候选中心 (1,16,2,0)，具备方向先验。缺少固定波对照，不能把速度单独归因于 RLS。"
    )
    add(
        f"\n连续 14 拍红线、窗内节点红线率超过 {bad:.0%} 或连续 4 拍惊奇超过 {high} 才会报警。门控和协方差放大联合消融。高阈值可能漏掉短促或已被 L1 吸收的创伤。"
    )
    for suite in list(suites)[:3]:
        d = curve.loc[(suite, main)]
        add(
            f"- {suite} 无伤每身中断 {d.alarm.sum():.3f} 次，非预抽样节点平均门 {d.healthy_gate.mean():.4f}。"
        )
    add("\n## 创伤定位与慢模型误差\n")
    for suite in list(suites)[3:]:
        d = curve.loc[(suite, main)]
        q = d[d["update"] > 0]
        add(
            f"- {suite} 伤前净位移 {1000 * d.x.iloc[299]:+.2f} mm。伤后每个受伤和健康节点分别报警 {d.hit_alarm.iloc[300:].sum():.3f}、{d.healthy_alarm.iloc[300:].sum():.3f} 次。末拍门分别为 {d.gate.iloc[-1]:.4f}、{d.healthy_gate.iloc[-1]:.4f}。"
        )
        add(
            f"- {suite} 初窗、伤前末窗、伤后首窗、末窗的速度 MAE（mm/s）依次为 "
            + "、".join(f"{q.v_error.iloc[i] * 1000:.2f}" for i in [0, 5, 6, 11])
            + "，红线 MAE（百分点）为 "
            + "、".join(f"{q.r_error.iloc[i] * 100:.2f}" for i in [0, 5, 6, 11])
            + "。"
        )
    add(
        "\n误差按更新前的在策预测计算。曲线只有 12 个结算点，无法据此确认收敛。逐拍表中 v_error 和 r_error 只在 update=1 有效，其余拍为零占位，汇总表这两列为按拍摊薄值。"
    )
    add("\n## 主窗均值\n")
    add(
        "无伤 300–599，创伤 420–599。速度为真实质量加权质心净位移除以时间。全身按节点等权，红线为动作后反射强度至少 0.5。锁死另外给出命中节点电流越线率，避免把所有红线都当成堵转电流。"
    )
    add(
        "\n|套件|控制臂|速度 mm/s|全身红线 %|命中红线 %|命中电流 %|\n|---|---|---:|---:|---:|---:|"
    )
    for j, suite in enumerate(suites):
        for arm, row in s.loc[suite].iterrows():
            tail = (
                f"{row.hit_red * 100:.3f}|{row.current * 100:.3f}" if j >= 3 else "—|—"
            )
            add(f"|{suite}|{arm}|{row.vx * 1000:+.3f}|{row.red * 100:.3f}|{tail}|")
    add("\n## 上行中断与入口校准\n")
    for suite in list(suites)[3:]:
        t = curve.loc[(suite, main)]
        add(
            f"- {suite} 每身平均中断次数，伤前 {t.alarm[:300].sum():.3f}，伤后 {t.alarm[300:].sum():.3f}。"
        )
    t = curve.loc[("JointLock", main)]
    add(
        "- JointLock 命中门值（执行前），"
        + "，".join(f"第 {i} 拍 {t.gate[i]:.3f}" for i in [299, 300, 360, 420, 599])
        + "。门控与协方差放大同时消融，无法单独区分两者的效应。"
    )
    t = curve.loc[("PolarityFlip", main)]
    add(
        "- PolarityFlip 命中 α（更新后），"
        + "，".join(f"第 {i} 拍 {t.alpha[i]:.3f}" for i in [299, 300, 360, 420, 599])
        + "。"
    )
    f = s.loc[("PolarityFlip", main)]
    add(
        f"- 末窗 |α|<0.1 的身拍占 {100 * f.near_zero:.2f}%，α<0 占 {100 * f.negative:.2f}%。沿用 B2b 的近零早退边界，弱动作会减少辨识激励。近零占比只描述状态，不能证明早退原因。"
    )
    add("\n## 全部配对检验\n")
    add(
        "先身体与时间平均，再尺寸等权。5 个配对种子双侧 t，逐项 95% CI，23 项共同 Holm。速度列用 Full 减对照，单位 mm/s。红线列用对照乘系数后减 Full，单位百分点。正差且校正 p<0.05 才通过。零界非劣从严按优效检验。小样本依赖差值近似正态，未过不能推断等效。"
    )
    add("\n|套件|指标|对照|差值 [95% CI]|Holm p|过门|\n|---|---|---|---:|---:|---|")
    for r in c.itertuples():
        k = 1000 if r.metric == "vx" else 100
        add(
            f"|{r.suite}|{r.metric}|{'' if r.factor == 1 else '0.6 × '}{r.reference}|{r.delta * k:+.4f} [{r.low * k:+.4f}, {r.high * k:+.4f}]|{r.holm:.5g}|{'是' if r.passed else '否'}|"
        )
    add("\n## 复核与复现\n")
    add(
        "原生 L0。L1 用 B2b Causal-Only，20 ms 更新，六步各 64 条采样。Single 使用相同快适应与 B2 速度代价，属于本轮机制对照。L2 下发姿态与紧迫度，根相位连续，宏观换参可造成目标跳变。节点中断即时调门，下一慢周期重选动作。冻结后仍按时钟生成目标并滚动执行 MPC。无中断臂不接收节点摘要。详见 [锁定方案](LOCK.md)。"
    )
    add(
        f"\n{a['batches']} 批，创伤 {a['trauma_batches']} 批。开环最大误差 {a['open_loop_max']:.1f}。五份 Graph-NoZ 哈希核对，FP32 确定性、关闭 TF32。峰值 PyTorch 保留显存 {a['peak_reserved'] / 2**20:.1f} MiB。backward、autograd.grad、监测到的非有限值和冻结字节差均为零。"
    )
    add(
        "\n运行 `python3 -B verify.py` 检查原始包、统计、报告与文件哈希。独立 NumPy 复算全部创伤批次 Full 的节点报警、门控、慢模型参数和预测误差。[审计](results/audit.json) · [逐种子](results/per_seed.csv) · [逐尺寸](results/by_size.csv) · [逐拍](results/curves.csv) · [检验](results/contrasts.csv)。CSV 中无伤的 hit 是预抽样节点，缺少校准或门控的臂填单位值，非慢层臂的中断列填零。"
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    Path("REPORT.md").write_text(render())
