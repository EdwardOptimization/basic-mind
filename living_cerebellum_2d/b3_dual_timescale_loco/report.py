from analysis import *


def render():
    a = json.load(open("results/audit.json"))
    s = pd.read_csv(out / "summary.csv").set_index(["suite", "arm"])
    c = pd.read_csv(out / "contrasts.csv")
    curve = pd.read_csv(out / "curves.csv").set_index(["suite", "arm", "tick"])
    lines = ["# B3｜慢速节律、活体小脑与创伤续爬", ""]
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
                f"- {suite}　Full 净速度 {1000 * f.vx:+.3f} mm/s，Single {1000 * z.loc[arms[1]].vx:+.3f}，Babble {1000 * z.loc[arms[6]].vx:+.3f}，反射 PD {1000 * pdv.vx:+.3f}。相对 PD 的全身红线降幅为 {100 * (1 - f.red / pdv.red):.2f}%。"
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
    add("\n![跨形态与创伤逐拍诊断](figures/b3_dual_timescale_loco.png)")
    add("\n## 为什么没有形成续爬\n")
    add(
        "三组无伤测试中，Full 都比随机波少后退，但均未获得正向净推进。反相后全身红线率相对两个对照均显著下降，速度未胜出。锁死后，命中红线率与速度均未同时胜过任一指定对照。"
    )
    for suite in list(suites)[3:]:
        x0 = curve.loc[(suite, main, 299), "x"]
        add(f"- {suite} 受伤前 Full 平均净位移 {x0 * 1000:+.2f} mm。")
    add(
        "两套伤前都未建立平均正向步态，因此创伤比较能检验持续适应对安全和位移的影响，无法证明既有前进能力恢复。"
    )
    add(
        "\n探索性观察：关闭中断和节点门控后，InDist、Scale、Topo 的速度均值依次为 "
        + "、".join(
            f"{s.loc[(suite, arms[2]), 'vx'] * 1000:+.3f}" for suite in list(suites)[:3]
        )
        + " mm/s。未来受伤节点在锁死前门值已明显下调，提示普通跟踪误差也可能导致过早减幅。此对比未纳入无伤主检验，且中断、重搜与门控共同改变，不能据此断定单一原因。"
    )
    add("\n## 物理可行性与开发边界\n")
    p = np.load("physical.npz")
    x = np.load("hinge.npy")
    v = (x[:, -1] - x[:, 100]) / 8
    add(
        "10 秒原生物理，PD 跟踪加原反射。开发扫描 144 组行波，另设零目标。按去掉前 2 秒的 N3、4 均速挑选 (1,16,2,0)，因此下表属于探索性证据。正速度沿 +x。法向列为节点 F/30 的时间标准差再平均，反映接触调制。水平外冲量来自切向摩擦，其上限随法向冲量变化。没有拆除接触模块做因果归因。"
    )
    add(
        "\n|N|种子|10 s 净位移 m|后 8 s 均速 mm/s|零目标后 8 s mm/s|法向波动 行波 / 零目标|\n|---|---|---|---|---|---|"
    )
    for j, n in enumerate([3, 3, 4, 4, 2, 2]):
        add(
            f"|{n}|{1 + j % 2}|{10 * p['X'][j, 142].mean():.4f}|{1000 * p['V'][j, 142].mean():.3f}|{1000 * p['V'][j, -1].mean():.3f}|{p['F'][j, 142]:.3f} / {p['F'][j, -1]:.3f}|"
        )
    add(
        f"\nN2 也有根部驱动。将根主动命令置零，只驱动相对铰链，跨两种子平均的后段速度在 {v.mean((0, 2)).min() * 1000:.3f} 至 {v.mean((0, 2)).max() * 1000:.3f} mm/s 之间。反射仍在，系统有惯性与非光滑接触，不能用扇贝定理证明零漂移。按方案 InDist 限定 N3、4。"
    )
    dev = json.load(open("dev.json"))
    vv, rr, _ = np.mean(dev["rows"], 0)
    add(
        f"\n接入小脑后，开发无伤与 train 流四组配置的平均速度均为负。按 v−0.12r 选 50 拍和步长 1.0，入选均速 {1000 * vv[3]:+.3f} mm/s。初值 (.8,12,1.57,0) 对各身体一致，包含正相差偏好。没有给 L1 方向奖励。预检用不同的固定参数和 PD，无法由该对比单独定位推进损失。"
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
        + "。门控与提前重搜同时消融，无法单独区分两者的效应。"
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
        "原生 L0。L1 用 B2b Causal-Only，20 ms 更新，六步各 64 条采样。Single 使用相同快适应与 B2 速度代价，属于本轮机制对照。L2 只下发姿态，根相位连续，宏观换参可造成目标跳变。节点中断允许提前结束慢周期。冻结后仍按时钟生成目标并滚动执行 MPC。无中断臂不接收节点摘要。详见 [锁定方案](LOCK.md)。"
    )
    add(
        f"\n{a['batches']} 批，创伤 {a['trauma_batches']} 批。开环最大误差 {a['open_loop_max']:.1f}。五份 Graph-NoZ 哈希核对，FP32 确定性、关闭 TF32。峰值 PyTorch 保留显存 {a['peak_reserved'] / 2**20:.1f} MiB。backward、autograd.grad、监测到的非有限值和冻结字节差均为零。"
    )
    add(
        "\n运行 `python3 -B verify.py` 检查原始包、统计、报告与文件哈希。[审计](results/audit.json) · [逐种子](results/per_seed.csv) · [逐尺寸](results/by_size.csv) · [逐拍](results/curves.csv) · [检验](results/contrasts.csv)。CSV 中无伤的 hit 是预抽样节点，缺少校准或门控的臂填单位值，非慢层臂的中断列填零。"
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    Path("REPORT.md").write_text(render())
