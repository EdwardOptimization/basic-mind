from pathlib import Path
import pandas as pd, numpy as np, json


def render():
    s = pd.read_csv("results/summary.csv")
    c = pd.read_csv("results/contrasts.csv")
    g = pd.read_csv("results/slot_growth.csv")
    a = json.load(open("results/audit.json"))
    nadd = ((g.P4 - g.P2) > 0).sum()
    balance = s.query('name=="Quad8" and arm=="EgoNav-Full"').iloc[0]
    verdict = []
    for k in (1, 2, 3):
        u = c[c.criterion == k]
        ok = u.passed.all() and (
            balance.inverted < 0.10 if k <= 2 else nadd == 0 and g.P4.max() <= 2
        )
        verdict.append("通过" if ok else "未通过")
    lines = [
        "# M4 ｜ 原版三维身体的机体本位导航",
        "",
        f"**判据一（转向追踪）{verdict[0]}，判据二（四足稳态）{verdict[1]}，判据三（重访）{verdict[2]}。** Quad8 Full 的全程平均趋近速度为 {balance.speed:.6f} mm/s，倒置比例为 {balance.inverted:.6f}。判据二要求速度显著超过 20 mm/s，倒置低于 10%，全零倒置走确定性界。",
        "",
        "全局校正后，仅两种形态相对静止的最近距离显著缩短。Quad8 开启转向后平均闭合速度提高，但未通过校正。Snake6 的平均闭合速度反低于关闭转向，根轴频繁倒置。两种形态都没有证实稳定的多航点追踪。",
        "",
        "## A ｜ 原生摩擦，连续 20 s",
        "",
        "每个种子每种形态 12 具身体，先对身体平均再对 5 个种子平均。闭合速度逐拍按同一目标前后距离差累计，捕获数按每体计，最近距离取各体全程最小值。倒置按根局部竖轴向下计。",
        "",
        "|形态|臂|闭合 mm/s|捕获数|最近 m|倒置比例|全节点红线比例|",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in s[s.window == "A"].itertuples():
        lines.append(
            f"|{r.name}|{r.arm}|{r.speed:.6f}|{r.captures:.6f}|{r.nearest:.6f}|{r.inverted:.6f}|{r.red:.6f}|"
        )
    lines.extend(
        [
            "",
            "图中轨迹按捕获最多、再按最近距离选例。以下给出每种形态 Full 的覆盖面，避免将最佳个例当作典型表现。",
            "",
        ]
    )
    for name in ["Snake6", "Quad8"]:
        hits = []
        forward = []
        for seed in range(31, 36):
            x = dict(np.load(f"raw/{seed}_{name}.npz"))
            hits.extend(
                (
                    np.linalg.norm(x["end"][:, :12] - x["target"][:, :12], axis=-1)
                    <= 0.18
                ).sum(0)
            )
            h = x["h"][:, :12]
            forward.extend(
                (
                    ((x["end"][:, :12] - x["p"][:, :12]) * h).sum(2)
                    / np.linalg.norm(h, axis=2)
                ).mean(0)
                * 50000
            )
        lines.append(
            f"- {name} 的 60 体中，{np.count_nonzero(hits)} 体至少捕获一次，{sum(h >= 2 for h in hits)} 体连续捕获至少两次。按每拍根前轴投影的质心平均速度为 {np.mean(forward):.6f} mm/s。"
        )
    feet = pd.read_csv("results/support.csv")
    lines.append(
        f"\n事后接触诊断中，Quad8 Full 恰有一对对角远端连杆承受正法向力的拍占 {(feet.diag9 + feet.diag6).mean() / 1000:.6f}。{(feet.alternations > 0).sum()} 体出现过两组对角接触之间的切换。统计跳过其他接触组合，不能据此推断严格周期小跑。"
    )
    lines.extend(
        [
            "",
            "受控比较针对整段开启转向的效果。关闭转向后评分和后续选波也会变化。PD 同用导航器和反射壳，Full 混合冻结先验的单步局部 CEM 与 PD，二者差异仅作描述，未注册小脑显著性检验。零倒置本身无法证明对角足实际交替承重。",
            "",
            "## B ｜ 第二次冰面加双电机反相",
            "",
            "前窗为切换后 2.5 s，全窗为 5 s。红线率只统计两枚反相电机对应节点，按节点拍计。",
            "",
            "|形态|窗|臂|闭合 mm/s|受损节点红线比例|",
            "|---|---|---|---:|---:|",
        ]
    )
    for r in s[s.window.isin(["P4early", "P4"])].itertuples():
        lines.append(f"|{r.name}|{r.window}|{r.arm}|{r.speed:.6f}|{r.injured:.6f}|")
    lines.extend(
        [
            "",
            f"120 体最多 {g.P4.max()} 槽，重访时新增槽的身体数为 {nadd}。P3 的槽 0 和 P4 的槽 1 平均激活比例分别为 {g.active0_P3.mean():.6f}、{g.active1_P4.mean():.6f}。上限由容量硬设，激活率仅说明检索行为。WorkingOnly 与 FrozenSlots 都保留快适应、无永久写入，轨迹相同，两项比较共享同一基线。",
            "",
            "重访时，两种形态的 Slots 平均闭合速度均为负。Quad8 相比 Working 后退较慢且红线率较低，Snake6 两项方向相反，均未通过校正。不同臂进入 P4 时已经可能处于不同姿态和航点，因此估计的是整段策略的总效果，无法单独归因于召回瞬间。",
            "",
            "槽键取命令与带符号执行器广义力代理 qfrc_actuator/2 的符号关系。它能直接辨别电机反相，冰面和反相共现，无法据此声称识别了摩擦或可在无力矩通道的硬件迁移。槽只存入口增益、偏置和双极性。召回一次覆盖这些量，继续在线更新 W 及入口校准。槽在连续识别 36 拍时快照，并未证明该拍极性在该工况最优。",
            "",
            "## 配对推断",
            "",
            "以下差值按实验臂减参照计算。区间为未校正的双侧 95% t 区间，30 项合并 Holm 校正。常差按协议给 p=1，全零倒置另按确定界。表中数值四舍五入，判定使用未舍入数。",
            "",
            "|判据|形态|窗口|参照|指标|差值|95% CI|Holm p|满足|",
            "|---|---|---|---|---|---:|---|---:|---|",
        ]
    )
    for r in c.itertuples():
        lines.append(
            f"|{r.criterion}|{r.name}|{r.window}|{r.reference}|{r.metric}|{r.delta:.6f}|[{r.low:.6f}, {r.high:.6f}]|{r.holm:.6g}|{'是' if r.passed else '否'}|"
        )
    lines.extend(
        [
            "",
            "## 物理与隔离边界",
            "",
            "Dev split 0 种子 1–2 的有界 PD 网格选例见 LOCK.md。Quad8 常态与冰面都可在对角驱动下直立并捕获目标，因此按优先级入选。Hex12 的指定组合在冰面退步。Snake6 选例两组均未捕获。正式 split 504，31–35 对应各自冻结的 17,902 参数 FP32 权重。两次出现冰面均把所有接触几何的滑动摩擦设为 0.10。除此与指定反相外沿用 M1 几何和常数。",
            "",
            f"MuJoCo 4.0.0，5 ms × 4，椭圆摩擦锥，solref .01 1。关闭抬升时开环逐拍最大误差 0。960 条正式轨迹初始压入全部为 0，四子步及步末共 4,800,000 次采样最大压入 {s.peak_mm.max():.6f} mm。该界限只覆盖离散采样。q={a['q']}。RTX 5080 上 PyTorch 峰值保留 {a['reserved']} 字节，设备抽样从运行中途开始，最高 {pd.read_csv('gpu.csv').device_MiB.max()} MiB。backward、grad、nonfinite 计数均为 0。",
            "",
            "L1 使用节点角度、角速、局部重力、线角速度、接触力和力矩代理、根相对旋转及直立度。L2 按六位小数的相对方位和距离、风险、倾斜评分。初始四种极性组合各 40 拍。静止与无转向臂屏蔽相应输出。姿态保护为预测局部倾斜软罚，未设置硬姿态约束。SE(2) 反事实覆盖导航传感器和有状态 L2 的逐字节输出，不声称重新旋转后的浮点物理求解逐位相同。独立物理回放使用已记录命令，未再次执行 GPU 优化。",
            "",
            "![M4 轨迹与重访](figures/m4_egocentric_3d_nav.png)",
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    Path("REPORT.md").write_text(render())
