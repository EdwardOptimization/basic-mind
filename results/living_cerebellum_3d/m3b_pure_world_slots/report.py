from analysis import *


def render():
    a = json.load(open("results/audit.json"))

    def get(k):
        return pd.read_csv("results/" + k + ".csv", float_precision="round_trip")

    c = get("contrasts")
    s = get("summary")
    g = get("slot_growth")
    g["strict"] = g.revisit < g.new
    by = g.groupby("body").mean(numeric_only=True)
    ok1 = c[(c.metric == "NRMSE") & c.phase.isin([456, 5, 6])].passTest.all()
    ok2 = c[(c.metric == "MSE") & (c.phase == 456)].passTest.all()
    bounds = (
        by.K6.between(2, 5) & (by.falseRate <= 0.15) & (by.P7 >= 0.5) & (by.strict == 1)
    )
    ok3 = bounds.all() and c[c.phase == 70].passTest.all()
    v = lambda b: "通过" if b else "未通过"
    lines = [
        f"""# M3b　纯运动学残差能否唤回外部世界记忆？

**预测召回{v(ok1)}，闭环跟踪收益{v(ok2)}，有界生长与反相无僵化联合判据{v(ok3)}。** 全局 Holm 校正后，36 项中 {c.passTest.sum()} 项满足对应门槛。统计单位为五个配对种子，每形态每种子 12 具身体。

两项校正后显著的差异都指向更大的误差。Quad8 重访合并 NRMSE 高于 Frozen，冰面重访 NRMSE 高于 Working。两形态重访跟踪均未显著胜过两个基线。虽然平均槽数落在范围内，重访仍反复写入。反相后新增槽也不能单独证明控制恢复。这个结果限制的是本次短窗评分与快状态固化规则，无法据此排除其他运动学召回机制。

![七阶段预测、跟踪与记忆](figures/m3b_pure_world_slots.png)

## 纯负重、冰面与反相
"""
    ]
    for name in names:
        lines.append("### " + name + "\n")
        for p, label in [(5, "纯负重"), (6, "纯冰面")]:
            x, y = c[
                (c.body == name) & (c.phase == p) & (c.metric == "NRMSE")
            ].itertuples()
            h = s[(s.body == name) & (s.phase == p) & (s.arm == arms[0])].iloc[0]
            lines.append(
                f"- {label}重访 NRMSE 为 {x.G:.5f}，相对 Frozen 和 Working 分别变化 {100 * (x.G / x.C - 1):+.2f}%、{100 * (y.G / y.C - 1):+.2f}%。首访对应阶段写入的槽占急性动作 {100 * h.hit:.1f}%。"
            )
        x, y = c[(c.body == name) & (c.phase == 70)].itertuples()
        lines.append(
            f"- 反相末秒跟踪 MSE 为 {x.G:.5f} rad²，相对 Static 变化 {100 * (x.G / x.C - 1):+.2f}%，显著且下降至少 20% 的检验{v(x.passTest)}。对 Working 原差 {y.diff:+.5f}，95% CI [{y.lo:.5f}, {y.hi:.5f}]，Holm p={y.Holm:.5g}，以 +0.025 rad² 为界的非劣检验{v(y.passTest)}。\n"
        )
    lines.append("""## 重访首秒

每段 3.6 秒，P4、P5、P6 为常态、纯负重、纯冰面重访，456 合并三窗。NRMSE 在 M1 归一化通道 0–10 上计算。红线率按原始 M1 三项离线统计。槽按出生阶段事后归属，常态只认槽零。首拍为 1，未命中记 51。

|形态|阶段|Growing NRMSE|MSE rad²|红线率|命中拍占比|至少命中一次|首命中拍|
|---|---|---:|---:|---:|---:|---:|---:|""")
    for r in s[(s.arm == arms[0]) & s.phase.isin([456, 4, 5, 6])].itertuples():
        lines.append(
            f"|{r.body}|{r.phase}|{r.NRMSE:.5f}|{r.MSE:.5f}|{r.red:.2%}|{r.hit:.2%}|{r.ever:.2%}|{r.first:.2f}|"
        )
    lines.append("""
四臂分项见 [summary.csv](results/summary.csv)，逐种子见 [per_seed.csv](results/per_seed.csv)。控制器走出不同轨迹，预测差包含状态分布差异。按出生阶段命中不能证明物理语义辨识。

## 生长与字节账本

|形态|P1 新增|P2–3 新增|P4–6 新增|每次误增|严格少增种子|K6|P7 新增|生长门|末端预算 KiB|
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|""")
    for n in names:
        r = by.loc[n]
        k = r.K6 + r.P7
        size = (71608 + (k + 1) * (int(n[-1]) * 1580 + 40) + 720 * (7 + k) + 8) / 1024
        lines.append(
            f"|{n}|{r.P1:.3f}|{r.new:.3f}|{r.revisit:.3f}|{r.falseRate:.3f}|{int(g[g.body == n].strict.sum())}/5|{r.K6:.3f}|{r.P7:.3f}|{v(bounds[n])}|{size:.2f}|"
        )
    lines.append("""
槽 0 不计入 K。K6 均值须在 [2,5]，每次误增 ≤0.15，五种子均须严格少增，P7 新增 ≥0.5。按 [逐种子增量](results/slot_growth.csv) 直接判定。无强制容量上限。

慢先验 17,902 个 FP32 共 71,608 B（69.93 KiB）。每个 Working 或永久槽每关节 395 个 FP32，含 α、β、误差基线与 14×28 矩阵，蛇每份 9,480 B，四足 12,640 B。图中单体逻辑容量含一份慢先验、一份 Working、K 份永久状态、K+1 个 40 B 签名、90×(K+7) 个 FP64 窗口值和 8 B 活动编号。排除 Python 容器、批量副本、仿真、MPC 临时量和日志。

## 全局 Holm 检验

G 为 Growing，F、W、S 为 Frozen、Working、Static。差值 G−对照，双侧配对 t，df=4，CI 为未校正 95%。70 表示 P7 末秒，仅 70/W 相对 +0.025 检验，其余相对零。70/S 另要求至少下降 20%。精确值见 [contrasts.csv](results/contrasts.csv)。

|形态|指标|阶段|对照|G|对照均值|差|95% CI|原 p|Holm p|过门|
|---|---|---|---|---:|---:|---:|---|---:|---:|---|""")
    for r in c.itertuples():
        lines.append(
            f"|{r.body}|{r.metric}|{r.phase}|{r.control[0]}|{r.G:.5f}|{r.C:.5f}|{r.diff:+.5f}|[{r.lo:+.5f}, {r.hi:+.5f}]|{r.p:.5g}|{r.Holm:.5g}|{'是' if r.passTest else '否'}|"
        )
    lines.append("""
## 信息流与独立核验

SlotBank 只接收 11 维残差及供复制的快状态。Working 持续更新，永久槽只读。冻结网前向、规划滚动、快特征及保护壳均屏蔽 12。通道 11 仍用于冻结网、快特征和保护壳，更新误差和雅可比仅用 0–10。结论限于运动学误差驱动，不能外推到完全无接触传感器。额外的原观测前向对照不反馈给控制器。
""")
    for n in names:
        x = s[(s.arm == arms[0]) & (s.body == n) & (s.phase == 456)].iloc[0]
        lines.append(
            f"- {n} 在 Growing 重访轨迹上，冻结网输入 12 清零 / 恢复观测 NRMSE 为 {x.prior:.6f} / {x.observedTorque:.6f}。"
        )
    b = a["counter"]
    lines.append(f"""
MuJoCo 4.0.0，q={a["physics"]["q"]}。M1 五权重 SHA-256 与无抬升开环通过。{a["trajectories"]} 条轨迹初始穿透全零。按保存动作独立回放 {a["transitions"]:,} 拍，逐拍核对原始观测和五次深度。四子步及步末峰值依次为 {", ".join(f"{w:.4f}" for w in a["depth_mm"])} mm。首次写入前含触发拍 {a["prewrite_pairs"]:,} 对相符。PyTorch 峰值保留 {a["peak_reserved"] / 2**20:.1f} MiB，未含 CUDA 上下文。backward、grad、nonfinite 均为零。

Dev 两形态共 {b["noisy_transitions"]:,} 次转换，对当前与下一观测的 12 通道替换随机噪声，覆盖 {b["switches"]} 次切换和 {b["writes"]} 次写入，候选残差、槽决策和快状态逐字节零差异。物理回放使用保存指令，未重跑 MPC 搜索。独立统计从 raw 重建，报告由核验过的表格生成。

Dev 同状态分叉和去重选择见 [LOCK.md](LOCK.md)。从本目录运行 python3 -B verify.py 检查冻结清单、轨迹、反事实、统计、报告与摘要。""")
    stages = get("stages")
    lines.append("## 补充诊断　重访时控制器实际用了哪些状态\n")
    lines.append(
        "以下为锁定后描述统计，使用 P4–6 全时段，不参与检验。旧槽只计本阶段开始前已写入的永久槽，新槽指当段新写入。接触为至少一个关节观测到正接触力，未计躯干。\n"
    )
    for n in names:
        x = stages[(stages.body == n) & stages.phase.isin([4, 5, 6])].mean(
            numeric_only=True
        )
        lines.append(
            f"- {n} 使用 Working {x.work:.1%}、槽零 {x.prior:.1%}、旧槽 {x.old:.1%}、新槽 {x.fresh:.1%}，关节接触拍占比 {x.sensed_contact:.1%}。"
        )
    lines.append("""
## 锁定后勘误

独立复核发现 analysis.py 的描述性命中归属把从零开始的阶段编号错移一段。analysis_checked.py 按 LOCK.md 将 P5、P6 分别对应到 P2、P3 创建的槽，P4 仅对应槽零。original_tables 保留原表。仅 hit、ever、first 列受影响，增长表和全部对比文件逐字节不变。counter_checked.py 仅在静态名称白名单中补入内置类型 float。原始锁定文件、正式数据、阈值和算法均保持原样。复算正式表请运行 python3 -B analysis_checked.py。""")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    Path("REPORT.md").write_text(render())
