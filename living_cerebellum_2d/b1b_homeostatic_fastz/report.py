from pathlib import Path
import json
import pandas as pd

normal = ["InDist", "Scale", "Topo"]
inj = ["JointLock", "SpringSnap", "PolarityFlip", "FrictionJump"]
arms = ["Homeo", "Persist"]


def render():
    summary = (
        pd.read_csv("results/summary.csv")
        .set_index(["suite", "model", "metric"])
        .sort_index()
    )
    seeds = (
        pd.read_csv("results/per_seed.csv")
        .pivot(index=["suite", "model", "seed"], columns="metric", values="value")
        .sort_index()
    )
    audit = json.load(open("results/audit.json"))
    fits = [json.loads(l) for l in open("raw/events.jsonl") if '"fit":' in l]
    params = {r["model"]: r["params"] for r in fits}

    def val(g, k, m):
        return summary.loc[(g, k, m), "mean"]

    def gain(g, k, m):
        return val(g, "Homeo/" + k, "gain_" + m)

    def win(g, k, m):
        return (
            gain(g, k, m) > 0
            and summary.loc[(g, "Homeo/" + k, "gain_" + m), "holm"] < 0.05
        )

    def rec(g, k, m="rec"):
        return seeds.loc[(g, k), m].median()

    pred = all(
        gain(g, "RLS", m) >= 0.3 and win(g, "NoZ", m)
        for g in normal[1:]
        for m in ["one", "ten"]
    )
    alarm = all(
        val(g, "Homeo", "auc") >= 0.85 and win(g, "RLS", "auc") and win(g, "NoZ", "auc")
        for g in normal
    )
    injury = all(
        gain(g, "Frozen-Homeo", "at50") >= 0.4 and rec(g, "Homeo") <= 50 for g in inj
    )
    stable = (
        all(val(g, "Homeo", "last16") <= val(g, "Homeo", "first16") for g in normal)
        and seeds.xs("Homeo", level=1).wall.max() == 0
        and audit["nonfinite"] == 0
    )
    mark = lambda ok: "通过" if ok else "未通过"
    out = [
        "# B1b ｜持久快状态与可学习衰减",
        f"**主候选总体{mark(pred and alarm and injury and stable)}。** 跨形态预测{mark(pred)}，反射预警{mark(alarm)}，创伤自校准{mark(injury)}，稳态{mark(stable)}。",
    ]
    add = out.append

    def table(cols, rows):
        fmt = lambda x: x if isinstance(x, str) else f"{x:.6g}"
        add(
            "|"
            + "|".join(cols.split())
            + "|\n"
            + "|---" * len(cols.split())
            + "|\n"
            + "\n".join("|" + "|".join(map(fmt, r)) + "|" for r in rows)
        )

    add(
        f"""Scale 上 Homeo 与 Persist 的末拍平均节点范数分别为 {val("Scale", "Homeo", "z200"):.4f} 和 {val("Scale", "Persist", "z200"):.4f}。Homeo 相对 Persist 在跨规模、跨拓扑的四项误差中有 {sum(int(val(g, "Homeo", m) < val(g, "Persist", m)) for g in normal[1:] for m in ("one", "ten"))} 项更低。四类创伤中，继续更新在第 50 拍比同权重冻结更好的有 {sum(int(gain(g, "Frozen-Homeo", "at50") > 0) for g in inj)} 类，降幅达到 40% 的有 {sum(int(gain(g, "Frozen-Homeo", "at50") >= 0.4) for g in inj)} 类。"""
    )
    add(
        "两种持久模型在无伤三组都出现首末误差回落。Scale 上 Homeo 的范数斜率较低，末拍范数却略高于 Persist。仅凭末值大小无法判断漂移。Homeo 在 Scale 和 Topo 都降低了单步误差，但固定记忆的十步开环误差高于 Persist 和 NoZ。这个差距限制了把单步改善推广到连续预测的结论。"
    )
    add("![预测、预警、恢复与快状态](figures/b1b_homeostatic_fastz.png)")
    add(f"""## 设计与解释边界

Homeo 和 Persist 分别代表 FastZ-Homeo 和 FastZ-Persist，含 {params["Homeo"]} 和 {params["Persist"]} 个 FP32 参数。共同使用两轮图消息、同初值预测器、相同训练样本顺序，动作拍预测后用该拍误差、前态、动作、后态、后态连续反射及旧 z 更新。Homeo 向 4 tanh 目标作逐分量 sigmoid 插值，零初值保证每分量在闭区间 [−4,4]，范数仍可增长。Persist 用 0.2 tanh 积分及 ±10 截断。两臂差异涵盖目标和门的整套更新形式。与 B1 的差异还含对齐、后态输入、窗口采样和辅助开环记忆时点，无法单独估计持久训练的因果贡献。

沿用 B1 学习率 0.003，未重新调参。31–35 各种子仅训练链 2、3、4，每批 96 条连续 128 拍，每 16 拍截断并保留 z，共 480 次 Adam。开环预测固定起点记忆，仅给执行动作。测试共用原物理轨迹，模型不控制身体，预警不代表能阻止触发。NoZ 载入原 Graph-NoZ 权重，Online-RLS、Online-Node-BP 原超参重跑。五种子区间描述拟合变化，未覆盖更换考场的不确定性。""")
    add(
        "## 预测与预警\n\n子集等权，one、ten 为固定尺度八通道单步和每十拍开环终点 RMS。Scale 和 Topo 每项对 RLS 平均降幅须至少 30%，且显著胜 NoZ。三组 AUROC 须至少 0.85 且按原锁显著胜 RLS 和 NoZ。"
    )
    table(
        "组 模型 one ten AUROC F1",
        (
            [g, k, *[val(g, k, m) for m in ["one", "ten", "auc", "f1"]]]
            for g in normal
            for k in arms + ["NoZ", "RLS", "BP"]
        ),
    )
    table(
        "组 对RLS单步降幅 对RLS十步降幅 对NoZ单步降幅 对NoZ十步降幅 对NoZ预警差 对RLS预警显著 对NoZ预警显著",
        (
            [
                g,
                *[gain(g, k, m) for k in ("RLS", "NoZ") for m in ("one", "ten")],
                gain(g, "NoZ", "auc"),
                mark(win(g, "RLS", "auc")),
                mark(win(g, "NoZ", "auc")),
            ]
            for g in normal
        ),
    )
    add(
        "上表降幅按种子配对比值计算。三组 AUROC 点估计均高于 NoZ，显著性按预注册校正结果判断。未设非劣界，不能把差异不显著解释成统计等效。"
    )
    add(
        "## 创伤后继续更新的效果\n\n伤前取 50–99 拍，at50 取 t=150，late 取 150–199 池化 RMS。每身体首次单拍 RMS ≤ 伤前的 1.5 倍计恢复，t=100 记 0，未恢复记 100。两尺寸合取中位数，再取种子中位数。短暂回落也计恢复，须同时检查每伤 at50 相对冻结的平均降幅 ≥40% 及恢复 ≤50 拍。"
    )
    for prefix, label in [("", "全节点"), ("hit_", "hit 节点")]:
        add("### " + label)
        table(
            "创伤 模型 伤前 at50 late 恢复拍数",
            (
                [
                    g,
                    k,
                    *[val(g, k, prefix + m) for m in ["pre", "at50", "late"]],
                    rec(g, k, prefix + "rec"),
                ]
                for g in inj
                for a in arms
                for k in [a, "Frozen-" + a]
            ),
        )
    add(
        "FrictionJump 对全身施加摩擦变化，hit 只是随机抽样。其余三伤的 hit 对应实际受伤节点。下表为逐种子相对各自冻结的降幅再平均，负数表示继续更新使预测变差。"
    )
    table(
        "创伤 模型 全身at50 全身late hit_at50 hit_late",
        (
            [
                g,
                k,
                *[
                    (1 - seeds.loc[(g, k), m] / seeds.loc[(g, "Frozen-" + k), m]).mean()
                    for m in ["at50", "late", "hit_at50", "hit_late"]
                ],
            ]
            for g in inj
            for k in arms
        ),
    )
    add("全身四伤的配对降幅均为正，且 Homeo 相对自身冻结的降幅均大于 Persist 相对自身冻结的降幅。两种冻结对照的起点不同，不能据此直接判定绝对误差优劣。断簧的受伤节点收益大于全身，极性翻转则相反，受伤节点在 t=150 略差于冻结。极性翻转的末段局部误差远高于伤前，即使首次回落很快也没有持续恢复。")
    add(
        "## 稳态与门控\n\n无伤各组要求末 16 拍 RMS 不高于首 16 拍。drift 为含零初值的平均节点范数线性斜率，wall 为 ±10 分量比例。"
    )
    table(
        "组 模型 first16 last16 z16 z200 drift wall",
        (
            [
                g,
                k,
                *[
                    val(g, k, m)
                    for m in ["first16", "last16", "z16", "z200", "drift", "wall"]
                ],
            ]
            for g in normal + inj
            for k in arms
        ),
    )
    sub = seeds.xs("Homeo", level=1)
    ss = sub.loc[["C2", "C3", "C4", "C6", "C8", "C10", "Y", "Limbs"]]
    add(
        f"无伤子集逐种子首末检查通过 {int((ss.last16 <= ss.first16).sum())}/{len(ss)}。全部子集 Homeo 的 ±4 边界占比最大值 {sub.edge4.max():.6g}。"
    )
    add(
        "γ 对照 50–99 与 100–115 拍，Δ 为后减前，末列为 hit 门均值上升的种子数。两段时间也有身体动力学差异，均值变化不能证明专门识伤。"
    )
    table(
        "创伤 常态 急性 Δ hit常态 hit急性 hitΔ 上升数",
        (
            [
                g,
                *[
                    val(g, "Homeo", p + "gamma_" + m)
                    for p in ["", "hit_"]
                    for m in ["pre", "acute", "delta"]
                ],
                (seeds.loc[(g, "Homeo"), "hit_gamma_delta"] > 0).sum(),
            ]
            for g in inj
        ),
    )
    add(
        f"四伤中有 {sum(int(val(g, 'Homeo', 'hit_gamma_delta') > 0) for g in inj)} 类的 hit 平均门值上升。常态门值已超过一半，断簧时均值下降，极性翻转时门值虽升但局部预测仍差。没有一致的平时小步、受伤大幅开门模式。即使门值上升，实际步幅还取决于目标与当前状态的距离。"
    )
    add(
        "## 预注册配对检验\n\n每臂单列 22 项双侧 t 检验，95% 区间，Holm 家族阈值 0.05。Homeo 决定主结论，Persist 仅作消融。AUROC 用绝对差，误差用 1 减比值。"
    )
    table(
        "组 模型/对照 指标 均值 下限 上限 p Holm",
        (
            [g, k, m, *[r[c] for c in ["mean", "lo", "hi", "p", "holm"]]]
            for (g, k, m), r in summary[summary.main].iterrows()
        ),
    )
    add(f"""## 审计

本机 {audit["gpu"]}，PyTorch {audit["torch"]}，确定性 FP32，TF32 关闭，峰值预留 {audit["peak_bytes"] / 2**20:.1f} MiB。{audit["train"]} 次拟合，{audit["cases"]} 次部署，违规反传 {audit["forbidden"]}，BP 反传 {audit["bp_backward"]}，非有限输出 {audit["nonfinite"]}。{audit["frozen_pairs"]} 组冻结反事实，t<100 核对预测与快状态字节，从 z100 起冻结。原始记录在 raw，统计在 results。目录内运行 `python3 -IB verify.py` 复核。审计仅覆盖留档与当前代码。按约定停驻。""")
    return "\n\n".join(out) + "\n"


if __name__ == "__main__":
    Path("REPORT.md").write_text(render())
