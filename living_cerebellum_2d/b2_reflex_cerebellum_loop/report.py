import json, pandas as pd
from pathlib import Path

clean = ["InDist", "Scale", "Topo"]
inj = ["JointLock", "PolarityFlip", "SpringSnap", "FrictionJump"]
tasks = ["PostureTrack", "LocoVel"]


def render(s, d, a):
    s = s.set_index(["task", "suite", "arm"]).sort_index()

    def gate(task, b, arm):
        z = d[
            (d.task == task)
            & (d.suite == b)
            & (d.arm == arm)
            & (d.baseline != "Prior-RLS")
        ]
        assert len(z)
        return "通过" if z.win.all() else "未过"

    def passed(task, groups, arm):
        return sum(gate(task, b, arm) == "通过" for b in groups)

    text = [
        "# B2 闭环实测",
        "",
        "## 判定",
        "",
        f"反射壳降低电流与角度合计越界积分的检验通过 {passed(tasks[0], clean, 'Pure-Reflex')}/3 组。",
    ]
    for arm in ["Logit", "Mod"]:
        text.append(
            f"{arm} 的姿态联合判据通过 {passed(tasks[0], clean, arm)}/3，速度协同通过 {passed(tasks[1], clean, arm)}/3。创伤末段联合通过 {sum(passed(t, inj, arm) for t in tasks)}/8。"
        )
    text += [
        "",
        "长链上，Mod 在降低姿态误差的同时将红线率从约 36% 压到 9.4%。纯慢先验六步规划的表现也接近这一水平，不能把整段收益归于在线学习。分叉树上两个候选的红线降幅均达标，但与两条基线的误差差异经校正后证据不足。关壳 PD 追踪更紧，代价是更严重的越界。",
        "",
        "速度目标 +0.35 对应静止时 MSE 0.1225。两个候选在三组中的平均速度均略为负，误差接近静止水平。低红线率伴随几乎没有推进。仅用同一慢先验时，六步法在三组中的速度误差都略高于一步法，净位移也更小。六拍仅覆盖 0.12 秒，现有对照不能区分预测漂移、视野不足和代价偏好。",
        "",
        "电机反相后，Mod 姿态误差与红线率的点估计都优于冻结版，但两者均未通过全局校正。二阶 Prior-RLS 的点估计更好，配对误差区间仍跨零。锁死时 Mod 相对冻结版的姿态误差差异接近零。没有足够证据宣称任何一类创伤已经实现闭环自救。",
    ]
    text += [
        "",
        "![B2 实测](figures/b2_reflex_cerebellum_loop.png)",
        "",
        "## 保命与事前避让",
        "",
        "越界严重度是电流与角度各自超过阈值的相对部分，按节点平均后乘时间积分。关壳时红线仍按同一状态阈值计算，不代表实际执行了反射。",
        "",
        "|组|关壳积分|开壳积分|关减开 [配对 95% CI]|Holm p|判定|",
        "|---|---:|---:|---:|---:|---|",
    ]
    for b in clean:
        r = s.loc[tasks[0], b]
        q = d[(d.suite == b) & (d.metric == "severity")].iloc[0]
        text.append(
            f"|{b}|{r.loc['NoReflex-PD', 'severity']:.5f}|{r.loc['Pure-Reflex', 'severity']:.5f}|{q.benefit:.5f} [{q.lo:.5f}, {q.hi:.5f}]|{q.holm:.3g}|{gate(tasks[0], b, 'Pure-Reflex')}|"
        )
    text += [
        "",
        "姿态看角度 MSE 与节点红线率。相对降幅以 Pure 为分母，过门要求率显著低于 Pure 的 60%，且 MSE 同时胜 Pure、Online。速度任务要求对 Pure、Online、一步法三者都降低质心速度 MSE 和红线率，并增加质心净位移。",
        "",
    ]
    for task in tasks:
        text += [
            "### " + task,
            "",
            "|组|控制臂|MSE|红线率 %|较 Pure 降幅 %|归一化 vx|净位移 m|联合|",
            "|---|---|---:|---:|---:|---:|---:|---|",
        ]
        for b in clean:
            r = s.loc[task, b]
            for arm, row in r.iterrows():
                if arm == "Frozen-Mod":
                    continue
                verdict = gate(task, b, arm) if arm in ["Mod", "Logit"] else "—"
                drop = 100 * (1 - row.fire / r.loc["Pure-Reflex", "fire"])
                text.append(
                    f"|{b}|{arm}|{row.mse:.6f}|{100 * row.fire:.4f}|{drop:.2f}|{row.vx:.5f}|{row.distance:.5f}|{verdict}|"
                )
    text += [
        "",
        "## 创伤后第 180–239 拍",
        "",
        "各格为 MSE / 红线率（%）。联合要求两项均胜 Frozen-Mod 和 NoZ-MPC。Prior-RLS 是二阶参照。仅 Mod 与自身冻结版能隔离继续更新的贡献。锁死关节仍留在评价分母中。",
        "",
    ]
    for task in tasks:
        text += [
            "### " + task,
            "",
            "|伤型|Mod|Logit|Frozen-Mod|NoZ-MPC|Prior-RLS|Mod 判定|Logit 判定|",
            "|---|---|---|---|---|---|---|---|",
        ]
        for b in inj:
            r = s.loc[task, b]
            text.append(
                "|"
                + b
                + "|"
                + "|".join(
                    f"{r.loc[x, 'mse']:.6f} / {100 * r.loc[x, 'fire']:.4f}"
                    for x in ["Mod", "Logit", "Frozen-Mod", "NoZ-MPC", "Prior-RLS"]
                )
                + "|"
                + gate(task, b, "Mod")
                + "|"
                + gate(task, b, "Logit")
                + "|"
            )
    text += [
        "",
        "## 分解比较",
        "",
        "同一慢先验下，以下为 NoZ-MPC 减 NoZ-1StepGrad 的描述性均值差。红线率差用百分点表示。速度目标为正，净位移越大越好。",
        "",
        "|任务|组|Δ MSE|Δ 红线率|Δ 净位移|",
        "|---|---|---:|---:|---:|",
    ]
    for task in tasks:
        for b in clean:
            r = s.loc[task, b]
            delta = r.loc["NoZ-MPC"] - r.loc["NoZ-1StepGrad"]
            text.append(
                f"|{task}|{b}|{delta.mse:+.6f}|{100 * delta.fire:+.4f}|{delta.distance:+.6f}|"
            )
    text += [
        "",
        "Mod 在创伤末段的配对优势。表内为参照减 Mod 的 MSE 和未校正 95% 区间，正数有利于 Mod。星号表示双侧 Holm 校正后仍显著。",
        "",
        "|任务|伤型|Frozen-Mod|NoZ-MPC|Prior-RLS|",
        "|---|---|---|---|---|",
    ]
    for task in tasks:
        for b in inj:
            row = [task, b]
            for base in ["Frozen-Mod", "NoZ-MPC", "Prior-RLS"]:
                q = d[
                    (d.task == task)
                    & (d.suite == b)
                    & (d.arm == "Mod")
                    & (d.baseline == base)
                    & (d.metric == "mse")
                ].iloc[0]
                row.append(
                    f"{q.benefit:+.6f} [{q.lo:+.6f}, {q.hi:+.6f}]"
                    + ("＊" if q.holm < 0.05 else "")
                )
            text.append("|" + "|".join(row) + "|")
    text += [
        "",
        "## 解释范围",
        "",
        "B1 的两跳图先验仅接收本体状态、执行动作与邻接图，部署时不训练。Logit 在反射 logit 上叠加残差，Mod 另按误差相对滑动均值调节学习率。两者每节点维护 18×9 个快权重，Mod 另存一个标量。O(d) 指快更新，不涵盖采样规划。Prior-RLS 与 Online-RLS 还维护 18×18 矩阵。",
        "",
        "一拍为 20 ms 仿真时间。两任务都以动作后状态评分。姿态给定未来六拍平滑目标，Pure 和一步法用下一拍。速度只下发 +0.35，预测代价按各节等权追踪，评分取质量加权质心速度。单步法与六步法同时改变求解器和计算量，比较不能单独识别视野或图跳数的因果效应。固定波驱动只提供一个无模型参照。",
        "",
        "JointLock 约束相对关节速度，SpringSnap 移除弹簧刚度，PolarityFlip 翻转一个电机，FrictionJump 将摩擦乘五。均未移除连杆。三节与六节混合等权，末段胜出也不能证明已回到无伤水平。不得由未显著推断等效。",
        "",
        "每种子每尺寸 32 身，任务和控制臂配对，种子间重新抽身体。每个组先等权合并尺寸，再以 5 个种子做双侧配对 t 检验。区间未作同时覆盖调整，171 项全局 Holm 校正。样本小，推断依赖种子差值近似正态。全部配对差、区间与校正 p 见 [contrasts.csv](results/contrasts.csv)，正数支持候选。各尺寸原始汇总见 [per_size.csv](results/per_size.csv)。",
        "",
        "## 执行审计",
        "",
        f"开环最大状态差 {max(a['open_loop_max_abs'].values()):.1g}。正式运行 {a['episodes']} 批，单步动作梯度 {a['action_grad_calls']} 次。采样规划梯度调用、backward、参数梯度、非有限轨迹值均为零。冻结前分叉和冻结后权重变化均为零。PyTorch 峰值保留显存 {a['peak_reserved_bytes'] / 2**20:.1f} MiB。",
        "",
        "复核命令为 `python3 -B verify.py`。原始包记录逐拍逐身体指标及冻结差值。重新执行可在空副本保留相对依赖与锁文件，依次运行 run_b2.py formal、analysis.py、plot.py、report.py。",
    ]
    return "\n".join(text) + "\n"


if __name__ == "__main__":
    Path("REPORT.md").write_text(
        render(
            pd.read_csv("results/summary.csv", float_precision="round_trip"),
            pd.read_csv("results/contrasts.csv", float_precision="round_trip"),
            json.load(open("results/audit.json")),
        )
    )
