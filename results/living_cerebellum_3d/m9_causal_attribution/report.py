from analysis import *


def markdown(df):
    return (
        "| "
        + " | ".join(df.columns)
        + " |\n|"
        + "---|" * df.shape[1]
        + "\n"
        + "".join(
            "| "
            + " | ".join(f"{v:.6g}" if isinstance(v, float) else str(v) for v in row)
            + " |\n"
            for row in df.itertuples(index=False, name=None)
        )
    )


def render():
    p = Path("results")
    s = pd.read_csv(p / "summary.csv")
    d = pd.read_csv(p / "contrasts.csv")
    audit = json.loads((p / "audit.json").read_text())
    lat = json.loads((p / "latency_memory.json").read_text())
    main = (
        d.query("primary==1")
        .sort_values(["a", "metric", "j"], ascending=[True, False, True])
        .copy()
    )

    def verdict(r):
        if r.holm >= 0.05:
            return "未分胜负"
        return "C" + str(int(r.i if r["mean"] < 0 else r.j)) + " 胜"

    main["裁决"] = main.apply(verdict, axis=1)
    title = "# M9 · 经典重辨识打败小脑了吗？\n\n"
    for a in [1, 2, 3]:
        q = main.loc[main.a == a, "裁决"].tolist()
        title += f"- **A{a}** 首次故障末段 C5 对 C2 为 {q[0]}，重访首秒 C6 对 C2 为 {q[1]}，C6 对 C5 为 {q[2]}。\n"
    title += Path("interpretation.md").read_text()
    title += """
## 预注册裁决

每具身体独立计算真值误差，先在种子内对每形态 4 具取均值，再等权合并三形态。独立单位为 20 个种子，df 19。下表差值为 Ci 减 Cj，负数有利于前者。heal 为 P2 末 2 秒，acute 为 P4 首秒，单位 rad²。95% 区间为未校正配对区间。双侧 t 的 9 项 Holm 小于 .05 才判胜，flip 为全枚举双侧符号翻转原始 p。未分胜负不证明等效。

"""
    title += markdown(
        main[
            [
                "a",
                "metric",
                "i",
                "j",
                "mean",
                "lo",
                "hi",
                "t",
                "p",
                "holm",
                "flip",
                "裁决",
            ]
        ]
    )
    title += "\n![M9](figures/m9_causal_attribution.png)\n\n## 六臂绝对表现\n\n"
    for task, cols in [
        (1, ["heal", "acute", "P2_Trec", "P4_Trec", "P4_miss", "P4_red", "P4_inv"]),
        (2, ["P2_speed", "P4_speed", "P2_red", "P4_red", "P2_inv", "P4_inv"]),
    ]:
        title += f"\n### Task {task}\n\n" + markdown(
            s[(s.body == "All") & (s.task == task)][["a", "c", *cols]]
        )
    title += """
Trec 为首次连续 10 拍 MSE ≤ .04、两伤关节均未越线且躯干正立的起始拍偏移。未达按 200 拍计，miss 单列其占比。red 为两个受伤关节的平均越线比例，inv 为 Rzz ≤ 0 的时间比例，二者越低越好。速度沿固定世界 +x 计，单位 m/s，负值保留。Task 2 用正常 PD 预选同一参考，再从相同初态重新出发，不能解释为各臂最优步态。

## 物理、信息和部署审计
"""
    contacts = np.sum(list(audit["by_task_sensor_group"].values()), axis=(0, 2))
    title += f"""
正式 240 具身体，8,640 条轨迹，{audit["ticks"]:,} 控制拍。初始穿透 {audit["initial"]}，含训练和探针的最大采样压入 {audit["depth_mm"]:.6f} mm。每拍四子步和步末按非地面几何体对、非正距离计数，同一持续接触可重复出现。训练 {audit["train_contacts"]:,.0f}，探针 {audit["probe_contacts"]:,.0f}，正式任务 {audit["task_contacts"]:,}，其中 Worm5、Tripod6、Mantis7 各 {contacts[0]:,}、{contacts[1]:,}、{contacts[2]:,}。相邻父子沿用 MuJoCo 默认过滤。

60 份 FP32 文件最大 {max(f.stat().st_size for f in Path("raw").glob("*.pt")):,} B。对称边转置误差 0.0，置换按 FP32 容差检查。A3 实际输入 12 维，预测以抵达动作标注，部署显式建模一拍等待。随机污染力矩检查覆盖 20 种子三种形态各一具、六臂前 16 拍，逐字节比较命令、增益和物理输出。独立 Python MuJoCo 回放每份正式批文件抽一条完整轨迹，共 12 条。训练压入依据逐批日志，未全量回放。部署 backward、grad、nonfinite 均为 0，依据反传禁用、no_grad 断言和有限值检查。详见 verify.py。

## 单体实时开销

本机 RTX 5080，单具 Mantis7，种子 101，预热 20 拍后连续测 100 拍。计入输入上卡、动作回主机同步。with_step 加入仿真，均不含传感噪声和候选生成，单位 ms。total 为单臂常驻逻辑张量、权重、队列和参考候选的字节预算，extra_peak 为动作调用期间 CUDA 额外分配峰值，二者有输入重叠，不直接相加。共享存储按地址去重，独立运行无槽臂不分配槽。批量并行会为禁用行预留空间。Python、框架、MuJoCo、离线日志和加载副本未计入逻辑状态。逐项见 [内存账本](results/latency_memory.json)。正式批运行 CUDA 最大保留 {json.loads((p / "gpu.json").read_text())["peak_reserved"]:,} B。

"""
    title += markdown(
        pd.DataFrame(
            [
                dict(
                    arm=k,
                    **{
                        m: v[m]
                        for m in ["mean", "p95", "with_step", "total", "extra_peak"]
                    },
                )
                for k, v in lat.items()
            ]
        )
    )
    title += """
## 解释边界与复现

C1–C3 是有壳 PD、直接重辨识、重辨识加槽。C4–C6 是冻结 MPC、因果校准 MPC、因果校准加槽。两类各四组联合参数，三档均由 Dev 选中索引 3，每 4 拍更新，32 拍滑窗。A3 经典方向由岭回归及激励保护估计。两类记忆均为逐关节三槽，召回不重置 W。神经模型沿用两层 SymNorm 根节点结构，为遵守信息限制，边特征改用相邻重力的和与逐元积。三档共用去力矩反射壳。A3 同时改变反馈和动作时序，A1/A2 同时改变多种噪声。跨档差异不能单独识别力矩通道的因果效应。C4 对 C1 还包含 MPC，C5 对 C2 也同时改变辨识器与规划方式。没有单独比较两档差值的交互检验。结论限于该网格和封存实例。

原始轨迹在 raw，LOCK.md 与 frozen.json 固定执行协议。已保存的结果可运行 python3 -B verify.py 只读核验。[种子表](results/per_seed.csv)、[均值表](results/summary.csv)、[全部配对区间](results/contrasts.csv) 可直接复算。下表均为探索性，速度越高越好，其余越低越好。
"""
    for task, cols in [
        (1, ["heal", "acute", "P2_Trec", "P4_Trec", "P4_red", "P4_inv"]),
        (2, ["P2_speed", "P4_speed", "P2_red", "P4_red", "P2_inv", "P4_inv"]),
    ]:
        for body in ["All", *names[:3]]:
            title += f"\n<details><summary>Task {task} · {body} · 六臂与配对差 95% CI</summary>\n\n"
            title += markdown(s[(s.body == body) & (s.task == task)][["a", "c", *cols]])
            sub = d[(d.body == body) & (d.task == task) & d.metric.isin(cols)].copy()
            sub["Δ [95% CI]"] = sub.apply(
                lambda r: f"{r['mean']:.5g} [{r.lo:.5g}, {r.hi:.5g}]", axis=1
            )
            title += (
                "\n"
                + markdown(
                    sub.pivot(
                        index=["a", "i", "j"], columns="metric", values="Δ [95% CI]"
                    ).reset_index()
                )
                + "\n</details>\n"
            )
    return title


if __name__ == "__main__":
    Path("REPORT.md").write_text(render())
