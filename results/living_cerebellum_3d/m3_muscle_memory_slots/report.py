from pathlib import Path
import pandas as pd, numpy as np, json


def render():
    def read(k):
        return pd.read_csv("results/" + k + ".csv")

    s = read("summary").set_index(["task", "name", "arm", "phase", "window"])
    g = read("slot_growth").groupby(["task", "name", "phase"]).mean()
    c = read("contrasts")
    a = json.load(open("results/audit.json"))
    lines = []
    add = lines.append

    def table(head, rows):
        add("| " + " | ".join(head.split()) + " |")
        add("|" + "---|" * len(head.split()))
        for row in rows:
            add("| " + " | ".join(map(str, row)) + " |")
        add("")

    add("# M3　终身生长的三维肌肉记忆槽\n")
    add(
        "结论按冻结协议逐项判定。5 个独立种子，每任务每形态每种子 12 具身体，同体四臂配对。\n"
    )
    results = []
    for j, label in enumerate(
        ["重访跟踪和红线", "有界生长和 R3 非劣", "冰面重访行进和红线"], 1
    ):
        r = c[c.group == j]
        ok = r.passed.all()
        if j == 2:
            ok = ok and all(
                2 <= g.loc["A", m, 6].K <= 6 and g.loc["A", m, 7].added > 0
                for m in ["Snake6", "Quad8"]
            )
        results.append(
            [label, f"{r.passed.sum()}/{len(r)}", "通过" if ok else "未通过"]
        )
    table("判据 显著且方向正确 合取结论", results)
    add("**有证据支持快速召回改善姿态跟踪，尚无证据支持它恢复前进。** 跟踪收益集中在 R1 和 R2，R0 的 Growing 与 Frozen 持平。P6 末两种形态均保留两个永久槽，重访未误增，R3 又各增一个。五个种子的新增率差完全相同，无法用 t 检验估计标准误。R3 四项非劣检验均未过全局校正，继续建槽不足以证明无僵化。\n")
    add("爬行重访的前两秒，受伤节点红线相对两个对照均显著下降。全段红线与两个窗口的速度均未通过。Growing 全段平均向后移动，现有数据也不足以在全局校正后断言速度显著变差。\n")
    add("![M3](figures/m3_muscle_memory_slots.png)\n")
    add("## A　首次遇见与重访\n")
    add(
        "Growing 的前 50 拍。降幅按首次均值计算，正值代表改善。命中率为重访前 50 拍内正确激活占比，10 拍列为此前已命中的身体比例。首次命中拍按观测后计，下一拍才能影响控制。恢复取 10 拍窗首次回到本段末 50 拍 MSE 的 110% 以内，未达记 151。\n"
    )
    rows = []
    for m in ["Snake6", "Quad8"]:
        for i in [1, 2, 3]:
            x, y = [s.loc["A", m, "Growing", p, "acute"] for p in [i, i + 3]]
            h = g.loc["A", m, i + 3]
            rows.append(
                [
                    m,
                    "R" + str(i - 1),
                    f"{x.mse:.5f}→{y.mse:.5f}",
                    f"{1 - y.mse / x.mse:.1%}",
                    f"{x.red:.2%}→{y.red:.2%}",
                    f"{x.recover:.1f}→{y.recover:.1f}",
                    f"{h.hit:.2%}",
                    f"{h.fast:.1%}",
                    f"{h.lag:.2f}",
                ]
            )
    table("形态 工况 MSE(rad²) 降幅 红线 恢复拍 命中率 10拍 首命中拍", rows)
    add(
        "对照明细按 MSE / 红线率 / 恢复拍列出。早期达标可以发生在误差峰值之前，恢复拍不等同于持续稳定时间。\n"
    )
    rows = []
    for m in ["Snake6", "Quad8"]:
        for p in [4, 5, 6]:
            rr = [
                s.loc["A", m, arm, p, "acute"]
                for arm in ["Growing", "Working", "Frozen", "Static"]
            ]
            rows.append(
                [m, "P" + str(p)]
                + [f"{z.mse:.4f} / {z.red:.2%} / {z.recover:.1f}" for z in rr]
            )
    table("形态 阶段 Growing Working Frozen Static", rows)
    add(
        "R1 反相的动作与力矩关系反转，R2 只改变连续动力学。前后阶段不同，首次与重访差异混有姿态和经历影响，因果判断应看同阶段配对。R2 同时包含弱电机，其局部力矩足以区分工况，不能据此声称 W 单独学到了质量或摩擦。R3 同理，不能把继续建槽归因于阻尼变化。\n"
    )
    add("## 永久载荷与生长\n")
    add(
        "慢权重 17,902 × 4 = 71,608 B（69.93 KiB）。每节点 α、β、误差基线 b 加 14×28 的 W，合计 395 个 FP32。B 另附 int32 波索引。按有效载荷计算，不含 Working、初始力矩响应、四拍窗口、L2 历史、候选波库、Python 容器和计算临时量。B 的历史随时间增长，不能把下表理解为进程内存有界。\n"
    )
    rows = []
    for task, m in [("A", "Snake6"), ("A", "Quad8"), ("B", "Snake6")]:
        v = g.loc[task, m]
        size = 1580 * int(m[-1]) + 4 * (task == "B")
        rows.append(
            [
                task,
                m,
                f"{size:,} / {size / 1024:.4f}",
                " → ".join(f"{k:.2f}" for k in v.K),
                f"{(71608 + size * v.K.iloc[-1]) / 1024:.4f}",
            ]
        )
    table("任务 形态 每槽(B/KiB) 逐段末平均K 末段总KiB", rows)
    add(
        "新增率按每阶段槽数计算。零方差配对差的 t 未定义，按预注册以 p=1 占位。即使各体都呈现同样的增长阶梯，也不据此宣布统计通过。R3 末 50 拍非劣界为 0.03 rad² 与红线率 2 个百分点。\n"
    )
    add("## B　连续爬行\n")
    add(
        "150 拍盲辨识及 350 拍常态学习后，四阶段各 250 拍，无筛选。各格为质心 x 速度 mm/s 与反相目标节点红线率。P1、P3 追踪同一节点。\n"
    )
    rows = []
    for p in range(1, 5):
        for win in ["acute", "full"]:
            rr = [
                s.loc["B", "Snake6", arm, p, win]
                for arm in ["Growing", "Working", "Frozen", "Static"]
            ]
            rows.append(
                ["P" + str(p), "前2秒" if win == "acute" else "全5秒"]
                + [f"{z.speed:+.2f} / {z.red:.2%}" for z in rr]
            )
    table("阶段 窗 Growing Working Frozen Static", rows)
    h = g.loc["B", "Snake6", 4]
    add(
        f"P4 前 50 拍命中 {h.hit:.2%}，10 拍内命中 {h.fast:.2%}，平均首命中 {h.lag:.2f} 拍。步态按陌生时段观测到的平均 Δx 选取，召回时覆盖 L2 输出，历史仍更新。切换跨越 1 秒选择窗会混合两个步态的反馈。采用 M2 的候选波和盲接线辨识，允许局部力矩读数及全身标量 Δx，无预置赢家。动作限幅、身体流和评估窗均不同于 M2，不能直接沿用 +95 mm/s。\n"
    )
    # Descriptive checks only. No new hypothesis tests or exclusions.
    runs = [dict(np.load(f)) for f in sorted(Path("raw").glob("*_B_*.npz"))]
    vel = np.stack([d["dx"][350:].reshape(4, 250, 4, 12).mean(1) * 50 for d in runs])
    forward = (vel[:, :, 0] > 0).sum((0, 2))
    equal = sum(
        np.all(d["motor"][:1100, :12] == d["motor"][:1100, 12:24], axis=(0, 2)).sum()
        for d in runs
    )
    add(
        f"补充描述（未预注册）。Growing 各阶段净前进身体依次为 {'、'.join(map(str, forward))}（各 60 具）。与 Frozen 在 P4 之前整段动作完全相同的有 {equal}/60 具。固定世界 x 轴净位移同时受朝向和步态影响，本设计无法分离转向、滑移与步态覆盖效应。未据此调整判据。\n"
    )
    add("## 全局检验\n")
    add(
        "G 为 Growing，差为 G 减对照，新增率为重访减首次。红线为比例。双侧配对 t，df=4，普通 95% CI，26 项统一 Holm。P7 的区间报告原差，检验中心为非劣界。P456 取三段前 1 秒等权，B 的 acute / full 为 P4 前 2 秒 / 全段。每种子的差值见 contrasts.csv。\n"
    )
    rows = []
    for r in c.itertuples():
        rows.append(
            [
                r.group,
                r.name,
                r.window,
                r.metric,
                r.control,
                f"{r.growing:.6f}",
                f"{r.baseline:.6f}",
                f"{r.diff:+.6f}",
                f"[{r.lo:.6f}, {r.hi:.6f}]",
                f"{r.p:.5g}",
                f"{r.holm:.5g}",
                "✓" if r.passed else "—",
            ]
        )
    table("组 形态 窗 指标 对照 G 对照均值 差 95%CI p Holm 通过", rows)
    add("## 方法与审计\n")
    add(
        "Dev split 0 的种子 1、2 均用 M1 权重 1。早期试验用原始力矩预测残差，常态也会报新奇，未建槽。最终按初始有效四拍估计各通道力矩增益，用动作和本地执行器力矩计算归一化预测误差，结合各槽冻结网络单步误差。失配沿用可塑 Working，稳定 22 拍（B 为 110 拍）后固化相对增益、衰减偏置与当前 b、W。常态匹配载入零槽。Frozen 只关闭写入，Working 不做零槽切换。Static 不更新 L1。\n"
    )
    add(
        f"正式 split 403，31–35 各用同号冻结权重，M1 q={a['q']}。MuJoCo 4.0.0，5 ms × 4，椭圆摩擦锥，solref 0.01、1。A 蛇、四足和 B 指令分别限幅 0.48、0.72、0.62。共 {a['trajectories']} 条轨迹，初始最大穿透 {a['initial_max']}，子步及拍末最大采样压入 {a['max_mm']:.6f} mm。关闭抬升开环误差 0。建槽前含首次写入拍比对 {a['matched_prefix']} 个身体拍，摘要不一致 {a['mismatches']}。backward、grad、nonfinite 分别为 {a['backward']}、{a['grad']}、{a['nonfinite']}。RTX 5080 分配器峰值 {a['peak_reserved']:,} B。正式数据保留所有样本。\n"
    )
    add(
        "复核入口为同目录下的 `python3 -B verify.py`。逐拍重演以记录的控制为输入，校验观测与位移。接口白名单和代码哈希约束槽输入，摘要覆盖观测、动作、目标、位置速度、预测误差和快状态。未做无力矩消融、纯冰面消融或超长运行，不能外推到无力矩传感器或无限工况。"
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    Path("REPORT.md").write_text(render())
