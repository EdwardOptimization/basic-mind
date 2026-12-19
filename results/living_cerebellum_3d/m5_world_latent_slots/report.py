from independent import *


def render():
    c = read("contrasts")
    g = read("slot_growth")
    lp = read("latent_probe")
    phy = json.loads(Path("physics_check.json").read_text())
    info = json.loads(Path("results/audit.json").read_text())
    parts = ["# M5 ｜ 16 B 世界隐码能否加快重访？", ""]

    def line(s):
        parts.append(s + "\n")

    c0 = c[c.window.isin(["P2s", "P3s"])]
    c1 = c[c.window.isin(["P456", "P5", "P6"]) & c.metric.isin(["one", "five"])]
    ctl = c[c.metric.isin(["red", "tracking"]) & ~(c.right == arms[1])]
    end = c[c.window == "P7s"]
    line(
        f"跨形态先验通过 **{c0.passed.sum()}/8**，重访预测通过 **{c1.passed.sum()}/36**，控制主比较通过 **{ctl.passed.sum()}/8**，P7 通过 **{end.passed.sum()}/4**。分母是预注册逐项要求，任一缺项即不能宣布该项成立。"
    )
    line(
        "五个种子各训练 144 条小身体随机摇晃，测试 2 形态 × 12 身体 × 4 臂，单条 25.2 秒连续运行。所有值按种子等权。G、W、F、S 依次代表 Growing、Working、禁写、零码。F 与 W 输出完全相同，因此两者并非独立证据。"
    )
    line(
        "**未证实闪回。** 唯一通过的重访项是 Quad8 在 P6 的一步预测胜过零码。相对 Working 的 12 项均未通过。永久槽偶尔能改善同状态预测，实际接管仅约 4%。末段使用码对质量的线性可读性较强，召回码对摩擦的留体 R² 两形态均为负。数据不支持四个世界清晰分簇。P7 生长不足，未能证明无僵化，也不能据此认定必然僵化。"
    )
    line("## 重访与生长")
    line(
        "|形态|P456 一步 G / W / S|五步 G / W / S|跟踪 G / W / S|红线 G / W / S|\n|---|---|---|---|---|"
    )
    s = read("summary")
    for n in names:
        a = s[(s.name == n) & (s.window == "P456")].set_index("arm")
        parts.append(
            "|"
            + n
            + "|"
            + "|".join(
                " / ".join(
                    f"{a.loc[arm, m]:.6f}" for arm in [arms[0], arms[1], arms[3]]
                )
                for m in metrics
            )
            + "|"
        )
    parts.append("")
    for n in names:
        a = g[g.name == n]
        add = a[["add4", "add5", "add6"]].sum(axis=1)
        wins = int((add < a.add2 + a.add3).sum())
        gate = (
            2 <= a.K6.mean() <= 5
            and add.mean() / 3 <= 0.15
            and wins == 5
            and a.add7.mean() >= 0.5
        )
        line(
            f"{n} 的 P6 末均值为 {a.K6.mean():.4f} 槽，重访每段新增 {add.mean() / 3:.4f}，{wins}/5 种子满足重访新增总量低于 P2–3，P7 新增 {a.add7.mean():.4f}。生长门{'通过' if gate else '未通过'}。"
        )
    line("## 槽实际出场的机会")
    line(
        "仅描述 P456 首 50 拍。在 G 自己的轨迹上固定观测与动作，额外计算同拍改用后台 Working 的误差。写入阶段匹配不等价于正确识别。"
    )
    for n, a in read("recall").groupby("name"):
        b = a.sum(numeric_only=True)
        line(
            f"{n} 共 {int(b.calls)}/9000 拍使用永久槽，{int(b.matching)} 拍的槽写于对应首次世界，{int(b.wins)} 拍优于同状态连续码。仅召回拍的槽 / 连续码 NRMSE 为 {(b.sum_slot / b.calls) ** 0.5:.6f} / {(b.sum_work / b.calls) ** 0.5:.6f}。"
        )
    line("## 物理可解释性")
    line(
        "按种子和形态分别做带截距的留一身体回归，合并各折预测计算 R² 后跨种子平均。每段末 50 拍平均实际输入码，另取仅有永久槽激活的拍，空段不参与后者。下表给出有效身体阶段数与 log m / log μ 的 R²。"
    )
    for (n, mode), a in lp.groupby(["name", "mode"]):
        line(
            f"{n} · {mode}，{a['count'].sum()}/420，{a.mass.mean():.6f} / {a.friction.mean():.6f}。"
        )
    line(
        "R² 只度量四种测试条件内的线性可读性。PCA 固定第一个种子，上排每点是一具身体一个阶段，下排每点是一个永久槽，按写入时所在世界着色并沿用上排投影。训练分布覆盖重冰附近，P7 仅对本条流是新组合。不能据此断言跨任意姿态零过拟合，也不能把闭环轨迹间的差异解释为同状态因果效应。"
    )
    line("![实验图](figures/m5_world_latent_slots.png)")
    line("## 边界与核查")
    line(
        f"编码器和条件图网络共 {info['parameters']} 个 FP32，净 {info['bytes']} B，最大文件 {max(info['files'])} B。每个永久码 4×FP32 = 16 B，预分配 5 槽共 80 B，另有 int64 计数、活跃索引、连续码、20 拍历史和 MPC 工作区。16 B 只指新增有效载荷。"
    )
    line(
        f"初始压入 0，训练和部署最大值分别 {1000 * max(phy['training'].values()):.6f} 与 {1000 * max(phy['deployment'].values()):.6f} mm。重放 720 条训练与 480 条部署流。反根差、通道 12 噪声反事实不一致、首次写槽前不一致、部署 backward、grad 与非有限输出均为 0。模型读法向力，保护壳与风险 logit 由角度和法向力确定。训练与在线推断不读世界参数，隔离依据为源码及接口检查。"
    )
    line("## 全部配对检验")
    line(
        "一步与五步按 M1 通道单位合并 0–10 维 RMSE，角度跟踪单位 rad²，红线为节点比例。s 表示末 50 拍，其余为首 50 拍。双侧配对 t，df=4，差为左减右，NI 行减 1.05 倍 W，区间为未校正 95% CI。LOCK 总数误写为 62，明列 8+36+12+4 共 60 项，全部纳入 Holm。同时列出补两个 p=1 的保守校正。两口径判定差异 "
        + str(int(((c.holm60 < 0.05) != (c.holm62 < 0.05)).sum()))
        + " 项。"
    )
    parts.extend(
        [
            "|形态|窗|量|比较|差|95% CI|p|Holm 60|Holm 62|通过|",
            "|---|---|---|---|---:|---|---:|---:|---:|---|",
        ]
    )
    for r in c.itertuples():
        parts.append(
            f"|{r.name}|{r.window}|{r.metric}|{r.left[0]}−{'1.05' if r.scale != 1 else ''}{r.right[0]}|{r.delta:.7g}|[{r.lo:.7g}, {r.hi:.7g}]|{r.p:.6g}|{r.holm60:.6g}|{r.holm62:.6g}|{'是' if r.passed else '否'}|"
        )
    return "\n".join(parts) + "\n"
