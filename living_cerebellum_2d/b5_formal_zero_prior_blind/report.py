from analysis import *


def render(out, audit):
    c = out["contrasts"]
    summary = out["summary"].set_index(["suite", "arm"])
    verdict = []
    net = [summary.loc[s, k].net for s in ["InDist", "Scale"] for k in [O, I]]
    for j, title in enumerate(["零方向步态", "纯动力学认领", "伤后适应"], 1):
        x = c[c.criterion == j]
        ok = x.passed.all() and (j != 1 or min(net) > 0)
        verdict.append(
            f"{j} {title} **{'通过' if ok else '未通过'}**（{x.passed.sum()}/{len(x)}）"
        )
    lines = [
        "# B5 正式评估｜对称相位探针与盲体爬行",
        "",
        "，".join(verdict) + "。",
        "",
        f"判据 1 的四个全程平均净位移最小值为 {min(net):+.2f} mm。正位移按套件均值判断，逐体比例另报。全部比较按原锁定口径，图中不分配额外显著性。",
        "",
        "![正式评估](figures/b5_formal_zero_prior_blind.png)",
        "",
        "## 正式效果",
        "",
        "KinCausal 在长链上仍接近 Oracle。EndRoot 从短链到长链的后半程均速下降，Scale 全程仅 39.2% 个体净前进。Topo 平均速度 −0.24 mm/s，区间跨零。证据支持链上平均获益，未确立跨拓扑稳定爬行或规模越大学得越快。", 
        "",
        "速度单位 mm/s，净位移单位 mm。A 取 300–599 拍，Flip 取 420–599 拍。方括号为种子均值双侧 95% t 区间。位移覆盖 600 拍。F1 依次为无向和有向，零图按零计。",
        "",
        "|套件|臂|速度 [95% CI]|净位移|正位移体占比|F1|红线率|",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for s in ["InDist", "Scale", "Topo", "Flip"]:
        for arm in cfg["arms"]["B" if s == "Flip" else "A"]:
            r = summary.loc[s, arm]
            lines.append(
                f"|{s}|{arm}|{r.speed:+.2f} [{r.speed_lo:.2f}, {r.speed_hi:.2f}]|{r.net:+.2f}|{r.positive:.1%}|{r.undirected:.1%} / {r.directed:.1%}|{r.red:.1%}|"
            )
    lines += [
        "",
        "## 主比较",
        "",
        "先按每个尺寸平均 24 体，再在种子内等权平均套件尺寸。五个配对差做双侧 t 检验（df=4），20 项全局 Holm。每项要求正差且校正 p<0.05。区间未经多重校正。",
        "",
        "|判据|套件|臂|参照|差 [95% CI]|原始 p|Holm p|通过|",
        "|---|---|---|---|---:|---:|---:|---|",
    ]
    for r in c.itertuples():
        lines.append(
            f"|{r.criterion}|{r.suite}|{r.arm}|{r.ref}|{r.diff:+.2f} [{r.lo:.2f}, {r.hi:.2f}]|{r.p:.4g}|{r.holm:.4g}|{'是' if r.passed else '否'}|"
        )
    lines += [
        "",
        "## 何时开始前进",
        "",
        "按五种链长等权，依次列出 0–1、1–2、2–3 秒均速和末秒正相位比例。第 1 秒末强制换符号，第 2 秒末才开始自主选择。正相位没有固定的物理方向含义，群体均速也无法证明每具身体瞬时掉头。",
        "",
    ]
    curves = out["curves"]
    for k in (O, I, E):
        y = (
            curves[(curves.arm == k) & curves.suite.isin(["InDist", "Scale"])]
            .groupby("tick")
            .mean(numeric_only=True)
        )
        v = y.speed.to_numpy().reshape(12, 50).mean(1)
        lines.append(
            f"- {k}  {v[0]:+.2f} → {v[1]:+.2f} → {v[2]:+.2f} mm/s，末秒 {y.phase_positive.iloc[-1]:.1%}。"
        )
    lines += [
        "",
        "## 定根诊断",
        "",
        "链上同向要求完全等于真图，反向要求完全等于转置，其余为错边。组内速度配对同一身体。分组依赖认领结果，不能识别单独改根的因果效应。",
        "",
        "|N|关系|体数|Oracle|EndRoot|差|末秒正相位|",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for (n, k), x in out["roots"].groupby(["n", "orientation"]):
        label = dict(same="同向", reverse="反向", other="错边")[k]
        lines.append(
            f"|{n}|{label}|{len(x)}|{x.oracle.mean():+.2f}|{x.end.mean():+.2f}|{x.gap.mean():+.2f}|{x.phase_positive.mean():.1%}|"
        )
    lines += [
        "",
        "## 反相伤的恢复程度",
        "",
        "控制第 300 拍对随机一处执行器反相，持续到结束。下面比较 150–299、300–419 和 420–599 拍。判据只检验末段相对冻结的增益，未做伤前等效性检验。Oracle 为描述性参照。",
        "",
        "|臂|伤前|伤后早段|末段|冻结末段|末段减伤前|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k in (O, I, E):
        r = summary.loc["Flip", k]
        z = summary.loc["Flip", "Frozen-" + k]
        lines.append(
            f"|{k}|{r.pre:+.2f}|{r.early:+.2f}|{r.speed:+.2f}|{z.speed:+.2f}|{r.speed - r.pre:+.2f}|"
        )
    lines += [
        "",
        "## 封存与可复核性",
        "",
        "按用户授权豁免原开发筛选，沿用原档 g0，不再调参。五个种子 31–35，共 45 批，1,080 具配对身体、7,320 条控制轨迹。认领 150 拍不计分。纯动力学限定于认领与定根，只使用干预、关节速率、两维线速度和电流。后续控制沿用原感知，L2 使用实际质心位移反馈。零方向先验仍保留振荡器、相位梯度和搜索范围。",
        "",
        f"物理开环误差 {audit['open_loop_max']}。五份 Graph-NoZ 按 SHA-256 校验。FP32、确定性算法、TF32 关闭，单进程峰值保留 {audit['peak_reserved_bytes'] / 2**20:.1f} MiB。记录非有限值、backward 与 grad 调用均为 0。静态检查控制与端点推断源码，逐批重放认领，重算路由并替换特权行测试首拍动作与快慢学习状态。每批首探针 12 正 12 负，次探针镜像。10 批反相实验逐拍字节检查，前半程状态、观测及动作一致，后半程冻结学习状态不变。",
        "",
        "原件只读依赖与哈希见 frozen.json。先前锁定由 seal.py 一次写入。运行 run_b5.py 可跳过已有批次，worker.py 曾提前执行 34、35。analysis.py、audit.py、plot.py、report.py 分别生成表、审计、图、报告。目录内运行 `python3 -B verify.py` 校验清单、重算统计并另用 SciPy 对原始轨迹交叉检验。复核不重跑完整闭环。",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    Path("REPORT.md").write_text(
        render(tables(), json.loads(Path("results/audit.json").read_text()))
    )
