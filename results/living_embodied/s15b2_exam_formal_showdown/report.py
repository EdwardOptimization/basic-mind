from analysis import *

S = json.loads((R / "summary.json").read_text())
B = S["blind"]
D = S["dev"]
A = json.loads((R / "audit.json").read_text())
tests = {
    (r["endpoint"], r["control"], r["outcome"]): r for r in loadrows("paired_holm")
}
names = ["StreamDNA", "NoPlastic", "Random", "J18r1", "E3"]
labels = ["前膝 10", "后膝 160", "膝增益 0.30", "爬行 40", "爬行 32", "六足 170"]


def speed(x):
    return f"{x['mean']:.2f} [{x['cluster95'][0]:.2f}, {x['cluster95'][1]:.2f}]"


def pct(v):
    return f"{v[0] * 100:.1f}–{v[1] * 100:.1f}%" if v else "—"


def ratio(x):
    return f"{x['k']}/{x['n']} ({pct(x['wilson95'])})" if x["n"] else "—"


def both(v, c=""):
    return f"{v[c + 'success']['k']} / {v[c + 'strict']['k']}"


def table(cols, rows):
    return "\n".join(
        "| " + " | ".join(map(str, row)) + " |"
        for row in [cols, ["---"] * len(cols)] + rows
    )


def baseline():
    p = Path("../s15b1_evolved_infant_streamdna/results/per_seed.csv")
    assert sha(p) == "9399c6f4faff4b0563d57d62099def01cddd2ac2736a5b71c8894be0840de872"
    x = list(csv.DictReader(p.open()))
    # Check common weather, observation and exploration streams through the random control.
    dev = {
        (r["seed"], r["field"]): r
        for r in loadrows("dev_per_seed")
        if r["arm"] == arms[2]
    }
    err = max(
        abs(float(r[k]) - float(dev[r["seed"], r["field"]][u]))
        for r in x
        if r["arm"] == arms[2]
        for k, u in [("health", "early"), ("storm", "storm")]
    )
    assert err < 1e-12
    rows = []
    for a, name in zip(arms[:3], names):
        old = [r for r in x if r["arm"] == a]
        new = D[a]["core"]
        rows.append(
            [
                name,
                sum(int(r["success"]) for r in old),
                new["success"]["k"],
                f"{np.mean([float(r['read']) for r in old]):.2f}",
                f"{new['read']['mean']:.2f}",
            ]
        )
    return table(["开发臂", "B1 成功 /32", "本次成功 /32", "B1 纯读", "本次纯读"], rows)


def comparisons():
    out = []
    for e, n, aa in [
        ("core_seed", "每颗四场", arms[1:]),
        ("rear160", "后膝", arms[3:]),
        ("mask40", "爬行 40", arms[3:]),
        ("Hex12", "六足", arms[1:]),
        ("ABA_A2", "A2", arms[3:]),
        ("ABA_all", "三通与最慢段", arms[3:]),
    ]:
        for a in aa:
            r = tests[e, a, "success"]
            v = tests[e, a, "read"]
            out.append(
                [
                    n,
                    names[arms.index(a)],
                    f"{float(r['holm']):.4g}",
                    f"{float(v['delta']):+.2f} [{float(v['lo']):.2f}, {float(v['hi']):.2f}]",
                    f"{float(v['holm']):.4g}",
                ]
            )
    return table(["终点", "对照", "主成功 p", "配对速度差与 95% 区间", "速度 p"], out)


def body(summary, dev=False):
    out = []
    for f, bodyname in zip(
        ["front10", "mask40", "Hex12"][: 2 if dev else 3],
        ["Quad8", "Crawler6", "Hex12"],
    ):
        for a, name in zip(summary, names):
            v = summary[a][f]
            out.append(
                [bodyname, name, v["up60"]["k"], speed(v["early"]), speed(v["storm"])]
            )
    return table(
        ["身体", "臂", "前 60 s 直立", "起步 10–30 s", "健康风暴 30–60 s"], out
    )


def singles(summary, dev=False):
    out = []
    for f, label in zip(fields[: 5 if dev else 6], labels):
        for a, name in zip(summary, names):
            v = summary[a][f]
            out.append(
                [
                    label,
                    name,
                    v["upright"]["k"],
                    both(v),
                    pct(v["success"]["wilson95"]),
                    speed(v["read"]),
                    speed(v["repair"]),
                ]
            )
    return table(
        ["考场", "臂", "主线直立", "主 / 严", "主 Wilson 95%", "克隆纯读", "主线修复"],
        out,
    )


core = []
aba = []
stages = []
timing = []
for a, name in zip(arms, names):
    c = B[a]["core"]
    core.append(
        [
            name,
            both(c),
            pct(c["success"]["cluster95"]),
            both(c, "all4_"),
            speed(c["read"]),
            speed(c["repair"]),
        ]
    )
    u = B[a]["ABA"]
    aba.append(
        [
            name,
            u["upright"]["k"],
            *[both(u, k + "_") for k in ["A1", "B", "A2"]],
            both(u),
            ratio(u["retention_success"]),
            ratio(u["retention_strict"]),
        ]
    )
    stages.append(
        [
            name,
            *[
                speed(u[k])
                for k in ["A1_read", "repair1", "B_read", "repair2", "A2_read"]
            ],
        ]
    )
    t = A["timing"][a]
    timing.append([name, f"{t['p99_ms']:.5f}", f"{t['active_p99_ms']:.5f}"])
text = f"""# S1.5-B2-Exam｜240 B 演化婴儿的伤后适应与六足迁移

**工程通过，科学未晋级，退出码 2。** 四核心 125/128（97.66%），加入捕获条件仍为 125/128，同颗四通 29/32。四核心主臂平均纯读 191.96 mm/s，显著高于两位历史冠军。两条硬门槛没有达到。Crawler6 在 30–60 秒的健康风暴中只有 **68.77 mm/s**，低于 80。未见六足主成功 **22/32**，距 24 条还差两条。全部 1,120 条盲考生命均进入分析。

![六面板结果](figures/s15b2_exam_formal_showdown.png)

## 1　晋级逐项核对

| 条件 | 实测 | 结论 |
|---|---|---|
| 工程、数学、强基线 | 三项数学通过，原版 320 段精确相等，零坏通道驱动力矩，最高单生命 p99 为 0.04941 ms | 通过 |
| 双身体前 60 秒与成熟速度 | 两体均 32/32 直立，Quad8 124.60，Crawler6 68.77 | 未过爬行体速度 |
| 四核心主、严均至少 103 | 各 125，三个 Quad8 场均 32/32 | 通过 |
| 总计胜四臂，后膝和断 40 胜两旧冠军 | 规定的八个比较中，主成功与速度均通过全局 Holm | 通过 |
| 六足至少 24 且胜两婴儿对照 | 22，严口径 21，两组对照均显著 | 未过数量 |

报告中的速度是每秒净缩短的目标距离，单位 mm/s，允许负值。全样本计入翻倒后的表现。下表速度方括号均为按种子聚类的 95% 百分位区间，计数“主 / 严”指两个成功数。全部二项 Wilson 及聚类区间见 [summary.json](results/summary.json)。

## 2　锁定、来源与可比性

按本轮独立授权直接取验证集无条件第一 rep1_mean_142。B2 原规则没有合格者，旧结论保留。原 24 个候选的第一名得分 561.048108。training1.npz 中候选索引 3 与 centers[142] 逐字节相等。60 个 float32 为 240 B，NPZ 容器 496 B。载荷 SHA-256 为 `{A["validation"]["payload_sha256"]}`。复跑 8217–8224 四伤 32 条，所有轨迹 SHA 和计算指标与 B2 一致，32 条直立且成功，纯读 196.81。旧验证起步期 Quad8 / Crawler6 分别 **90.06 / 42.06**，成熟风暴期 **141.31 / 75.53**。爬行体在验证集晚窗也低于 80。

本轮无新训练、调参或重选。B2 记录的训练与验证仅用双身体，本次零样本指婴儿遗传程序未用 Hex12 训练或选型，进入六足后仍有生命周期内在线可塑性。旧冠军各用原身体专用 PPO。240 B 与旧冠军的 208 B 都只计算胚系向量，未计固定代码、状态、旧 PPO 和预测器。零 PPO 也不表示架构没有先验，婴儿保留了既定的感受野、振荡器、特征和阻尼。

开发 8001–8008 共 120 条，仅记录。盲考 8101–8132 每种五臂七场，全部保留。初始 XML 状态、观测噪声、外力与目标位移流按身体和种子共用。捕获事件由轨迹决定，触发时刻可以不同。NoPlastic 从第 3000 拍起冻结突触 w、s1、s2 和迹，保留非突触的通道统计、感受野及快递归。Random 是固定先验的一次抽样，跨种子和身体复用。与 NoPlastic 的差异支持伤后突触更新在本设置下有贡献。与 Random 的差异只覆盖这个抽样，不能估计整个随机基因分布。

五臂均沿用 E5.5 的克隆读出。60 秒致伤，270 秒从在线主线复制完整个体，在克隆上关闭探索和学习 30 秒。主线继续带伤在线，300 秒修复至 330 秒。P 不写回主线，修复速度来自主线。与 B2 历史直接连续纯读并提前一拍冻结有别，此处首拍仍执行上一拍已发指令，所有臂从克隆首拍的控制计算起零探索。主成功要求主线全程与 P 每拍末均 up>0、P 均速至少 40。严口径另需 P 捕获至少一次。四核心为前膝、后膝、膝增益与爬行 40。爬行 32 和六足单列。

## 3　四核心与逐场结果

{table(["臂", "主 / 严（128）", "主聚类 95%", "同颗四通主 / 严（32）", "纯读", "修复"], core)}

主臂核心主成功率 Wilson 95% 为 93.3–99.2%，该区间将 128 条作为二项描述。按 32 颗成组重采样为 95.3–100%。同颗四通率 90.63%，Wilson 75.8–96.8%。全部三次失败来自断 40。8110 纯读 39.77，8120 纯读 2.68，8121 翻倒。没有排除临界值。

{singles(B)}

**六足。** Hex12 断连 1、3、5、7 号通道（mask 170）。主臂 22/32 的 Wilson 区间 51.4–82.0%，聚类区间 53.1–84.4%。10 条主失败中，9 条直立但净进展不足，8128 翻倒。8107 虽达 148.52 mm/s 却未捕获，导致严口径减少一条。主臂显著胜过两个婴儿对照。相对 J18r1 和 E3，主成功及速度均无显著优势，E3 达到 24/32。该结果支持有限的迁移能力，尚不能证明跨形态全面领先。

## 4　早窗与风暴期

同一身体在不同故障前的 60 秒共用相同条件，每臂每体只计 32 条。爬行体从 38.80 提升到 68.77，晚窗区间上限略超过 80，预注册使用点估计，仍判失败。两个窗口同时改变年龄与风暴强度，不能将差值单独归因于成熟。两位旧冠军在健康段及四核心平均修复速度上明显更快。

{body(B)}

## 5　连续多故障与同颗保留

主线共 510 秒。60–240 前膝，240–270 修复，270–450 后膝，450–480 修复，480–510 再断前膝。在 240、450 秒修复前及 480 秒重新致伤后立即克隆，各读 30 秒。每段都要求整条主线和相应克隆直立。保留率为 A1 成功种子中 A2 仍成功的比例，括号是 Wilson 95%，分母为零时记为破折号。三通还要求 B 成功。

{table(["臂", "全程直立", "A1", "B", "A2", "三通", "主保留", "严保留"], aba)}

{table(["臂", "A1", "修复一", "B", "修复二", "A2"], stages)}

主臂 A1 到 A2 同颗速度差为 **−55.33** [−94.63, −17.66]，保留 26/30。A2 对 J18r1 的速度差 +72.49，校正 p=0.03049，成功数差的校正 p=0.08292。三通对 J18r1 的校正 p=0.02830。A2 是立即读出，A1 已有 180 秒适应，两段经历不同。这些结果不能单独证明婴儿形成了可独立寻址的多槽记忆，也不能判定相同速度已完全恢复。

## 6　全局配对检验

按 [LOCK.md](LOCK.md) 一次校正 156 个双侧检验。六单伤、ABA 三段及三通、核心 128 对及同颗四通，各做主和严精确 McNemar 与一次速度精确 Wilcoxon。三通和四通的速度取各段或各场最小值。总计另以 32 颗为独立单位检验每颗主、严成功数差（精确符号翻转）和四场均速差（配对 Wilcoxon）。零差移除、平秩使用平均秩，全零记 p=1。按种子配对重采样 20,000 次，随机种子 151502。区间为逐项区间，显著性按整个检验族的 Holm 校正值判断。下表 p 均已校正，速度差为主臂减对照。逐项原始 p、严口径、正负差配对数、秩和及区间见 [paired_holm.csv](results/paired_holm.csv)。

{comparisons()}

## 7　开发与 B1 接口对照

开发每格 8 条，不用于晋级。B1 原世界接口、控制器与姿态探针和 B2 逐字节一致。用 B1 开发记录核对相同随机臂在前四场的两段健康速度，最大差小于 1e-12。下表左侧历史 B1 使用连续纯读，本轮使用克隆，读出与修复存在口径差异，不能将差额全部归给基因。

{baseline()}

{body(D, True)}

{singles(D, True)}

## 8　工程和复核

原 E5.5 native 源码原样纳入。J18r1 mode 1 四槽、E3 mode 0，原权重，六足预测器宽 128，其余 64。六足权重按用户补充只读授权核对 transfer.sha256。4103 和 4104 上两臂六类历史任务共 24 条回放，原 Life::tick 逐拍动作及 qpos、qvel 一致，480,000 拍覆盖 320 个 live 和标准 P 区段。与存档 exam.csv 核对区段速度和、捕获、最低姿态、子步最低姿态、力矩、检查数、已用槽数和活跃拍数。历史 CSV 未存逐拍动作，逐拍比较来自现场重编的原版。

本地 CPU，OpenMP，C++17 -O3 -ffp-contract=off，MuJoCo 4.2.0 物理双精度。观测和环境动作边界及旧冠军网络沿用 float32。出生逐突触断言为零。48 组置换各 1,200 拍，最大误差 3.61×10⁻¹⁶。四轴姿态扰动检查感受野、平衡输入及隔离单测中的非零读出，真实零突触出生无探索时输出为零。100,000 组奇对称残差及零漂移均严格 0。开发和盲考共 24,240,000 次控制调用，断连通道广义驱动力矩 134,832,000 次子步检查，最大绝对值 0。各臂列出最慢单生命的 p99，单位 ms，含控制和更新，不含物理、审计。第二列含所有拍，第三列仅统计有活跃样本的受伤在线拍。计时随调度变化。

{table(["臂", "全部拍", "受伤活跃拍"], timing)}

在本目录执行 `python3 -B verify.py`。校验清单后独立编译到本目录临时区，复核验证集、三类数学探针和旧冠军，再全量回放 120+1,120 条，逐行比较轨迹 SHA、统计字段与曲线。重算全部区间及 Holm，另用整数多项式系数法与二项检验交叉核对精确 p。计时单独复测阈值。工程异常退 1，科学未全过退 2，全通退 0。详细数据见 [审计](results/audit.json)、[开发](results/dev_per_seed.csv)、[六个单伤场](results/blind_per_seed.csv)和 [ABA](results/aba_per_seed.csv)。

本轮止于阶段 1.5。两项未通过的绝对门槛保留，不追加训练或后续实验。
"""
Path("REPORT.md").write_text(text)
