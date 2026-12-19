from plot import names, path
from analysis import *


def render():
    audit = json.load(open("results/audit.json"))
    s = pd.read_csv("results/summary.csv", float_precision="round_trip")
    raw = pd.read_csv("results/per_seed.csv")
    v = s.set_index(["suite", "model", "metric", "against"]).sort_index()

    def get(g, k, m, r="self", key="mean"):
        return v.loc[(g, k, m, r), key]

    def win(g, k, m, r):
        return get(g, k, m, r) > 0 and get(g, k, m, r, "holm") < 0.05

    clean = list(groups)[:3]
    order = refs + ["Homeo"] + arms

    def stable(k):
        d = raw[
            (raw.model == k)
            & (raw.against == "self")
            & raw.suite.isin(sum([groups[g] for g in clean], []))
        ]
        tab = d.pivot(index=["seed", "suite"], columns="metric", values="value")
        assert len(tab) == 40
        return int((tab.last16 <= tab.first16).sum())

    def pct(x):
        return f"{x:+.2%}"

    def val(g, k, m):
        x = get(g, k, m, "self", "median" if m.endswith("rec") else "mean")
        return f"{x:g}" if m.endswith("rec") else f"{x:.5f}"

    def gain(g, k, m, r):
        return pct(get(g, k, m, r))

    def status(ok):
        return "通过" if ok else "未通过"

    def gates(k):
        pred = sum(
            get(g, k, m, "RLS") >= 0.3 and win(g, k, m, "NoZ")
            for g in clean[1:]
            for m in ["one", "ten"]
        )
        warn = sum(
            get(g, k, "auc") >= 0.85
            and all(win(g, k, "auc", r) for r in ["NoZ", "RLS"])
            for g in clean
        )
        injury = sum(
            get(g, k, "at50", "Frozen" + k[-1]) >= 0.4
            and get(g, k, "rec", "self", "median") <= 50
            for g in faults
        )
        return [pred, warn, injury, stable(k)]

    target = [4, 3, 4, 40]
    lines = []
    add = lines.append

    def table(header, rows):
        add("| " + " | ".join(header) + " |")
        add("|" + "---|" * len(header))
        for row in rows:
            assert len(row) == len(header)
            add("| " + " | ".join(map(str, row)) + " |")
        add("")

    add("# B1c ｜冻结图先验与本地残差快权重\n")
    add(
        f"**主候选 Prior+NLMS 总体{status(gates(arms[0]) == target)}。** 下表按预注册联合门槛计通过数。Prior+RLS 是独立二阶参照，不能替代主候选。\n"
    )
    table(
        ["模型", "预测", "预警", "创伤", "无伤首末", "总体"],
        [
            [names[k]]
            + [f"{a}/{b}" for a, b in zip(gates(k), target)]
            + [status(gates(k) == target)]
            for k in arms
        ],
    )
    for k in arms:
        add(
            f"**{names[k]}** 在 Scale、Topo 相对 NoZ 的单步降幅分别为 "
            + "、".join(gain(g, k, "one", "NoZ") for g in clean[1:])
            + "，十步降幅分别为 "
            + "、".join(gain(g, k, "ten", "NoZ") for g in clean[1:])
            + "。负值表示误差上升。\n"
        )
    k = "PriorN"
    passed = sum(get(g, k, "auc") >= 0.85 and win(g, k, "auc", "RLS") for g in clean)
    add(
        f"NLMS 在四项外推预测中对纯 RLS 的降幅全部越过 30%。Scale 十步对 NoZ 的改善经 Holm 校正后 p={get('Scale', k, 'ten', 'NoZ', 'holm'):.4f}，未达到显著标准。其余三项通过。仅按 AUROC ≥0.85 且显著胜纯 RLS 计算，预警通过 {passed}/3。三组 AUROC 都低于 NoZ，按原 B1 联合门槛计为 0/3。\n"
    )
    for arm in arms:
        best = max(faults, key=lambda g: get(g, arm, "at50", "Frozen" + arm[-1]))
        add(
            f"{names[arm]} 在 t=150 相对自身冻结的最大降幅为 {gain(best, arm, 'at50', 'Frozen' + arm[-1])}（{best}），四伤均未达到 40%。\n"
        )
    for g in ["PolarityFlip", "JointLock"]:
        add(
            f"**{g}** 末段 hit 节点上，"
            + "，".join(
                f"{names[k]} 为 {val(g, k, 'hit_late')}"
                for k in ["NoZ", "RLS", "Homeo"] + arms
            )
            + "。\n"
        )
    for k in arms:
        beats = lambda m: [
            g for g in faults if all(get(g, k, m, r) > 0 for r in ("NoZ", "RLS"))
        ]
        add(
            f"{names[k]} 在 late 对两基线的配对平均降幅都为正的创伤，全节点为 {'、'.join(beats('late')) or '无'}，hit 为 {'、'.join(beats('hit_late')) or '无'}。这些直接比较属于描述性结果。\n"
        )
    add(
        "两种残差层都降低了 JointLock 末段全身误差，且均低于两条基线。但只看锁死关节，两者仍落后于纯 RLS。PolarityFlip 上二阶残差比 NLMS 更接近纯 RLS，仍未追平。两伤均未在受伤节点同时超越两条基线。全身平均会掩盖局部失败。\n"
    )
    add(
        "十步预测方面，NLMS 在两个外推组都保住了相对 NoZ 的点估计优势。二阶残差在 Scale 上却放大开环误差，提示伤后局部预测与固定记忆连续预测可能存在权衡。比较的规则与校准值同时改变，现有数据无法分离二者贡献。\n"
    )
    add(f"![B1c 同流对照]({path})\n")
    add("## 机制与校准\n")
    add(f"""正式种子 31–35 共用 B1 的 16 套物理流。每套 64 身体、200 拍。实测每份 Graph-NoZ 有 {audit["parameters"]} 个 FP32 参数，净重 {audit["parameters"] * 4 / 1024:.2f} KiB。仅加载，前后签名一致。dev 1、2 各按 B1 正式配置训练 NoZ，链 2、3、4 各 384 条 128 拍轨迹，Adam 480 步，学习率 0.003，窗口 16。独立链 3 正常与 train 扰动流上，将两流平均单步、两流平均十步和扰动身体前 50 拍恢复 RMS 等权求和，跨种子选最小值。完整网格与记录见 train_eval.py 和 dev.jsonl。

NLMS 的 η、γ、ε 为 {cfg["best"]["PriorN"]}，残差 RLS 的 λ、β 为 {cfg["best"]["PriorR"]}，初始 P=I/β。前者仅增加三个共享标量，每节点 W 为 18×9 共 648 字节，固定输出宽度下更新 O(d)。后者每节点另需 18×18 的 P 共 1296 字节，更新 O(d²)。计算量只描述局部更新，未计图先验和审计存档。

W 从零开始。状态、动作、常数及一跳邻居状态均值构成特征。图先验给出后态和反射概率，叠加线性残差，概率截到 [0,1]。预测完成后才用后态和二元标签形成创新。NLMS 每拍衰减旧 W，再加按特征平方和加 ε 归一的外积。RLS 用逆相关矩阵算增益。反射函数只用于环境和真值标签。十步从每十拍真值起滚动，仅输入执行动作，固定起点 W。模型不控制身体。

## 2×2 与历史标尺

按无图先验和有图先验两行理解，无更新分别为 Identity、Graph-NoZ，有二阶更新分别为 Online-RLS、Prior+RLS。Identity 保持状态、反射恒零。纯 RLS 沿用 B1 的 λ=0.97、β=1 并以未裁剪输出更新反射。残差 RLS 有独立校准且用裁剪后误差，四格比较包含这些差异。NLMS 为额外一阶臂，未单设无先验 NLMS。Homeo 只读 B1b 逐种子表。\n""")
    metrics = ["one", "ten", "auc", "f1"]
    table(
        ["组", "模型", "单步", "十步", "AUROC", "F1"],
        [[g, names[k]] + [val(g, k, m) for m in metrics] for g in clean for k in order],
    )
    add(
        "尺度按 B1 固定八通道，子集内池化 RMS，子集等权。InDist 为链 2/3/4，Scale 为链 6/8/10，Topo 为 Y5 与四肢 7。反射 AUROC 池化节点拍，F1 阈值 0.5。下表直接比较两种残差层，正数有利于 NLMS。\n"
    )
    table(
        ["组", "单步降幅", "十步降幅", "AUROC 差"],
        [
            [
                g,
                gain(g, "PriorN", "one", "PriorR"),
                gain(g, "PriorN", "ten", "PriorR"),
                f"{get(g, 'PriorN', 'auc', 'PriorR'):+.5f}",
            ]
            for g in clean
        ],
    )
    add("## 四伤和冻结反事实\n")
    add(
        "每伤合并链 3、6。t=100 动作前施伤，Frozen 从此停止全部更新。pre 为 50–99，at50 为 t=150，late 为 150–199。每身体首次单拍 RMS 不高于自身伤前 RMS 的 1.5 倍记恢复，受伤拍记 0，未恢复记 100。先合两尺寸取中位，再跨种子取中位。短暂穿越也计恢复，不能据此断定末段恢复。摩擦变化影响全身，该伤 hit 仅是随机节点。\n"
    )
    for pre, title in [("", "全节点"), ("hit_", "hit 节点")]:
        add("### " + title + "\n")
        table(
            ["伤种", "模型", "pre", "at50", "late", "恢复拍"],
            [
                [g, names[k]]
                + [val(g, k, pre + m) for m in ["pre", "at50", "late", "rec"]]
                for g in faults
                for k in order[1:] + ["FrozenN", "FrozenR"]
            ],
        )
        table(
            ["伤种", "候选", "拍段", "对自身冻结", "对 NoZ", "对 RLS"],
            [
                [g, names[k], m]
                + [gain(g, k, pre + m, r) for r in ["Frozen" + k[-1], "NoZ", "RLS"]]
                for g in faults
                for k in arms
                for m in ["at50", "late"]
            ],
        )
    add("## 稳态与漂移\n")
    add(
        "首末各 16 拍。节点 W Frobenius 范数先在各子集各拍求均值与 99 分位，再等权平均。斜率取含零初值的 201 个均值对拍号回归。有限窗口不能保证长期有界。\n"
    )
    table(
        [
            "组",
            "模型",
            "首",
            "末",
            "16 均值 / P99",
            "100 均值 / P99",
            "200 均值 / P99",
            "斜率/拍",
        ],
        [
            [g, names[k], val(g, k, "first16"), val(g, k, "last16")]
            + [
                val(g, k, "norm" + j) + " / " + val(g, k, "p99" + j)
                for j in ["16", "100", "200"]
            ]
            + [f"{get(g, k, 'drift'):.6g}"]
            for g in groups
            for k in arms
        ],
    )
    add("## 预注册检验\n")
    add(
        "每臂 22 项双侧配对 t 检验独立做 Holm 校正，显著要求方向为正且校正 p < 0.05。95% 区间未校正。误差改善取每种子 1−候选/参照，AUROC 取候选减参照。五种子只覆盖拟合变异，共用考场。Scale、Topo 各误差对 RLS 平均降幅须 ≥30% 且显著胜 NoZ。三组 AUROC 须 ≥0.85 且按 B1 显著胜 RLS 和 NoZ。每伤 at50 比自身冻结降 ≥40% 且恢复中位 ≤50。显著性仅用于指定门槛。\n"
    )
    for k in arms:
        add("### " + names[k] + "\n")
        table(
            ["组", "量", "参照", "改善", "95% CI", "Holm p"],
            [
                [
                    x.suite,
                    x.metric,
                    names[x.against],
                    f"{x.mean:+.5f}",
                    f"[{x.lo:+.5f}, {x.hi:+.5f}]",
                    f"{x.holm:.5g}",
                ]
                for x in s[s.main & (s.model == k)].itertuples()
            ],
        )
    add("## 审计与复核\n")
    add(
        f"""使用 {audit["gpu"]}，PyTorch {audit["torch"]}，FP32，关闭 TF32，确定性算法，峰值保留 {audit["peak"] / 2**20:.1f} MiB。物理代码、{audit["suites"]} 套轨迹、{audit["weights"]} 份权重和 {audit["baseline"]} 份基线输出与 B1 同 SHA-256。{audit["guarded_non_bp"]} 组非 BP 部署的违规反传为 {audit["forbidden_calls"]}，记录非有限值 {audit["nonfinite"]}。{audit["frozen"]} 组冻结反事实的前缀预测和 W 按位一致，冻结后 W 逐拍不变。\n\n在本目录执行 `python3 -B verify.py` 可复算原始结果、核对报告、图与清单。B1 与 B1b 原目录须可读。仅完成 B1c，停驻。\n"""
    )
    return "\n".join(lines)


if __name__ == "__main__":
    Path("REPORT.md").write_text(render())
