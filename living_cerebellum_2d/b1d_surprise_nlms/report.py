from analysis import *

s = pd.read_csv("results/summary.csv").set_index(
    ["suite", "model", "metric", "against"]
)
raw = pd.read_csv("results/per_seed.csv").query("against=='self'")
names = dict(
    Mod="Prior+NLMS-Mod",
    Logit="Prior+NLMS-Logit",
    PriorN="Prior+NLMS",
    PriorR="Prior+RLS",
    NoZ="Graph-NoZ",
    RLS="Online-RLS",
    BP="Online-Node-BP",
    Frozen="Frozen-Mod",
)


def value(g, k, m, ref="self"):
    return s.loc[(g, k, m, ref), "mean"]


def gain(g, m, ref):
    r = s.loc[(g, "Mod", m, ref)]
    return f"{r['mean']:+.2%} [{r.lo:+.2%}, {r.hi:+.2%}] p={r.holm:.3g}"


def stable(k):
    tab = raw[
        (raw.model == k) & raw.suite.isin(sum(list(groups.values())[:3], []))
    ].pivot(index=["suite", "seed"], columns="metric", values="value")
    assert len(tab) == 40
    return (tab.last16 <= tab.first16).sum()


f = open("REPORT.md", "w")


def line(*a):
    print(*a, file=f)


def row(*a):
    line(
        "| "
        + " | ".join(f"{v:.5f}" if isinstance(v, float) else str(v) for v in a)
        + " |"
    )


def table(*a):
    line()
    row(*a)
    row(*["---"] * len(a))


line("# B1d ｜惊奇度调制与反射残差")
line()
line("""**反射预警修复，硬创伤局部改善，未守住全部开环优势。** 固定学习率的 Logit 已将三组 AUROC 提高 0.0075–0.0099，状态预测维持 B1c NLMS 水平。两新臂的 AUROC 均略高于 NoZ（Holm p<0.024）。Mod 的 F1 比 NoZ 高约 0.0009，校正后不显著，仍低于 B1c NLMS。

Mod 在三组单步和 InDist、Topo 十步的均值均优于 NoZ，但六项均落后于固定学习率。Scale 十步相对 NoZ 的配对误差增加 2.52%（Holm p=0.134）。无伤首末稳定未能保证开环优势。

**PolarityFlip 的门值响应最清楚。** hit 平均学习率从 0.0524 升至 0.1039，末段回到 0.0552。相对 B1c NLMS，末段全体和 hit 误差分别下降 8.94% 和 12.95%。JointLock 的 hit 改善仅 1.21%，全体末段未改善。两伤 hit 仍落后于 Prior+RLS 和 Online-RLS。四伤第 150 拍全体相对冻结的最大降幅为 13.07%，均未达 40%。

SpringSnap 与 FrictionJump 的 hit 门值末段高于急性期，未呈现普遍回落。FrictionJump 末段 hit 误差反而增加 1.30%。基线抬升也能压低门值，故门值回落本身不能证明功能恢复。冻结对照衡量继续更新的总贡献，调质的增量看与 Logit 的差异。""")
line()
line("![预测、恢复与调质](figures/b1d_surprise_nlms.png)")
line()
line("## 无伤外推")
line()
line(
    f"按每套每种子末 16 拍不高于首 16 拍，Mod {stable('Mod')}/40，Logit {stable('Logit')}/40。十步每十拍从真值启动，固定起点记忆，仅输入执行动作。"
)
table("组", "模型", "单步", "十步", "AUROC", "F1")
for g in list(groups)[:3]:
    for k in ["NoZ", "PriorN", "Logit", "Mod", "PriorR", "RLS", "BP"]:
        row(g, names[k], *[value(g, k, m) for m in ["one", "ten", "auc", "f1"]])
line()
line("## 创伤恢复")
line()
line("表中为第 150 拍与末 50 拍 RMS。hit 只含实际受伤节点。")
table("伤型", "模型", "150 全体", "150 hit", "末段全体", "末段 hit")
for g in faults:
    for k in ["Mod", "Frozen", "Logit", "PriorN", "PriorR", "NoZ", "RLS", "BP"]:
        row(
            g,
            names[k],
            *[value(g, k, m) for m in ["at50", "hit_at50", "late", "hit_late"]],
        )
line()
line("## 调质动态")
line()
line(
    "每格为 m / η。先用本拍状态误差与旧基线算门值，随后更新 EMA。首拍以自身误差初始化。"
)
table("伤型", "节点", "50–99", "100–115", "150–199")
for g in faults:
    for p in ["", "hit_"]:
        row(
            g,
            p.strip("_") or "全部",
            *[
                " / ".join(
                    f"{value(g, 'Mod', p + j + '_' + w):.5f}" for j in ["m", "eta"]
                )
                for w in ["pre", "acute", "late"]
            ],
        )
line()
line("## 同流配对")
line()
line(
    "Mod 相对参照的降幅，正值为改善。先在每颗种子内等权平均两套，再算 1−Mod/参照。方括号为五种子双侧配对 t 的 95% 区间，p 经四伤共 80 项 Holm 校正。无伤两臂各 24 项独立校正，预警用绝对差，详见 results/summary.csv。共享流，区间只反映种子差异。"
)
for g in faults:
    line()
    line("### " + g)
    table("参照", "节点", "150 拍", "末 50 拍")
    for k in ["Frozen", "PriorN", "PriorR", "NoZ", "RLS"]:
        for p in ["", "hit_"]:
            row(
                names[k],
                p.strip("_") or "全部",
                gain(g, p + "at50", k),
                gain(g, p + "late", k),
            )
line()
line("## 实施与边界")
line()
line(
    "B1 的 16 套原流各 64 身体 × 200 拍，种子 31–35 的 NoZ 只读冻结。B1c 两份 dev 权重在独立 N=3 正常与 train 流上按 LOCK.md 八组网格校准，选得 ηmax=0.2、τ=2.5、α=0.02。固定 ηbase=0.05、γ=0.001、ε=1、k=4、δ=0.05。Logit 维持固定学习率，两臂都在先验 logit 上加残差，后态标签减预测概率更新。反射函数仅生成真值。Mod 每节点 18×9 权重与一个 FP32 基线共 652 B。固定输出宽度下局部更新 O(d)，不含冻结图网络与审计存档。"
)
line()
line(
    "历史五臂只读引用 B1c 逐种子表和曲线。表内 PriorN、PriorR、NoZ、RLS、BP 分别指 Prior+NLMS、Prior+RLS、Graph-NoZ、Online-RLS、Online-Node-BP。Frozen 从 100 拍起停止更新。空白调质字段代表该臂未记录。审计见 results/audit.json。使用已观察的 B1 流，不能据此推断新流泛化或规模增长。"
)
