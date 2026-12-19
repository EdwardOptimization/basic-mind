from analysis import *

a = json.load(open("results/audit.json"))
s = pd.read_csv("results/summary.csv").set_index(["suite", "model", "metric"])


def val(g, k, m, x="mean"):
    return s.loc[(g, k, m), x]


def passes(g, k, m):
    return val(g, k, "gain_" + m) > 0 and val(g, k, "gain_" + m, "holm") < 0.05


cross = all(
    val(g, "RLS", "gain_" + m) >= 0.30 and passes(g, "NoZ", m)
    for g in ["Scale", "Topo"]
    for m in ["one", "ten"]
)
alert = all(
    val(g, "Fast", "auc") >= 0.85
    and passes(g, "RLS", "auc")
    and passes(g, "NoZ", "auc")
    for g in ["InDist", "Scale", "Topo"]
)
trauma = all(
    val(f, "Frozen", "gain_at50") >= 0.4 and val(f, "Fast", "rec") <= 50 for f in faults
)


def tag(b):
    return "通过" if b else "未通过"


phy = pd.DataFrame(json.load(open("physics.json")))
normal = phy[phy["mode"] == "normal"]
quiet = phy[phy["mode"] == "quiet"]
lock = phy.dropna(subset=["locked"])
out = []


def p(msg=""):
    out.append(msg)


p(f"""# B1 ｜冻结图种子的跨形态预测和创伤自校准

**跨形态预测{tag(cross)}，反射预警{tag(alert)}，创伤自校准{tag(trauma)}。** 稳定性与部署审计见下。按委托停驻，未启动 B2。

![B1 九面板结果](figures/b1_cerebellum_base.png)

## 如何读这次实验

同一组身体与动作记录供全部模型回放，模型不控制身体。Fast 是 Seed-Graph-FastZ，NoZ 是 Graph-NoZ，Hop1 是独立训练的一轮消息模型。Frozen 在 t=100 保存 Fast 的快变量并永久沿用。RLS 和 BP 各节点从零起步，输入都含本地状态、执行动作、常数与一跳邻居均值。BP 使用独立两层 MLP 和在线 Adam。反射只看本节点，同时预测下一拍二值事件。**能预警不等于能阻止触发。**

Fast 两轮分别聚合父、子消息。13,441 个 FP32 标量占 53,764 字节，各节点另存八维 z。每拍按当前创新、状态、执行动作、反射量和 z 做一次局部更新，只使用 0.2 tanh 与 ±10 截断。训练窗口长 16，测试连续 200 拍。NoZ 与 Fast 的世界模型同构，同预算独立拟合，差别可能包含训练波动。Frozen 才直接隔离创伤后继续更新的效果。

## 物理与冻结

SOUP_V1 采用浮动根刚性连杆，角弹簧与阻尼提供柔顺性。库仑冲量接触后允许整体抬升修正。无驱动末段与首拍的平均能量比最高 {(quiet["tail"] / quiet.E0).max():.3%}，正常反射率 {normal.rate.min():.2%}–{normal.rate.max():.2%}。四伤相对相同指令无伤轨迹的最小归一化 RMS 差 {phy.response.min():.5f}。锁死关节最大角漂移 {lock.motion.max():.3g} rad，平均绝对电流由 {lock.healthy.mean():.4f} 升至 {lock.locked.mean():.4f} A。正式测试投影后最低高度 {a["min_height"]:.3g} m，最大单次修正 {1000 * a["max_lift"]:.3f} mm。能量检查衡量耗散收敛，接触数值残差仍存在。电流遵循准静态反电动势模型，未模拟绕组电感。

dev 1、2 选出外层 Adam 0.003，RLS λ=0.97、初始逆协方差为单位阵，BP 学习率 0.01。只用链 2、3、4 训练，半数中途降低刚度与电机增益。全部拟合完成后才生成封存数据。每个子集 64 条独立身体轨迹，16 个子集共 1,024 条，测试轨迹跨模型和种子共用。

## 预测与预警

one 与 ten 分别为固定物理尺度归一化后八维单步和开环第十拍 RMS。每十拍从真值出发，开环保持在线记忆不变，只给未来执行动作。执行动作含反射影响，因此结果只解释给定动作下的预测。rate 是真实触发率，F1 以 0.5 切分。各组对子集等权。""")


def table(names, ks, metrics):
    p("\n|suite|model|" + "|".join(metrics) + "|")
    p("|" + "---|" * (len(metrics) + 2))
    for g in names:
        for k in ks:
            p(f"|{g}|{k}|" + "".join(f"{val(g, k, m):.7g}|" for m in metrics))


table(list(groups)[:3], models, ["one", "ten", "auc", "f1", "rate"])
p("\n### 各链长和拓扑")
table(sum(list(groups.values())[:3], []), models, ["one", "ten", "auc", "f1"])
p("""
## 创伤恢复

pre 为动作 50–99 的 RMS，at50 为 t=150，late 为 150–199。rec 为每个种子内 128 条轨迹首次回到自身基线 1.5 倍以内的中位步数，再对种子取均值。首拍符合记 0，未恢复记 100。单拍回落可能源于噪声或未受伤节点稀释，不能说明持续恢复。""")
table(faults, models + ["Frozen"], ["pre", "at50", "late", "rec"])
p("""
## 预注册配对检验

以 31–35 五个训练种子为统计单位，双侧配对 t 区间，22 项对零检验统一 Holm 校正。区间为逐项 95%，只量化给定考场的训练种子波动。gain 为 Fast 对表中对照的相对误差降幅（0.30 表示 30%）或 AUROC 绝对差，正值有利。规模和拓扑均须两误差对 RLS 降幅 ≥0.30 且显著优于 NoZ。三组预警各须 AUROC ≥0.85 且显著胜两对照。四伤各须 at50 对 Frozen 降幅 ≥0.40 且 rec ≤50。末段只辅助解释。

|suite|model|metric|mean|lo|hi|p|holm|
|---|---|---|---|---|---|---|---|""")
for (g, k, m), row in s[s.main].iterrows():
    p(
        f"|{g}|{k}|{m}|"
        + "".join(f"{row[x]:.7g}|" for x in ["mean", "lo", "hi", "p", "holm"])
    )
p("""
## 快变量诊断

norm 和 p99 为节点范数均值和第 99 百分位，wall 为达到截断壁的分量占比，drift 为范数对步号的线性斜率，dz 为每拍更新的平均 L2 长度。统计包含 z 初值与末值，图展示动作前状态。""")
table(groups, ["Fast", "Hop1"], ["norm", "p99", "wall", "drift", "dz", "z16", "z200"])
p("""
### 补充诊断（开封后增加，不参与判决）

首个小链测试中发现长程误差抬升，因此补看无创伤各组开头与结尾各 16 拍的 RMS。上表 z16、z200 为第 16、200 次更新后的平均节点范数。""")
table(list(groups)[:3], ["Fast", "NoZ", "Hop1"], ["first16", "last16"])
p(f"""
## 审计与复现

本机 {a["gpu"]}，PyTorch {a["torch"]}，FP32，关闭 TF32。正式进程 PyTorch 峰值预留 {a["peak_bytes"] / 2**20:.1f} MiB，未计 CUDA 上下文。{a["train"]} 次拟合、{a["cases"]} 次评测，非有限输出 {a["nonfinite"]}，禁止反传 {a["forbidden"]}，训练切分违规 {a["leaks"]}。BP 单独记录 {a["bp_backward"]} 次 backward。{a["frozen_pairs"]} 组反事实逐字节核对伤前预测及 z，伤后 Δz 为零。审计覆盖当前封存程序与留档，无法证明外部未留档的行为。

在此目录以 `python3 -IB verify.py` 只读复核。重新生成请复制源码和锁文件到独立空目录，保留 dev.json、physics.json，依次执行 train_eval.py formal、analysis.py、plot.py、report.py。原始环境和预测为 raw/*.npz，完整拟合损失、模型签名与逐次审计在 raw/events.jsonl。per_seed.csv 同时保留原值和配对差，summary.csv 附区间，curves.csv 按动作拍号 t=0..199 对应下一状态 1..200。
""")
out.insert(1,Path("interpretation.md").read_text())
Path("REPORT.md").write_text("\n".join(out))
