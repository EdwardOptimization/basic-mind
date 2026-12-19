from analysis import *


def render():
    cfg = json.load(open("frozen.json"))
    audit = json.load(open(out / "audit.json"))
    m = pd.read_csv(out / "summary.csv").set_index(["suite", "arm"])
    c = pd.read_csv(out / "contrasts.csv")
    by = pd.read_csv(out / "by_size.csv")
    cur = pd.read_csv(out / "curves.csv")
    lines = ["# B3c｜局部精英选择与无方向先验步态", ""]
    add = lines.append

    def val(s, a, col="vx"):
        return m.loc[(s, a), col] * (1000 if col == "vx" else 100)

    flip, lock = "PolarityFlip", "JointLock"
    for title, test, ok in [
        ("跨规模与拓扑", c[(c.arm == D) & (c.suite != flip)], True),
        ("反相自愈", c[c.suite == flip], val(flip, D, "red") <= 8),
        ("无方向先验", c[c.arm == Z], True),
    ]:
        add(
            f"- **{title} · {'通过' if test.passed.all() and ok else '未通过'}**。显著且方向正确 {test.passed.sum()}/{len(test)} 项。"
            + (
                f"末段红线 {val(flip, D, 'red'):.2f}%，上限 8%。"
                if title == "反相自愈"
                else ""
            )
        )
    add(f"""
**主要发现**　长链身体的速度随 N 增长保持稳定，Scale 上局部均速超过 PD，但红线降幅未达四成，且相对目标的差距在校正后仍显著。拓扑均值掩盖了分化，Y5 前进而 Tree7 后退。反相后 α 跨零并随速度恢复转负，锁死后 α 仍为正，局部末速低于冻结和静态对照。撤去方向先验后，InDist 和 Scale 的后半程平均速度虽转正，整段净位移仍为负，现有证据不足以认定学会了稳定前进行波。

![B3c](figures/b3c_decentralized_l1.png)

## A｜提速与安全代价

速度单位 mm/s，红线为动作后反射 ≥0.5 的节点比例。无伤取 300–599 拍，伤后取 420–599 拍。

|套件|局部|全局|PD|局部减全局|局部减PD|红线 局部 / 全局 / PD (%)|局部较PD降幅|
|---|---:|---:|---:|---:|---:|---|---:|""")
    for s in cfg["suites"]:
        d, g, p = [val(s, a) for a in [D, G, P]]
        r, h, q = [val(s, a, "red") for a in [D, G, P]]
        add(
            f"|{s}|{d:.2f}|{g:.2f}|{p:.2f}|{d - g:+.2f}|{d - p:+.2f}|{r:.2f} / {h:.2f} / {q:.2f}|{100 * (1 - r / q):.1f}%|"
        )
    add("""
|身体|局部|全局|PD|红线 局部 / 全局 / PD (%)|
|---|---:|---:|---:|---|""")
    for n in [3, 4, 6, 8, 10, 5, 7]:
        x = (
            by[(by.n == n) & by.suite.isin(["InDist", "Scale", "Topo"])]
            .groupby("arm")[["vx", "red"]]
            .mean()
            .loc[[D, G, P]]
        )
        add(
            "|"
            + str({5: "Y5", 7: "Tree7"}.get(n, n))
            + "|"
            + "|".join(f"{v * 1000:.2f}" for v in x.vx)
            + "|"
            + " / ".join(f"{v * 100:.2f}" for v in x.red)
            + "|"
        )
    add("""
局部与全局同时改变评分范围、迭代次数、噪声和精英比例。配对差可以评价整套控制器，无法单独归因于某个改动。评分直接读取一跳，预测状态经过两层图传播和多步递推，远端动作仍可间接影响本地排序。固定的是每个节点选取的动作序列维度。总计算仍随节点数增长，有限尺寸的结果无法证明任意规模都消除了维度灾难。

### 伤后末段

|伤情|控制臂|速度|全身红线 %|命中红线 %|
|---|---|---:|---:|---:|""")
    for s in [flip, lock]:
        for a in [D, F, N, G, P, B]:
            add(
                f"|{s}|{a}|{val(s, a):.2f}|{val(s, a, 'red'):.2f}|{val(s, a, 'hit_red'):.2f}|"
            )
    for s in [flip, lock]:
        x = cur[(cur.suite == s) & (cur.arm == D)].set_index("tick")
        add(
            "\n"
            + s
            + " 命中节点更新后 α（拍号→均值）为 "
            + "、".join(
                f"{i}→{x.loc[i, 'alpha']:.3f}" for i in [299, 300, 360, 420, 599]
            )
            + "。"
        )
    add("""
冻结臂的慢层和快校准一起冻结，仍生成目标并滚动执行。与它的差值包含两个时间尺度的联合效应。JointLock 为描述性结果。

## B｜对称搜索

|套件|控制臂|后半速度|全程位移 mm|后半平均相差 rad|正相差占比 %|后半红线 %|
|---|---|---:|---:|---:|---:|---:|""")
    for s in ["InDist", "Scale", "Topo"]:
        for a in [Z, Q, S]:
            x = cur[(cur.suite == s) & (cur.arm == a)].x.iloc[-1]
            add(
                f"|{s}|{a}|{val(s, a):.2f}|{x * 1000:.2f}|{m.loc[(s, a), 'phase']:.3f}|{val(s, a, 'pos'):.1f}|{val(s, a, 'red'):.2f}|"
            )
    add(
        "\n逐尺寸后半速度（mm/s），可单独查看不受 N3 校准分批影响的身体。\n\n|身体|局部对称|全局对称|固定驻波|\n|---|---:|---:|---:|"
    )
    for n in [3, 4, 6, 8, 10, 5, 7]:
        x = by[by.n == n].groupby("arm").vx.mean()
        add(
            "|"
            + str({5: "Y5", 7: "Tree7"}.get(n, n))
            + "|"
            + "|".join(f"{x[a] * 1000:.2f}" for a in [Z, Q, S])
            + "|"
        )
    add(f"""
初始驻波，候选相差对称均匀。N3 分批校准导致两条局部臂首窗快状态浮点差。首 50 拍两臂波参数完全一致，命中 α 最大差 {audit["standing_first50_max_abs"][3]:.3g}，单拍位移最大差 {audit["standing_first50_max_abs"][0]:.3g} m。图中相差是当前指令的有符号算术均值，异向行波会抵消。速度反馈仍指定前进方向，拓扑深度和正弦波族仍由设计给定。固定驻波同时固定振幅、频率和偏置，在线搜索相对驻波的收益不能仅归给相差。方向偏好和稳定前进须分开判断。

## 预注册配对检验

每格 24 身先平均身拍，同套件各尺寸等权。31–35 五个种子配对双侧 t，逐项 95% CI，16 项共同 Holm。速度为候选减参照，红线为 0.6 倍 PD 减候选（百分点）。差为正且校正 p<0.05 才过。小样本依赖种子差值近似正态，未过不能推出等效。身体与 B3b 复用，属于同面板检验。

|套件|候选|参照|指标|差 [95% CI]|Holm p|过门|
|---|---|---|---|---:|---:|---|""")
    for r in c.itertuples():
        f = 1000 if r.metric == "vx" else 100
        add(
            f"|{r.suite}|{r.arm}|{r.ref}|{r.metric}|{f * r.delta:+.3f} [{f * r.lo:+.3f}, {f * r.hi:+.3f}]|{r.holm:.6g}|{'是' if r.passed else '否'}|"
        )
    add(f"""
## 复现与异常记录

[预注册及补记](LOCK.md) · [参数](frozen.json) · [逐种子](results/per_seed.csv) · [逐尺寸](results/by_size.csv) · [曲线](results/curves.csv) · [审计](results/audit.json)

仅 dev1、2 在 N3、4 无伤与 train 联扫，γ、两轮 σ、精英数和 β 选为 {cfg["chosen"]}。B3b 原盒及风险/动作权重 0.3/0.006 保持。每个 MPC 每拍 H6，局部 2×32，全局 1×64，等推演数不保证相同耗时。初次 N3 的 GPU 快校准批形状导致浮点分叉，保留 invalid 首批，第二批中止。修复后原参数重跑，实际消耗包含作废工作。全部正式批次 Global、PD、Babble 与 B3b 的位移增量、全身和命中红线、命中 α、门及报警最大绝对差为 {audit["b3b_max_abs"]}。

SOUP_V1 开环最大差 {max(audit["open_loop"].values())}。冻结五份 Graph-NoZ，FP32 确定性、关闭 TF32。{audit["batches"]} 批中 {audit["injury"]} 批创伤，冻结字节差、两类反传调用和监测非有限值均为零。峰值 PyTorch 保留显存 {audit["peak_bytes"] / 2**20:.1f} MiB。CSV 速度 m/s，位移 m，率为比例，α 与门无对应模块时填 1，Babble 的慢波参数填零。运行 `python3 -B verify.py` 复核。""")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    Path("REPORT.md").write_text(render())
