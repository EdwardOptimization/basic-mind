from analysis import *


def render():
    summary, curves, tests = [
        pd.read_csv(f"results/{k}.csv") for k in ["summary", "curves", "contrasts"]
    ]
    audit = json.load(open("results/audit.json"))
    s = summary.set_index(["suite", "group", "arm"]).sort_index()
    c = curves.set_index(["suite", "group", "arm", "step"]).sort_index()

    def val(u, g="all", a=0):
        return s.loc[(u, g, arms[a])]

    def tr(u, g="hit", a=0):
        return c.loc[(u, g, arms[a])]

    def diff(u, g, a, b, m):
        t = tests[
            (tests.suite == u)
            & (tests.group == g)
            & (tests.candidate == arms[a])
            & (tests.reference == arms[b])
            & (tests.metric == m)
        ]
        assert len(t) == 1
        return t.iloc[0]

    P = "PolarityFlip"
    J = "JointLock"
    f = diff(P, "hit", 0, 2, "mse")
    gates = tests[tests.kind == "gate"]

    def count(u):
        q = gates[gates.suite == u]
        return f"{q.passed.sum()}/{len(q)}"

    def passed(u):
        return gates[gates.suite == u].passed.all() and (u != P or f.reduction >= 0.4)

    title = "通过" if all(map(passed, cfg["suites"])) else "未通过"
    probes = tests[(tests.candidate == arms[0]) & (tests.reference == arms[1])]
    dev = json.load(open("dev.json"))
    devloss = np.array(dev["loss"])

    def best(k):
        return min(v for v, r in zip(devloss, dev["grid"]) if r[-1] == k)

    out = [
        f"""# B2b 入口校准与主动试探

**联合判据{title}。** 反相组通过 {count(P)} 项统计检验，受伤节点末段 MSE 从冻结臂的 {f.ref:.5f} 变为 {f["mean"]:.5f}，相对降幅 {f.reduction:.2%}，40% 门槛{"达标" if f.reduction >= 0.4 else "未达标"}。锁死组通过 {count(J)} 项。无伤三组通过 {sum(map(passed, clean))}/3 组。

**反相后出现部分补偿。** 对冻结臂的 hit MSE 配对改善为 {f.benefit:.4f}，95% CI [{f.lo:.4f}, {f.hi:.4f}]，Holm p={f.holm:.4f}。通过校正的项目是对 NoZ 的全身 MSE、对 NoZ 和 Mod 的 hit 红线率。伤后 1 秒 hit 的 α 均值为 {tr(P).alpha[169]:.4f}，仅 {tr(P).negative[169]:.2%} 变负，接近 −1 的占比为 {tr(P).near_minus_one[169]:.2%}。其余节点末段均值 {val(P, "healthy").alpha:.4f}。跟踪改善不能证明增益已恢复到正确幅值。

**未检出主动试探的额外收益。** 关闭试探时，反相 hit MSE 为 {val(P, "hit", 1).mse:.5f}，点估计更低。四伤中主臂相对 Only 通过 {probes.passed.sum()}/{len(probes)} 项。反相后调质被激活，随后在 α 仍远离 −1 时回落。残差减小可能早于通道辨识完成，现有对照无法确定偏置、输出残差和反射壳各自的作用。

**锁死未可靠减负。** hit 红线率从冻结臂的 {val(J, "hit", 2).fire:.3%} 降到 {val(J, "hit").fire:.3%}，校正后证据不足。其余节点 MSE 比 NoZ 高 {val(J, "healthy").mse - val(J, "healthy", 4).mse:.5f}。锁死节点 α 仍接近初值，未趋零。断簧和摩擦突变的全身 MSE 与红线率点估计均高于 NoZ，无法确认无害。

**无伤有代价。** 三组红线率均比 Pure 降低超过 40%，但 MSE 与红线率均高于 NoZ 和 Mod。长链上存在少量误翻转。开发集全八通道和排除接触力两组最佳综合损失分别为 {best(0):.6f} 与 {best(1):.6f}，只用于选参。

![逐拍跟踪、红线与入口增益](figures/b2b_causal_self_healing.png)

## 无伤全程

|套件|主臂 MSE|NoZ|Mod|主臂红线|Pure|NoZ|Mod|较 Pure 降幅|α 均值|负号占比|通过项|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"""
    ]
    for u in clean:
        a, p, n, b = [val(u, a=i) for i in [0, 3, 4, 6]]
        out.append(
            f"|{u}|{a.mse:.5f}|{n.mse:.5f}|{b.mse:.5f}|{a.fire:.3%}|{p.fire:.3%}|{n.fire:.3%}|{b.fire:.3%}|{1 - a.fire / p.fire:.2%}|{a.alpha:.5f}|{a.negative:.6%}|{count(u)}|"
        )
    out += [
        "",
        "## 创伤末段与实测机制",
        "",
        "全身与 hit 各自按节点计算。红线按动作后反射强度至少 0.5 计，电流越线单列，阈值为归一化绝对电流 0.72。锁死时电流越线作为堵转负担的代理。FrictionJump 改变全局摩擦，hit 仅为随机标记，其余节点也受干预。",
        "",
        "|套件|控制臂|全身 MSE|全身红线|hit MSE|hit 红线|hit 电流越线|其余 MSE|其余红线|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for u in [P, J, "SpringSnap", "FrictionJump"]:
        for i, arm in enumerate(arms):
            a, h, r = [val(u, g, i) for g in ["all", "hit", "healthy"]]
            out.append(
                f"|{u}|{arm}|{a.mse:.5f}|{a.fire:.3%}|{h.mse:.5f}|{h.fire:.3%}|{h.current:.3%}|{r.mse:.5f}|{r.fire:.3%}|"
            )
    out += [
        "",
        "### 入口增益是否辨识到改变",
        "",
        "α 为动作后更新值。1 秒对应第 169 拍结束。接近 −1 的描述区间取 ±0.2，均值和节点占比分开报告。",
        "",
        "|套件|hit 伤前末拍|1 秒|1 秒为负|1 秒接近 −1|末段|其余末段|首个负均值拍|通过项|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for u in trauma:
        x = tr(u)
        neg = x.index[(x.index >= 120) & (x.alpha < 0)]
        out.append(
            f"|{u}|{x.alpha[119]:.4f}|{x.alpha[169]:.4f}|{x.negative[169]:.2%}|{x.near_minus_one[169]:.2%}|{val(u, 'hit').alpha:.4f}|{val(u, 'healthy').alpha:.4f}|{neg.min() if len(neg) else '未出现'}|{count(u)}|"
        )
    out += [
        "",
        "### 试探是否额外有效",
        "",
        "试探强度按裁剪前噪声均方根计。下表差值为 Only 减主臂，正值支持试探。",
        "",
        "|套件|hit 伤前 m|伤后十拍 m|末段 m|伤后十拍试探 RMS|末段 RMS|hit MSE 差|Holm p|hit 红线差|Holm p|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for u in trauma:
        x = tr(u)
        a, b = [diff(u, "hit", 0, 1, m) for m in ["mse", "fire"]]
        out.append(
            f"|{u}|{x.m.iloc[:120].mean():.4f}|{x.m.iloc[120:130].mean():.4f}|{x.m.iloc[180:].mean():.4f}|{np.sqrt((x.probe_rms.iloc[120:130] ** 2).mean()):.5f}|{val(u, 'hit').probe_rms:.5f}|{a.benefit:.5f}|{a.holm:.4g}|{b.benefit:.5f}|{b.holm:.4g}|"
        )
    out += [
        "",
        "## 主判据逐项复核",
        "",
        "差值为参照减主臂，Pure 一列检验 0.6 倍参照减主臂。率为小数。未指定非劣界，锁定时采用零界，须差值有利且校正后显著。未通过不能证明等效或有害。",
        "",
        "|套件|范围|指标|参照|有利差|95% CI|Holm p|通过|",
        "|---|---|---|---|---:|---:|---:|---|",
    ]
    for r in gates.itertuples():
        out.append(
            f"|{r.suite}|{r.group}|{r.metric}|{r.reference}|{r.benefit:.6f}|[{r.lo:.6f}, {r.hi:.6f}]|{r.holm:.4g}|{'是' if r.passed else '否'}|"
        )
    out.append(f"""
## 方法与边界

- 每尺寸 32 身，5 个配对种子，先等权平均尺寸再平均种子。无伤用 240 拍，创伤第 120 拍开始，末段 180–239。双侧配对 t 检验，{len(tests)} 项一起做 Holm 校正，区间为逐项区间。小样本依赖差值近似正态。详见 [全部对比](results/contrasts.csv)。
- 仅用开发种子 1、2 无伤和 train 流。基础步长、峰值、试探标准差、差分步长及去接触力标志为 {cfg["params"]}。见 [预注册](LOCK.md)。冻结 48.10 KiB Graph-NoZ，六拍各 64 条候选，使用经过反射壳的动作。每节点中心差分只取自身输出，投影到动作切线的分量更新增益和偏置，余差更新 Logit。常驻校准状态每节点常数开销，差分一次批前向需额外 2N 个图副本。
- 试探用上一拍调质和独立高斯噪声，裁剪前条件均值为零。反射饱和时命令微扰仍可能被压制。α 为模型有效动作斜率，锁死约束关节速度，电流仍响应指令，物理上无须对应 α=0。Only 与 Logit 还相差余差分配和调质，不能单独归因于入口。冻结臂同时停止全部快更新与试探。
- 正式流与 B2 重用，已有历史成绩可知。原始包中只取前向参照，复算五臂逐拍逐身最大差 {audit["B2_max_difference"]}。为保持 B2 张量布局保留并行占位槽，未用历史梯度臂。首次无伤核对修正旧包 Pure 读取下标，控制与检验保持原锁。
- 开环最大误差 {max(audit["open_loop"].values())}。共 {audit["batches"]} 批，FP32 确定性，关闭 TF32，峰值保留显存 {audit["peak_reserved_bytes"] / 2**20:.1f} MiB。backward、autograd.grad、非有限观测与冻结字节差均为零。冻结逐拍在线比较含 W、误差基线、α、β 和调质，原始包保存比较标志，另存 α、β、调质、试探和节点指标可离线复查。
- 当前目录运行 `python3 -B verify.py` 复核。[审计](results/audit.json) · [分种子](results/per_seed.csv) · [逐拍](results/curves.csv) · [汇总](results/summary.csv)
""")
    return "\n".join(out)


if __name__ == "__main__":
    Path("REPORT.md").write_text(render())
