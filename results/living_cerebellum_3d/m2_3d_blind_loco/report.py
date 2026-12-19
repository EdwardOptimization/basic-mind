from analysis import *


def make():
    def table(s):
        return pd.read_csv("results/" + s + ".csv")

    summary = table("summary").set_index(["morph", "arm"])
    tests = table("contrasts")
    df = table("per_seed")
    cl = table("claiming")
    audit = json.load(open("results/audit.json"))
    batches = audit["batches"]
    rows = []
    ok1 = True
    for g, ms in groups.items():
        x = (
            cl[cl.morph.isin(ms)]
            .groupby("seed")[["pairing", "polarity", "K", "C"]]
            .mean()
        )
        vals = x.mean()
        ok1 &= (vals.iloc[:3].values >= [0.98, 0.95, 0.9]).all()
        ci = x.sem() * student.ppf(0.975, 4)
        rows.append(
            "|"
            + g
            + "|"
            + "".join(f"{100 * v:.2f} ± {100 * h:.2f}|" for v, h in zip(vals, ci))
        )
    gs = list(groups)[1:]

    def score(g, l):
        return summary.loc[(g, l)]

    ok2 = tests[(tests.arm == "K") & tests.morph.isin(gs)].pass_test.all() and all(
        score(g, "K").net > 0 and max(score(m, "K").speed for m in groups[g]) >= 15
        for g in gs
    )
    ok3 = tests[tests.arm == "KI"].pass_test.all()
    verdict = lambda b: "通过" if b else "未通过"
    worst = max(batches, key=lambda b: b["depth"])
    body = np.load("raw/" + worst["file"])
    j, k = np.unravel_index(body["depth"].argmax(), (len(body["labels"]), 12))
    count = sum((np.load(p)["depth"] >= 0.026).sum() for p in Path("raw").glob("*.npz"))
    depth_rows = []
    for file in sorted(Path("raw").glob("*.npz")):
        d = np.load(file)
        for l, values in zip(d["labels"], d["depth"].reshape(-1, 12)):
            for idx, value in enumerate(values):
                depth_rows.append((file.stem, l, idx, value * 1000))
    peakK = max(v for f, l, b, v in depth_rows if l == "K")
    exceed = "、".join(
        f"{l} 臂 {sum(v >= 26 and arm == l for f, arm, b, v in depth_rows)} 条"
        for l in ["C", "Z"]
    )
    errors = [(b["file"], e) for b in batches for e in b["failures"]]
    errtext = "\n".join(
        f"- {file}，{e['arm']} 臂，身体 {e['body']}，行走第 {e['invalid_from']} 拍，仿真 {e['t']:.2f} s，最大绝对广义位置 {np.max(abs(np.array(e['qpos']))):.3f}。"
        for file, e in errors
    )
    out = (
        f"""# M2 ｜ 3 秒盲认领、三维行进与二次反相

**认领{verdict(ok1)}，行进{verdict(ok2)}，自愈{verdict(ok3)}。** 物理采样压入门{verdict(audit["depth_pass"])}。三个研究判据分别计分，任一硬门不满足都不能宣称 M2 整体通过。

五种形态各 5 个种子 × 12 具，共 300 具，全部保留。每具先在硬件反射壳下乱动 150 拍，计划行走 700 拍。表中 K 为 Blind-KinCausal，C 为 Blind-Causal，O 为 Oracle，S 为零参考静立，Z 同时清零邻接与结构相位。全部速度以世界 X 轴的全身质心位移计，单位 mm/s。

### 数值发散与缺失终点

原始运行在 M1 观测断言处中断。保留 formal.log，从未完成批次按同一种子续跑，复现有限值越界，失败行如下。

{errtext}

独立重放在同一拍触发同一断言。保留失败轨迹，未改物理或策略。recover.py 在失败后停止该行物理，批张量继续占位以免影响其余独立身体。failure_*.json 记录首次无效拍（从 1 起），此拍起的占位、原始批日志中受其影响的均速均无物理意义。**不前填、不删行、不按剩余身体或种子重算**。这项异常处理未预注册，涉及缺失的终点和比较均记 NA，不能通过判据。{tests.p.notna().sum()}/36 项可计算，缺失项只在 Holm 排序中按 1 占位，保留原比较数。发散可能在触发前已经污染物理，完整保留压入峰值。

## 主要发现

- 长蛇 K 后半程比静立快 {tests.iloc[0].delta:.3f} mm/s（Holm p={tests.iloc[0].holm:.5f}）。两种长蛇全程均速都达到门槛，但 Snake8 的零图后半程均值更高。精确认图带来的速度优势没有得到证明。
- 多足 K 全程平均净移 {score("Legged-3D", "K").net:.3f} mm。Quad8 伤前已有大量后退样本，无法将其末速解释为已学会步行后的恢复。
- 两种形态的快状态均出现 α 反转，伤点红线显著少于冻结臂。Snake6 末速胜静态先验，对冻结臂未过全局校正。Quad8 末速仍为负。局部风险恢复与任务恢复需要分开判断。

## 1　认领

各组先在种子内等权平均形态，再给均值 ± 95% t 区间半宽，单位为百分点。常数样本的零半宽仅描述这五个种子，不保证总体无误差。

|组|接线|极性|K 无向 F1|C 无向 F1|
|---|---:|---:|---:|---:|
"""
        + "\n".join(rows)
        + """

接线与符号依赖无噪声带符号执行器力矩代理，不能外推至只有角度传感器的硬件。C 由跨关节速度脉冲回归建最大生成树，同轴远邻可能比异轴近邻响应更强，树也无法表示多足髋部团。K 再用精确姿态、角速度和局部轴假设恢复铰链及共享母体，未提供 XML、物种或真图。运动学精确度是重要先验。额外世界垂速与角速度只进认领，冻结慢网络仍看原 13 维和姿态。

## 2　行进

|形态或组|K 前 7 s|K 后 7 s|O 后|C 后|S 后|Z 后|K 全程|K 净移 mm|K 根倒置拍 %|K 非正净移具数|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
"""
    )
    for m in names + gs:
        a = score(m, "K")
        n = df[(df.arm == "K") & df.morph.isin(groups.get(m, [m]))].nonpositive.sum()
        out += (
            f"|{m}|{a.early:.3f}|{a.late:.3f}|"
            + "".join(f"{score(m, l).late:.3f}|" for l in "OCSZ")
            + f"{a.speed:.3f}|{a.net:.3f}|{100 * a.inverted:.2f}|{int(n)}|\n"
        )
    out += """
初探按时间反演成对，平衡的是频率符号，实际位移没有对称保证。谱相位、度数分工和局部重力回归构成手工波形族。每秒仅以 Δx 和超额红线平方罚更新岭预测器。S 仍有 CEM 控制噪声，Z 同时干预预测与节律，无法单独定位某一层图的贡献。根倒置指自由根局部竖轴指向下方，包含翻滚。即使位移为正也不能直接判为稳定步行。15 mm/s 门槛按整段 14 s 判定。

## 3　二次反相

第 7 秒从 K 最近两秒平均绝对指令前半的节点中随机翻转一个。I 持续适应，F 在翻转瞬间冻结快状态，N 全程静态。以下为 11–14 s 末窗，红线只计受伤节点。F 仍有 L2 选波，N 伤前历史不同。
"""
    for m in ["Snake6", "Quad8"]:
        b = [v for v in batches if m in v["file"]]
        out += f"\n{m} 在翻转前 2 s 净前进 {sum(v['pre'] for v in b)}/60，伤前整段净前进 {sum(v['active'] for v in b)}/60。\n"
    out += "\n伤前未前进者也在分母中，不能将全样本解释为已学会行进者的恢复。α 过零仅说明内部增益转向。\n\n|形态|路线|末速|红线 %|末段 α|\n|---|---|---:|---:|---:|\n"
    for m in ["Snake6", "Quad8"]:
        for l in ["KI", "KF", "KN", "CI", "CF", "CN"]:
            a = score(m, l)
            out += f"|{m}|{l}|{a['tail']:.3f}|{100 * a.red:.3f}|{a.alpha:.4f}|\n"
    out += """
## 4　全部预注册对照

五个种子配对，双侧 t，df=4，差值为左减右，95% CI 未校正。36 项共用一次 Holm 校正。late 为后半速度，tail 为末速，red 为受伤节点红线比例差，只有 red 期望为负。单形态对照同时展示。原始 p 和 t 见 [contrasts.csv](results/contrasts.csv)。

|范围|对照|量|差值 [95% CI]|Holm p|方向与显著性|
|---|---|---|---:|---:|---|
"""
    for r in tests.itertuples():
        if pd.isna(r.p):
            out += f"|{r.morph}|{r.arm} − {r.control}|{r.metric}|NA|NA|不可判定|\n"
            continue
        out += f"|{r.morph}|{r.arm} − {r.control}|{r.metric}|{r.delta:.5f} [{r.lo:.5f}, {r.hi:.5f}]|{r.holm:.6g}|{verdict(r.pass_test)}|\n"
    out += f"""
## 5　边界与重放

- 初始抬升 {audit["lifted"]}/300 具，修复后穿透均为 0。关闭抬升复核五形态每种 200 拍，最大误差 0。最大采样压入 **{audit["depth_mm"]:.6f} mm**，出现在 {worst["file"]} 的 {body["labels"][j]} 臂，身体序号 {k}（从零起）。达到或超过 26 mm 共 {count} 条臂轨迹。其中{exceed}。K 无伤臂峰值 {peakK:.6f} mm。只测 50 Hz 拍末，未覆盖每个 5 ms 子步。
- 初探正负各 {audit["positive"]} 个身体宏步，静立实际无波。重放原始指令并比对质心、接触、波形选择及反相命令。翻转前 I/F 同步逐字节比较，保存观测、动作和全部快状态的组合摘要，翻转后逐拍核对 F 的 α、β、b、W 摘要。
- RTX 5080 上 M1 冻结 FP32 权重每份 17,902 参数，Dev 用 1，正式对应 31–35。q={audit["q"]}。Torch 保留显存峰值 {audit["peak_bytes"] / 2**20:.2f} MiB，分配器限 1.9 GB。禁用反传，backward=0，grad=0，nonfinite=0。该计数仅表示未检测到 NaN 或无穷值，有限数值发散另记。详细批次见 [audit.json](results/audit.json)。
- 在此目录执行 `python3 -B verify.py`。正式源文件和 Dev 依据见 [LOCK.md](LOCK.md) 与 frozen.json。SHA-256 覆盖交付件，运行缓存和清单自身除外。

![M2](figures/m2_3d_blind_loco.png)
"""
    return out.replace("|nan|", "|NA|")


if __name__ == "__main__":
    Path("REPORT.md").write_text(make())
