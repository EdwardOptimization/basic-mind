import json
from analysis import *


def render():
    audit = json.loads(Path("results/audit.json").read_text())
    s = pd.read_csv("results/summary.csv").set_index(keys)
    t = pd.read_csv("results/contrasts.csv")
    v = s.loc["A"].xs("BioDiv-Full", level="arm")
    both = t[t.part == "A"].groupby("machine").passed.all()
    fast = set(v.index[v.speed >= 20])
    stable = v.drop(index="Snake6").inverted < 0.15
    verdicts = [
        both.sum() >= 3 and (v.speed > 0).all(),
        len(fast) >= 3
        and ("Alien5" in fast or ("Snake6" in fast and bool(fast & {"Quad8", "Hex12"})))
        and stable.all(),
        t[t.part == "B"].passed.all(),
    ]
    verdict = lambda x: "通过" if x else "未通过"
    lines = [
        "# M7｜冻结小脑与在线图谱协同发现",
        "",
        f"**通用发现{verdict(verdicts[0])}，实质推进与直立{verdict(verdicts[1])}，反相自愈{verdict(verdicts[2])}。** 全局校正后方向正确且显著 {t.passed.sum()}/16 项。",
        "",
        f"- A 同时显著胜过随机与静立 {both.sum()}/4，保持期正速度 {(v.speed > 0).sum()}/4。达到 20 mm/s 的有 {len(fast)}/4，非蛇倒置率低于 15% 的有 {stable.sum()}/3。",
        f"- B 两机伤后速度和红线合计通过 {t[t.part == 'B'].passed.sum()}/8。α 反映驱动校准，运动恢复按速度和红线另判。",
        "",
        "四种机器入选短试验的平均速度都为正，固化后平均速度都为负。非蛇保持期 Full 和 PD 均无倒置，无法据此区分直立保护能力。蛇的 Full 倒置率低于 PD，但仍有约三分之一时间倒置。Full 和 PD 各自在线选技能，差异包含控制器改变探索经历的影响。",
        "",
        "反相后两机末段平均 α 均转负。只有 Alien5 对 Frozen、Static 的受伤红线率下降通过全局校正，两机都没有可靠速度优势。Alien5 的 Full 伤后还出现了两种对照未出现的倒置。数据支持局部风险改善，尚不支持固定技能下的整体运动恢复。",
        "",
        "## 方法与边界",
        "",
        "本机 RTX 5080，MuJoCo 4.0.0 接触仿真。31–35 五种子，每种机器每种子 12 体，四臂配对。M6b 每种子冻结 17,934 个 FP32 参数，文件上限 75 KiB。L1 在局部 PD 上用 24 个候选推演 5 拍，计入根倾斜、轨迹偏差、预测红线与控制变化。Causal 可以看见带符号驱动力矩代理，显式用 α 符号补偿，不能把恢复单独归因于网络权重。",
        "",
        "L2 只用驱动无向图的 4 个谱向量。固定 0.8 s 周期，余弦和正弦系数独立零均值初始化。每体技能 8 个 FP32 共 32 B，不含基矩阵、振荡时钟和小脑快状态。30 次连续试验共 24 s 仿真时间，按真实距离变化减倒置与红线罚选历史最优。负进展后试时间反演，反演不保证翻正。重根基依赖节点编号与数值库，未证明覆盖全部步态。固化后 10 s 不再更新 L2，随机臂保持末次随机样本。初始目标 2 m、±45°，进入 0.15 m 后同向延长 2 m。",
        "",
        "B 从 A Full 末态续行 12 s，第 4 s 翻转伤前 RMS 动作最大电机，冻结对照从该拍锁住快状态。静态臂从分叉时使用初始快状态。A 统计 24–34 s，B 统计 8–12 s。速度为逐拍目标距离减少量之和除时长，负值表示远离。倒置指根 Rzz≤0，红线 A 为驱动节点平均，B 仅受伤节点。",
        "",
        "![研究图](figures/m7_bio_division_synergy.png)",
        "",
    ]
    for p in "AB":
        lines.extend(
            [
                "## " + p + " 四臂保持期",
                "",
                "|机器|臂|闭合 mm/s|倒置 %|红线 %|平均 α|",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for m in names if p == "A" else ["Quad8", "Alien5"]:
            for a in arms[p]:
                r = s.loc[p, m, a]
                al = "—" if pd.isna(r.alpha) else f"{r.alpha:.5f}"
                lines.append(
                    f"|{m}|{a}|{r.speed:.5f}|{100 * r.inverted:.5f}|{100 * r.red:.5f}|{al}|"
                )
        lines.append("")
        if p == "A":
            lines += [
                "Full 减 PD-SameL2，正速度差表示更快，正风险差表示更差。PD 对比仅作描述。",
                "",
                "|机器|速度差 mm/s|倒置差 百分点|红线差 百分点|",
                "|---|---:|---:|---:|",
            ]
            for m in names:
                r = s.loc[p, m, arms[p][0]] - s.loc[p, m, arms[p][2]]
                lines.append(
                    f"|{m}|{r.speed:+.5f}|{100 * r.inverted:+.5f}|{100 * r.red:+.5f}|"
                )
            lines.append("")
    post = pd.read_csv("results/retention.csv")
    lines += [
        "## 探索所得能否保持（事后描述）",
        "",
        "每体按固化系数回查对应的唯一试验。下表为 Full 的平均闭合速度（mm/s）。入选试验取自同一批择优数据，包含切换前的运动惯性，且当时朝向与保持期可能不同。单次高分会受选择偏差影响，无法单独证明步态可复用。",
        "",
        "|机器|24 s 探索|入选的 0.8 s|10 s 保持|保持速度为正的身体|",
        "|---|---:|---:|---:|---:|",
    ]
    for m in names:
        g = post[post.machine == m]
        lines.append(
            f"|{m}|{g.explore_speed.mean():.5f}|{g.selected_speed.mean():.5f}|{g.hold_speed.mean():.5f}|{(g.hold_speed > 0).sum()}/60|"
        )
    lines += [
        "",
        "L2 没有目标方位输入。固化后即使身体转向，仍重复同一闭环。B 的伤前轨迹来自这套固定技能，选取电机只要求动作活跃，并未筛掉伤前就倒退或静止的个体。",
        "",
        "## 全部预注册对比",
        "",
        "单位为 mm/s 或红线率原始比例。Full 减对照，按种子配对双侧 t 检验，自由度 4，普通 95% 区间，16 项全局 Holm。红线须更低，速度须更高。",
        "",
        "|部分|机器|对照|量|差值 [95% CI]|Holm p|结果|",
        "|---|---|---|---|---:|---:|---|",
    ]
    for r in t.itertuples():
        lines.append(
            f"|{r.part}|{r.machine}|{r.against}|{r.metric}|{r.delta:.7g} [{r.low:.7g}, {r.high:.7g}]|{r.holm:.7g}|{verdict(r.passed)}|"
        )
    lines += [
        "",
        "## 复核",
        "",
        f"初始化压入为零，最大采样压入 {audit['peak_mm']:.6f} mm。正式分批计时合计 {audit['simulation_seconds']:.2f} s，含 B 分叉回放。PyTorch 峰值保留 {audit['peak_reserved_bytes'] / 2**20:.2f} MiB。详见 [锁定方案](LOCK.md)、[汇总](results/summary.csv)、[配对检验](results/contrasts.csv) 和 [审计](results/audit.json)。",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    Path("REPORT.md").write_text(render())
