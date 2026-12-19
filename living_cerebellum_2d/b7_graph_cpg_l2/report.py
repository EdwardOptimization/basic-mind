from analysis import *


def render(tables, audit):
    by = tables["by_size"].set_index(["label", "arm"])
    c = tables["contrasts"]
    s = tables["summary"].set_index(["label", "arm"])
    passed = c.groupby("criterion").ok.all()

    def yes(x):
        return "通过" if x else "未通过"

    def metric(l, k, col):
        return by.loc[(l, arms[k]), col]

    def show(x):
        return f"{x['mean']:+.2f} [{x.lo:+.2f}, {x.hi:+.2f}]"

    def pair(l, k):
        return f"{metric(l, k, 'v'):+.2f} / {100 * metric(l, k, 'red'):.2f}%"

    cfg = F["cfg"]
    out = [
        "# Living Cerebellum B7｜局部振荡器能否改善分叉步态与锁关节后的推进？",
        "",
        "、".join(
            f"**{name}{yes(passed[i])}**"
            for i, name in enumerate(["分叉树", "链条", "伤后续爬"], 1)
        )
        + "。",
        "",
        f"两树等权合并，Full 后段速度为 {show(s.loc[('Trees', arms[0])])} mm/s。全局校正后，{int(c.ok.sum())} / {len(c)} 项满足预设方向和显著性。",
        "",
        f"两树上放开逐边相位与逐节点幅值后，相对 Synced 的速度差为 {show(c[(c.label == 'Trees') & (c.ref == arms[1])].iloc[0])} mm/s。对深度波的差为 {show(c[(c.label == 'Trees') & (c.ref == arms[2])].iloc[0])} mm/s。下表保留负向差异，即使显著反向也算未通过。",
        "",
        "![跨形态速度、红线、相位与创伤恢复](figures/b7_graph_cpg_l2.png)",
        "",
        "## 同体配对结果",
        "",
        "每格为后段速度 mm/s 与节点红线率。清洁取 700–999 拍，损伤取 750–999 拍。图中浅色为评分段，伤后速度曲线采用过去一秒移动平均。",
        "",
        "|形态|Full|Synced|DepthWave|Standing|Frozen|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for l in labels:
        out.append(
            "|"
            + l
            + "|"
            + "|".join(
                pair(l, k) if (l, arms[k]) in by.index else "—" for k in range(5)
            )
            + "|"
        )
    out += [
        "",
        f"链条等权平均，Full 为 {metric('C4', 0, 'v') / 2 + metric('C6', 0, 'v') / 2:+.2f} mm/s，原深度波为 {s.loc[('Chains', arms[2]), 'mean']:+.2f} mm/s。",
        "",
        "## 异相与速度分开看",
        "",
    ]
    for l in labels[3:5]:
        out.append(
            f"- {l} 同层节点的 phase_spread 为 Full {metric(l, 0, 'phase_spread'):.4f}、Synced {metric(l, 1, 'phase_spread'):.4f}。Full 相比 Synced 的均速差为 {metric(l, 0, 'v') - metric(l, 1, 'v'):+.2f} mm/s。"
        )
    out += [
        "",
        "取 Tree7 的 2–5 号与 Spider9 的 3–6 号节点，对每体每拍计算圆方差 1−|平均单位相量| 后平均。零表示齐相。共享边差的图振子仍可能因邻居数不同发生短暂异相。分散度刻画目标振荡器，不能单独证实稳定交替接触。Full 同时放开边相位和节点幅值，消融只能识别联合变化。",
        "",
        "## 锁死节点的局部响应",
        "",
        "第 500 拍开始锁定，控制器只通过观测感知后果。下表比较 400–499 与 750–999 拍。深度波没有独立节点幅值。",
        "",
        "|形态|控制|幅值前 → 后 (rad)|红线前 → 后|",
        "|---|---|---:|---:|",
    ]
    for l in labels[-2:]:
        for k, a in enumerate(arms):
            r = by.loc[(l, a)]
            amp = "—" if k == 2 else f"{r.pre_a:.3f} → {r.a_hit:.3f}"
            out.append(f"|{l}|{a}|{amp}|{100 * r.pre_r:.2f}% → {100 * r.r_hit:.2f}%|")
    out += [
        "",
        f"Full 相比冻结臂，锁定 C6 的速度差为 {show(c[(c.label == labels[5]) & (c.ref == arms[4])].iloc[0])} mm/s，锁定 Tree7 为 {show(c[(c.label == labels[6]) & (c.ref == arms[4])].iloc[0])} mm/s。锁定节点幅值降到下界附近，只证明局部抑制生效。",
        "",
        "堵转由局部低速或高红线连续两窗触发。幅值下降可以与红线上升并存，红线还受接触和关节角影响。冻结臂保持 L1 快状态与 L2 学习参数，保留时钟积分和动作规划。与 Full 之差包含两层适应及持续探索，不能单独归因于移交推进负荷。",
        "",
        "## 全部预注册比较",
        "",
        "每种子先平均 24 体，合并树按形态等权。五个种子的配对差用双侧 t 检验，95% 区间未做多重调整，20 项共用 Holm。差均为 Full 减参照。Y5 和链对深度波仅描述，链判据没有预设对深度波的非劣界。",
        "",
        "|形态|参照|差与 95% CI (mm/s)|原始 p|Holm p|判断|",
        "|---|---|---:|---:|---:|---|",
    ]
    for _, r in c.iterrows():
        out.append(f"|{r.label}|{r.ref}|{show(r)}|{r.p:.5g}|{r.holm:.5g}|{yes(r.ok)}|")
    out += [
        "",
        "## 结果能说明什么",
        "",
        "Full 在两棵树上产生明显异相，但均速仍向后。Synced 用同一图动力学和搜索过程，均速更高。当前证据支持保留低维协调对照。仅凭本轮不能排除较长搜索时间或不同的局部信用分配能找到有效步态。每次评估只观察一个身体的一秒结果，多个边和节点同时发生变化，控制器很难据此区分各个变化的贡献。这是待检验的解释。",
        "",
        "## 锁后技术修复",
        "",
        "首次 JointLock-C6 千拍开环复核失败。CUDA 图捕获跨到切换掩码的生成器暂停点，旧掩码存储可能提前释放。首次损伤结果全部移入 invalid/，不参与统计。保留原掩码引用后，两套损伤开环与 B1 逐拍一致。按原参数和种子重跑全部损伤组，再用保存的控制命令从初态回放五臂，关节速度、位移增量和红线逐字节一致。损伤组为开封后技术修复复跑。原始锁和补充哈希分别见 frozen.json、amendment.json。复现实验请走 reproduce.py，避免旧入口的掩码问题。",
        "",
        "## 实施边界与复核",
        "",
        f"- 仅开发种子 1、2 的 C4 和 Fork4，用 B1c 保存的 dev 模型代理校准，B6 未保存 dev 权重。选定 κ={cfg[0]}，ω={cfg[1]:.5f} rad/s，初幅 {cfg[2]}，相位步长 {cfg[3]}，罚系数 {cfg[4]}，安全率 {cfg[5]}，堵转阈值 {cfg[6]}，节点红线阈值 {cfg[7]}。代理与正式先验存在差异。正式种子 31–35 全臂直接加载同号 B6 冻结权重，每份 {audit['parameters'] / 256:.1f} KiB。",
        "- 直接提供真实图，省去 B6 认领期。Full 从全零相位差开始，节点偏置固定为零。以一秒宏窗的速度与安全罚选择冠军。探索方向正负成对，个体步长和边界裁剪会改变实际更新均值。每体只经历一条连续轨迹，冠军比较可能受起始姿态和先前动作影响。",
        "- 原档 g0 深度波在第 600 拍前结束选参，Full 继续搜索至末段。二者差异还包括频率、优化方法和探索时长。每节点两轮各 32 个候选，FP32，确定性算法，关闭 TF32。",
        f"- 七套 B1 开环状态、命令与能量最大差 {max(audit['B1_open_loop'].values()):.1f}。图转置预测最大差 {audit['orientation_error']}。冻结前后字节差均为零。backward、autograd.grad 和非有限记录均为零。正式进程峰值预留 {audit['max_reserved_bytes'] / 2**20:.0f} MiB。另用 NumPy 从逐拍原始量和扰动重建全部 Full 宏窗的冠军与候选，逐窗校验。详见 results/audit.json 与 checksums.sha256。",
        "",
        "原始轨迹在 raw/。复算统计、绘图与报告依次运行 python3 -B analysis.py、plot.py、report.py。完整千拍物理复测入口为 physics.py，交付核验运行 python3 -B verify.py。",
    ]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    Path("REPORT.md").write_text(
        render(
            {
                n: pd.read_csv("results/" + n + ".csv")
                for n in ["by_size", "summary", "contrasts"]
            },
            json.load(open("results/audit.json")),
        )
    )
