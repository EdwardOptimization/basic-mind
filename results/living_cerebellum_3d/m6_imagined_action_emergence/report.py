from analysis import *


def diagnostics():
    rows = []
    for name in names:
        for seed in range(31, 36):
            d = dict(np.load(f"raw/{seed}_{name}_A_0_12.npz"))
            start = np.array(
                [Body(name, seed, 6, b).d.subtree_com[1, :2].copy() for b in range(12)]
            )
            delta = d["target"] - d["xy"][-1]

            def err(goal, x):
                return np.degrees(
                    np.arccos(
                        np.clip(
                            (x * goal).sum(1)
                            / np.maximum(
                                1e-12,
                                np.linalg.norm(x, axis=1)
                                * np.linalg.norm(goal, axis=1),
                            ),
                            -1,
                            1,
                        )
                    )
                )

            gain = err(d["target"] - start, np.tile([1, 0], (12, 1))) - err(
                delta, d["root"][-1, :, :2, 0]
            )
            dist = np.linalg.norm(np.diff(d["xy"], axis=0, prepend=start[None]), axis=2)
            rows.append(
                [
                    name,
                    seed,
                    1000 * dist.sum(0).mean(),
                    gain.mean(),
                    (np.linalg.norm(delta, axis=1) < 1.2).mean(),
                    float(d["u"].std(0).mean()),
                ]
            )
    return pd.DataFrame(
        rows, columns="machine seed path_mm turn_deg closer command_sd".split()
    )


def md(df):
    return (
        "| "
        + " | ".join(df.columns)
        + " |\n|"
        + "---|" * len(df.columns)
        + "\n"
        + "\n".join(
            "| "
            + " | ".join(f"{x:.6g}" if isinstance(x, float) else str(x) for x in row)
            + " |"
            for row in df.itertuples(index=False, name=None)
        )
    )


def render():
    a = json.loads(Path("results/audit.json").read_text())
    sm = pd.read_csv("results/summary.csv")
    ct = pd.read_csv("results/contrasts.csv")
    d = pd.read_csv("results/diagnostics.csv")
    pd.testing.assert_frame_equal(d, diagnostics())
    f = sm[(sm.arm == arms[0]) & (sm.test == "A")].set_index("machine")
    ok = f.speed >= 15
    verdict = [
        all(ct[ct.control == arm].win.all() for arm in arms[2:4])
        and ct[ct.control == arms[1]].win.sum() >= 3,
        ok.Alien5 and ok.sum() >= 3 and (f.loc[names[1:]].inverted < 0.15).all(),
        ct[ct.test == "flip"].win.all(),
    ]

    def holm(test, name, arm, metric):
        return ct[
            (ct.test == test)
            & (ct.machine == name)
            & (ct.control == alias[arms[arm]])
            & (ct.metric == metric)
        ].holm.item()

    injury = sm[(sm.test == "flip") & (sm.machine == "Quad8")].set_index("arm")
    alias = dict(zip(arms, ["Full", "RLS", "Random", "Stand", "Frozen", "Static"]))
    sm.arm = sm.arm.map(alias)
    ct.control = ct.control.map(alias)
    part = d.groupby("machine").mean().drop(columns="seed").reset_index()
    return f"""# M6｜冻结小脑能否从物理想象中找到动作？

**通用动作、实质推进、反相重规划依次为{"、".join("通过" if x else "未通过" for x in verdict)}。** 五种子均速按 Snake6、Quad8、Hex12、Alien5 排列为 {"、".join(f"{f.speed[n]:.6g}" for n in names)} mm/s。达到 15 mm/s 的形态有 {ok.sum()} 种。Full 在全局 Holm 校正后方向正确且显著的比较共 {ct.win.sum()}/28，反相 {ct[ct.test == "flip"].win.sum()}/8，麻痹 {ct[ct.test == "lock"].win.sum()}/8。

Hex12 是唯一达到速度门槛的形态，但相对随机、静立、RLS 的 Holm p 依次为 {"、".join(f"{holm("A", "Hex12", k, "speed"):.6g}" for k in [2, 3, 1])}。Quad8、Hex12 和 Alien5 的倒置率都超过 15%。Snake6 平均远离目标，跨形态的稳定导航没有得到支持。

仅有的两项显著改善都在 Quad8 反相后的伤点红线率。Full、Frozen、Static 分别为 {"、".join(f"{100 * injury.red[arms[k]]:.4f}%" for k in [0, 4, 5])}。同一窗口速度对两个对照的 Holm p 分别为 {holm("flip", "Quad8", 4, "speed"):.6g} 和 {holm("flip", "Quad8", 5, "speed"):.6g}。这支持局部保护效果，无法证明恢复推进。Alien5 反相及两体麻痹均无通过校正的改善。麻痹直接削弱力矩，红线下降还可能来自出力受限。

![实测轨迹、命令及损伤曲线](figures/m6_imagined_action_emergence.png)

## 怎样理解这些动作

M1 每份 17,902 个 FP32 参数，约 69.93 KiB，未重训。在线快状态与搜索另耗内存。先按躯干水平朝向变换姿态和目标方向。每拍采 24 条四节点线性样条，冻结模型在 12 拍内用局部速度和中点旋转积分估计沿目标的节点平均速度，兼顾连杆倾斜、关节回中、红线、动作及其变化。指数加权后按反射壳执行首拍，余段前移。没有输入时钟波形，也没有让 MuJoCo 试走候选。想象中的节点均速与连杆倾斜只是代理量，可能奖励局部摆动。真实水平质心位移取决于接触时地面的冲量，动作幅度、翻滚或长路径都不能单独证明定向步态。图中关节色块是执行命令，未检验稳定周期。Dev 多步仅在 Quad8、Hex12 闭合更快，无法确认普遍必要性。

以下为事后描述，无新增假设检验。依次是 Full 的质心累计路程、初末目标方位误差改善、末距缩短比例和关节命令时间标准差。正转向改善代表朝向误差减小。

{md(part)}

## 实测结果

A 为全程 12 s，flip 与 lock 为伤后 10–14 s。speed 单位 mm/s，net 为 mm，inverted 与 red 为比例。A 统计所有节点，B 只统计伤点红线。peak_mm 取全程最大。Full 与 Frozen 从相同的伤前状态出发，Static 从开始就不适应。冻结快状态后仍每拍重算动作。因此比较检验持续更新的增益。α 是内部增益估计，不能直接当作恢复。通道 12 可读带符号的驱动力矩，反相直接影响观测。麻痹仍保留 5% 出力，阻尼提高 15 倍。

{md(sm)}

## 配对推断

每种子先平均 12 具身体，再对 5 个配对差做双侧 t 检验。差值为 Full 减对照，速度取正、红线取负，区间为未校正 95% CI，显著性用全部 28 项统一 Holm。未达标不证明等效。表中数值从 CSV 取六位有效数字。

{md(ct)}

## 复核与成本

本地 RTX 5080，MuJoCo 4.0.0。正式批次累计 {a["seconds"]:.2f} s，含建模、图捕获和仿真，不含独立复核。PyTorch 峰值保留 {a["peak_reserved"] / 2**20:.2f} MiB，分配器上限 1.9×10⁹ 字节。50 Hz 为仿真控制频率，未测单机硬实时期限。{a["trajectories"]} 条轨迹，{a["steps"]} 拍，每拍四个子步及步末采样。初始压入为零，最大 {a["max_depth_mm"]:.6g} mm。无抬升开环误差 0，SE(2) 最大动作差 {a["se2"]:.6g}。全部轨迹用存档动作独立回放，快状态由在线字节断言及逐拍摘要核验。部署禁止反传，非有限检查覆盖落盘数值与规划输出。正式输入与算法见 LOCK.md、frozen.json。复核命令为 `python3 -B verify.py`。
"""


if __name__ == "__main__":
    diagnostics().to_csv("results/diagnostics.csv", index=False)
    Path("REPORT.md").write_text(render())
