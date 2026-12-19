import pandas as pd
from pathlib import Path
import json


def render():
    s, c, k = [
        pd.read_csv("results/" + p + ".csv") for p in ["summary", "contrasts", "skills"]
    ]
    audit = json.loads(Path("results/audit.json").read_text())
    a = s[(s.part == "A") & (s.arm == "SkillRep-Full")]
    compare = s[s.part == "A"].drop(columns="part").set_index(["machine", "arm"])
    diff = (
        compare.xs("SkillRep-Full", level="arm")
        - compare.xs("PD-SameDiscovery", level="arm")
    ).reset_index()
    n = int(c[c.part == "A"].groupby("machine").passed.all().sum())
    good = int((a.speed >= 15).sum())
    inv = (a[a.machine != "Snake6"].inversion < 0.10).all()
    signs = k[k.controller == "L1"].copy()
    signs["pair_ok"] = (signs.left_deg > 0) & (signs.right_deg < 0)
    skills = (
        signs.groupby("machine")[
            ["go_mm", "go_yaw", "left_deg", "right_deg", "pair_ok"]
        ]
        .mean()
        .reset_index()
    )

    import numpy as np

    distribution = []
    for machine in a.machine:
        counts = np.concatenate(
            [
                np.load(f"raw/{seed}_{machine}_A.npz")["hit"][:, :12].sum(0)
                for seed in range(31, 36)
            ]
        )
        assert (
            abs(counts.mean() - a.loc[a.machine == machine, "captures"].iloc[0]) < 1e-9
        )
        distribution.append(
            dict(
                machine=machine,
                zero=int(sum(counts == 0)),
                one=int(sum(counts == 1)),
                multiple=int(sum(counts >= 2)),
                maximum=int(counts.max()),
            )
        )

    def table(df):
        return df.to_markdown(index=False, floatfmt=".6g")

    def verdict(x):
        return "通过" if x else "未通过"

    return f"""# M7b 机体本位三槽导航与反相

五颗独立种子，每形态每种子 12 具。每个技能库仅保留 24 个谱系数和一个实测方位角，共 100 B。搜索缓存、瞬时控制量、冻结网络和 L1 快状态另计。所有判定均基于未舍入数据。

* 闭环导航{verdict(n >= 3 and (a.speed > 0).all())}。同时显著超过三个指定对照的形态有 {n}/4，正闭合速度有 {sum(a.speed > 0)}/4。
* 实质推进与直立{verdict(good >= 3 and inv)}。达到 15 mm/s 的有 {good}/4，三种非蛇形态倒置率均低于 10% 的检查{verdict(inv)}。
* 反相分工{verdict(c[c.part == "B"].passed.all())}。末段八项中通过 {sum(c[c.part == "B"].passed)}/8。恢复极性估计本身不足以证明恢复导航。

**结论**　Quad8 和 Hex12 同时胜过三个导航对照。Alien5 相对静立的校正 p 为 {c[(c.machine=="Alien5") & (c.against=="Zero-Action-Stand")].holm.iloc[0]:.6f}，相对随机技能也未通过。Snake6 三项均未通过。Full 共 {sum(d["one"] for d in distribution)} 具只捕获一次，{sum(d["multiple"] for d in distribution)} 具捕获两次以上。结果支持部分形态的偏轴趋近，尚未证明连续左右转弯追点。

反相后仅 Alien5 对两个对照的伤点红线率显著下降。Quad8 两项红线比较未过校正，两体均未证实末段速度优势。相对 PD，Full 在 Snake6 减少倒置并改善平均速度，Quad8 和 Hex12 平均速度略低，Alien5 略高。

## 入选技能

GO 位移用 mm，GO 转角与左右转角用度。pair_ok 为方向同时正确的身体比例。数值来自入选时的稳态测量窗口，可能受择优偏差影响。Quad8 有 {int((~signs.loc[signs.machine=="Quad8","pair_ok"]).sum())} 具未同时找到符号正确的双向转弯，全部保留。逐体角度见 skills.csv，phi_deg 是机体坐标下的 GO 方位。

{table(skills)}

## 导航与伤后表现

A 统计整个 20 s。B 统计 9–14 s。speed 为 mm/s，captures 为每具捕获数，inversion 为倒置时间占比。red 在 A 为所有节点的平均红线率，在 B 仅计算受伤节点。PD 在 A 单独探索，在 B 复用 Full 的库。Zero 从探索终态起零动作。

{table(s)}

下表为 A 中 Full 减 PD，正速度差表示 Full 更快，负倒置率或红线率差表示 Full 风险更低。此处不作显著性推断。

{table(diff)}

Full 的 60 具身体分别有多少零捕获、单次捕获、连续捕获，以及单体最高捕获数如下。

{table(pd.DataFrame(distribution))}

初始航点相对根朝向生成，GO 自身可能斜行。因此初始目标相对自然行进方向的误差不一定在 60–120 度，单次趋近不能证明连续全向导航。

## 配对推断

Full 减对照。以种子为单位，双侧配对 t、未校正 95% 区间、全局 Holm 校正。红线要求负差，其余要求正差。False 行均未达标。

{table(c)}

## 复核

文件时间与单调计时采用不同系统时钟。从冻结清单落盘到末份正式数据写完共 {audit["formal_wall_seconds"]:.2f} 秒。累计正式分段运行 {audit["seconds"]:.2f} 秒（各进程耗时相加，含仿真、推理和记录整理，不含独立复核及 Dev）。共 {audit["ticks"]} 个控制步，最大采样压入 {audit["peak"] * 1000:.6f} mm。刚体变换后重建入选库和 {audit["transformed_decisions"]} 个导航选择，参考动作逐位一致。L1 最终命令在四种形态的变换探针上逐位对比。全量 MuJoCo 回放使用记录的实际电机命令。协议和开发筛选见 LOCK.md 和 DEV.md。
"""
