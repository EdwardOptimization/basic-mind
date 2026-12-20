from pathlib import Path
import json
import pandas as pd


def render():
    read = lambda f: pd.read_csv("results/" + f + ".csv")
    a = json.loads(Path("results/audit.json").read_text())
    c = read("claiming").groupby("name")[["pair", "sign", "f1"]].mean()
    skills = read("skills").groupby("name")[["go", "left", "right"]].mean()
    g = read("slot_growth")
    s = read("summary")
    t = read("contrasts")
    names = ["Quad8", "Hex12", "Alien5"]
    full = s[s.arm == "FullStack-Blind"]
    n = int((full.speed >= 15).sum())
    wins = int(t[t.phase == "S3"].win.sum())
    primary = t[(t.phase != "S3") & (t.control != "FullStack-StaticL1") & t.win]
    reds = len(primary[(primary.phase == "P4a") & (primary.metric == "red")])
    fast = primary[primary.metric == "speed"].name.nunique()
    growth = True
    table = []
    for name in names:
        v = g[g.name == name]
        K = v.groupby("phase").K.mean()
        r = v[v.phase > 2]
        growth &= 0.9 <= K[4] <= 2 and r.extra.mean() <= 0.1 and r.hit10.mean() >= 0.9
        table.append(
            f"|{name}|"
            + " → ".join(f"{x:.3f}" for x in K)
            + "|"
            + "|".join(
                f"{100 * x:.3f}%"
                for x in [
                    r.extra.mean(),
                    r.hit4.mean(),
                    r.hit10.mean(),
                    r[r.phase == 3].hit10.mean(),
                    r[r.phase == 4].hit10.mean(),
                ]
            )
            + "|"
        )
    verdict = lambda passed: "通过" if passed else "未通过"
    one = (c.values >= [0.98, 0.95, 0.95]).all()
    two = wins == 9 and (full.inv < 0.1).all() and n >= 2
    three = reds == 6 and fast >= 2 and growth
    lines = [
        f"""# M8｜86 秒连续盲体实验

**联合判据{verdict(one and two and three)}。** 盲认领{verdict(one)}。偏轴导航{verdict(two)}，校正后胜出 {wins}/9，{n}/3 形态达到 15 mm/s。肌肉记忆{verdict(three)}，急性伤点红线胜出 {reds}/6，速度达到显著优势的形态 {fast}/3，生长与召回门{verdict(growth)}。

最明确的结果是槽能识别重访。即使四拍内识别成功，仍可能在首次反相期间翻倒并保持倒置。Alien5 的 Slots 臂在 P4 全段倒置占比为 {100*s[(s.arm=='FullStack-Slots')&(s.phase=='P4')&(s.name=='Alien5')].inv.iloc[0]:.3f}%。伤点红线仅反映局部阈值，不能代表整机安全。Hex12 闭合最慢，三体完整臂平均捕获都不到一次，尚无稳定多航点跟踪的证据。

![四阶段实测](figures/m8_fullstack_blind_microkernel.png)

## 认领与探索

拓扑未完全恢复的样本为 Quad8（31，7）和 Hex12（33，5）、（35，5），括号为种子和从零起算的体号。全部沿用各自认领图，未纠错或排除。每形态 5 颗种子各 12 具。150 拍盲动后，按认领图连接共根节点，在驱动图上取四个归一化拉普拉斯模式。25 次各 1.2 秒，过渡一周期，测量两周期，再用 1 秒零参考过渡。后 3 列是入选窗口的表观性能，有择优偏差。

|形态|配对|极性|含根 F1|GO mm/s|左 rad/s|右 rad/s|
|---|---:|---:|---:|---:|---:|---:|"""
    ]
    for name in names:
        lines.append(
            "|"
            + name
            + "|"
            + "|".join(f"{x:.3%}" for x in c.loc[name])
            + "|"
            + "|".join(f"{x:.4f}" for x in skills.loc[name])
            + "|"
        )
    lines.append("""
## 20 秒偏轴追踪与 P4 重访

水平航点距质心 0.85 m，按根朝向交替偏转 60–120°，捕获半径 0.22 m。各臂共享偏角流，捕获时按自身位姿换点。闭合只累加同一航点的步前步后距离差。S3 红线为全部关节均值，P4 只看反相节点。P4a 为 P4 前 2.5 秒。

|阶段|形态|臂|闭合 mm/s|捕获/体|倒置 %|红线 %|
|---|---|---|---:|---:|---:|---:|""")
    for phase in ["S3", "P4a", "P4"]:
        for x in s[s.phase == phase].itertuples():
            lines.append(
                f"|{phase}|{x.name}|{x.arm}|{x.speed:.4f}|{x.hits:.4f}|{100 * x.inv:.4f}|{100 * x.red:.4f}|"
            )
    lines.append("""
每颗种子先平均 12 具，取五个配对差。双侧 t 检验，df=4，完整臂减对照，95% 区间未校正。45 项统一 Holm 校正，严格低于 0.05 且方向正确才记胜。Working 与 Frozen 在空库下产生相同控制，两个比较高度重复。Static 继承分叉状态后停止更新。

|形态|阶段|指标|对照|差值 [95% CI]|原始 p|Holm p|胜|
|---|---|---|---|---:|---:|---:|---|""")
    for x in t.itertuples():
        k = 100 if x.metric == "red" else 1
        lines.append(
            f"|{x.name}|{x.phase}|{'红线百分点' if k == 100 else 'mm/s'}|{x.control}|{k * x.diff:.4f} [{k * x.lo:.4f}, {k * x.hi:.4f}]|{x.p:.6g}|{x.holm:.6g}|{'是' if x.win else '否'}|"
        )
    lines.append("""
## 肌肉记忆

每段 8 秒。P1 末从命令均方前半节点均匀抽一个，在 P2 和 P4 反相。四拍历史拟合局部带符号力矩响应，稳定后写入增益、衰减偏置和预测误差基线。召回保留在线可塑 W。K 只计新生槽，常态槽隐式存在。每体两次重访，按切换后首次正确激活计命中，80 ms 是四拍观测窗，动作修正从下一拍开始。

|形态|P1 → P4 末平均 K|误增|4 拍命中|10 拍命中|P3 十拍|P4 十拍|
|---|---|---|---|---|---|---|""")
    lines.extend(table)
    lines.append(f"""
## 字节和边界

M6b 原文件 74,676–74,712 B（约 74.7 kB，72.93–72.96 KiB），17,934 个 FP32 权重占 71,736 B。GO 36 B，左右各 32 B。常态增益基线 4N B，每个新增槽 12N B。按一槽计，权重净载荷加技能、基线与槽分别为 Quad8 71,964 B、Hex12 72,028 B、Alien5 71,916 B。

另计运行状态。Causal 每节点 395 个 float32，共 1,580(N+1) B，四拍动作及力矩历史 32N B，认领映射与极性 12N B，图 4(N+1)² B，谱基 16N B。未含 Python 对象、计数器、规划工作区、探索记录、环境和审计日志。100 B 仅指冻结技能库。

传感器按连杆分组，根节点可辨，电机线置换，初始反相概率逐线独立为 50%。需要零位姿态对齐、关节角和速度、局部角速度、相对姿态、接触及带符号驱动力矩代理。认领和召回都依赖该代理，无法据此推断仅靠运动学也能恢复。导航使用质心里程计、根航向和相对航点。测试覆盖三个给定几何族，开销与有效性不外推至任意机器。

审计覆盖 {a["ticks"]:,} 个控制步、{a["depth_samples"]:,} 次压入采样，初始零穿透，最大 {a["max_depth_m"] * 1000:.6f} mm。写槽前逐字节比对 {a["prewrite_pairs"]:,} 对。PyTorch 最高保留 {a["peak_reserved_B"] / 2**20:.1f} MiB，未含驱动上下文。部署 backward、grad、日志非有限值均为 0。M1 原七形态关闭抬升开环误差为 0。

复核运行 python3 -B verify.py。原始分叉轨迹在 raw/，逐种子及全部区间在 results/。审计通过只表示记录与复算一致。""")
    return "\n".join(lines) + "\n"
