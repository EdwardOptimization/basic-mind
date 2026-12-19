from analysis import *


def table(f):
    def fmt(x):
        return f"{x:.5g}" if isinstance(x, (float, np.floating)) else str(x)

    return "\n".join(
        [
            "|" + "|".join(f.columns) + "|",
            "|" + "|".join(["---"] * len(f.columns)) + "|",
        ]
        + [
            "|" + "|".join(map(fmt, row)) + "|"
            for row in f.itertuples(index=False, name=None)
        ]
    )


def render():
    audit = json.loads(Path("results/audit.json").read_text())
    other = json.loads(Path("supplement/results/audit.json").read_text())
    d = pd.read_csv("results/summary.csv")
    c = pd.read_csv("results/contrasts.csv")
    alt = pd.read_csv("supplement/results/contrasts.csv")
    phys = json.loads(Path("physics.json").read_text())
    shifts = json.loads(Path("supplement/shifts.json").read_text())
    peak = max(json.loads(Path("results/replay.json").read_text()).values())

    def verdict(r):
        return "、".join(
            n + ("通过" if y else "未通过")
            for n, y in zip(["跨形态预测", "事前避痛", "反相自愈"], r["gates"])
        )

    def means(ph):
        f = (
            d[d.phase == ph]
            .pivot(index=["body", "model"], columns="metric", values="mean")
            .reset_index()
        )
        return table(f)

    rows = []
    for n in walk[:2]:
        h = []
        for s in seeds:
            z = load(s, n, 1)
            gain = z["trace"][:, 4, np.arange(16), z["hit"], 30]
            h.append(gain)
        h = np.concatenate(h, 1)
        mask = h[100:] < 0
        hit = mask.any(0)
        rows.append(
            [
                n,
                h[99].mean(),
                h[109].mean(),
                h[149].mean(),
                h[-1].mean(),
                int(hit.sum()),
                np.median(mask.argmax(0)[hit]) + 100 if hit.any() else "无",
            ]
        )
    alpha = table(
        pd.DataFrame(
            rows,
            columns=[
                "形态",
                "t99",
                "t109",
                "t149",
                "t199",
                "曾为负的节点数",
                "首次负值拍中位数",
            ],
        )
    )
    fx = c[c.gate == 3]
    sy = c[(c.gate == 1) & (c.metric == "n10") & (c.base != c.candidate)]
    track = c[(c.gate == 2) & (c.metric == "rate")]
    compare = sy[["body", "relative", "holm", "ok"]].copy()
    compare["复测降幅"] = alt.loc[compare.index, "relative"]
    compare["复测Holm"] = alt.loc[compare.index, "holm"]
    compare["复测达标"] = alt.loc[compare.index, "ok"]
    return f"""# M1 ｜冻结图小脑在三维身体上的迁移

**按锁定判据计算，{verdict(audit)}。** **原批次与补充复测均未通过物理验收**，详见下节。补充复测中，{verdict(other)}。代码与统计复核结果独立于科学判据。

- 四种未见形态中，十拍相对在线 RLS 的误差降幅为 {sy.relative.min():.1%} 至 {sy.relative.max():.1%}。对称模型反根最大绝对差为 {audit["maxdiff"]:.6g}。转置只检验边方向，未重建 MuJoCo 的物理根。
- PostureTrack 相对有壳 PD 的红线降幅依次为 {", ".join(f"{r.body} {r.relative:+.1%}" for r in track.itertuples())}。负值表示恶化。MSE 改善与避痛分别判断。
- 反相后末段受伤节点的八个配对比较通过 {int(fx.ok.sum())} 项，最大 Holm p 为 {fx.holm.max():.4g}。快状态包含入口增益、偏置与残差，冻结对照检验整体持续适应，无法单独归因于增益。实际电机力矩作为电流代理，带符号的反馈使反相可辨，不能外推到只有无符号电流的硬件。

![M1 主图](figures/m1_mujoco_3d_cerebellum.png)

## 物理边界与初始化复测

MuJoCo 4.0.0，自由基座与胶囊惯量，椭圆摩擦锥，仅地面接触，关闭自碰撞。50 Hz 控制由四个 5 ms 子步实现。下表为七体结构自检，列出断电 30 秒末最大广义速度、采样点最大软接触压入和单点反相最大角差。摩擦接触有微滑。采样检查无法排除子步间瞬态。

{table(pd.DataFrame([[n, *v] for n, v in phys["check"].items()], columns=["形态", "末速", "压入 m", "角差 rad"]))}

结构抽检漏掉了随机初角沿链累积的情形。正式开环有 {len(shifts)} 具蛇体初始胶囊轴线低于地面，最深压入 {1000 * max(x[3] for x in shifts):.2f} mm。保留原批次全部样本，未改 SOUP 参数。另在 supplement 按预先记录的放置修正规则重放两种长蛇开环，仅对上述身体作刚性竖直平移。其余轨迹共用，所有模型权重相同。复测属于事后敏感性分析，无法恢复首次封存的物理合格性。训练和闭环初始轴线检查无同类缺陷。两版还共同出现一次运动中压入超限，种子 32 的 Snake6 第 21 号样本在第 19 拍压入 27.03 mm，超过 26 mm 判线。未降低验收要求，verify.py 在完成数值与哈希核查后以非零状态退出。全闭环电机输入重放的最大采样压入为 {peak * 1000:.2f} mm。

{table(compare)}

## 方法与可复用范围

小身体 dev 1–2 的无壳抽搐触发率为 {phys["rate"]:.2%}。阈值、随机流与全局检验见 [LOCK.md](LOCK.md)。种子 31–35 各自仅在 Snake3、Snake4、Biped4 训练一次，零控制、奖励或 RL 训练。两个预测网络各用相同批次和更新次数。SymNorm 有 17,902 个 FP32 参数，重 {17902 / 256:.2f} KiB。独立进程加载 raw 下各个 SymNorm3D 权重，调用 train_eval_m1.read，部署时关闭梯度。训练及部署的 PyTorch 峰值保留显存为 {audit["peak"] / 2**20:.1f} MiB，不含驱动上下文。部署禁用反传，backward、autograd.grad、非有限值分别为 {audit["backward"]}、{audit["grad"]}、{audit["nonfinite"]}。

每个节点只用自身 13 维观测和动作。局部速度取连杆质心，地面法向力按节点累加。髋节点在共享躯干上两两相连，髋膝相连。DirSum 的髋边按节点顺序定向，消融同时改变边方向、归一化和几何信息。SymNorm 的六个相对旋转分量和常数通道分别聚合八维门控消息。姿态只在边上以相对量输入，开环用预测局部角速度推进。局部表示在坐标系与重力一起变换时不变，物理侧翻仍可感知。十拍评测使用已知未来动作，模型状态限幅见锁定文档。

## 开环和反根

每种身体每种子 32 条 200 拍。n1 和 n10 是单步及非重叠十拍末端 NRMSE。InDist 为三个小型组等权均值。maxdiff 先逐种子取最大再列表求均值，首段给出全局最大。

{means("open")}

{means("reverse")}

## 闭环与反相

每形态每种子 16 具配对身体。跟踪全程和反相末段分别列出。mse 为角误差平方均值，rate 为红线比例，area 为归一化超限的时间积分。受伤指标只取被反转节点的第 150–199 拍。控制每拍两轮，每轮 32 个候选，前瞻六拍，精英独立到节点。实时指逐拍因果更新，未验证墙钟硬实时期限。

{means("track")}

{means("hit")}

下表为每拍更新后受伤节点的 α，首次负值拍只统计反相后曾出现负值的节点，全部逐拍值见原始 trace 最后一列。

{alpha}

## 全部配对检验

跨五个种子配对，正差为支持假设的方向。DirSum 自身比较取反根减原向。lo、hi 为未校正双侧 95% t 区间。27 个双侧检验共同 Holm 校正，幅度门槛用均值之比。五个独立种子下尾部概率依赖 t 分布假设。详细数据见 [逐种子结果](results/per_seed.csv) 与 [补充复测](supplement/results/contrasts.csv)。

{table(c[["gate", "body", "metric", "base", "candidate", "effect", "lo", "hi", "holm", "ok"]])}

## 复核

在本目录运行 `python3 -B verify.py`。复核覆盖封存哈希、预检、预测回算、逐拍配对、冻结状态字节、报告表格与全文件清单。replay.py 可从保存的电机输入重放闭环。部署原始文件中 trace 的最后一维依次为当前状态、下一状态、指令、壳后动作、实际电机输入、目标、更新后 α。未进入 M2。
"""


if __name__ == "__main__":
    Path("REPORT.md").write_text(render())
