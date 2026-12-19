from analysis import *
from dev import grid
from diagnostic import split_axes


def render(out, audit):
    data = out["detail"].copy()
    data["id"] = data.arm.str.split("-").str[0]
    data["kind"] = data.arm.str.split("-").str[1]
    j = data.groupby("id").speed.min().idxmax()
    end = data[data.kind == "Causal"]
    s = end.groupby(["id", "n"]).speed.mean().unstack()
    assert (s.min(axis=1) < 20).all()
    cfg = grid[int(j[1:])]
    lines = [
        "# B5 ｜ 双向探针能否让盲体发现步态？",
        "",
        "**Dev 未达标，正式套件未开封。** 端点臂在 N=3 的跨种子最佳后半程均速为 %.2f mm/s，N=4 为 %.2f mm/s。这两个上限允许各尺寸分别选参。九组复测中端点臂跨尺寸和种子的最高总均速为 %.2f mm/s。"
        % (s[3].max(), s[4].max(), end.groupby("id").speed.mean().max()),
        "",
        "![Dev](figures/b5_zero_prior_blind_loco.png)",
        "",
        "## 哪一环未过线",
        "",
        f"图中 {j} 按八格中最低均速最大选作展示，参数依次为幅值、角频率、相位绝对值、岭系数、好奇心权重、安全惩罚和安全率，取值为 {cfg}。图 B–D 等权合并四格。端点由随机传感器顺序打破平局，正相位比例无法直接解释为正确率。",
        "",
        "|种子|N|臂|后半程 mm/s|95% CI|12 秒净位移 mm|红线率|无向 F1|有向 F1|",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in data[data.id == j].itertuples():
        lines.append(
            f"|{r.seed}|{r.n}|{r.kind}|{r.speed:.2f}|[{r.lower:.2f}, {2 * r.speed - r.lower:.2f}]|{r.net:.2f}|{r.red:.2%}|{r.undir:.2%}|{r.directed:.2%}|"
        )
    lines += [
        "",
        "## 全部复测配置",
        "",
        "|配置|参数|Oracle N3|Oracle N4|End N3|End N4|最小净位移 mm|",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for i, g in enumerate(grid):
        sub = data[data.id == f"g{i}"]
        means = sub.groupby(["kind", "n"]).speed.mean()
        lines.append(
            f"|g{i}|{g}|"
            + "".join(
                f"{means[l, n]:.2f}|" for l in ["Oracle", "Causal"] for n in [3, 4]
            )
            + f"{sub.net.min():.2f}|"
        )
    lines += [
        "",
        "## 证据边界",
        "",
        "每格区间依据 24 具身体，未校正择优，不能代替五种子正式推断。前两秒强制反向，随后才由模型选择。对称搜索没有保证选中能使身体前进的波。即使无向骨架正确，反根也会改变冻结 Graph-NoZ 的有向消息传递。现有 Dev 没有隔离这一因素，无法归因于定根、配对极性或 L2 中的任何单项。",
        "",
        "正式三项判据均未检验。没有运行长链、异形树、反相伤或冻结反事实。结果表仅含 Dev，contrasts 为各格区间下限与门槛之差。最初六轮扫描的原始轨迹保存在 d1–d6，复测在 dev。见 [方案及校准记录](LOCK.md)。",
        "",
        f"无伤 B1 开环最大误差 {audit['open_loop_max']}。已校验五份正式权重的文件哈希，Dev 只加载开发权重。{audit['batches']} 批记录中非有限值和反传调用均为零，CUDA 峰值保留 {audit['peak_reserved_bytes'] / 2**20:.1f} MiB。复核从干预通道重算端点树，四个复测批另做首拍特权行替换及 L2 对照。复核没有重跑完整物理轨迹。",
    ]
    lines += [
        "",
        "## 同一具身体上的差距",
        "",
        "仅对展示配置 g0 作事后分组。反向指整条链的无向边完全正确、所有箭头反向。即使这一组，端点臂也落后于相同身体的 Oracle。符号搜索没有完全补偿反根。错边组的差距也很大。分组由认领结果决定，无法据此估算单独改变根的因果效应。",
        "",
        "|N|图关系|身体数|Oracle mm/s|End mm/s|",
        "|---|---|---:|---:|---:|",
    ]
    for r in split_axes().itertuples():
        lines.append(f"|{r.n}|{r.group}|{r.count}|{r.oracle:.2f}|{r.end:.2f}|")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    Path("REPORT.md").write_text(
        render(tables(), json.loads(Path("results/audit.json").read_text()))
    )
