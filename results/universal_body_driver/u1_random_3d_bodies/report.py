from run_u1 import jobs, Path, np, json
import pandas as pd


def render():
    d = pd.read_csv("results/randmorph_24.csv")
    table = pd.read_csv("results/summary.csv")
    c = pd.read_csv("results/contrasts.csv")
    m = json.load(open("results/latency_memory.json"))
    p = json.load(open("physics_check.json"))
    a = table.set_index(["group", "arm"])
    ctr = c[c.group == "Rand"].reset_index(drop=True)
    f = a.loc["Rand", "full"]
    b = a.loc["B", "full"]
    z = [
        np.load("raw/" + k + str(s) + ".npz")["learn"][[149, -1], 5] for k, s, _ in jobs
    ]
    falls = np.array(z) < 0.15
    passed = (
        f.matched >= 0.95 * f.motors and f.signed >= 0.90 * f.motors,
        f.speed >= 30
        and f.one >= 0.6
        and all(ctr.holm[:3] < 0.01)
        and all(ctr.delta[:3] > 0),
        a.loc["Rand", "right"].success >= 0.5
        and all(ctr.exact[3:5] < 0.05)
        and all(ctr.delta[3:5] > 0),
        ctr.delta[5] > 0 and ctr.delta[6] < 0 and all(ctr.holm[5:7] < 0.05),
    )
    assert list(passed) == [True, True, False, True]

    def stamps(x):
        return "、".join(map(str, x.seed))

    r = f"""# U1 ｜ 能认线、能追点，摔倒后大多爬不起来

**四项过三项，整套未通过。** 24 台随机机上，配线和初始极性全部认对。Full 平均闭合 {f.speed:.2f} mm/s，{round(f.one * 24)}/24 抓到至少一枚，{round(f.two * 24)}/24 连抓两枚以上，总计 {int(f.hits)} 枚。反相叠加弱化时，在线辨识改善了速度和伤点安全。强制翻身未达标，断腿重搜也没有显示优势。尤其要警惕参考组，36 台合计仅 {int(b.hits)} 枚，不能据此声称已经能驾驭任意机器。

![八台结构投影和真实轨迹、全组分布与故障曲线](figures/u1_universal_driver.png)

## 先看失败发生在哪里

- **随机组**。认领末拍 {falls[:24, 0].sum()} 台倒置，探索末拍 {falls[:24, 1].sum()} 台倒置。零捕获机器为 {stamps(d[d.hits == 0])}。其中 {stamps(d[(d.hits == 0) & (d.down > 0.5)])} 在追点时超过一半时间朝下。两肢的 {stamps(d[d.legs == "2-2"])} 一枚也没抓到。1017 能在单独翻身考场成功，连续导航依旧失败。这里的共现不能证明几何上绝对走不动。
- **参考组**。认领末拍倒置 {falls[24:, 0].sum()}/36，探索末拍 {falls[24:, 1].sum()}/36。当前 42 试连续进行，探索只惩罚失稳，没有中途暂停翻身。进入导航时很多机器已在背上，脉冲也多半救不回来。倒置时机头投影可能不稳定。参考机沿用历史拓扑与关节参数范围，接触刚度、步长、抽样和评测有变化，不作跨轮配对推断。
- **断腿**。伤后仅观察 12 秒，停滞检查需 3 秒，重搜本身要 12 秒。若伤后才开始积累停滞证据，窗口主要测到搜索代价，无法判断最终新冠军是否更好。old 伤前也允许重搜，已启动的搜索不取消。4b 的零增益只适用于这个窗口。

## 四项原始成绩

配对 / 配对且极性正确分别为随机组 {int(f.matched)}/{int(f.motors)}、{int(f.signed)}/{int(f.motors)}，参考组 {int(b.matched)}/{int(b.motors)}、{int(b.signed)}/{int(b.motors)}。逐机均值均为 100%。反相按每线独立抛硬币，实际 258/468。未纠错。主组与 B 分开计算，所有判据见 [冻结方案](LOCK.md)。

速度单位 mm/s。倒置取 Rzz < 0.15。伤后数据仅取第 6–18 秒。红线为伤点绝对角度超过 1.04 rad 的时间比例。翻正要求 Rzz > 0.5 连续 1 秒，时间只平均成功者，含确认时间。

组 | 控制 | 速度 | 总枚 | ≥1 | ≥2 | 倒置 | 红线
---|---|---:|---:|---:|---:|---:|---:
"""
    for x in table.itertuples():
        if x.arm in ("right", "resume", "passive") or (
            x.group not in ("Rand", "B") and x.arm != "full"
        ):
            continue
        red = "—" if pd.isna(x.red) else f"{x.red:.2%}"
        r += f"{x.group}|{x.arm}|{x.speed:.2f}|{x.hits:.0f}|{x.one:.1%}|{x.two:.1%}|{x.down:.1%}|{red}\n"
    r += """
full、go、random、stand 分别为全驱动、只走、平滑随机参考、零姿态 PD。flip / frozen 比较复合伤时在线与冻结辨识，lock / old 比较锁关节时是否允许新重搜。锁定按 15 倍阻尼和 0.05 倍出力模拟。两故障均选伤前累计绝对角速度最大的关节。随机参考也经过同一 PD 和保护层。Go 保留翻身，关闭转向与重搜。因此导航差异是整套策略的差异。

组 | 强制翻倒对照 | 成功 | 比例 | 成功平均秒
---|---|---:|---:|---:
"""
    for x in table.itertuples():
        if x.arm not in ("right", "resume", "passive") or x.group not in ("Rand", "B"):
            continue
        stamp = "—" if pd.isna(x.time) else f"{x.time:.2f}"
        r += f"{x.group}|{x.arm}|{round(x.success * x.n)}/{x.n}|{x.success:.2%}|{stamp}\n"
    r += """
right 调用主动翻身，resume 继续导航，passive 完全断电。仰面落地时固定朝向 0.75 秒，速度清零后释放。

### 随机组配对差值

每机一票，n=24，df=23。区间为未校正双侧配对 t 的 95% CI。比例差用 0–1 表示。导航三项和复合故障两项分别做 Holm。翻身以精确 McNemar 为准，W 为双侧 Wilcoxon p。其余均为描述性比较。

实验减对照 | 指标 | 差值 [95% CI] | t 检验 p | W | Holm 或精确 p
---|---|---:|---:|---:|---:
"""
    for x in ctr.itertuples():
        pval = x.exact if x.arm == "right" else x.holm
        tail = "—" if pd.isna(pval) else f"{pval:.4g}"
        r += f"{x.arm} − {x.control}|{x.metric}|{x.delta:.4f} [{x.lo:.4f}, {x.hi:.4f}]|{x.p:.4g}|{x.w:.4g}|{tail}\n"
    r += """
### 24 台完整成绩单

各肢节数按生成顺序。4a 和 4b 为全驱动伤后速度。每台完整对照在 [逐机 CSV](results/randmorph_24.csv)，参考组和全部配对统计见 [汇总](results/summary.csv) 与 [差值](results/contrasts.csv)。

种子 | 各肢节数 | N | 速度 | 枚 | 倒置 | 翻正秒 | 4a | 4b
---|---|---:|---:|---:|---:|---:|---:|---:
"""
    for x in d.itertuples():
        t = "失败" if pd.isna(x.right_time) else f"{x.right_time:.2f}"
        r += f"{x.seed}|{x.legs}|{x.N}|{x.speed:.1f}|{x.hits:.0f}|{x.down:.1%}|{t}|{x.flip_speed:.1f}|{x.lock_speed:.1f}\n"
    r += f"""
## 怎样接新机器

只要 [driver.py](driver.py)、NumPy 和 SciPy。每路对应一根可双向驱动的铰链，命令归一到 ±1，编码器与电机数量相等，零位、尺度、限位和动力范围需与本测试相容。实机未验证，角度保护不能保证任意未知机器安全。

```python
from driver import Driver
driver = Driver(n)
# 每 20 ms 调一次。首拍局部位移全零。数组使用 float64。
u = driver.step(q, dq, upright_cos, (dx, dy, dyaw), (bearing, distance))
```

q、dq 为 rad 和 rad/s，upright_cos 为躯干竖轴与世界竖轴的点积。位移以前一拍机头投影为前向，左为正，单位 m、rad。目标在当前机体坐标给出。输出直接按电机端口发送。第 1–150 拍配线，第 151–2670 拍探索，下一拍自动导航。finish_learning 仅用于评测分叉时先消耗最后一拍测量。发现和重搜期间需允许自由活动。

- 盲认领用平衡双拍激励、逐关节速度差回归和匈牙利匹配。编码器响应历史按字典序排列，随后在此顺序上生成随机协同。完全相同、无法区分的响应不具备唯一认领保证。端口重命名时将 streams 同步重排。
- C2 采用 20 拍窗，每 4 拍拟合，激励不足时保留估计，限幅补偿 PD。这里重新实现了运动学原理，未搬用 M9 的内存与耗时数字。
- 20 次广搜含时间反演，16 次局部精炼，6 次复测。每试过渡 10 拍，再测两个 25 拍周期。三个槽共享候选，复测时本槽取两次较低分，其他槽仍能接纳该动作。自然行进角用于选转向，参考经低通。倒置持续半秒后尝试带记忆的非对称摆动。停滞触发重搜可能在无故障时发生，不能当作故障确诊。

## 开销与审计

本机 16 进程 CPU 正式运行约 9.45 秒。60 台全程控制调用平均 {m["formal_mean_ms"]:.4f} ms，最慢单机 P99 为 {m["worst_machine_p99_ms"]:.4f} ms，最大 {m["formal_max_ms"]:.4f} ms。**没有达到每拍严格小于 1 ms 的保证**。包含认领求解和调度干扰，不含物理。raw 元数据的 ms 数组实际为纳秒，已在 latency.py 换算。

代表机 | 认领末 KiB | 导航末 KiB | 其中 C2 KiB | 追踪分配峰值 KiB | 导航 P99 ms
---|---:|---:|---:|---:|---:
"""
    for k, v in m["profiles"].items():
        r += f"{k}|{v['resident_KiB']['149']:.1f}|{v['resident_KiB']['4169']:.1f}|{v['base_KiB']:.1f}|{v['traced_peak_KiB']:.1f}|{v['nav_ms'][2]:.4f}\n"
    r += f"""
常驻估计递归计入 Python 对象、数组和随机状态。tracemalloc 峰值含回放输入复制和临时分配。两者均不含解释器、共享库、仿真器或未被追踪的原生工作区，不能当作进程 RSS。

- 全部初始穿透为 0，{sum(x["steps"] for x in p.values()):,} 个物理步地面最大压入 {max(x["peak_mm"] for x in p.values()):.4f} mm。60 台均开启碰撞。非地面自接触 {sum(x["self"] for x in p.values()):,} 点步，其中纯肢体 {sum(x["limb"] for x in p.values()):,} 点步。**以下机器纯肢体计数为零**，{", ".join(k for k, x in p.items() if not x["limb"])}。全套确实发生碰撞，未实现每台都有事件。逐机见 [物理检查](physics_check.json)。
- 独立脚本在 60 台认领、探索和导航共 250,200 拍联合施加端口置换、编码器置换、力矩字段噪声、世界旋转平移，比较逆映射后命令字节。检验范围是局部传感接口和实测轨迹，未声称世界变换后重新积分的浮点物理逐位相同。每类首台另用 Python 逐物理步回放全部分支。伤前 120 对前缀一致，无反传、梯度与非有限值。
- 原始 npz 各行依次为世界 x,y,yaw、目标 x,y、Rzz、局部 dx,dy,dyaw、方位、距离、闭合量、捕获标志和 q,dq,u 三段。末态另存。复核从本目录运行 `python3 -B verify.py`。哈希覆盖代码、原始文件、表、报告与图。不要重跑正式入口。
"""
    return r


if __name__ == "__main__":
    Path("REPORT.md").write_text(render())
