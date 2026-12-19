from analysis import *


def render():
    sm = pd.read_csv("results/summary.csv")
    op = pd.read_csv("results/open_loop.csv")
    ct = pd.read_csv("results/contrasts.csv")
    audit = json.loads(Path("results/audit.json").read_text())
    a = sm[(sm.arm == arms[0]) & (sm.test == "A")].set_index("machine").loc[names]

    def wins(test, metric):
        return ct[(ct.test == test) & (ct.metric == metric)].pivot(
            index="machine", columns="control", values="win"
        )

    v = wins("A", "speed")
    nr = int(wins("NRMSE10", "error").values.sum())
    both = int(v[arms[2:4]].all(axis=1).sum())
    rls = int(v[arms[1]].sum())
    pos = int((a.speed > 0).sum())
    fast = int((a.speed >= 15).sum())
    upright = int((a.inverted.iloc[1:] < 0.15).sum())
    redcount = int(wins("flip", "red").values.sum())
    faster = int(wins("flip", "speed").any(axis=1).sum())
    tests = [
        nr == 4,
        pos == 4 and both >= 3 and rls >= 2,
        fast >= 3 and upright == 3,
        redcount == 4 and faster >= 1,
    ]

    def verdict(i):
        return "通过" if tests[i] else "未通过"

    def table(df):
        return df.to_markdown(index=False, floatfmt=".6g")

    elapsed = int(Path("end.time").read_text()) - int(Path("start.time").read_text())
    p = op.groupby(["machine", "h"])[["root", "rls"]].mean().reset_index()
    old = pd.read_csv("../m6_imagined_action_emergence/results/summary.csv")
    ref = (
        old[(old.test == "A") & (old.arm == "Imagined-MPPI-Full")]
        .set_index("machine")
        .loc[names]
    )
    compare = pd.DataFrame(
        dict(
            M6=ref.speed,
            M6b=a.speed,
            M6_inv_pct=100 * ref.inverted,
            M6b_inv_pct=100 * a.inverted,
        )
    ).reset_index()
    return f"""# M6b ｜ 躯干质心预测与零波形动作

正式种子 31–35 共通过 {sum(tests)}/4 项。Snake6 全程闭合均速 {a.speed.iloc[0]:+.6f} mm/s。多足机倒置与推进分别判定，M6 仅作历史参照。

|判据|裁决|证据|
|---|---|---|
|0 长程预测|{verdict(0)}|十步显著胜 RLS {nr}/4，反根差 0，17,934 个 FP32 参数|
|1 跨体动作|{verdict(1)}|正向 {pos}/4，同时胜随机和静立 {both}/4，胜 RLS {rls}/4|
|2 直立与推进|{verdict(2)}|≥15 mm/s 有 {fast}/4，多足机倒置 <15% 有 {upright}/3|
|3 伤后重规划|{verdict(3)}|反相红线显著下降 {redcount}/4 对，速度至少胜一对照 {faster}/2 体|

四体倒置都比 M6 少，但 Hex12 速度也下降，Quad8 甚至低于静立。Snake6 从负转正只描述样本均值，尚无显著导航优势。10 步仅 Snake6 显著优于 RLS，20 步另有 Alien5。多足机两个时距均未胜过零速度预测，长程漂移仍是限制。

反相后，Quad8 只显著胜 Frozen 的红线率，Alien5 只显著胜 Static。两体末段都远离目标。麻痹下所有速度、红线比较均未显著胜出，Alien5 红线率还高于 Frozen。不能把部分保护效果解读为恢复行走。

## 预测与导航

{table(p)}

NRMSE 按躯干局部三维速度误差总范数除以真值总范数，1 对应全零预测。即使低于 RLS，超过 1 仍表明绝对误差大。每种子每体另取 12 具随机激励，每具 15 个预测起点，仅 RLS 在起点前在线更新。

{table(compare)}

速度为整机质心到固定目标距离的净减少量除时长，单位 mm/s。倒置按躯干 Rzz≤0 计。静立也可能因落地与被动松弛获得正分。节点 0 的局部速度由 MuJoCo 躯干质心世界速度投影得到，规划不再奖励肢体均速。躯干仍可相对整机质心摆动，网络没有显式动量约束。图结构、训练、动作幅度、采样与惩罚同时改变，无法分离各因素的因果贡献。Dev 两种视界详见 LOCK.md。

## 全臂均值与创伤

{table(sm[["test", "machine", "arm", "speed", "red", "inverted", "peak_mm"]])}

A 为 12 s 全程，红线统计全部驱动节点。flip 反相与 lock 麻痹均在 6 s 施加，表中速度、受伤节点红线和倒置取 10–14 s，比例为 0–1，压入取全程最大值。受伤节点从 Full 伤前命令 RMS 上半区抽取。只有 Full 和 Frozen 伤前字节一致，Static 从开始不更新。观测含带符号力矩代理，不能外推为无力矩感知。红线下降也可能来自减小动作，需结合速度判断。

## 配对检验

每体每种子先平均 12 具，五个独立种子双侧配对 t，df=4。差值为 Full（开环为冻结网络）减对照，lo、hi 为未校正 95% CI。全局 36 项 Holm，速度正差、误差及红线负差且校正 p<0.05 才记胜。表格按六位有效数字展示，原值见 CSV。

{table(ct)}

## 可复核范围

训练仅 Snake3、Snake4、Biped4 被动激励，单步预热后六步自回归，部署冻结。20 拍、4 结点、两轮各 48 条样条。正式训练、开环及闭环墙钟 {elapsed} s，闭环分项合计 {audit["seconds"]:.2f} s。闭环峰值分配器保留 {audit["peak_reserved"]} B，上限 1.9×10⁹ B。初始压入 0，闭环 1,680 条共 1,080,000 拍均回放，五次采样最大压入 {audit["max_depth_mm"]:.6f} mm。开环最大 {audit["open_peak_mm"]:.6f} mm，训练最大 {max(audit["training_peaks_mm"]):.6f} mm。正式墙钟超出约 25 分钟的预估上沿。采样不能约束采样点之间的瞬时值。SE(2) 与边转置测试最大差均为 0。部署禁反传，有限性、冻结和回放检查见 results/audit.json。

![M6b](figures/m6b_root_imagined_emergence.png)
"""


if __name__ == "__main__":
    Path("REPORT.md").write_text(render())
