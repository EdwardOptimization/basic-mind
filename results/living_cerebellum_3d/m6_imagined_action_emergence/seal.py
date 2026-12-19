from run_m6 import *


def table(folder):
    rows = [
        "|形态|H|闭合 mm/s|朝向误差改善 °|直立 %|最大压入 mm|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in names:
        for h in (1, H):
            vals = []
            for seed in (1, 2):
                d = np.load(f"{folder}/{seed}_{name}_A_0_{h}.npz")
                target = d["target"]
                init = np.array(
                    [
                        Body(name, seed, 0, k).d.subtree_com[1, :2].copy()
                        for k in range(2)
                    ]
                )

                def angle(x):
                    return np.arctan2(x[:, 1], x[:, 0])

                delta = target - d["xy"][-1]
                err = angle(delta) - angle(d["root"][-1, :, :2, 0])
                vals.append(
                    [
                        (1.2 - np.linalg.norm(delta, axis=1).mean()) * 1000 / 12,
                        np.rad2deg(
                            abs(angle(target - init))
                            - abs((err + np.pi) % (2 * np.pi) - np.pi)
                        ).mean(),
                        100 * (d["root"][..., 2, 2] > 0).mean(),
                        d["depth"].max() * 1000,
                    ]
                )
            rows.append(
                "|"
                + name
                + "|"
                + str(h)
                + "|"
                + "".join(
                    f"{v:.4f}|"
                    for v in [*np.mean(vals, 0)[:3], max(np.array(vals)[:, 3])]
                )
            )
    return "\n".join(rows)


if __name__ == "__main__":
    assert not list(Path("raw").glob("*")) and not Path("frozen.json").exists()
    Path("LOCK.md").write_text(
        """# M6 预注册
正式 31–35，各形态每种子 split 6 的 12 具身体，M1 同号权重，力矩通道 12 有符号，不能外推到无力矩传感器。Dev 两种子各两具 split 0，共用唯一 Dev 权重 1。初试如下。
 
"""
        + table("pilot")
        + """

最终校准如下。H=1 共用样条和热启动，只计首步。朝向改善为初末绝对目标方位误差之差。多步必要性由实测判断，不以 Dev 胜出为开跑条件。
 
"""
        + table("dev")
        + """

第二套四体平均闭合更高，选第二套。多步仅在 Quad8 和 Hex12 快于单步，未证普遍必要。采用 12 拍、4 线性节点、24 样本、一轮 MPPI。以节点均速近似质心速度，连杆倾角代理躯干倾角。真实评估用 subtree_com 与躯干 z。参数见封存源码。Dev 速度低且分散，保留建议下限 15 mm/s，不随低值下调。A 固定 1.2 m 均匀 ±60°，12 s 净闭合除时间。B 同目标 14 s，在 6 s 从 Full 前段 RMS 上半区均匀选一个关节，反转 gear 或阻尼乘 15 且 gear 乘 .05。Full 和 Frozen 伤前一致，Static 从零时刻停更。末 10–14 s 速度与伤点红线率。红线用 M1 q，倒置为躯干 z≤0。
每种子先平均身体。A 12 个速度差与 B 16 个速度及红线差共 28 个双侧配对 t，df=4，95% 边际区间，全局 Holm <.05 且方向正确，恒零差 p=1。判据一四体均胜随机与静立，至少三体胜 RLS。判据二 Alien5 及至少另两体均速 ≥15，Quad8、Hex12、Alien5 倒置各 <15%。判据三两体反相全胜两个对照的两指标，锁死全报。无删样，无正式调参。
 
## Alien5
三根肢体分别 2、2、1 关节，根关节互连。精确随机生成器见 soup_3d_m6.py。以下是自检实例 seed 1 split 0 k 200。
 
```xml
"""
        + check()["xml"]
        + "\n```\n"
    )
    files = [
        "LOCK.md",
        "physics_check.json",
        "planner_mppi.py",
        "run_m6.py",
        "soup_3d_m6.py",
        *Path("pilot").glob("*"),
        *Path("dev").glob("*.npz"),
        *[checked(f"raw/{i}_SymNorm3D.pt") for i in [1, *range(31, 36)]],
        checked("physics.json"),
        checked("dev.json"),
    ]
    Path("frozen.json").write_text(
        json.dumps({str(p): sha(p) for p in files}, indent=2)
    )
