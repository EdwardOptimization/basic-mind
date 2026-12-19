from soup_3d_m6b import *
import datetime

assert not list(Path("raw").rglob("*.pt")) and not Path("LOCK.md").exists()
text = (
    """# M6b 预注册
本地封存时间 """
    + datetime.datetime.now().isoformat()
    + """
仅 Dev 1、2 split 0。每形态每种子 4 具，600 拍。下表为两种子合并均速 mm/s、倒置比例与最大采样压入 mm。开环明细见 open.log。两种视界共用 2×48 条 4 结点分段线性样条，H=1 只计首拍。选择 20 拍的依据为 Snake6 平均正向且三种多足机平均倒置分别低于 15%，压入低于 26 mm。只作开发筛查，无显著性结论。保留原提议门槛，避免按 Dev 收益降低标准。

"""
)
for name in ["Snake6", "Quad8", "Hex12", "Alien5"]:
    for h in [1, 20]:
        data = [np.load(f"dev/{seed}_{name}_A_0_{h}.npz") for seed in (1, 2)]
        v = np.mean(
            [
                (1.2 - np.linalg.norm(d["target"] - d["xy"][-1], axis=-1)) * 1000 / 12
                for d in data
            ]
        )
        inv = np.mean([d["root"][..., 2, 2] <= 0 for d in data])
        depth = max(d["depth"].max() for d in data) * 1000
        text += f"- {name} H={h} {v:.6f} {inv:.6f} {depth:.6f}\n"
        assert depth < 26 and (h == 1 or (v > 0 if name == "Snake6" else inv < 0.15))
text += """
## 正式设计
31–35 各自独立训练，仅 Snake3/4、Biped4 各 32×200 拍，半数五拍阶跃、半数五拍结点线性插值。单步 400 次再六步 800 次，每阶段每体另有 4 次预热更新。FP32 17934 参数。节点 0 动作和关节通道为零，按真实父子关系接边。沿用 M1 连杆传感器和阈值，含带符号力矩代理。躯干速度在质心测量并投影至躯干本体系。规划只奖励躯干速度，目标距离按 M6 整机质心。H20，50 Hz，2×48，K4，噪声 .32/.16，限幅 .52。权重与所有更新以哈希源码为准。

split 6，每体每种子 12 具配对，同方向 ±60° 距离 1.2 m。A 四臂全程 12 s。B 两体两伤各三臂，前 6 s Full 命令 RMS 上半部随机一关节，反相或阻尼×15 出力×.05。末段 10–14 s。倒置为 Rzz≤0。开环另取 12 具，40–180 拍每隔 10 拍起报，RLS 只用此前数据，冻结网络无快态，局部躯干速度 NRMSE 为误差 L2 除真值 L2。
 
每个种子先等身体平均。全局 36 个双侧配对 t，df=4，未校正 95% CI，Holm p<.05 且方向正确。含开环 10/20 各四项、A 速度 12 项、B 速度和受伤红线 16 项。无排除、无追加、无正式调参。
0 要求十步 4/4 胜 RLS，反根零差，冻结 ≤80 KiB。
1 要求四体均速各正，至少三体同时胜随机与静立、两体胜 RLS。
2 要求至少三体均速 ≥15 mm/s 且除蛇外每体倒置 <15%。
3 要求反相两体红线各胜两对照且至少一体速度胜一对照。麻痹完整报告。
初始零穿透，全程采样压入严格小于 26 mm。任何物理门失败均不放宽。
"""
print(text)
Path("LOCK.md").write_text(text)
files = (
    [
        "LOCK.md",
        "physics_check.json",
        "dev.log",
        "open.log",
        "train_m6b.py",
        "openloop.py",
        "model_root_3d.py",
        "soup_3d_m6b.py",
        "planner_mppi.py",
        "run_m6b.py",
        "analysis.py",
        "replay.py",
        "seal.py",
        "formal.sh",
    ]
    + list(Path("dev").rglob("*.npz"))
    + list(Path("dev").glob("*.pt"))
)
Path("frozen.json").write_text(json.dumps({str(f): sha(f) for f in files}, indent=2))
