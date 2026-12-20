from pathlib import Path
import hashlib, json


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check():
    for p, h in json.loads(Path("frozen.json").read_text()).items():
        assert digest(p) == h, p


if __name__ == "__main__":
    from controllers_m9 import classic, neural

    assert not Path("frozen.json").exists() and not list(Path("raw").iterdir())
    grid = json.loads(Path("dev/grid.json").read_text())
    assert len(grid) == 6
    phys = json.loads(Path("physics_check.json").read_text())
    assert all(
        v["speed"] < 0.02 and v["start"] == 0 and v["flip"] > 0.1 and v["maxmm"] < 26
        for v in phys.values()
    )
    assert all(
        json.loads(p.read_text())["depth"] < 0.026
        for p in Path("dev").glob("*_A*.json")
    )
    lock = """# M9 预注册
正式种子 101–120，split 1，每形态 k=0..3，训练仅 tiny split 0 每种六具。Dev 1,2 split 0 每种一具，按传感和家族共同选择三臂平均最小的配置，零起始行号。每臂分数为 Task1 P2 末100与P4 首50拍 MSE 等权加 0.03 倍全程倒置率。仅做联合配置搜索。Dev 发现并修正 MPC 候选广播问题后重跑。所有测试模板见过 Dev，正式实例未见。
A1 理想，A2 电流滞后一拍，偏置均匀 ±.08，读噪 .08。A2/A3 测量标准差 q=.003，dq=.04，归一 IMU=.005。A3 无电流，一拍动作队列，预测器学习实际到达动作到下一状态，训练随机动作序列首拍为零。对称边用相邻重力和及逐元积，避免额外绝对姿态。红线和壳均仅用角与法向力。传感偏置在回归中作截距消去，经典不把电流偏置当作机械偏置。神经雅可比中心差分，A2 延迟投影与电流融合。三槽在线最近邻，初始正常槽，召回只混合增益，W 不重置。并行臂共享张量布局，非槽行禁写禁读出。所有硬件故障施加于到达动作，故障时点和标签不喂控制器。Task2 中性 PD 正常四候选各200拍，按世界+x位移减0.3倍倒置率择优，重置后所有档共享。
主检验仅 Task1 每档 C5−C2 P2[300,400)，C6−C2 和 C6−C5 P4[600,650)，拍前真值关节均方，先身体再形态等权，20种子双侧配对 t，df19，95% CI，统一 Holm .05，精确双侧符号翻转。其余均探索性。Trec 为阶段起连续10拍关节均方≤.04 且正立且两伤节点未红线的首拍偏移，未达记200。红线为两伤节点拍均率，倒置 Rzz≤0，速度世界+x m/s。初始穿透零，四子步和步末采样压入严格小于26mm，接触按采样点计。失败保留全部结果，不改门。
## 网格及分数
顺序 kp kd 前馈 窗长 岭 召回率 MPC幅度 W步长。每四拍更新。
"""
    for obj in (classic, neural, grid, phys):
        lock += "\n```json\n" + json.dumps(obj, indent=2) + "\n```\n"
    lock += (
        "\n## XML 精确生成器及结构检查\n断电30秒末最大广义速率<.02，反相六拍差>.1 rad，初始零穿透。Dev XML 见 dev/。\n```python\n"
        + Path("soup_3d_m9.py").read_text()
        + "\n```\n"
    )
    Path("LOCK.md").write_text(lock)
    files = (
        "LOCK.md physics_check.json soup_3d_m9.py phys.cpp phys.so build.sh model_m9.py train_m9.py controllers_m9.py run_m9.py physics.py freeze.py".split()
        + [str(p) for p in Path("dev").glob("*") if p.is_file()]
    )
    Path("frozen.json").write_text(json.dumps({p: digest(p) for p in files}, indent=2))
