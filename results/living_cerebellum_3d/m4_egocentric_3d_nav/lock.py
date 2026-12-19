from soup_3d_m4 import *
import pandas as pd

out = []
for f in ["dev", "waves"]:
    x = pd.read_csv(f + ".csv")
    if f == "dev":
        x = x[(x.name != "Snake6") & (x.f == 2) & (x.steer == 1) & (x.amp == 0.65)]
    else:
        x = x[(x.f == -3) & (x.steer == -1) & (x.k == 1.3) & (x.scale == 0.05)]
    for (n, i), g in x.groupby(["name", "ice"]):
        assert len(g) == 2
        out.append(
            f"|{n}|{i}|{g.speed.mean():.4f}|{g.hits.mean():.2f}|{g.inverted.mean():.4f}|{g.peak.max():.4f}|{g.best.mean():.4f}|"
        )
Path("LOCK.md").write_text(
    """# M4 事前协议
Dev split 0，种子 1、2 各一体，10 s，±60°，距离 0.70 m，捕获 0.18 m。原生摩擦与 μ=0.10，无反相。下表为 Oracle 有界 PD 网格选例，非独立泛化估计。多足 2 Hz、幅 .65、正差速，蛇 −3 Hz、幅 .55、相位梯度 1.3、偏航比例 .05、负曲率。逐次试验见 dev.csv 和 waves.csv。另有种子 1 四体短程全栈试跑，正式版改用距离跳变识别刷新。
 
|形态|冰|趋近 mm/s|捕获数|倒置率|最大压入 mm|最近 m|
|---|---:|---:|---:|---:|---:|---:|
"""
    + "\n".join(out)
    + """
 
Quad8 对角支撑可直立追踪，按优先级选它与 Snake6。蛇仅证部分趋近。保留 M1 原几何、dt .005、四子步、椭圆锥、solref .01 1，初始负间隙抬升再加 2 mm，初始压入 0，正式五采样均 <26 mm。M1 q=1.1162607669830322。RTX 5080，分配器限 1.9 GB。仅冻结推理。
 
正式 split 504，31–35 各 12 体，八臂配对，20 s，质心平面距离，根前轴投影，±60° 交替，0.65 m，≤0.18 m 刷新。A 原生摩擦。B 每 5 s 切换，偶段全接触滑动摩擦 .10 并反转固定随机两电机，姿态、目标、快状态连续。M1 节点角、速、局部重力、局部线角速度、接触力、带符号 qfrc_actuator/2，根坐标相对旋转及直立度。槽按命令与带符号力矩识别增益符号，无法独立识别冰面。连续 36 拍存 α β 和双极性，3 拍匹配召回，W 永不入槽。Working 与禁写预期等价。初始四组合各 40 拍，按闭合、对准变化和风险评分，后续每 80 拍检查退步。L1 两轮八候选单步节点 CEM 与 PD 混合，局部重力倾斜罚随躯干偏斜增强。静止零命令。无转向臂仅将转向置零。
 
全局 30 项，五种子体均配对双侧 t、未校正 95% CI、Holm <.05 且方向正确。常差保守 p=1。A 两形态 Full 对无转向和静止，20 s 累计闭合速度、捕获数、全程最近距离三项均须显著，Quad8 根 z 轴向下拍占比 <10%。判据二 Quad8 总均 ≥20 mm/s、倒置 <10%，另检验速度高于 20、倒置低于 .10，结构性全零倒置按确定界。B 两形态 Slots 对 Working 和禁写，P4 前 125 拍及全部 250 拍速度更高、受损两节点红线比例更低均显著，最多两槽且 P3/P4 零新增。其余描述性。负结果照录。
"""
)
Path("physics_check.json").write_text(json.dumps(check()))
files = (
    list(Path().glob("*.py"))
    + [Path(x) for x in ["LOCK.md", "dev.csv", "waves.csv", "physics_check.json"]]
    + [
        checked(x)
        for x in ["soup_3d.py", "physics.json"]
        + [f"raw/{s}_SymNorm3D.pt" for s in range(31, 36)]
    ]
)
Path("frozen.json").write_text(json.dumps({str(f): sha(f) for f in files}, indent=2))
