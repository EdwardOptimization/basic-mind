from soup_3d_m2 import *

assert not Path("LOCK.md").exists()
lock = (
    Path("protocol.md").read_text()
    + """
## Dev Oracle 预检
每形态 2×4 具。链以平滑谱相位驱动俯仰与偏航，高度数节点由自身与邻近末端的垂速差和重力变化估算抬升符号，和低度数节点相差约四分之一周期。前期 dev/test 为旧版探索记录（早期 dev 使用公共节流，test 逐节点硬件壳，均未加世界系补充观测），不计正式结果。pilot 使用交替相位，sync 改为同步。low 将乱动缩至 ±0.12，reg 对垂直速度差做多元回归并取同步幅度系数 0.65。链的高度数模式为零，low 与 reg 在链上相同。下表为选用版本后 7 s 速度、全程均速、最大采样深度。

|形态|记录|后半 mm/s|全程 mm/s|mm|
|---|---|---:|---:|---:|
"""
)
files = [
    "physics_check.json",
    "soup_3d_m2.py",
    "l1.py",
    "run_m2.py",
    "claiming_3d.py",
    "symcortex_3d.py",
    "LOCK.md",
]
for name in names:
    tag = "pace" if name in names[-2:] else "low"
    paths = [f"{tag}{i}_{name}.npz" for i in (1, 2)]
    files += paths
    ds = [np.load(f) for f in paths]
    x = np.concatenate([d["X"][:, 0] for d in ds], 1)
    lock += f"|{name}|{tag}|{(x[-1] - x[350]).mean() / 7:.4f}|{(x[-1] - x[0]).mean() / 14:.4f}|{max(d['depth'].max() for d in ds) * 1000:.4f}|\n"
for f in ["physics.json", "soup_3d.py"] + [
    f"raw/{i}_SymNorm3D.pt" for i in [1, *range(31, 36)]
]:
    checked(f)
    files.append("../" + M.name + "/" + f)
Path("LOCK.md").write_text(lock)
Path("frozen.json").write_text(json.dumps({k: sha(k) for k in files}, indent=2))
