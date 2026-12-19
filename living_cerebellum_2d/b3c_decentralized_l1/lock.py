from run_b3c import *

dev = json.load(open("dev.json"))
chosen = dev["chosen"]
assert (
    chosen
    == dev["grid"][np.array(dev["rows"])[:, 0].reshape(8, 2, 4).mean((0, 1)).argmax()]
)
old = Path("../b3b_isomorphic_l2")
src = json.load(open(old / "frozen.json"))
pins = {
    p: h
    for p, h in src["sha"].items()
    if p.startswith("../") or p in ["soup_step.py", "models.py", "guard.py"]
}
assert all(sha(p) == h for p, h in pins.items())
assert sha("soup_step.py") == sha(old / "soup_step.py")
assert not list(Path("raw").iterdir())
with open("LOCK.md", "x") as f:
    f.write(f"""# B3c 正式运行前协议

仅 dev 1、2，各 N3、4，每种无伤及 train 各 12 身，600 拍。dev.json 按种子、N、流顺序，行内为后半速度 m/s、红线、全程人均中断、最低平均门。前四列原盒，后四列对称盒。同噪声一次联合四选一，两盒八格后半速度等权最大，平局取首。γ、σ1、σ2、E、β 锁为 {chosen}。T=600 以配对复用 B3b 全流。

B1 原物理及冻结 NoZ。沿用 B2b Causal-Only。每拍 Global 1×64，Decent 2×32，均 H6、双端噪声线性插值，取中心与零动作保底。局部以末次执行前的指令平铺为初均值，逐节点按自身累计损失加 γ 倍无向物理邻居平均累计损失排序，将精英整段的逐步均值传入第二轮，执行首步。全局沿用前六。两者预测均仍有图传播。原 L2 参数 {base}，顺序为窗长、风险权、动作权、安全率、障碍、好奇、岭、痛觉、惊奇。初值与盒半宽 (1,16,2,0) ± (.25,2,.4,.1)。PD、Babble 同 B3b。NoZ 无中断。冻结从 300 拍开始，执行时钟及滚动规划继续。

对称组初值和半宽 (.75,13,0,0) ± (.55,7,π,.25)，慢窗共享 128 个均匀候选，固定驻波始终使用初值，仍保留门控。正式 31–35，每格 24 身，世界 930000+1000×seed+20×套序号+N，套序从零 {suites}。伤在 300 拍动作前施加。无伤 300–599、创伤 420–599。先身拍均值，再尺寸等权。统计单位为种子，双侧配对 t、逐项 95% CI，下列 16 项共同 Holm，方向正确且校正 p<.05，逐组全过才成立。

* Scale、Topo 各要求 Decent-Full 速度超过零、Global-Full、Babble+Reflex，全身红线低于 .6 倍 L2+PureReflex。
* PolarityFlip 要求 Decent-Full 速度超过 Decent-Frozen 和 Decent-NoZ-MPC。另以原 L2 安全率 {base[3]} 为末段平均红线低位上限。JointLock 描述性。
* InDist、Scale 各要求 Decent-ZeroPrior 速度超过零、Decent-FixedStanding、Global-ZeroPrior。Topo 描述性。相差符号与位移另报。
""")
paths = [
    "LOCK.md",
    "dev.json",
    "dev.py",
    "lock.py",
    "run_b3c.py",
    "controllers.py",
    "cortex_l2.py",
    str(old / "frozen.json"),
]
pins.update({p: sha(p) for p in paths})
with open("frozen.json", "x") as f:
    json.dump(
        dict(
            chosen=chosen,
            base=base,
            suites=suites,
            sha=pins,
            T=600,
            B=B,
            H=H,
            K=K,
            clean=names(False),
            injured=names(True),
        ),
        f,
        indent=2,
    )
