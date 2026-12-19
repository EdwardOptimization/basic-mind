from run_b2b import *

assert not Path("frozen.json").exists()
old = json.load(open(B2 / "frozen.json"))
files = {p: h for p, h in old["sha"].items() if p.startswith("../")}
for p in ("soup_step.py", "models.py", "controllers.py", "run_b2.py"):
    files[str(B2 / p)] = old["sha"][p]
for p in ("soup_step.py", "models.py"):
    assert sha(p) == old["sha"][p]
dev = json.load(open("dev.json"))
params = dev["best"]
Path("LOCK.md").write_text(f"""# B2b · 正式开封前锁定
开发集仅 1、2 各 8 身 N=3，160 拍，无伤和 train 各一流。16 组同噪声，按 MSE + 0.1 红线率 + 0.05 平均绝对增益偏移 + 负增益率最小选择。依次为基础与峰值步长、试探标准差、差分步长、排除接触力标志，选中 {params}。见 dev.json。投影正则 0.001，NLMS 正则 0.01。W 学正交余差及红线 logit。试探用上拍调质乘独立标准正态，首拍为零。冻结臂 120 拍起不写且停探。
B2 同流 PostureTrack，31–35，每尺寸 32 身，240 拍，H6 K64，规划代价 0.4、0.01，B1d 调质 0.2、2.5、0.02。全身、hit、其余等节点平均，先尺寸等权再种子等权。无伤全程，伤后 180–239。FrictionJump 为全局干预。
双侧配对 t，逐项 95% CI，以下所有检验统一 Holm。非劣未指定界，按零容忍，须差值有利且校正 p<0.05，另报点估计。无伤三组反射低于 Pure 的 60%，两指标不劣于 NoZ 和 Mod。反相对冻结、NoZ、Mod 的全身与 hit 两指标均胜，且对冻结 hit MSE 点降幅至少 40%。锁死 hit 红线和电流越线对冻结与 NoZ 均下降、其余节点两指标不劣。断簧和摩擦对 NoZ 全身、hit、其余两指标不劣。四伤另对 Only、Only 对冻结、Only 对 Logit 各比较全身与 hit 两指标。增益为拍末，报告 169 拍及末段、负号比例。一次正式运行，失败不回调。
""")
for p in [
    "LOCK.md",
    "lock.py",
    "dev.json",
    "controllers.py",
    "run_b2b.py",
    "models.py",
    "soup_step.py",
    str(B2 / "checksums.sha256"),
    str(B2 / "frozen.json"),
]:
    files[p] = sha(p)
for p, h in files.items():
    assert sha(p) == h
Path("frozen.json").write_text(
    json.dumps(
        dict(
            params=params,
            sha=files,
            arms=arms,
            **{
                k: old[k]
                for k in ("suites", "horizon", "K", "Nbody", "T", "mod", "hp", "pd")
            },
        ),
        indent=2,
    )
)
