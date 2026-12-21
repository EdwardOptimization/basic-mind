import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import R, Engine, np, check
from oracle import passed
import itertools, subprocess, hashlib


def probes():
    # Independent colored excitation, no body-specific parameters.
    xp = np.zeros((16, 16500, 8))
    for idx in range(16):
        n = (8, 6)[idx // 8]
        r = np.random.default_rng(60000 + 8001 + idx % 8)
        noise = r.standard_normal((16500, n))
        z = xp[idx].ravel()[: 16500 * n].reshape(16500, n)
        z[0] = noise[0]
        for t in range(1, len(z)):
            z[t] = 0.80 * z[t - 1] + 0.60 * noise[t]
    return xp


def select(rows):
    def key(x):
        u = (x[:, :, 2].min(1) > 0).reshape(2, 8).sum(1)
        v = x[:, 10:30, 0].sum(1).reshape(2, 8).mean(1)
        return min(u.min(), 7), u.sum(), v.min(), v.mean()

    return max(range(len(rows)), key=lambda i: key(rows[i]))


def calibrate(e, base):
    tasks = [(f, s, 0, 0) for f in (5, 6) for s in range(8001, 8009)]
    grid = np.array(
        list(
            itertools.product(
                [0.095, 0.30, 0.65, 1.0], [0.10, 0.30], [0.08, 0.14, 0.22]
            )
        )
    )
    scores = []
    ms = []
    for rate, dv, amp in grid:
        z = e.run(tasks, 60, hp=[rate, dv], xp=amp * base)
        scores.append(z["rows"][:, :, :11])
        ms.append(z["p99"])
    return dict(
        grid=grid,
        rows=np.array(scores),
        p99=np.array(ms),
        winner=np.array(select(np.array(scores))),
    )


def formal(e, base, hp):
    jobs = [(f, s, a, 0) for a in range(4) for f in range(5) for s in range(8001, 8009)]
    return e.run(jobs, 330, hp=hp[:2], xp=hp[2] * base, record=True)


if __name__ == "__main__":
    assert __debug__ and not Path("LOCK.md").exists()
    check("infant")
    assert passed(np.load(R / "oracle_raw.npz"))
    e = Engine("./.work/birth.so")
    base = probes()
    cal = calibrate(e, base)
    np.savez_compressed(R / "calibration.npz", **cal)
    hp = cal["grid"][cal["winner"]]
    print(hp, flush=True)
    Path("LOCK.md").write_text(f"""# S1.5-B0b 执行锁

继承 LOCK.initial.md 全部判据。初始锁 SHA-256 {hashlib.sha256(Path("LOCK.initial.md").read_bytes()).hexdigest()}。protocol.sha256 为神谕前源码与库，infant.sha256 为婴儿校准前源码及神谕记录。神谕四伤 32/32，两健康体各 8/8 直立，放行。每批预筛 8001–8004，精英统一决选 8001–8008。

婴儿共享参数已按两身体各八种子前 60 秒由 24 组选择。先最大化两体较低直立数（截于7），再总直立数、较低健康均速、两体均速。选中行（零基）{int(cal["winner"])}。学习率 {hp[0]}，速度阻尼 {hp[1]}，探索标准差 {hp[2]}。独立同分布通道 AR(1) 系数 0.80，随机源 default_rng(60000+seed)，不依赖伤型和臂。固定四臂配对，无复选。execution.sha256 在正式生命前生成。

原始 npz 内 tasks 列依次为场、种子、臂、固定参数行。rows 每秒 48 列，0–4 为进展和、捕获、拍末最低、子步最低、零矩断言数，5–7 为感受度/原型/突触更新拍数，8–11 为 actual_xy（m/s）、平均直立、累计最大断连力矩、探针平方和，12–19 为八个 β，20–27 为 g（尾部补零），28–35 为八方向进展和，36–43 为拍数，44–46 为节律权重平方范数、惊奇、平衡权重平方范数的秒均值，47 保留。进展和乘 20 再按秒平均为 mm/s。校准保留前 11 列，神谕搜索保留逐候选分种子进展、最低直立度与捕获。p99 单位 ms。
""")
    with open("execution.sha256", "x") as h:
        subprocess.run(
            [
                "sha256sum",
                "LOCK.md",
                "results/calibration.npz",
                "infant.sha256",
                "protocol.sha256",
                "initial.sha256",
                "inputs.sha256",
            ],
            stdout=h,
            check=True,
        )
    check("execution", "infant")
    z = formal(e, base, hp)
    np.savez_compressed(R / "life_raw.npz", **z)
    x = z["rows"]
    print(
        "success",
        ((x[:, :, 2].min(1) > 0) & (x[:, 270:300, 0].mean(1) * 20 >= 40))
        .reshape(4, 5, 8)
        .sum(2),
    )
    print("health", x[:40, 10:30, 0].sum(1).reshape(5, 8).mean(1))
