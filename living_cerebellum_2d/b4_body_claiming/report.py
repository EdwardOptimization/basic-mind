from analysis import *


def render(tables, audit):
    summ = tables["summary"].set_index(["task", "suite", "arm"])
    tests = tables["contrasts"]

    def get(task, s, l):
        return summ.loc[(task, s, l)]

    pt = "PostureTrack"
    sg = "Shuffled+Sign"
    lines = ["# B4 ｜ 三秒通电后，能认出并接管陌生身体吗？", ""]
    add = lines.append
    for arm, mirror in [(Ca, Fc), (Ki, Fk)]:
        x = tests[tests.arm == arm]
        win = lambda f: x[x.family == f].win.all()
        suites = ["InDist", "Scale", "Topo"]
        pair = min(get(pt, s, arm).pair_acc for s in suites)
        sign = min(get(sg, s, arm).sign_acc for s in suites[:2])
        drop = all(
            get(pt, s, R).red > 0 and get(pt, s, arm).red <= 0.6 * get(pt, s, R).red
            for s in suites
        )
        flags = [
            win(1) and pair >= 0.95 and sign >= 0.95,
            win(2) and drop,
            win(3),
        ]
        verdict = "，".join(
            f"{k}" + ("通过" if ok else "未通过")
            for k, ok in zip(["认领", "跟踪", "爬行与自愈"], flags)
        )
        add(f"**{arm}**　{verdict}。最低配对 {pair:.2%}，符号压力最低极性 {sign:.2%}。")
        v = get("Crawl", "Scale", arm).speed
        h = get("PolarityFlip", "Damage", arm).speed
        b = get("PolarityFlip", "Damage", mirror).speed
        add(
            f"\n长链后半均速 {v:.2f} mm/s。二次反相后末段 {h:.2f} mm/s，冻结镜像 {b:.2f} mm/s。\n"
        )
    assert all(get(pt, s, R).red == 0 for s in suites)
    assert tests[tests.family == "S"].win.all()
    assert set(tests[(tests.ref == N) & (tests.metric == "mse") & tests.win].suite) == {
        "InDist"
    }
    add(
        "两种方法在符号压力下均显著胜过 Oracle-WrongSign。跟踪时，纯反射零下行，三个套件的红线率均为零，相对降幅无定义，无法达到降低四成的门槛。相对零图，只有几何臂在 InDist 的跟踪改善通过校正。"
    )
    add(
        f"\n长链上，纯干预臂在跟踪套件的无向边 F1 达 {get(pt, 'Scale', Ca).undir_F1:.2%}，但根准确率仅 {get(pt, 'Scale', Ca).root_acc:.2%}。方向错误会改变从根计算的步态相位。几何臂恢复了全部方向并能前进，现有对照仍无法分离方向对 L1 与 L2 的各自贡献。单靠干预尚未证明能稳定接管长链。\n"
    )
    add("![B4](figures/b4_body_claiming.png)")
    add("""
## 干预能辨认什么

每具身体的电机和传感器分别随机排列。150 拍正交余弦扰动后，按角速度与电流的单拍增量响应做匈牙利配对。电流是 SOUP 公开的本地读数，能直接反映驱动，因此配对成绩不能外推到无电流传感器的硬件。极性只用角速度响应的符号。纯干预臂用归一化反向角速耦合求最大树，按交叉响应与线速的不对称性选根。几何臂另用连杆绝对角和关节相对角的圆周一致性寻找父节点。它依赖无噪声的连杆几何先验。两臂都没有从节点数查树。

|套件|方法|配对|极性|无向 F1|有向 F1|根|
|---|---|---:|---:|---:|---:|---:|""")
    for task, suites in [(pt, ["InDist", "Scale", "Topo"]), (sg, ["InDist", "Scale"])]:
        for s in suites:
            for l in [Ca, Ki, W]:
                row = get(task, s, l)
                add(
                    "|"
                    + ("符号 " if task == sg else "")
                    + s
                    + "|"
                    + l
                    + "|"
                    + "|".join(f"{row[k]:.2%}" for k in acc)
                    + "|"
                )
    add("""
## 即时接管

无重置。每种子每尺寸 24 具配对身体，目标按传感器编号下发。下表按尺寸等权，240 拍均方误差单位 rad²，比值为误差除以 Oracle-A，越低越好。红线为动作后反射达到 0.5 的节点比例。零图持有真配对、真符号，随机对照同时打乱图和配对。若推断符号或配对出错，与零图的差值还包含接线代价。纯反射没有主动下行，低红线也可能来自静止。

|任务|套件|方法|MSE|比值|红线|
|---|---|---|---:|---:|---:|""")
    for (task, s, l), row in summ.iterrows():
        if task in (pt, sg):
            add(
                f"|{task}|{s}|{l}|{row.mse:.5f}|{row.mse / get(task, s, O).mse:.3f}|{row.red:.2%}|"
            )
    add("""
## 推进与反相

沿用带方向先验的 B3c Full。深度由各臂图递推，零图深度全零，故图消融同时影响 L1 消息和 L2 相位。无伤统计 300–599 拍，中途反相在控制第 300 拍施加，统计 420–599 拍。冻结只锁 L1，L2 仍更新。速度为质心水平速度 mm/s。高速没有独立绝对阈值。

|任务|N|方法|均速|红线|受伤点 α（仅创伤）|
|---|---:|---|---:|---:|---:|""")
    for r in tables["by_size"].itertuples():
        if r.task in ("Crawl", "PolarityFlip"):
            alpha = f"{r.alpha:.3f}" if r.task == "PolarityFlip" else "—"
            add(f"|{r.task}|{r.n}|{r.arm}|{r.speed:.2f}|{r.red:.2%}|{alpha}|")
    add("""
## 判据逐项核对

五个种子 31–35 为独立单位，双侧配对 t 区间，所有检验统一 Holm 校正。正差有利于认领臂，误差和红线取对照减认领，其余取认领减对照。S 为符号压力附加检验。通过还需满足锁定的绝对门槛。样本仅五个种子，未显著不能视为等效。

|组|套件|方法|对照|量|差|95% CI|校正 p|胜|
|---|---|---|---|---|---:|---|---:|---|""")
    for r in tests.sort_values(["task", "suite", "arm", "metric", "ref"]).itertuples():
        add(
            f"|{r.family}|{r.suite}|{r.arm}|{r.ref}|{r.metric}|{r.gain:.5g}|[{r.lo:.5g}, {r.hi:.5g}]|{r.holm:.4g}|{'是' if r.win else '否'}|"
        )
    add(f"""
## 复核边界

共 {audit["cases"]} 个配对批次，{audit["bodies"]} 具身体。B1 开环最大误差 {audit["open_loop_max_error"]}，每份冻结慢先验 {audit["parameters"] * 4 / 1024:.2f} KiB。正式进程 CUDA 峰值保留 {audit["max_reserved_bytes"] / 2**20:.1f} MiB。反传与非有限记录均为零。全部认领从原始记录重算。每批另测清零几何通道后纯干预认领不变、替换同批对照状态及图后两臂首拍动作和更新不变。冻结镜像伤前轨迹及伤前后快状态逐字节比较。独立复核覆盖落盘轨迹和统计，没有第二次重跑全部物理轨迹。

锁定与方法见 [LOCK.md](LOCK.md)。在本目录运行 `python3 -B verify.py`。逐拍表为每种子每臂的身体均值，原始每体数据在 raw。认领列仅填两种推断和随机参照，非创伤 α 是占位零。""")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    Path("REPORT.md").write_text(
        render(compute(), json.load(open("results/audit.json")))
    )
