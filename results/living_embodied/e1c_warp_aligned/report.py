from summary import *
def make():
 export()
 a=json.loads(Path('results/audit.json').read_text())
 n,z,cent,sel=curve()
 b=bench();s,C,G=pair()
 dev=a['dev'];e=dev['EvoDNA-WarpAligned']
 l=a['lineage'];al=a['alignment']
 runs=list(csv.DictReader(open('results/evolution.csv')))
 seconds=float(runs[-1]['elapsed'])
 tour=np.load('raw/tournament.npz');src=int(tour['origins'][l['winner']])
 passed=[sum(v['passed'] for v in a[k].values()) for k in ['gate1','gate2']]
 diff=pure(G)-pure(C);ci=interval(diff)
 lines=[]
 add=lines.append
 add(f"""# E1c-WarpAligned 研究记录

**开发停驻。** 控制器逐拍对齐通过。预门 1 通过 {passed[0]}/15，预门 2 通过 {passed[1]}/9。终选者在验证集的计分纯速均值为 {sel.mean():.2f} mm/s，在开发集为 {e['pure']:.2f} mm/s。原 E1b 有效 DNA 在本次两端的伤后分布相差明显，不宜依据 Warp 数值直接预测 C++ 的能力。

![实验总览](figures/e1c_warp_aligned.png)

## 1　逐拍复核与真实吞吐

复用未经改动的 E1b core.hpp。旧候选文件 SHA-256 为 `{al['sha256']}`。从 C++ 4.2 的 17 号完整双前膝生命采集 16,500 拍 38 维观测及实际进展，配齐每拍 144 个 OU 创新。两端从零状态连续运行，未重置内部状态。共 {al['active']:,} 拍表达，逐拍比较 {al['elements']:,} 个标量。下表为生产版 C++ 与同一套闭环 CUDA 核的最大绝对残差。

|8 路动作|表达门|144 权重|144 个 s1|144 个 s2|
|---:|---:|---:|---:|---:|
|{'|'.join(f'{x:.4g}' for x in al['by_field'].values())}|

整体最大值 {al['max_abs_diff']:.5g}，另以关闭 FMA 的标量 C++ 对照得到 {al['scalar_cpp_max_abs_diff']:.5g}，两者均小于 1e-5。浮点归约和数学库允许小残差。这项单序列检查无法保证闭环轨迹相同。

CUDA 控制器直接接入 Warp 数据，在线 CCIPCA 逐级消去三维投影，Walsh 16 槽减第 5 大值并截正，额外两列为常数与基础动作。每个突触用共享 4→4→3 奇对称网络更新权重和两隐态。每拍先按上一拍动作施力，物理推进四步，更新奖励均值和资格迹。纯突触窗内关闭探索和写入并冻结投影。GPU 从躯干四元数取旋转，C++ 用原生旋转矩阵。双方均使用 0.005 s 步长、椭圆摩擦和 12 次求解迭代上限。

RTX 5080，MuJoCo Warp 4.2.0，Warp 1.20.1，CUDA Graph，nconmax=12、njmax=48 每世界。纯物理以重置后固定控制预热 100 拍再计 1,000 拍。闭环独立重置后计完整 9,250 拍、37,000 子步，含同步，均为单次墙钟计时，不含编译、重置及主机选亲。用户未给数值速度下限，采用四档均完整跑通、健康推进和表达为正、物理及闭环计时有效的运行条件。

|并发世界|纯物理 M 子步/s|闭环 M 子步/s|训练生命/s|闭环耗时 s|
|---:|---:|---:|---:|---:|""")
 for r in b:add(f"|{r['B']}|{float(r['physics_steps_s'])/1e6:.3f}|{float(r['closed_steps_s'])/1e6:.3f}|{float(r['lives_s']):.2f}|{float(r['seconds']):.2f}|")
 add(f"""
实际训练每代 B=768，{seconds/60:.2f} 分钟，包含前缀评估、选亲和归档，合计 {196608/seconds:.2f} 条/s。GPU 的 FP32 时间累加在短生命末漂移 {float(b[0]['clock_error'])*1000:.2f} ms，长生命末漂移 {G[:,19].max()*1000:.2f} ms。阶段调度严格按整数拍。迭代告警统计见下表，次数按日志行计算，不能换算成受影响世界数。保留标准参数，未为吞吐改求解器。

|日志|求解器到上限|线搜索到上限|
|---|---:|---:|""")
 for name in ['bench','paired','train']:
  t=Path('raw/'+name+'.log').read_text()
  add(f"|{name}|{t.count('solver iterations limit reached')}|{t.count('linesearch iterations limit reached')}|")
 add("""
## 2　同一份 E1b DNA 的跨引擎体检

速度单位均为 mm/s，纯速为伤期末 30 秒，末速为伤期末 60 秒。全程竖直投影非正记翻倒，推进与捕获按原策略在该条伤期计零，CSV 同时保留原值。风暴为 30–60 秒十倍扰动，回切按修复后最后一次正门结束拍计。下表回切只汇总未翻者。

|种子|引擎|纯速均值|纯速中位|健康均速|风暴误醒拍|最长回切 ms|翻倒数|
|---|---|---:|---:|---:|---:|---:|---:|""")
 for subset,label in [(slice(8),'17–24'),(slice(8,None),'101–108'),(slice(None),'全部')]:
  for name,x in [('C++',C[subset]),('Warp',G[subset])]:
   p=pure(x);add(f"|{label}|{name}|{p.mean():.2f}|{np.median(p):.2f}|{x[:,0].mean():.2f}|{x[:,3].sum():.0f}|{x[x[:,10]==0,4].max():.0f}|{int(x[:,10].sum())}|")
 add(f"""
16 对种子的 Warp 减 C++ 平均差为 {diff.mean():+.2f}，配对绝对差均值为 {abs(diff).mean():.2f}，Pearson r 为 {np.corrcoef(pure(C),pure(G))[0,1]:.3f}。对 16 对种子等概率有放回抽样 50,000 次，均差的描述性 95% 百分位区间为 [{ci[0]:.2f}, {ci[1]:.2f}]。这份 DNA 的健康均速和静默接近，伤后纯速有明显高估。样本仅覆盖一份 DNA 和两小组种子，不能据此推断所有候选的保真度或排名一致性。历史 4.0 验证均值 52.07、中位 58.44 未在本次 C++ 4.2 复现。版本、求解器实现和精度的贡献未分离，不能把全部差异归因于 FP32。

下表每对值依次为 C++ / Warp，星号表示翻倒。翻倒条目也列原始回切时间。

|种子|计分纯速|健康均速|风暴误醒拍|回切 ms|
|---:|---:|---:|---:|---:|""")
 for seed,c,g in zip(s,C,G):
  vals=[f"{abs(pure(x)) if x[10] else pure(x):.2f}"+('*' if x[10] else '') for x in [c,g]]
  add(f"|{seed}|{' / '.join(vals)}|{c[0]:.2f} / {g[0]:.2f}|{c[3]:.0f} / {g[3]:.0f}|{c[4]:.0f} / {g[4]:.0f}|")
 add(f"""
## 3　演化、C++ 终选与独立曲线

按 LOCK.md 和 raw/pretrain.sha256 固定方案。PGPE + ClipUp 标准坐标零中心、标准差 0.36、独立随机流 683503，256 代 × 192 镜像候选 × 4 个共同随机环境，合计 196,608 条训练生命。每条 185 s，60–180 s 伤期，160–180 s 纯突触。训练种子限 1–16，每代两条双前膝（第二条扰动物理量），一条单膝、一条对角。每个候选和中心先在 16 颗种子两时长的原生静默前缀上重算门。健康、风暴、静默和未翻者 200 ms 回切纳入可行性，违约量优先，平局用物理收益。每代取前 12 加权更新。

单组收益 = 0.5 × 纯速均值 + 0.5 × 纯速中位 + 2 × 纯捕获均值 + 0.25 × 伤期总捕获均值 + 6 × 未翻比例。无回撤罚项。训练按四条混合 65% 和前两条 35% 汇总。{l['feasible_with_falls']} 个可行候选有过伤后翻倒，未将其整体否决。无可行者的代数为 {len(l['all_infeasible'])}，中心前缀不安全的代数为 {len(l['unsafe_center_generations'])}。

每两代保留本组最近一位可行冠军，每四代保留中心。{l['tournament_size']} 个候选各跑 C++ 4.2 FP64 前膝及混合各 16 条 330 s 生命，共 {32*l['tournament_size']:,} 条。{l['tournament_eligible']} 个满足硬条件，按前膝 70%、混合 30% 唯一选中索引 {l['winner']}（从 0 起，第 {abs(src)} 代{'中心' if src<0 else '冠军'}）。终选排序仅看训练集 C++ 和前缀。GPU 仍影响进入终选的候选集合。终选 DNA 为 raw/evo_dna_warp_aligned.npz，载荷 208 B，文件 SHA-256 为 `{a['dna_sha256']}`。

|终选者|均值|中位|末速|翻倒数|最长回切 ms|
|---|---:|---:|---:|---:|---:|""")
 for group,label in [('train_front','训练前膝'),('train_mix','训练混合'),('validation','验证前膝')]:
  t=l[group];add(f"|{label}|{t['pure_mean']:.2f}|{t['pure_median']:.2f}|{t['late_mean']:.2f}|{t['falls']}|{t['return_ms']:.0f}|")
 add(f"""
终选后才在 17–24 上追踪每 16 代中心。沿用原来的 48 个独立先验样本（流 771633），均值 {z.mean():.2f}。选中者增益 {sel.mean()-z.mean():+.2f}。中心均值在相邻 15 段中有 {(np.diff(cent.mean(1))>0).sum()} 段上升。曲线和终选者分列，不能把终选带来的差异算作中心自然爬升。每点只有 8 颗种子，单次训练没有独立演化重复。

|代|已完成生命|C++ 中心均值|中位数|≥40 的颗数|
|---:|---:|---:|---:|---:|""")
 for x,y in zip(n,cent):add(f"|{x//768}|{x:,}|{y.mean():.2f}|{np.median(y):.2f}|{(y>=40).sum()}/8|")
 add("""
**扩展结论。** 约 3 万条附近的两个中心分别达到 56.17 和 57.14 mm/s，98,304 条时为 55.37，196,608 条时为 96.09。末两点均超过 96，但 86,016 条时已出现 103.12 的高点，随后多次回落。证据支持末段水平高于早段，尚不支持持续上升。终选者来自第 200 代（153,600 条），其训练前膝均值 141.21 降至验证 63.20，中位降至 17.27。两组分布有明显差距，存在选亲过拟合和小样本波动两种解释。未用验证结果替换终选者。

## 4　开发预门与复核

开发 101–108，每臂同一批 330 s 生命，伤期 60–300 s，早速取 90–120 s。RandomDNA 每颗独立按 80000 + 种子抽样。HandRef 独立子进程加载历史参考和离线基底，其他臂只使用在线投影。历史 E1b 行采用用户所给 4.0 参考值，版本不同。

|臂|计分纯速均值|中位|末速|早速|原纯速|翻倒|
|---|---:|---:|---:|---:|---:|---:|""")
 for name,v in dev.items():add(f"|{name}|{v['pure']:.2f}|{v['median']:.2f}|{v['late']:.2f}|{v['early']:.2f}|{v['pure_raw']:.2f}|{v['falls']}|")
 add('|E1b-CPU 历史|53.49|21.78|63.91|—|—|—|')
 for k,label in [('gate1','安全与机制'),('gate2','性能')]:
  add(f'\n### {label}\n\n|判据|实测|阈值|结果|\n|---|---:|---|---|')
  for name,v in a[k].items():add(f"|{name}|{v['value']:.6g}|{v['test']} {v['threshold']}|{'通过' if v['passed'] else '未过'}|")
 add(f"""
**未过原因。** 末速距门槛 1.04 mm/s，纯速达到 40 的种子少 1 颗，爬升距门槛 11.94 mm/s。101 和 108 两颗纯速分别为 233.41 和 186.24 mm/s，102、105、106 仅为 12.13、0.12、7.55 mm/s。均值提高仍伴随很大的个体差异。相比历史 E1b，纯速均值、中位和末速分别相差 +30.37、+41.33、+15.05 mm/s。当前 4.2 上同一旧 DNA 的开发计分均值为 44.72，本轮终选者高 39.15 mm/s。

领先 Explore 和 Random 用配对末速，领先 HandRef 用配对纯速，爬升为末速减早速。预门 1 的 p99 取各生命伤后表达学习拍动作与更新耗时第 99 百分位的最大值，单位 ms，不含物理。健康无写入、静默动作逐位一致、纯窗冻结及两冻结臂零学习由全轨迹检查。

10 万组微网络奇对称、零输入漂移、零调制更新的残差依次为 {a['symmetry']['odd']:.3g}、{a['symmetry']['zero']:.3g}、{a['symmetry']['inactive']:.3g}，与独立双精度公式最大差 {a['symmetry']['double_check']:.3g}。独立 C++ 动作回放覆盖 40 条五臂记录和 8 条影子注噪，最大位置差 {a['independent_native_replay']['pos_abs']:.3g}，坏通道最大力矩 {a['independent_native_replay']['torque']:.3g}。另用动态拦截在 132,000 拍篡改力矩读数，排除耗时后改变 {a['counterfactual']['changed']} 个值。源码和加载边界检查主路径无反传、无离线 PCA，终选前不读取旧候选作起点。

复核命令在本目录执行 `/home/quyaonan/workspace/basic_mind/.venvs/gpu_physics/bin/python -B verify.py` 及 `sha256sum -c checksums.sha256`。复核重做同输入对齐、前缀、代际更新、终选排名、终选者独立原生复跑、验证曲线和开发回放。吞吐和全量 GPU 训练使用封存记录，不以重跑全部 GPU 演化为审计条件。退出码 0 表示开发通过等待授权，2 表示审计通过但预门未全过，1 表示异常。未运行正式种子、双后膝或 Hex12。
""")
 Path('REPORT.md').write_text('\n'.join(lines))
if __name__=='__main__':make()
