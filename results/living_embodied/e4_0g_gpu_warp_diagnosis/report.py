import csv,json
from pathlib import Path
from analyze import R,names
s=json.load(open(R/'summary.json'))
saf={(a['n'],a['name']):a for a in s['safety']}
met={(a['n'],a['name'],a['metric']):a for a in s['metrics']}
bodies={8:'Quad8',6:'Crawler6'}
labels=dict(zip(names,['E4.0 存档','原版复测','Fixed-Single 8','MultiSeed 32','MultiShoot 8','Combo 32','全确定性 8','排序 + Fixed 8','排序 + Multi 32','排序 + Shoot 8','排序 + Combo 32']))
lines=[]
def p(t=''):lines.append(t)
def report_table(methods):
 p('|形态|配置|pure_mean ρ · 前八|S ρ · 前八|假安全 / 安全|漏翻倒 / 真翻倒|生命/s|')
 p('|---|---|---:|---:|---:|---:|---:|')
 for n,b in bodies.items():
  for m in methods:
   r=saf[n,m]
   def cell(k):
    a=met[n,m,k];return f"{a['rho']:.3f} · {a['hit8']}/8"
   speed=f"{r['throughput']:.2f}" if r['throughput'] else '—'
   p(f"|{b}|{labels[m]}|{cell('pure_mean')}|{cell('S')}|{r['false']}/{r['safe']}（{r['conditional']:.1%}）|{r['fall_miss']}/{r['cpu_fall']}|{speed}|")
 p()
p('''# E4.0g ｜ RTX 5080 上的物理偏差、复现性和候选排序

**不放行 RTX 5080 作为主筛或安全裁判。** 四个主方案都未达到双形态、双口径的联合门槛。1024 世界批次可跑到 52.5–56.8 生命/s，但 Crawler6 的 32 粒单段与分段复合分只找回真前八的 3 个与 2 个。核查发现两处会改变结果的实现细节，分别是求解容差被放宽、默认并发约束行顺序不固定。收紧容差改善局部精度，固定约束顺序改善复现性，接触切换仍会放大数值差异。

建议把 5080 用在并行物理调试、相同输入敏感性检查和探索性统计。候选淘汰、前八入围、翻倒与安全放行继续以统一 C++ Long 为准。只复测 GPU 前八仍会丢掉真前八。当前证据只覆盖这批 32 份 DNA、两种身体和训练域，不能外推到正式种子。

![物理偏差、候选排名与批内一致性](figures/e4_0g_gpu_warp_diagnosis.png)

## 1　主结果

原版复测沿用 E3 默认。图中蓝色与橙色曲线分别为健康与断膝，虚线为默认，实线为容差对齐。Fixed 只在模型导入后把 tolerance 从 1e−6 回调到 CPU 的 1e−8。MultiSeed 在此基础上扩为 32 粒，MultiShoot 用原 8 粒分段，Combo 即 32 粒分段。两项均做了 32×32 世界单批实测。按预注册对 4 格逐一判定，每格要求 ρ≥0.60 且至少 5/8，理想为 0.75 和 6/8。''')
p()
report_table(names[:6])
p('''**分母决定解释。** 假安全表示同 ID、同原训练粒中 GPU 安全但 CPU 不安全，占 GPU 安全数。漏翻倒表示 CPU 翻倒而 GPU 未翻倒，占 CPU 翻倒数，即使有其他违规也计入。E4.0 的 Crawler6 复合分 ρ=0.119，32/176=18.18% 是条件假安全率，漏翻倒率为 32/61=52.46%，占全体 32/256=12.50%。扩展的 24 粒没有 CPU 对照，安全率只取前八粒。安全还检查健康误醒、动作偏差、风暴误醒、静默偏差、非有限值、伤期坏力矩和 Quad8 回切是否超过 200 ms。

**吞吐。** 每条生命 16,500 拍、66,000 子步。墙时含同步、分段重置及其状态校验，扣除独立的七次设备读回检查，不含 JIT、建图、整批初始化和收取。各批 JSON 的 inclusive 含初始化 reset、检查与收取，仍不含建图。单批实测无重复计时置信区间。1024 世界的生命吞吐提高，但每候选用粒也翻四倍。Quad8 的 Fixed 与 Multi 分别约 1.82 与 1.64 候选/s，Crawler6 约 1.92 与 1.70 候选/s。

## 2　为什么会分叉

### 2.1　把反馈拿掉后，误差从哪里开始

每形态各一条健康、一条双膝断开。ID 16、训练流 1，干净直立起跑，伤态从第一拍就断，故意不引入早先风暴和姿态历史。E4.0 的 C++ 头文件计算脑与观察，物理为 double，神经为 float。按原规则延迟一拍，实际 ctrl 为前拍输出乘 0.68，固定 3 维外力先舍入到 FP32 再提升喂给 CPU。两侧均保持每拍 4 个子步，开环只回放实际 ctrl 及力。每形态另设两条 z 增一浮点间距的同后端对照和两条每步回填 C++ 前态与 warmstart 的局部误差对照。

下表每格为原版最大绝对 qpos / qvel 差。qpos 混合平移、四元数和关节角，不能把整列当米。''')
p()
cp=list(csv.DictReader(open(R/'checkpoints.csv')))
p('|形态与状态|5 ms|20 ms|1 s|5 s|10 s|30 s|')
p('|---|---:|---:|---:|---:|---:|---:|')
for n,b in bodies.items():
 for mask in [0,10]:
  a=[r for r in cp if int(r['n'])==n and int(r['mask'])==mask and r['variant']=='orig']
  p('|'+b+(' 断膝' if mask else ' 健康')+'|'+'|'.join(f"{float(r['qpos']):.3g} / {float(r['qvel']):.3g}" for r in a)+'|')
p('''
[96 行检查点](results/checkpoints.csv) 给出四个配置各六时点的完整精度、两端逐电机广义力矩、质心高度、接触数和速度。[逐步误差](results/open.csv.xz) 为压缩 CSV，含全部四配置 96,000 行。[全窗统计](results/open_stats.csv) 列出局部误差、分叉时间及运动量。质心取两端 mj_step 同相位的根子树缓存，接触与力矩也取本次动力学求值，朝向按步后根四元数的最短旋转角，忽略四元数符号。水平速率取根平面速度范数，净接近速度用同一 CPU 目标及切换时刻，两端分别累计子步距离差。

|形态与状态|首次接触|首次接触数不同|首次 qpos 差 >0.001|30 s 质心差 mm|转角 °|接触 CPU/GPU|完整通道最大力矩差|全窗平均水平速率 CPU/GPU mm/s|
|---|---:|---:|---:|---:|---:|---:|---:|---:|''')
for a in s['open_stats']:
 if a['variant']!='orig':continue
 n=int(a['n']);mask=int(a['mask'])
 r=next(y for y in cp if y['step']=='6000' and y['variant']=='orig' and y['n']==str(n) and y['mask']==str(mask))
 p(f"|{bodies[n]} {'断膝' if mask else '健康'}|{a['first_contact']}|{a['first_ncon_diff']}|{a['first_q1e3']}|{float(r['com_z_abs'])*1000:.3f}|{float(r['angle_deg']):.2f}|{int(float(r['ncon_cpu']))}/{int(float(r['ncon_gpu']))}|{float(r['tau_good_abs']):.4g}|{float(a['speed_cpu']):.1f}/{float(a['speed_gpu']):.1f}|")
p('''
前四步还没有接触，四条原版在第 7 步首次触地。Crawler6 断膝到第 151 步（0.755 s）接触数已分叉，Quad8 断膝到第 1723 步（8.615 s）才出现。每步从同一 CPU 前态重新出发时，四条原版共 24,000 步的接触数差异为零，力矩最大偏差低于 4.8×10⁻⁷。连续回放时 Crawler6 断膝已有 2483 步接触数不一致。30 s 平均水平速率仅相差约 34 mm/s，但对固定目标的净接近速度从 CPU 390.8 降至 GPU 62.5 mm/s。方向和触地时序足以改变任务分。

### 2.2　配置核查和单变量消融

- 两 XML 及设备读取都为 Euler、5 ms、Newton 2、椭圆锥 1，iterations 12，ls_iterations 50，ls_tolerance 0.01，ccd_iterations 35，ccd_tolerance 1e−6，impratio 1（设备存逆平方根）。CPU 模型容量字段为 −1，Warp 使用共享接触池每世界预算 12 和每世界 48 条约束。原六世界开环接触池峰值为 17/72 和 18/72，约束峰值 9/48 和 14/48。加倍其中一项时基准轨迹检查点均未改变。
- put_model 后 E3 把逐世界 gear 和 damping 复制到设备，CUDA observe 每拍直接写入同一缓冲。put_data 后 reset_data，初始根高 0.212 m 在 FP32 表示内一致，qvel 为零，初始 warmstart 与 C++ 一致。闭环在第 1、3000、3001、13500、15000、15001、16500 拍后读回全部世界，检查外力、伤掩码、gear、阻尼、坏力矩。健康 1 和 0.36，受损 0 和 10。开环断膝每子步均为零力矩，闭环依原核每拍末检测。未见通道错位或参数未同步。
- 本机 mujoco_warp 4.2.0 的 _src/io.py 第 1087–1090 行主动将 FP32 tolerance 下限设为 1e−6。回调仅对齐终止阈值，保留迭代上限与 FP32 运算。下表耗时是 6 世界含记录的 6000 步同步墙时，百分比相对原版。''')
p()
p('|形态|只改一项|耗时 s|变化|断膝局部 qvel P99|断膝 qpos 1 s / 30 s|')
p('|---|---|---:|---:|---:|---:|')
for n,b in bodies.items():
 cfg=s['configs'][str(n)]
 for v,l in zip(['orig','tol','contact','jac'],['原版','容差 1e−8','接触 24','约束 96']):
  dt=cfg[v]['seconds'];a=next(a for a in s['open_stats'] if a['n']==str(n) and a['mask']=='10' and a['variant']==v)
  one=next(y for y in cp if y['step']=='200' and y['variant']==v and y['n']==str(n) and y['mask']=='10')
  p(f"|{b}|{l}|{dt:.3f}|{dt/cfg['orig']['seconds']-1:+.1%}|{float(a['local_v_p99']):.3g}|{float(one['qpos']):.3g} / {float(a['q30']):.3g}|")
p('''
收紧容差使四条轨迹的局部 qvel P99 全部下降，长程收益不稳定。Quad8 健康的 30 s 最大 qpos 差从 2.57 升至 5.97。单改根高 1.49×10⁻⁸ m 时，原版 30 s 同后端 qpos 差为 0.36–2.24。该对照也可能叠加并发顺序差异。证据支持微小数值差在接触切换中放大，未测 Lyapunov 指数，也没有 FP64 Warp 对照，无法把所有偏差单独归因于 FP32。
''')
p('''### 2.3　相同输入也会分叉，约束排序可修复批内复现性

E4.0 原版存档与本次原版复测，Crawler6 同一批 256 条生命有 98 条翻倒标记不同，S 排名之间 ρ=0.193。两次各自对 CPU 的 S 相关为 0.119 和 0.418。Quad8 有 49 条翻倒标记改变。原版复测从白名单源码重编 sm_120、关闭 FMA，未读取 E3 二进制，无法从历史差异单独断言原因。为隔离批内差异，按追加的 [复现性取证](DIAGNOSTIC.md) 在一次运行内复制输入。

256 世界按健康、断膝交错排列，每组 128 个副本。不加扰动，完全相同的开环初态、ctrl、力和掩码，均用原容差。下表为 30 秒后的不同 (qpos,qvel) 数，1 表示全组一致。时间覆盖 6000 子步，排除检查点回读。[全部 120 行](results/duplicates.csv) 同列各时点的批内偏差及首个副本对 CPU 的偏差。''')
p()
p('|确定性选项|Quad8 健康/断膝|Crawler6 健康/断膝|Quad8 秒|Crawler6 秒|')
p('|---|---:|---:|---:|---:|')
for flag,label in enumerate(['默认 0','接触 1','约束 2','归约 4','全开 7']):
 z=[a for a in s['duplicates'] if int(a['flag'])==[0,1,2,4,7][flag] and a['step']=='6000']
 def pair(n):return '/'.join(a['unique'] for a in z if a['n']==str(n))
 p(f"|{label}|{pair(8)}|{pair(6)}|{float(z[2]['seconds']):.3f}|{float(z[0]['seconds']):.3f}|")
p('''
默认 deterministic=0。只开约束行规范排序（模型导入后、建图前设置 m.opt.deterministic=2）使四组在六个时点全一致，代价约 6%–8%。它能修复本例观测到的批内分叉，但 Crawler6 断膝的代表副本对 C++ 仍有 1.052 的 qpos 最大差，Quad8 断膝为 0.413。全开还改变浮点归约，耗时明显增加。以上结果只证明本次副本间一致性，不保证跨驱动或跨设备逐位相等。

### 2.4　排序修复是否让多粒平均可靠

以下为发现原版复现问题后独立追加的验证，保留主方案结果。全确定性 8 仅开掩码 7，容差仍为 1e−6。其余四项在主方案基础上仅加掩码 2，见[补充计划](ORDER.md)。''')
p()
report_table(names[6:])
p('|形态|1024 世界前八粒 vs 独立 256 世界|22 字段有变化的生命 /256|翻倒标记变化 /256|两批前八粒 S 相关|')
p('|---|---|---:|---:|---:|')
for r in s['paired']:
 if r['metric']=='S' and r['left']!='Baseline':
  p(f"|{bodies[r['n']]}|{labels[r['left']]} vs {labels[r['right']]}|{r['changed_lives']}|{r['changed_falls']}|{r['rho']:.3f}|")
p('''
**追加验证的关键判断。** 未固定约束顺序时，Crawler6 从 256 扩到 1024 世界，仅原八粒的翻倒标签就变了 125/256（单段）和 88/256（分段）。加约束排序后，两次扩批的原八粒全部 22 字段逐值一致，能在固定轨迹上比较加样效果。单段 S 相关从 0.440 提高到 0.537，前八却从 4 降到 3。分段 S 从 0.390 到 0.449，前八从 3 降到 2。32 粒没有解决关键名次损失。

**Crawler6 失准早于断膝。** [逐粒统计](results/by_seed.csv) 显示，E4.0 历史 Warp 在受伤前已有 15 条生命翻倒，CPU 为 0。历史 32 条假安全有 27 条来自第 2、4、8 粒（分别 15、8、4 条）。对应单膝掩码 2、32、32。加约束排序的 Fixed 在第 3 粒 32 条生命全部于受伤前翻倒，CPU 同粒均未在此前翻倒。因而即使消除批内随机分叉，仍可能让同一粒的错误一致地作用于全部候选。翻倒会把速度及捕获归零，错误同时传到两套名次。未对历史闭环逐时刻作因果干预，无法给 ρ=0.119 的各个成因分配百分比。

## 3　分段与真值噪声

分段采用 60 s 健康和风暴，依次在 60、90、120、150、180、210、240 s 重置物理，消费下一随机目标。保留原时钟，七次逐世界回读确认 qpos 初态、qvel 与 warmstart 清零。仅替换目标坐标和游标，比较更新前后脑及累计统计的字节摘要，并校验整个上传缓冲区。保留 w/s/t、latent、sense、资格迹、OU、上一动作、翻倒和捕获历史。每拍在重置后先量到新目标的距离，瞬移不记分。270–300 s 不再重置，按原实现关 OU、停突触写入，传感与预测继续。300–330 s Quad8 回切、Crawler6 持伤。分段改变初态与目标分布，且短段 30 s 仍显著超过实测分叉时间。Quad8 原八粒从 Fixed 的 24/256 翻倒增到 Shoot 的 95/256，不能将条件假安全率下降解读为可靠性提升。

从 E4.0 的 CPU 原表拆半，不增加仿真。Quad8 的 pure_mean 和 S 前后半相关仅 0.152、0.210，两套前八交集都是 0。Crawler6 为 0.399、0.401，均命中 4/8，且前后半单膝掩码构成不同。单次拆半体现该样本的排名不稳定，不能当作八粒真值相关性的硬上限。32 粒可能改变总体估计，现有数据无法确认总体实力。这里判的是复原指定八粒 C++ 排名的能力。

## 4　复核口径与证据

1. [LOCK.md](LOCK.md) 锁定实验。仅本机 5080，OMP、OpenBLAS、MKL 均为 2，进程限制在两个逻辑核。初次编译曾因磁盘空间不足中止，改在本目录的私有内存挂载中编译、暂存，完整结果落盘。C++ 仅生成四条 30 s 参考。32 候选逐份哈希核对，512 条 C++ Long 原始记录与两种名次均读取 E4.0。新粒 9–32 为本地编号，使用命名空间 4007 的训练子流。未加入可选摩擦随机化。
2. 每生命有翻倒则 pure_v、pure_caps 和 captures 归零。pure_mean 为纯窗净接近速度均值，S 为 0.4 均值 + 0.4 中位 + 0.2 下四分位 + 2 平均纯捕获 + 0.25 平均伤期捕获。排名按降序，同分 ID 小优先。Spearman 用平均秩，Kendall 用 τ-b。[所有候选对照](results/rankings.csv) 和 [相关与召回](results/metrics.csv) 含原版、主方案及追加方案，[安全](results/safety.csv) 和 [拆半](results/split.csv) 单列。
3. [原始格式和复核](README.md) 说明数组布局。独立脚本用标准库重算分数、排序、Pearson、平均秩相关和逐对 Kendall，检查 SHA-256、两形态 CPU 分数名次、假安全、开环数组和检查点。审计通过只说明结果可从保存数据复核，不能替代科学放行。''')
p()
p('**求解告警。** 按设备日志统计求解迭代上限 / 线搜索上限打印条数，'+ '，'.join(f"{title} {s['warnings'][file]['solver']} / {s['warnings'][file]['linesearch']}" for file,title in [('closed','原版复测及四主方案'),('duplicate','复制探针及全确定性'),('ordered','约束排序追加组')])+'。打印条数无法换算成受影响世界数。未见接触池或约束容量溢出告警。迭代上限 12 和 50 与 CPU 一致，保留以维持可比性。')
p('''
### 附表　全量排序指标
''')
p('|形态|方案|口径|ρ|τ-b|r|前八|前三|')
p('|---|---|---|---:|---:|---:|---:|---:|')
for a in s['metrics']:
 p(f"|{bodies[a['n']]}|{labels[a['name']]}|{a['metric']}|{a['rho']:.3f}|{a['tau']:.3f}|{a['r']:.3f}|{a['hit8']}/8|{a['hit3']}/3|")
Path('REPORT.md').write_text('\n'.join(lines)+'\n')
