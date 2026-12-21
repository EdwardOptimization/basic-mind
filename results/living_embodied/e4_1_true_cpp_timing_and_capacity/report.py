from verify import read,js,hard
from pathlib import Path
import numpy as np
from protocol import write
audit=js('audit');arms=js('decision')['arms'];reps=audit['representatives']
rows=read('summary');main=read('main')
def nm(a):return a.replace('Atau','Aτ')
lines=[]
def add(t=''):lines.append(t)
def row(*x):add('|'+'|'.join(map(str,x))+'|')
def head(*x):
 add();row(*x);row(*(['---']*len(x)))
def fmt(x):return f'{float(x):.2f}'
def signed(x):return f'{float(x):+.2f}'
def val(r):return f"{r['success']}/{r['n']} · {fmt(r['mean'])} · {fmt(r['median'])}"
def cells(tag,a,i):
 return [next(r for r in rows if r['block']==tag and r['arm']==a and r['group']==k and int(r['rep'])==i) for k in ['front','mixed','crawler']]
add('''# E4.1　原生长生命上的信用时序与更新器容量

**止步，不进入 E4.2。** 预注册的时序选择保留 A，三个新臂均未取得严格胜利。按训练终选保留的 A rep 2（第 23 代中心，208 B）是默认参照，主开发和独立确认均有硬安全失败。三次重复只支持本次预算下的判断。没有证据把失败归为这类共享更新器的理论容量上限。

[预注册](LOCK.md) · [逐种子主开发](results/main.csv) · [确认](results/confirm.csv) · [配对差](results/paired.csv) · [审计](results/audit.json) · [封存 DNA](raw/champion.npz)

**范围缺口**　E3 和 E1c 的 HandRef 入口依赖白名单外的门控、流式学习器及健康基底。白名单中只找到包装脚本、哈希或旧记录，未执行外部依赖，也未用历史结果填补任何一格。两块 L1e-HandRef 均缺测。完整性通过只覆盖实际产物。

![三次重复、主开发分布、权重分叉和独立确认](figures/e4_1_true_cpp_timing_and_capacity.png)

## 一、先看配对胜负

每个重复用相同 24 颗开发种子。个体成功要求全程直立、纯窗净接近速度 ≥40 mm/s 且至少一次捕获。前膝低谷要求全程直立、pre ≥30 且 pure <10。表中速度均用原始物理读数，含翻倒。配对文件另列翻倒后只保留非正纯速的敏感性统计。三重复共用开发种子，72 条观测中只有 24 颗独立环境种子。''')
head('X 相对 Y','前膝成功数差 0 / 1 / 2','配对均差 0 / 1 / 2（mm/s）','均差中位','混合 Δpp','Crawler Δpp','前膝低谷差','X 硬违规 /216','胜出')
for a,b in [('Atau','A'),('B','A'),('C','B'),('C','A')]:
 r=next(x for x in read('verdicts') if x['X']==a and x['Y']==b)
 row(nm(a)+' − '+nm(b),' / '.join(f"{int(r['dn'+str(i)]):+}" for i in range(3)),' / '.join(signed(r['dv'+str(i)]) for i in range(3)),signed(r['median']),signed(100*float(r['mixed'])),signed(100*float(r['crawler'])),r['low'],audit['main_hard_failures'][a],'否' if r['win']=='False' else '是')
add('''
Aτ 绑定上一拍门、活跃特征和 OU，未表达槽停止推进资格迹。它在 rep 0 有收益，另两次反向。前膝 38/72 → 30/72，合并纯速中位 43.60 → 29.27 mm/s，硬安全也失守。按较宽松的时序选择规则，B、C 均沿用 A。这个对照同时改变信用归属与未表达槽的迹更新，无法拆分两者效应。

B 的纯加宽未在任何重复增加至少 3 个成功个体。C 相对 B 少 5 条低谷，前膝成功总数仍为 27/72，只有一次重复达到 +3，均差中位远低于 +10。C_iso 未触发，无法识别新信息与额外乘法参数的相对作用。两级扩容均未建立可靠的尾部收益。

## 二、每次独立演化的结果

每场列出成功数 / 样本数、纯速均值、中位数（mm/s）。★ 为独立训练域 16 条条件选出的代表。最后三列依次为前膝低谷、三场翻倒总数和三场硬违规生命数。完整四分位与修正均值见 [summary.csv](results/summary.csv)。''')
head('臂','rep','来源','终选 F','前膝','混合','Crawler6','低谷','翻倒','违规')
for a in arms:
 for i in range(3):
  f=next(r for r in read('final') if r['arm']==a and int(r['rep'])==i and r['rank']=='1')
  x=cells('main',a,i)
  row(nm(a),str(i)+(' ★' if i==reps[a] else ''),f['gen']+(' 代中心' if f['source']=='center' else ' 代精英'),fmt(f['fit']),*map(val,x),x[0]['low'],sum(int(r['falls']) for r in x),sum(int(r['unsafe']) for r in x))
add('''
### 历史锚点与冻结对照

相同 C++ 二进制与事件流。Explore-Frozen 使用 E3 的门和探索参数，保留均值更新，禁止突触写入。Frozen-Base 只运行底座。E3 的前膝主开发成功数高于任何新臂的代表。历史锚点的选育预算和经历不同，不能用它们估算单一架构改动的收益。''')
def anchors(tag,aa):
 head('冻结对象','前膝','混合','Crawler6','前膝低谷','硬违规')
 for a in aa:
  x=cells(tag,a,reps.get(a,-1))
  row(nm(a)+(' rep 2' if a=='A' else ''),*map(val,x),x[0]['low'],sum(int(r['unsafe']) for r in x))
 row('L1e-HandRef','缺测','缺测','缺测','—','—')
anchors('main',['E1c','E3','Explore-Frozen','Frozen-Base'])
add('''
## 三、同状态分叉

主开发前膝，270 s 控制拍前克隆物理模型、积分状态、动作队列、目标及脑。Z 只把突触 w 清零，P 保留原值，均停写且无 OU。每臂只取训练代表，所有 24 对都入表。''')
head('代表','P 均值','Z 均值','P−Z 均差','P−Z 中位','正 / 负 / 平')
for r in read('pz'):
 row(nm(r['arm'])+' '+r['rep'],*[fmt(r[k]) for k in ['P','Z','mean','median']],' / '.join(r[k] for k in ['positive','negative','ties']))
add('''
四份代表的平均净贡献均为正。B 的代表有最大平均差，但另两份谱系没有复现足以胜出的前膝成功率。这项分叉隔离了已达状态中权重读出的作用，不能单凭它推断从出生开始学习的总效应，也不能保证每条生命都获益。

## 四、独立确认 2201–2216

默认冠军与 A 最佳训练重复完全相同，复用同一组结果。没有另从开发成绩挑选 A，没有把重复的相同轨迹当成第二份证据。''')
anchors('confirm',['A','E1c','E3','Explore-Frozen'])
add('''
前膝 A 相对 Explore-Frozen 多 6 个成功，配对均差 +68.03 mm/s。相对 E1c 少 3 个，均差 −25.80。相对 E3 少 4 个，均差 −38.77。A 的前膝纯速中位数从主开发 49.93 降至 17.95 mm/s。16 颗确认种子只用于报告，未据此替换任何对象。

## 五、安全与测量

四臂主开发的 11 条违规均来自未翻倒 Quad 回切超时。A rep 2 在混合 2117 直到 29,700 ms 仍开门。回切记录为修复后最后一次开门拍的结束时间，30,000 ms 表示观察到窗口边缘。确认时 A 在 2213 健康期写了 3 拍，2215 风暴误醒 2 拍。两种 Quad 损伤在 60 s 前共用轨迹，所以这两颗种子对应四条违规，不能解释成四个独立事件。详见 [违规清单](results/safety_failures.csv)。

活动拍按单生命 p99 再取最大，单位 ms。候选延迟会受系统调度影响。选亲和复测已按记录纳入硬违规，无法保证换次运行恰好复现计时与依赖它的选择。''')
head('臂','选亲最大','超时的代次 /96','终选池最大','超时生命 /768','选中三份在终选集最大','三份主开发最大')
for a,x in audit['latency'].items():
 row(nm(a),f"{x['pool_max']:.5f}",x['generations_over'],f"{x['final_pool_max']:.5f}",x['final_pool_over'],f"{x['selected_max']:.5f}",f"{x['main_max']:.5f}")
add(f'''
所有开发对象的最慢活动拍 p99 在主块为 {audit["main_p99_max_ms"]:.5f} ms，在确认块为 {audit["confirm_p99_max_ms"]:.5f} ms。候选池出现超过 0.2 ms 的生命，不能宣称全流程满足延迟线。坏通道广义驱动力矩、静默动作差和 pure 写入为零。10 万随机组的奇对称、零漂移、局部符号不变及零上下文退化测试均零残差。关闭新增输出后，两体初始完整轨迹逐位对齐。原生回放覆盖 {audit["replay_count"]} 条代表或违规生命，另用仅接收动作的独立物理实现逐拍核对，并替换坏执行器命令测试影子轨迹。

## 六、复现与记账

- [LOCK.md](LOCK.md) 和 lock.sha256 在选亲前生成。CPU 28 线程，MuJoCo 4.2 FP64 物理，原生 float32 控制器。4×3×32×128×4 = 196,608 条有效选亲生命，共 12,976,128,000 子步。终选 3,072 条，202,752,000 子步。轮换场景的当代精英 F 不代表固定测试集的纵向学习曲线。
- 有效选亲各代计时合计 {audit["training_seconds"]:.1f} s，终选 {audit["selection_seconds"]:.1f} s。主开发 1,152 条，确认 192 条，另有 96 次代表 P 重跑和 96 条 30 s 的 Z 分支。沿用冻结底座，未重训。基准、回放与审计不计入选亲。
- B rep 2 第 25 代完成模拟后遇到磁盘写满。核对既有排序、中心、速度和步长后按同一扰动流重算这一代，额外 512 条、33,792,000 子步未重复计入有效预算。首轮该代计时未落盘。原始报错与恢复日志为 results/phase2.log 和 results/resume.log。恢复只改存储，不改变评分、样本和预算。
- 每代 .bin 保存全部候选三组 S、违规与翻倒数、最大 p99、用时及重建校验值。每个 *_archive.npz 含重建并校验的全部 32 个中心和精英。未保留选亲每条生命的完整原始读数，无法仅靠档案独立重算选亲每条 S。终选 16×16 条原始读数保留在 conditions_*.csv 和 *_final.npz。全部 [曲线](results/curve.csv)、[终选](results/final.csv)、[分叉](results/fork.csv) 和 [胜负](results/verdicts.csv) 可查。
- 在本目录用指定虚拟环境执行 `../../../.venvs/gpu_physics/bin/python -B verify.py`。校验 SHA-256、架构测试、各代排序与重建、终选复算、代表原生回放、逐种子配对与胜负。退出码 0 指已交付部分完整性通过。缺测项和科学门限单列。未运行正式考场及任何后续阶段。
''')
write('results/safety_failures.csv',[dict(block=tag,**r) for tag in ['main','confirm'] for r in read(tag) if hard(r,r['group'])])
Path('REPORT.md').write_text('\n'.join(lines)+'\n')
