import runtime,csv,json
import numpy as np
from pathlib import Path
def read(s):return json.load(open('results/'+s+'.json'))
def csvread(s):return list(csv.DictReader(open('results/'+s+'.csv')))
S={(r['scope'],r['arm']):r for r in csvread('summary')}
def tab(labels,cols,head,scope='All'):
    names=['组别']+head.split()
    assert len(names)==1+len(cols.split())
    out=['|'+'|'.join(names)+'|','|'+'|'.join(['---']+['---:']*(len(names)-1))+'|']
    for a in labels:
        r=S[scope,a]
        out.append('|'+a+'|'+'|'.join(f'{float(r[k]):.6f}' for k in cols.split())+'|')
    return '\n'.join(out)
def tier(a):return [a+s for s in ('4','8','','32','64')]
def mat(labels,scope='All'):
    return tab(labels,'active read_U cos6D rel_err6D rel_pass6D read_K signed_read','活跃柱 U 余弦 相对误差 通过率 K 有符号投影',scope)
q=read('verification')
cap=read('capacity_audit')
holm=csvread('paired_holm')
sig=[r for r in holm if int(r['reject'])]
assert len(sig)==q['significant']
sigrows='\n'.join('|{scope}|{metric}|{contrast}|{mean_delta:.6f}|{p_holm:.5g}|'.format(**{**r,'mean_delta':float(r['mean_delta']),'p_holm':float(r['p_holm'])}) for r in sig)
stats=('|范围|指标|配对差|均差|校正 p|\n|---|---|---|---:|---:|\n'+sigrows if sig else '全局校正后没有拒绝项。')
text=f'''# S2-H0b　灵巧手六维操控与零重训扩容

{Path('conclusion.md').read_text()}

![六面板实验图](figures/s2h0b_dexhand_scaling.png)

## 1　门禁和两处修改

按 S2-H0 合并护缘方案复用引擎及通道测试。几何、摩擦、碰撞掩码与关节不变，球体 45.6 g，加六个各 2.4 g 的胶囊，总重 60 g。手指间、手指与掌底之间沿用碰撞过滤。掌内定义为水平半径小于 85 mm、高度 15–135 mm。Hand24 仅新建时执行一次静态单步，零初始穿模和警告。其后直到四冠冻结均不载入，预检 24 通道是训练手速度加合成信号。

A、B 用原始 14 维平方距离乘负 β。C、D 招募与路由距离均改为 √(d²/14)，路由对距离加 .02 取对数后乘负 β。新奇度以 .05 更新，阈值为 .02 + .58 gate(2 tanh(g70/2))。A、C 的柱突触更新系数为 1，B、D 为本柱路由概率。有效直接载荷按原口径为 252/256 B，保存容器仍是 72 个 float32 槽。未加基因，外部适应度不传入脑内。

- 两手 × 原生与 Warp × 两条 180 s 激励均为 6/6 满秩、全子步 U=100%、零警告与溢出。原生随机激励下 vz 标准差均值依次为 4.06、9.13 mm/s，Warp 为 2.39、4.50 mm/s。对照旧报告中原生 6.92、4.75 mm/s，减重后两手变化方向不一致。满秩不足以证明可控夹抬。
- 40,000 次断肌腱关节子步力矩均严格为零。初始 36 种臂、通道数和容量组合各测 500 拍，GPU 与 C++ 最大动作差 1.2331×10⁻⁶，招募计数一致。每组 48 次全关节置换最大误差 0。外部 v=±1000 全状态差 0。0.1 与 10 倍缩放最大相对 L2 误差 0.00982%。LocalGate 受控总重塑极差 7.11×10⁻¹⁵。
- g[70]=−3，独立 32 个六维探针方向，每态 250 拍。使用训练手物体速度和位置记录，其他未填入通道置零，另配探索噪声。两手的 C、D 均在 8,000 拍内达到 64 柱。这是开放环通道测试，未使用正式盲态。

## 2　训练和选冠

RTX 5080，MuJoCo Warp 4.2.0，FP32、cone=0、Newton 8 次迭代。每代每臂 2 个独立搜索重复，各 512 组镜像对。两手分别批量 8,192，合计 75 × 16,384 = 1,228,800 条完整生命，44,236,800,000 物理子步。每拍 20 ms，物理步 5 ms。每代打乱 16 态并续接 8 态，24 段各 7.5 秒。四臂、同一镜像对共享随机流。每手适应度为 U×K，两手取均值。六轴基元尺度为 25、25、9 mm/s 及三个 0.55 rad/s，另有三个耦合态和刹停。实际与目标角速度均乘 0.045 m。移动拍按掌内 max(0, 2s·z/(‖s‖²+‖z‖²)) 计分，掌外记 0。仅上一段均分 ≥0.2 才给低速刹停分。严格静止序列得零，随机运动仍可因负值截断获得正分。

75 代单调计时 {read('timing')['evolution_s']:.2f} 秒（59 分 11 秒），不含预热、选冠及盲考。主机 UTC 时间戳跨度约 57 分 19 秒，两种时钟相差约 112 秒，采用计算进程记录的单调耗时。全程峰值全局接触 23,971/131,072、单世界约束 47/64，溢出和非有限报警均为零。训练平均 U=99.999966%，单条最低 64.91%。首十代至末十代群体均分 A 0.13116→0.14046，B 0.13177→0.14202，C 0.12604→0.14125，D 0.12617→0.13960。代间顺序会改变难度。

每重复保留 55、65、75 代更新后均值和 46–75 代最佳个体。MuJoCo 4.2.0 原生 C++17 FP64、cone=1 下，用 8217–8232 × 两手完成 1,024 条健康验证，候选从 0 编号。A4、B1、C6、D2 分别取得 0.142616、0.143754、0.141884、0.141773。冠军原生通道门通过后写入 [冻结锁](LOCK.md) 和两份摘要。训练末代 D 两个重复分别只用 1 柱和全部 16 柱，健康验证选中了前一重复的 75 代均值。没有按盲考结果重新挑选。

## 3　配对盲考

每组 8101–8132 × 3 手，各 32 态连续学习两遍，每遍 240 s，16 个未见耦合方向在冻结后首次生成。按同一顺序复现第二遍以控制态难度。终点克隆打乱全 32 态做 240 s 纯读，禁止探索、重塑、招募、中心与统计量更新，保留递归动态。下表为三手等权。cos6D 仅平均 31 个有方向态。移动拍相对误差为 ‖s−z‖/√(‖s‖²+‖z‖²)，刹停为 √(1−刹停分)。全段掌内、平均误差 ≤.75 且平均余弦 ≥.5 才通过，刹停用 K≥.5 替代余弦。误差与通过率涵盖全部 32 态。有符号投影保留负分，只看移动态。

{mat('ABCD')}

### 未见形态 Hand24

{mat('ABCD','Hand24')}

{tab('ABCD','unseen_cos unseen_err unseen_pass unseen_early unseen_late unseen_gain','未见余弦 未见误差 未见通过率 首遍K 次遍K 增量','Hand24')}

### 同一 DNA 的五档容量

C 和 D 无后缀表示 M=16。各档从零突触出生，不更新 DNA。重塑为两遍学习每拍每关节绝对权重变化和的累计。未见态在线效率以第二遍与第一遍的配对 K 差衡量。首次遇见的前 8 态、后 8 态另见 summary.csv 的 first8 和 last8。

{mat(tier('C')+tier('D'))}

{tab(list('AB')+tier('C')+tier('D'),'remodel unseen_early unseen_late unseen_gain unseen_cos unseen_pass unseen_err','总重塑 首遍K 次遍K 增量 未见余弦 未见通过率 未见误差')}

### 切断肌腱、恢复与修复

第一遍结束时克隆，第二遍前 180 s 对三手分别切断 3、4、4 个关节，阻尼调为原值 20 倍，最后 60 s 恢复。与健康分支按种子、目标和探索噪声配对。早期和晚期为受伤首、末 60 秒，恢复量为晚期伤健 K 差减早期伤健差。修复差为修复后减同期健康。断言只针对执行器广义力，关节仍可在接触力下被动运动。

{tab('ABCD','cut_early cut_late repair injury_drop recovery repair_gap','伤早K 伤晚K 修复K 早期伤健差 恢复量 修复差')}

### 干预对照

早冻从第 60 秒开始维持突触和价值，继续其他适应。错目标将目标编号加 7 模 32，按原目标评分。双倍同时放大输入和计分目标，考察闭环速度跟随。特征的单位不变性无法保证机构的实际速度翻倍。

{tab(['B','B-NoPlastic','D','D-NoPlastic','D-WrongTarget','D-DoubleScale'],'learn_K2 read_K signed_read cos6D rel_pass6D rel_err6D','在线次遍K 纯读K 有符号投影 余弦 通过率 误差')}

## 4　统计与独立验收

以 32 个种子为配对单位，三手先等权，Hand24 另列。全局 {q['holm']} 项双侧精确 Wilcoxon，去零、并列平均秩，Holm 校正后 {q['significant']} 项达到 .05。主效应取边际差，交互为半差中差。通过率先还原整数计数。推断范围限于这四个冻结冠军与给定环境，没有独立重复整套进化。所有未拒绝结果均不构成等效证明。

{stats}

首个串联进程在验收重放到 A 臂三手后收到终止信号（退出码 143），未据此签发验收。复核训练与盲考封条后，从头单独执行 verify.py，以下按完整重放计。

原生选冠约 {read('selection')['seconds']:.1f} 秒，盲考约 {read('blind_time')['seconds']:.1f} 秒，独立重放约 {q['seconds']:.1f} 秒。核验从源码重新编译，按保存的 GPU 原始 U、K 重算 75 代排名、均值、候选池与冠军，未重新运行 GPU 演化。逐位比对 {q['hashes']:,} 条原生分支 SHA-256、逐拍招募与重塑及分段结果。正式受伤共 {q['checks']:,} 次关节子步零力矩断言。按组与阶段最慢控制拍 p99 为 {q['worst']:.6f} ms，单生命分阶段最慢 p99 为 {q['worst_life']:.6f} ms。只计 Brain.tick，计时受调度影响，单独重算分位数，不入轨迹哈希。独立排名与整数动态规划复算全部精确 p 和 Holm 值。

在本目录执行 `python3 -B verify.py`，再执行 `sha256sum -c checksums.sha256`。计算协议见 [PROTOCOL.md](PROTOCOL.md)，逐种子与逐态见 [per_seed.csv](results/per_seed.csv)、[recall_states.csv](results/recall_states.csv)，完整检验见 [paired_holm.csv](results/paired_holm.csv)。原始压缩数组中 metrics 各列为 U、K、余弦、误差、通过、末柱数、重塑、力矩检查数、掌内拍数、有符号投影、累计物理步。series 末轴为逐拍活跃柱数和重塑量。盲考段序依次为两遍学习、纯读，主臂另附损伤分支。

本批到此停驻。
'''
Path('REPORT.md').write_text(text)
