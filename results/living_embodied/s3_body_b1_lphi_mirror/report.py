from analysis import *
with open('results/paired_holm.csv') as src:rows=list(csv.DictReader(src))
p={r['test']:float(r['holm']) for r in rows}
def fmt(v):return f'{v:.3g}'
def tab(header,data):
 print()
 print('| '+' | '.join(header.split())+' |')
 print('|'+'---|'*len(header.split()))
 for r in data:print('| '+' | '.join(str(v) for v in r)+' |')
 print()
m={b:life(b) for b in bodies}
def records():
 for b,n in zip(bodies,['Quad8','Crawler6','Hex12']):
    for i,l in enumerate('AB'):
        yield b,n,l,slice(3*i,3*i+3)
def val(b,s,k,label='Plastic'):
 return m[b][label][k][slice(None) if label.startswith('MirrorOff') else s].mean()
def f(b,s,k,label='Plastic'):
 return f'{val(b,s,k,label):z.4f}'
def pair(b,s,k1,k2,label='Plastic'):
 return f(b,s,k1,label)+' → '+f(b,s,k2,label)
print('''# B1｜288 B 局部镜像提高了部分方向精度，未带来额外的断肢修复收益

**结论**　对这六份冻结冠军，Mirror-Body（B）在 Quad8 和未见的 Hex12 上方向更准。Hex12 严格通过率从 46.5% 升至 52.6%，综合投影 K 却从 0.0656 降至 0.0426。两个控制器在这两种身体上均有显著的在线修复收益。没有身体显示 B 的修复增益显著超过 Spinal-3F（A）。双手转球迁移很弱。

![B1 六面板](figures/s3_body_b1_lphi_mirror.png)

### 1　完整身体与重载

每格平均 3 份冠军 × 32 个配对生命。K 是六段有向速度投影的均值，倒置时记零，混合 m/s 与 rad/s。X、Y 用 mm/s，偏航用 rad/s。严格率按方向统计，要求投影 >0.01 且余弦 >0.5。停车为零意图三轴速度范数 RMS，U 为 114 秒正立比例。ATP 为活动期平均平方指令，不能换算成焦耳。重载只增大躯干质量和惯量。''')
tab('身体 臂 K X Y 偏航 cos6 严格率 停车 U ATP 重载K',[[n,l,f(b,s,'K'),*[f'{val(b,s,k):.2f}' for k in ['X_mm_s','Y_mm_s']],f(b,s,'yaw'),f(b,s,'cos6'),f'{val(b,s,"strict"):.1%}',f(b,s,'stop'),f'{val(b,s,"U"):.1%}',f(b,s,'ATP'),f(b,s,'K','Heavy')] for b,n,l,s in records()])
print('''下表为 B 减 A 的全局 Holm 校正 p 值。Crawler6 与 Hex12 的综合投影下降显著。速度差尤其受 A202 影响，Hex12 上三个配对进化重复的 B−A 分别为 −0.0014、−0.0697、+0.0020。重载 Hex12 上 B 仍较慢。没有证据表明 B 更耐重载，停车也未见显著优势。''')
tab('身体 K cos6 严格率 停车 重载K 修复DiD 接回晚期',[[n,*[fmt(p[b+'.BA.'+k]) for k in ['K','cos6','strict','stop','Heavy','DiD','re_late']]] for b,n,l,s in records() if l=='A'])
print('''### 2　真实断肢与接回

每条腿两个关节，切断 gear 并把阻尼改为 10。每次受伤 1,500 tick × 4 子步 × 2 轴，所有检查的实际关节驱动力矩精确为零。早晚各 15 秒，同一指令顺序。NoHeal 在受伤时冻结学习，保留动态状态、感觉归一化、惊讶和同一随机扰动流，噪声幅度仍可随各自轨迹变化。DiD 为可塑组晚减早再扣除 NoHeal 晚减早。接回后恢复原 gear 和阻尼，持续学习。''')
tab('身体 臂 受伤可塑K 受伤NoHealK DiD 校正p 接回K 接回变化p',[[n,l,pair(b,s,'early','late'),pair(b,s,'early','late','NoHeal'),f(b,s,'DiD'),fmt(p[b+'.'+l+'.DiD']),pair(b,s,'re_early','re_late'),fmt(p[b+'.'+l+'.re_gain'])] for b,n,l,s in records()])
print('''B 的 Quad8、Crawler6 接回晚期显著低于早期，无法据此声称平滑恢复。两个 15 秒均值也不足以检验瞬时平滑性。

### 3　镜像是否识别了受伤

伤前最后一秒对比切断生效后第一秒。噪声比为每生命 σ 后/前再平均，伤前冻结阶段只计算潜在幅度，不注入噪声。范数为各通道前向列的二范数，在伤前和受伤末端取组均值。''')
tab('身体 B惊讶 噪声比 断肢范数 健肢范数 范数变化差p 正常K 关镜K 关镜DiD',[[n,pair(b,s,'surp_pre','surp_post'),f(b,s,'wake'),pair(b,s,'cut_pre','cut_late'),pair(b,s,'live_pre','live_late'),fmt(p[b+'.B.norm_delta']),f(b,s,'K'),f(b,s,'K','MirrorOff'),f(b,s,'DiD','MirrorOff')] for b,n,l,s in records() if l=='B'])
print('''初始样本 Gate 0 的惊讶上升没有保留到冠军。Hex12 惊讶和噪声反而下降，校正 p 分别为 6.71×10⁻⁸、7.85×10⁻⁵。站立末期实测速度很小会放大相对误差，盲测前后还同时改变了意图和扰动开关，不能把前后差单独归因于切断。未发现断肢列范数选择性下降至零。

关闭 B 的镜像与惊讶后三体 K 都显著降低（校正 p ≤ 2.25×10⁻⁷），DiD 变化均不显著。这个消融表明 B 依赖共同进化的镜像通路。它不能替代与独立进化的 A 比较，也不能分离前向、逆向和探索各自的作用。''')
tab('身体 臂 正常K 从出生冻结K 错意图K 速度翻倍K',[[n,l,*[f(b,s,'K',label) for label in ['Plastic','NoPlastic','WrongIntent','DoubleScale']]] for b,n,l,s in records()])
print('''从出生冻结或循环错轴都明显损害表现。逐生命速度翻倍与正常 K 最大差为零。

### 4　双手转球｜跨机械域诊断

直接使用同一批 288 B 文件，无手部进化或参数调整。按 S2-H2 原生 60 g 球、0.32 指令比例、世界系角速度和 14 向流程。每生命从零学习 14×500 + 14×150 tick，随后从同一状态克隆 14 份，各冻结测试 200 tick。零样本指跨域不再进化，仍允许个体内学习。每线 16 个配对种子。K 为持球时 2ω·z / (‖ω‖² + ‖z‖² + 10⁻⁸)，掉球记零。X、Y、Z 是每对正负轴的平均分，另含八条对角线。通过需 K ≥0.2 且余弦 ≥0.5。''')
hands=[]
for b in ('hand16','hand24'):
 x=np.load('raw/'+b+'.npz')['x'].reshape(2,3,16,8).mean((1,2))
 for i,v in enumerate(x):hands.append([b,'AB'[i],*[f'{v[j]:.4f}' for j in [0,1,2,3,7,4]],f'{v[5]:.2%}',f'{v[6]:.1%}',fmt(p[b+'.BA.K'])])
tab('身体 臂 K X Y Z 对角线 cos14 通过率 持球率 臂间p',hands)
print('''持球率高，14 向通过率均不超过 2.24%。两种手的臂间 K 差异均未通过校正。results/hands.csv 沿用的 cos6 列在手部表示 14 向余弦。

### 5　证据边界与复核

- 每个生命种子先平均三个进化重复，再做双侧精确配对 Wilcoxon，去零、并列取平均秩，共 83 项全局 Holm。显著性只针对这些冠军的生命种子分布，每臂只有三个独立进化种子。见 [逐线表](results/by_line.csv) 与 [全部检验](results/paired_holm.csv)。
- 两臂均为 72 个 float32，无形态或通道身份输入。脊髓矩阵与两更新率占满 12 槽，两个增益安排在 52–53。零意图令期望基底归零，本体反馈仍可驱动关节。控制器和先验见 [先验账本](PRIORS_LEDGER.md)。手部 XML 来自 s2h2_dexhand_balanced_3axis/raw，Hex12 来自 s3b1_isomorphic_streamblock_3d/raw，均在 [冻结](LOCK.md) 后通过夹具复验才引入，来源文件摘要见 [模型清单](models.sha256)。
- RTX 5080、Warp FP32、cone 0，384 个体 × 4 世界 × 2 身体，450 代用时 2,732.44 秒。前 25 代共享固定先验，后 50 代联合进化。原生 C++17 FP64、cone 1 选拔，84 个候选均通过数值资格。冻结后 500 tick 夹具最大动作误差 2.68×10⁻⁶ 以内，48 次通道置换与外部标量注入误差为零。详见 [初锁](LOCK.initial.md) 和 [复验](results/postfreeze.json)。
- [验证日志](results/verification.log) 记录源码重编译、2,016 条选择和 4,224 条盲测轨迹的逐位复验、450 次优化器重算及统计核对。进化重算从保存的世界适应度出发，不声称 GPU 接触求解器逐位可重演。raw 共 6,469,537 字节。复核命令为 `python3 -B verify.py` 与 `sha256sum -c checksums.sha256`。B1 至此停驻。''')
