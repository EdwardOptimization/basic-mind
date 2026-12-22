from analysis import *
def get(file):return list(csv.DictReader(open('results/'+file+'.csv')))
def read(s):return json.loads(Path('results/'+s+'.json').read_text())
def fmt(n):return f'{float(n):.4f}' if abs(float(n))>1e-12 else '0'
def table(head,body):
    def line(c):return '| '+' | '.join(map(str,c))+' |'
    return '\n'.join([line(head),line(['---']*len(head))]+[line(v) for v in body])
def main():
    S={(x['scope'],x['arm']):x for x in get('summary')}
    H={(x['scope'],x['metric'],x['contrast']):x for x in get('paired_holm')}
    def getv(a,k,s='All'):return float(S[s,a][k])
    def summary(scope,labels):
        n={'All':1344,'Hand24':448,'Diagonal':768,'Hand24Diagonal':256}[scope]
        return table(['臂','U','初学 K','回访 K','纯读 cos','纯读 K','通过段','通过率','活跃柱'],[[a,*[fmt(getv(a,k,scope)) for k in ('U','K_first','K_fast','cos_read','K_read_signed')],f"{int(getv(a,'n_pass',scope))}/{n}",f"{getv(a,'pass_read',scope):.2%}",fmt(getv(a,'active',scope))] for a in labels])
    def effect(m,c,s='All'):
        r=H[s,m,c]
        return fmt(r['mean_delta'])+' ('+format(float(r['p_holm']),'.3g')+')'
    def effects():
        return table(['指标','载荷主效应','主干主效应','交互','D − A'],[[k]+[effect(k,c) for c in ('TactileLoad','TrunkRes','Interaction','D-A')] for k in ('K_first','K_fast','gain','cos_read','K_read_signed','pass_read')])
    def cap(a,m):return a if m==16 else a+str(m)
    def sizes():
        return table(['臂','M0','M4','M8','M16','M32'],[[a]+['—' if m==0 and a in 'AB' else fmt(getv(cap(a,m),'K_read_signed'))+' / '+f"{getv(cap(a,m),'active'):.1f}" for m in (0,4,8,16,32)] for a in 'ABCD'])
    def curve():
        rows=get('windows')
        return table(['代数','A','B','C','D'],[[str(l)+'–'+str(h)]+[fmt(r['signed']) for r in rows if r['rep']=='both' and int(r['start'])==l and int(r['end'])==h] for l,h in [(1,5),(21,25),(46,50),(71,75),(75,75)]])
    def damage():
        return table(['臂','损伤前半差','损伤后半差','恢复量','修复后差'],[[a]+[effect(m,a+' vs 0') for m in ['cut_early_gap','cut_late_gap','recovery','repair_gap']] for a in 'ABCD'])
    def direction():
        x={(r['arm'],r['group']):r for r in get('components')}
        return table(['臂','±X','±Y','±Z','对角','对角 K 中 Z 贡献','纯读首秒 → 末秒 K'],[[a]+[fmt(x[a,k]['K'])+' / '+x[a,k]['passes'] for k in ('X','Y','Z','Diagonal')]+[fmt(x[a,'Diagonal']['Kz']),fmt(x[a,'All']['K_1s'])+' → '+fmt(x[a,'All']['K_4s'])] for a in 'ABCD'])
    V=read('verification');t=V['slowest_group']
    report=f"""# S2-H1 灵巧手三轴在手转球

**A、B、D 在冻结纯读时能按目标改变转向，但尚未获得可靠的任意轴转球控制。** 三手等权时，A 的纯读有符号 K 最高，达到 0.1196。它在 1,344 个纯读段中通过 37 段，其中 30 段来自 ±Z。四臂在 ±X 和 ±Y 上合计 1,536 段，均未同时达到 cos ≥ 0.5 和 K ≥ 0.2。方向均值改善与单段操控可靠性有明显距离。

![六面板结果](figures/s2h1_dexhand_inhand_rotation.png)

## 1　四臂主考

A 为平铺，B 为平铺加约束载荷，C 为共享主干加微柱残差，D 为主干残差加约束载荷。每臂 64 个 float32 遗传参数，共 256 B。主考 M=16，32 组相同评估种子，三手各 14 态。学习、回访、纯读分别持续 10、3、4 秒。每个纯读方向单独从同一个回访终点克隆完整状态，关闭探索、招募、写入和传感器适应，保留低通和振荡。U 按三阶段拍数加权，含跳过的起始拍。

{summary('All',arms[:4])}

{direction()}

分轴单元格为 K / 通过段数，单轴组各 192 段，对角组 768 段。按点积三项拆分，A 的对角 K 有约 64% 来自 Z 分量。C 只招募一柱，14 个纯读指令的同终点角速度轨迹最大差为 0，正反方向相消，3 个偶然通过段不能证明按指令控制。分轴和首末秒拆分为事后描述，见 [分量表](results/components.csv) 和 [逐手逐轴结果](results/axis_read.csv)。

## 2　配对主效应

格内为平均差（全局 Holm 调整 p）。载荷为 ((B−A)+(D−C))/2，主干为 ((C−A)+(D−B))/2，交互为 (D−C)−(B−A)。gain 是快速回访减初学，两段时长不同且经历顺序固定，该差值不能单独证明学习效率提升。pass 差为比例差。

{effects()}

"""
    report+=f"""载荷效应在两种架构间差别很大。平铺 B−A 的纯读 K 差为 {effect('K_read_signed','B-A')}，主干 D−C 为 {effect('K_read_signed','D-C')}。C 缺失按指令读取的能力，放大了总体载荷效应。四个冠军各自经过选育，不能从这一对比推断给固定 DNA 增减载荷的因果结果。

统计先在每个种子内汇总，再做 32 对双侧精确 Wilcoxon 符号秩检验，去零，绝对值并列用平均秩。全部 {len(H)} 项放入同一 Holm 家族，显著性阈值 0.05。详见 [配对表](results/paired_holm.csv) 和 [种子表](results/by_seed.csv)。32 个种子估计的是固定冠军的评估差异，四冠都来自第 2 个进化重复。第 75 代 B 的两重复群体有符号分分别为 0.0065 和 0.1384，C 为 0.0064 和 0.1078，架构结论受进化重复数限制。

## 3　新手和新方向

未见是指未进入进化及健康选冠。每个新方向在正式生命内已经历一次学习和一次快速回访。纯读测试的是这些经历留下的控制能力。

### Hand24 全 14 态

{summary('Hand24',arms[:4])}

### 三手的 8 个对角方向

{summary('Diagonal',arms[:4])}

### Hand24 的 8 个对角方向

{summary('Hand24Diagonal',arms[:4])}

## 4　零重训扩容

每格是纯读 K / 快速回访末活跃柱数。M=0 仅有主干。全部从空突触出生，使用同一臂的冻结 DNA。

{sizes()}

"""
    report+=f"""**提高上限到 32 没有带来进一步收益。** A 的 M4→8→16 两次变化分别为 {effect('K_read_signed','A M8-M4')}、{effect('K_read_signed','A M16-M8')}，M16→32 为 {effect('K_read_signed','A M32-M16')}。B 从 4 到 8 改善，16 到 32 为 {effect('K_read_signed','B M32-M16')}。C 所有非零档都只用 1 柱。D 相对纯主干在 M4 已有收益，M8→16 差为 {effect('K_read_signed','D M16-M8')}，M16 与 M32 的平均活跃数及读出完全相同。逐段检查发现，D 的 M16 和 M32 在三手各 32 个种子、每个种子 42 段上的 4,032 个哈希全部相同。C 的 M4、M8 和 M32 与 M16 的对应哈希也全部相同。该阶梯支持部分低容量段的提升，未验证任意放大都能进一步节省经历。各档在线指标见 [总表](results/summary.csv)。

## 5　断肌腱与对照

在初学末从同一状态分支，随机断开 3、4、4 个关节执行器，保留阻尼，42 秒继续写入后修复，再运行 42 秒。表中差值为干预减同期完整手，恢复量为后七段差减前七段差。括号为相对零的全局调整 p。

{damage()}

四臂后半段仍低于健康手，未检测到损伤期间差距显著缩小。修复后 A 仍有显著缺口，其他臂的差异未达显著，仍不足以判定已完全恢复。

{summary('All',['D']+arms[18:])}

禁止从出生写入突触与价值后，纯读 K 约为零。输入反向目标时 K 反号。D 相对这两项的纯读差分别为 {effect('K_read_signed','D vs D-NoPlastic')} 和 {effect('K_read_signed','D vs D-WrongTarget')}。自他感官同时放大两倍时差为 {effect('K_read_signed','D vs D-DoubleScale')}，未检出差异，未做等效性检验。此对照检验单位变化，物理目标仍为 1 rad/s。

## 6　Gate 0、训练与封存

- 60 g 复合球保留原几何，指根半径 81 mm。初次短测多指轻触，延长观察出现滚偏。最终让球面落座，按指尖几何留约 1 μm 间隙。两训练手无初始穿模，180 秒静置 U=1，落座 10 秒后至结束每步至少 4、5 指接触。软接触下的微小压缩与初始几何重叠分开。沿用 H0b 碰撞掩码，未模拟指间碰撞。Hand24 仅在建模时单步静检，接触、穿模与警告均为零。
- 初版周期激励有轴仅 0.497 rad/s。最终以 0.32 幅值、0.65–2.5 Hz 混合随机激励，原生与 Warp 共八流，角速度协方差全为 3/3，轴标准差最低 0.855 rad/s，U=1，零溢出。静置两阶段 |K| 最大 0.000112。随机抖动以每手 32 个独立样本估计期望，Hand16 两阶段 0.00039、0.00090，Hand20 为 0.00019、−0.00129。**均值过门，单条不保证**，第二阶段 4/64 条 |K| ≥ 0.02，最大 0.02335，另有周期激励单条达 0.03911。即使 K 期望为零，生命末的截零仍允许正适应度，须核对有符号值。
- 物体角速度转到掌系，RMS 感官 ε=1e−7，内源误差取三轴感官与目标之差的均方根。寻址用 0.04 低通，8 维背景反射直通，局部学习按柱概率门控。真实 FP32 qfrc_constraint 从第 6 项后逐关节核对。它也含关节限位反力，悬空但触限时不能保证为零。500 拍同流 GPU/C++ 最大动作差 9.72×10⁻⁷。每臂每维 48 组全关节加背景置换差为零，外部 v±1000 全状态差为零。合成 24 通道不含未见形态。尺度相对误差最大 3.06×10⁻⁶，重塑极差 3.55×10⁻¹⁵，断裂压力测试 40,000 次执行器广义力矩严格为零。
- 50 Hz，每拍 4 个 5 ms 子步。每生命 12×10 秒跳前 20 拍，20×3 秒跳前 10 拍。掌外当拍记零，段内先平均 2ω·z/(‖ω‖²+‖z‖²+1e−8)，再按阶段均分，适应度 U³ max(0,0.3 K₁+0.7 K₂)。U 采用全拍留掌率。复合球的运动、接触和臂内学习都连续进行。
- RTX 5080，Warp FP32 cone=0。第一次第 3 代触及 Newton 8 次上限，升至 32 后从头重跑。第二次第 18 代发生约束溢出，69 行超过 64，整代丢弃，扩至 96 后从逐位核验的第 17 代状态续跑。保留 [第一次记录](RETRY.md) 与 [第二次记录](RESUME.md)。正式 75 代全部零溢出，1,228,800 条生命，平均 U=0.999948。正式耗时 4,334.88 秒，计入失败尝试的批次时间约 4,526 秒（不计编译和预热）。GPU 两次运行同种子记录未逐位相同，独立验收以保存的分数重放更新。
- 下表为两个重复等权的群体有符号均分，详细适应度、活跃柱见 [逐代记录](results/evolution.csv)。

{curve()}

原生 C++17 MuJoCo 4.2.0 FP64、cone=1，健康种子 8217–8232，32 个候选各两手，1,024 条生命。[选冠表](results/health.csv) 中 A、B、C、D 适应度依次为 0.14850、0.13915、0.10392、0.13820。通过工程门并写入 [四冠锁](LOCK.md)、champion.sha256 和 frozen.sha256 后，才在正式考核中加载 Hand24 并生成对角轴。种子 8101–8132 共 21 配置 × 3 手 × 32 组，含 28,224 个独立终点读出克隆。

## 7　独立验收

在实验目录执行 `python3 -B verify.py`。重新编译原生库，从训练分数独立重放 75 代排序与参数更新，复算全部候选、选冠、在线、纯读、损伤和容量组。共 {V['hashes']:,} 个分段轨迹 SHA256 逐位一致。另从逐拍物理量复算 K、cos、通过与 U。断肌腱全子步共 {V['cut_checks']:,} 次断言严格为零。精确检验再用独立秩与整数子集计数复算，所有 Holm 结果一致。验收状态为 {V['status']}。

原始运行最慢分组 p99 为 {t['group_ms']:.5f} ms（A32、Hand24、快速回访），单生命分阶段最慢 p99（B32、Hand24、初学）为 {V['max_life_p99_ms']:.5f} ms，低于 20 ms。仅计脑核，未含物理积分与文件写入。见 [逐段哈希](results/bouts.csv)、[计时](results/latency.csv) 和 [验收结果](results/verification.json)。

`sha256sum -c checksums.sha256` 核对交付清单。清单不收缓存、临时目录、HOME、字体和超过 30 MB 的文件。大体积选冠档另由 frozen.sha256 覆盖。协议和变量释义见 [初始锁](LOCK.initial.md) 与 [分析细则](experiment.md)。
"""
    Path('REPORT.md').write_text(report)
if __name__=='__main__':main()
