from analysis import *
def read(name):return list(csv.DictReader(open('results/'+name+'.csv')))
summary={(r['scope'],r['variant']):r for r in read('summary')}
tests={(r['scope'],r['metric'],r['contrast']):r for r in read('paired_holm')}
def table(headers,rows):
    return '\n'.join(['| '+' | '.join(map(str,L))+' |' for L in [headers,['---']*len(headers),*rows]])+'\n'
def score(scope,names):
    fields=['active','K_fast','cos_read','K_read_signed','pass_read','pass_S0','U_fast','U_read']
    return table(['条件','实际柱数','快速 K','纯读 cos','纯读 K','通过率','S0 通过率','回访正立率','纯读正立率'],[[n,*[format(float(summary[scope,n][k]),'.5f') for k in fields]] for n in names])
def effect(pairs,keys=metrics):
    def cell(r):return f"{float(r['delta']):+.5f} ({float(r['holm']):.3g})"
    return table(['范围','比较',*keys],[[s,n,*[cell(tests[s,k,n]) for k in keys]] for s,n in pairs])
def training():
    d=read('recruitment')
    rows=[]
    for i in [1,15,30,45,60,75]:
        z=[x for x in d if int(x['generation'])==i]
        rows.append([i,*[' / '.join(f"{float(u['active']):.2f}" for u in z if u['arm']==a) for a in arms]])
    return table(['代','A','B','C','D'],rows)
def champions():
    return table(['臂','重复（从 1 起）','来源','健康适应度','健康 K2','健康柱数'],[[r['arm'],int(r['rep'])+1,r['slot'],*[f'{float(r[k]):.5f}' for k in ['fitness','K2','active']]] for r in read('selection') if int(r['selected'])])
def main():
    audit=json.load(open('results/verification.json'))
    text=f"""# S2-S1　共享运动主干与零初始化残差微柱

**这份冻结 DNA 用得上少数残差柱。把上限从 8 提到 64 没有继续增加实际容量，因而没有显示持续扩容收益。** D 的三体快速回访 K 从纯主干的 0.00128 升到四柱的 0.07431，纯读 K 从 −0.00002 升到 0.14481。两项都通过全局校正。D64 仅招募 2–6 柱，平均 3.75。未见身体上方向一致，单独的配对检验没有通过全局校正。

![训练招募、盲考扩容与未见体迁移](figures/s2s1_trunk_residual_scaling.png)

## 1　训练和选冠

A/B 为平铺，C/D 共享常开运动主干。A/C 全局更新，B/D 按路由概率更新。输入仅含传感量与目标，外部 v 不参与。四组都使用同一 64 个 FP32 有效位点，展开到带保留槽的布局后读取 g[70]。两主干振子突触与 IMU、dq 共用 bal，价值基线复用 lr。新柱出生自身输出为零，归一化仍可能改变旧柱贡献。没有据此假定整体动作连续。

Gate 0 在两个训练体、每臂 4096 条生命上覆盖全部 1–16 柱，初代 g[70] 样本标准差 0.9871。这说明覆盖足够，不能推出柱数均匀。低阈值非盲探针两体最少 64 柱。静止及抖动两期绝对均值最高分别 0.000032、0.00767。初次关节误差为零，额外 IMU 置换 A/C 约 1e−14，未放行。原生两处场距与 IMU 内积补排序后完整复测，关节和 IMU 置换以及 ±1000 注入误差均为零，500 拍最大动作差 3.8821e−6，单位缩放最大 0.370%，均匀等状态 LocalGate 总重塑极差 7.11e−15，断腿力矩为零。初次证据在 gate0_first。总重塑不变仅指标准化探针。

RTX 5080，Warp FP32，cone=0，njmax=96。75 代 × 16384 条 180 秒完整生命，每臂两个独立重复，每重复 512 镜像对，双训练体。下表为当代终点 active 均值，每格按重复 1 / 2 排列。逐代 K1、K2、有符号均分、适应度、阈值及饱和率见 [recruitment.csv](results/recruitment.csv)。

{training()}
D 在最后十代的两重复平均 16.00 / 4.48 柱，K2 分别约 −0.00039 / 0.01646。平铺组也大量招募。以第 55、65、75 代均值及第 46–75 代单次最佳构成每臂八候选。两训练体 × 健康种子 7001–7016，按 U max(0, 0.25 K1 + 0.75 K2) 平均值选冠。

{champions()}
冻结见 [LOCK.md](LOCK.md)。冻结后同一工程门一次通过，最大动作差 1.593e−6，置换误差零。随后才引入未见输入。D 胜者来自少柱重复，不能将其成绩归因于招募越多越好。

## 2　冻结扩容与迁移

原生 C++17，MuJoCo 4.2.0 FP64，cone=1。32 个配对种子 8101–8132，每体每档独立从零出生，扩容不改 DNA。四坡按躯干受世界系水平恒力模拟，力为体质量乘 2 m/s²。目标和速度在机体系，K 为 2 v·z/(||v||²+||z||²+1e−8)，非全子步正立计零。前 240 秒先 16 主航向态再 16 对角态，每段 375 拍去前 20。随后 32 段各 100 拍去前 10。第 304 秒复制物理与脑状态，连续 32 段各 200 拍去前 20，冻结噪声、招募、突触和适应，振子与路由继续前向。纯读能检验冻结后行为，不能单独区分逐态记忆、通用反馈与运动惯性。

### 三体等权，全部 32 态

{score('all',[a+str(m) for a in arms for m in ladder[a]])}
预注册通过率按段均 cos>0.5 且 K>0。该定义对接近静止的漂移很敏感，D-NoPlastic 也有 37.5%。另列 S2-S0 定义 cos≥0.5 且 K≥0.2 作描述性核对，早冻通过率为零。判读优先看有符号 K 和 cos，未替换注册检验。

**稳定性代价明显。** D0 回访与纯读正立率均为 98.96%，D64 降至 61.22% 和 56.19%。计分已将非正立拍记零，仍不能把方向与速度的改善解释为整体生存更稳。D64 在 304 秒前平均每关节累计重塑为残差 213.36、公共通路 28.28，数值是权重绝对增量之和。

D4 已在 96 条生命中的 82 条复现 D64 的分段与逐拍记录。D8 起全部 96 条的逐拍 active、两路重塑和分段数组与 D64 相同，见 [saturation.csv](results/saturation.csv)。这个平台期表示更高上限未被使用，无法回答真正使用数十柱的 DNA 能否获益。

### 未见 16 个对角态，三体等权

{score('novel',['D'+str(m) for m in ladder['D']])}
### 未见 Hex12，全部 32 态

{score('transfer',['D'+str(m) for m in ladder['D']])}
同时限定 Hex12 与未见航向时，D64 快速 K 0.05058、纯读 K 0.12459，属描述性分项。每体逐态记录见 results/states_*.csv。

## 3　全局统计和对照

各单元为配对均差（双侧精确 Wilcoxon 的全局 Holm 校正 p）。先在生命内取均值，再按体等权，统计单位是 32 个种子。零差剔除，并列用平均秩，全零 p=1。888 项合并校正，{audit['rejected']} 项通过 0.05。重复的相同对比仍保留在检验族中。完整结果见 [paired_holm.csv](results/paired_holm.csv)。all、novel、transfer 分别表示三体全部态、三体对角态、Hex12 全部态。

{effect([(s,n) for s in scopes for n in ['D4-D0','D64-D0','D64-D4','D64-D8','D64-D16']])}
### M16 因子对照与干预

主干效应为 ((C−A)+(D−B))/2，局部门控效应为 ((B−A)+(D−C))/2，交互为 (D−C)−(B−A)。只反映四份分别选拔的冠军，种子不能代替独立进化重复。

{effect([('all',q+'_16') for q in ['TrunkRes','LocalGate','Interaction']])}
{score('all',['A-Injury','B-Injury','C-Injury','D-Injury','C-NoPlastic','D-NoPlastic','D-WrongTarget','D-DoubleScale'])}
{effect([('all',n+'_vs_intact') for n in variants if '-' in n],metrics[:3])}
损伤为 120–240 秒首对关节执行力矩置零，240 秒恢复。D 损伤期 K 从 0.09249 降到 0.03964，修复后回访和纯读仍低于健康配对。早冻同时关掉学习、招募和噪声，无法单独识别突触可塑性。目标旋转只改脑输入，计分不变。倍速输入的差异未通过校正，不能据此断言严格尺度不变。

## 4　独立验收与复查

从本目录运行 `python3 -B verify.py` 与 `sha256sum -c checksums.sha256`。重放从每代原始记录重新计算秩、更新、候选和冠军，未重复运行 GPU 物理。控制拍计时不纳入逐位比较。重编译后对 1024 条选冠、2880 条正式生命复算 {audit['hashes']} 份摘要（含 2880 个克隆快照），另对逐拍与分段数组逐位比较。全程约束峰值 {audit['max_constraints']}、溢出 {audit['overflows']}，损伤关节子步 {audit['broken_joint_substeps']:,} 次，最大力矩 0。最慢单生命控制器 p99 为 {audit['worst_life_p99_us'][0]:.3f} µs，见 [verification.json](results/verification.json)。独立整数生成函数重算全部精确检验与 Holm 校正。验收通过只支持可复现性。

原始压缩数组位于 raw。分段和逐拍字段见 [protocol.md](protocol.md)。脚本、失败记录和封存索引同目录保存。所有结论限于本次种群、身体和生命流，未追加实验。
"""
    Path('REPORT.md').write_text(text)
if __name__=='__main__':main()
