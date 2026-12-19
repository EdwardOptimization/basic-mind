from analysis import *
def report(d,a):
    s=d['summary'].set_index(['task','arm','suite','model','group','metric'])
    c=d['contrasts'].set_index(['task','arm','suite','model','group','metric'])
    def val(task,arm,suite,k,metric,group='all'):
        return s.loc[(task,arm,suite,names[k],group,metric),'mean']
    def op(j,k,m):return val('open','transpose' if j=='Reversed-Scale' else 'normal',j,k,m)
    def tr(j,k,m):return val('track','PostureTrack',j,k,m)
    def walk(j,k,arm=end,m='speed',g='all'):return val('walk',arm,j,k,m,g)
    def test(task,arm,j,k,m,g='all'):return c.loc[(task,arm,j,names[k],g,m)]
    def good(r,sign):return r.holm<.05 and sign*r.delta>0
    first=[];second=[];third=[]
    for j in trees[1:]:
        first.extend([test('open','normal',j,3,'ten'),test('track','PostureTrack',j,3,'mse')])
    second.append(test('open','transpose','Reversed-Scale',0,'ten'))
    for j in ['Pooled','Scale']:
        for g in ['reverse','all']:third.append(test('walk',end,j,3,'speed',g))
    verdict=[
        all(good(r,-1) for r in first) and all(op(j,3,'one')<=op(j,0,'one') for j in trees[1:]) and op('Scale',3,'ten')<=op('Scale',0,'ten') and op('Scale',3,'auc')>=.97,
        good(second[0],1) and max([a['raw_stars'][1]]+list(a['reroot'].values())[2:])<1e-6,
        all(good(r,1) for r in third[:2])]
    result=['通过' if v else '未通过' for v in verdict]
    lines=['# Living Cerebellum B6｜无向均值消息与小分叉训练','',
        f'**枢纽泛化{result[0]}，反向不变性{result[1]}，盲体爬行增益{result[2]}。**',
        '',f'把同一 Scale 轨迹的图转置后，B1 的十步误差从 {op("Scale",0,"ten"):.5f} 变为 {op("Reversed-Scale",0,"ten"):.5f}。在统一邻接矩阵内存布局后，两种对称模型的预测最大差均为零。固定目标时这一性质也适用于 L1。完整系统中，SymCortex 仍用有向深度设定相位，错边和改根均可能改变行为。',
        '',f'合并链反向组，B1 的 EndRoot 与同体 Oracle 均速差为 {walk("Pooled",0,g="reverse")-walk("Pooled",0,oracle,g="reverse"):+.2f} mm/s，Motif4 为 {walk("Pooled",3,g="reverse")-walk("Pooled",3,oracle,g="reverse"):+.2f} mm/s。未预设等效界，不能据此认定掉速彻底消除。','',
        '![跨尺寸预测、反向差异与控制](figures/b6_symmetric_norm_prior.png)','',
        '## 预注册检验','',
        '差取候选减 B1。反向 B1 行取转置减原图。每个种子内按尺寸等权，反向子组按该种子内符合条件的身体合并。五个种子做配对双侧 t 检验，区间为未校正 95% CI。101 项共用 Holm 校正，完整结果见 results/contrasts.csv。合并链为速度主检验，Scale 作补充。','',
        '|任务|套件|指标|组|差 [95% CI]|Holm p|','|---|---|---|---|---:|---:|']
    for r in first+second+third:
        task,arm,j,k,g,m=r.name
        lines.append(f'|{task} {k}|{j}|{m}|{g}|{r.delta:+.6f} [{r.lo:+.6f}, {r.hi:+.6f}]|{r.holm:.5g}|')
    lines+=['','## 预测','',
        '每尺寸 64 体、200 拍。B1 固定尺度八通道 RMS，十步从每个不重叠窗口的真实起点自由滚动，AUROC 汇集节点与拍。Scale 十步保持采用均值不升的保守定义，单步同样只判均值。未做统计等效检验。','',
        '|套件|模型|单步|十步|AUROC|','|---|---|---:|---:|---:|']
    for j in [*suites,'Reversed-Scale']:
        for k in range(4):
            lines.append(f'|{j}|{names[k]}|'+''.join(f'{op(j,k,m):.6f}|' for m in ['one','ten','auc']))
    lines+=['','## PostureTrack','',
        '每尺寸 24 体、240 拍。沿用 B2b 正弦目标与 PD，B3c/B5 去中心化两轮各 32 候选，预测时域 6。MSE 单位为 rad²，红线率按身体、节点与拍平均。','',
        '|套件|模型|MSE|红线率|','|---|---|---:|---:|']
    for j in ['Scale',*trees]:
        for k in range(5):lines.append(f'|{j}|{names[k]}|{tr(j,k,"mse"):.6f}|{tr(j,k,"red"):.3%}|')
    lines+=['','## 盲体爬行','',
        '每尺寸 24 体。150 拍认领后控制 600 拍，后 300 拍取速度（mm/s），全程净位移（mm）及红线率另列。表内每格的两值依次为 Oracle、Causal-EndRoot，均用原档 g0。反向仅指推断图严格等于真链转置，按 EndRoot 结果配对 Oracle。分组依赖认领，不能解释成随机改根干预。InDist 此处只含 C3、C4。','',
        '|套件|模型|全部速度|反向体数|反向速度|全程位移|红线率|','|---|---|---:|---:|---:|---:|---:|']
    for j in ['InDist','Scale','Pooled',*trees]:
        for k in range(4):
            def pair(m='speed',g='all',fmt='.2f'):return ' / '.join(format(walk(j,k,arm,m,g),fmt) for arm in [oracle,end])
            n=s.loc[('walk',end,j,names[k],'reverse','speed'),'bodies'] if j not in trees else '—'
            rev=pair(g='reverse') if j not in trees else '—'
            lines.append(f'|{j}|{names[k]}|{pair()}|{n}|{rev}|{pair("mm")}|{pair("red",fmt=".2%")}|')
    lines+=['','## 实现与审计','',
        'B1 直接载入原档 NoZ。NormDir 将子和换成子均值并附有子标志。Sym 的每条 i←j 消息为节点 i 的有界门乘节点 j 的三组 tanh 特征，三组分别乘 1、相对角余弦、相对角正弦。通过矩阵乘法精确分解均值聚合。角向量先单位化，极小模长用下限保护。单分量绝对值至多 2，度数不会放大此上界。该保证只覆盖消息聚合，无法保证任意长闭环的稳定性。无向邻接保持转置不变，并未强制成对力严格等大反向。','',
        '三种新模型每种每种子训练 480 次 Adam，学习率 0.003，批量 96，窗口 16。仅使用被动小身体。链按 C2/C3/C4 轮换，Motif4 增加 Fork4 等频轮换，因而减少了链样本曝光。对称两臂共享架构。相对 B1 的变化同时包括消息形式和参数量，不能单独归因于牛顿第三定律。开发仅种子 1、2 各 96 步。','',
        f'参数数目为 {a["params"]}。B1 开环逐拍状态及执行动作最大误差 {max(a["physics"].values()):.1f}。Scale 转置预测最大差为 {a["reroot"]}。度 4、6、10 星图上的预测、固定目标 L1 动作和更新状态及代价最大差依次为 {a["raw_stars"]}。Tree7 总度数为 5，含 4 个子节点。Spider9 从未训练。','',
        f'**数值补充**　原始转置视图的步幅不同，星图测试暴露了浮点差异。上述主表保留原始结果。锁定后增加 export.frozen(seed) 作为冻结推理入口，只对邻接矩阵做 contiguous()。对全部 Scale 转置轨迹重新计算后，相对已保存正向预测的最大差为 {a["canonical"]}。L1 入口也统一布局后，星图三项差异为 {a["stars"]}。详见 LAYOUT.md。','',
        f'{a["gpu"]}，确定性 FP32，TF32 关闭。记录的单进程峰值保留 {a["peak"]/2**20:.1f} MiB。部署反传与 grad 调用均为零，保存的预测、控制状态峰值、动作、能量和指标无非有限值。与 B5 重合的 35 批认领轨迹最大差 {a["archive_trace_max"]:.6g}。本轮 B1 减原档 B5 的平均速度差，Oracle 为 {a["archive_speed_delta"][0]:+.4f}，EndRoot 为 {a["archive_speed_delta"][1]:+.4f} mm/s。并行批形状有变化，部分控制轨迹分化，具体原因未单独识别。配对基线均取本轮重跑。','',
        '训练和部署源码分别由 frozen.json、deploy.sha 绑定。按 fit.py formal、deploy.py、analysis.py、audit.py、report.py、plot.py 顺序生成。已有批次会跳过。运行 python3 -B verify.py 可从原始记录重建统计、报告与审计并核对清单，不重新训练或重跑全部闭环。']
    mx=max(list(a['reroot'].values())[2:])
    discussion=['## 数值门槛与主判据的区别','',f'原始 Scale 对称臂最大差 {mx:.4g}，用户给定的预测门槛 1e-5 {"满足" if mx<1e-5 else "未满足"}。LOCK.md 将预测和控制均按更严格的 1e-6 计分。统一布局后的结果属于另行复核，不追溯更改预注册结论。','','## 哪些变化有帮助','']
    for j in ['Tree7','Spider9','Scale']:
        values=[op(j,k,'ten') for k in range(4)]
        best=int(np.argmin(values))
        discussion.append(f'- {j} 十步误差最低的是 {names[best]}（{values[best]:.5f}）。相对 B1，NormDir 的均值变化为 {values[1]/values[0]-1:+.2%}，Motif4 为 {values[3]/values[0]-1:+.2%}。在相同的对称架构内，加入 Fork4 后变化为 {values[3]/values[2]-1:+.2%}。')
    discussion.extend(['','这些排序只描述均值。Fork4 对 SymNorm-Chain 的比较未列入显著性检验。跟踪与爬行还受到控制器和认领误差影响，开环改善不能直接推出闭环改善。',''])
    idx=lines.index('## 实现与审计')
    lines[idx:idx]=discussion
    return '\n'.join(lines)+'\n' 
def tables():return {k:pd.read_csv(f'results/{k}.csv',float_precision='round_trip') for k in ['summary','contrasts','by_size']}
if __name__=='__main__':
    Path('REPORT.md').write_text(report(tables(),json.load(open('results/audit.json'))))
