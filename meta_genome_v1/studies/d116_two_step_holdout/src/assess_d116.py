"""Frozen primary tests and descriptive ablations. No optimization or cohort selection."""
from run_d116 import *
from verify_d116 import AUX
from training_axes import write_axes,verify_axes
import csv
LABELS=('净收益高于 tuned','净收益高于同构初值','净收益高于 sham','净收益高于六族 repeat24',
        '突变后试探实际改变动作，百分点','早发现，尝试数','突变后试探的净收益差','危险抑制减少受伤，百分点')
def contrasts(names,z):
    # All inputs are group totals; keep the sign test entirely integer.
    k={name:z[:,j] for j,name in enumerate(names)}
    a=k['v1'];n=k['fork_no_seek']
    x=[a[:,0]-k[t][:,0] for t in GATES[:4]]
    x.extend([100*a[:,27],n[:,30]-a[:,30],a[:,25]-n[:,25],100*(k['cut_brake'][:,1]-a[:,1])])
    return np.stack(x,axis=1),WORLDS*np.array([ATTEMPTS]*4+[256,1,128,ATTEMPTS],np.int64)
def primary(names,sums):
    total,factor=contrasts(names,sums)
    assert total.shape==(REPS,8) and total.dtype==np.int64
    sign=1-2*((np.arange(2**REPS)[:,None]>>np.arange(REPS))&1)
    exceed=((sign@total)>=total.sum(0)).sum(0)
    resample=np.random.default_rng(1160913).integers(REPS,size=(100000,REPS))
    multiplicity=np.stack([(resample==i).sum(1) for i in range(REPS)],axis=1)
    draws=(multiplicity@total)/(REPS*factor)
    low,lo95,up95=np.quantile(draws,[0.05/8,.025,.975],axis=0)
    vals=total/factor
    items=[]
    for j,name in enumerate(GATES):
        p=exceed[j]/65536
        score=vals[:,j].mean()
        adjusted=min(1.,8*p)
        ok=score>0 and adjusted<=.05 and low[j]>0
        items.append(dict(key=name,values=vals[:,j].tolist(),numerators=total[:,j].tolist(),
            denominator=int(factor[j]),mean=float(score),lo=float(lo95[j]),hi=float(up95[j]),
            lower=float(low[j]),tail=int(exceed[j]),raw=float(p),adjusted=float(adjusted),
            positive=int((vals[:,j]>0).sum()),passed=bool(ok)))
    return items,multiplicity
def metrics(z,extra):
    # Mean additive counts per world for each seed and arm.
    a=z.mean(2)
    u=extra.mean(2)
    def e(name):return u[:,:,AUX.index(name)]
    def v(i):return a[:,:,i]
    full=100/ATTEMPTS;post=100/128
    return dict(net=v(0)/ATTEMPTS,hurt=v(1)*full,win=v(2)*full,comfort=e('retreat')*full,
        request=v(6)*full/2,seek=v(5)*full/2,block=v(7)*full/2,
        pre=e('pre_net')/128,pre_hit=e('pre_hit')*post,pre_harm=e('pre_harm')*post,
        pre_seek=e('pre_probe')*post/2,pre_both=e('pre_complete')*post,
        lag=v(30),reach=e('post_reach')*100,post=v(25)/128,post_hit=v(29)*post,post_harm=v(26)*post,
        post_req=e('post_requested')*post/2,post_seek=v(27)*post/2,post_both=e('post_contact')*post,
        post_brake=e('post_blocked')*post/2,rest=e('rest_net')/128,rest_hit=e('rest_hit')*post,
        rest_harm=e('rest_harm')*post,rest_seek=e('rest_probe')*post/2,
        rest_lag=e('rest_wait'),last=e('last_net')/128,
        growth=v(8),replace=v(9),fold=v(10),after12=v(36),credited=v(12),edits=v(13),
        parent=v(33)*full/2,bytes=v(18),final=v(21),reads=v(17),sense=v(16)/(2*ATTEMPTS),
        peak=v(19),fractional=v(34),untried_active=v(39)*full/2)
def pairwise(names,measures,weights):
    comparisons={k:{} for k in names[1:]}
    for key in ('net','hurt','win','lag','reach','post','rest','pre','last'):
        vals=measures[key]
        diff=vals[:,0:1]-vals[:,1:]
        low,high=np.quantile((weights@diff)/16,[.025,.975],axis=0)
        for j,name in enumerate(names[1:]):
            comparisons[name][key]=[float(diff[:,j].mean()),float(low[j]),float(high[j])]
    return comparisons
def write(root,name,rows):
    with (root/name).open('x') as f:f.write('\n'.join(rows)+'\n')
def test_table(root,criteria):
    rows=['# D116 八项固定方向','','分数按每次尝试计，受伤和试探率按百分点计。正差支持预先约定的方向。均值按 16 个外层初始化配对，区间为重抽 100,000 次的逐项双侧 95% 描述区间。联合下界取每项一侧 0.00625 分位。翻转分母为 65,536，尾数含等值。','',
        '| 项目 | 均值 | 逐项区间 | 联合下界 | 正向组 | 翻转尾数 | 单侧 p | 校正 p | 判定 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for k,q in enumerate(criteria):
        rows.append(f"| {k+1}. {LABELS[k]} | {q['mean']:+.5f} | [{q['lo']:+.5f}, {q['hi']:+.5f}] | {q['lower']:+.5f} | {q['positive']}/16 | {q['tail']} | {q['raw']:.8f} | {q['adjusted']:.8f} | "+('通过' if q['passed'] else '未通过')+' |')
    rows+=['','## 各独立组合的方向差值','','| 组 | '+' | '.join(str(i+1) for i in range(8))+' |','|---|'+'---:|'*8]
    for r in range(16):rows.append('| '+str(r)+' | '+' | '.join(f"{q['values'][r]:+.5f}" for q in criteria)+' |')
    rows+=['','第五项为非负操作检验。把它单独解释成试探提高收益不成立。第六项取关掉试探后的等待减完整程序等待，第七项取完整程序净收益减关掉试探的净收益。二者从规律发生改变的同一历史分叉。第八项取删除危险抑制后的受伤率减完整程序受伤率。']
    write(root,'GATES.md',rows)
def tables(root,names,means,pairs):
    rows=['# 各组全部成绩','','同一世界每次尝试包括两步动作。退回表示任一步为 0。试探、请求和抑制按动作数归一，解锁、受伤和退回按尝试数。突变和恢复均从发生当次开始统计 128 次，突变前从紧邻的前 128 次取值。未成功等待按 128 计。程序不获任何阶段标志。','']
    sections=[('整段','net win hurt comfort request seek block','收益 解锁% 受伤% 退回% 试探请求% 实际改变% 危险抑制%'),
              ('突变前后及恢复','pre post rest last pre_hit post_hit rest_hit pre_harm post_harm rest_harm','突变前收益 突变后收益 恢复收益 末段收益 前解锁% 后解锁% 恢复解锁% 前伤% 后伤% 恢复伤%'),
              ('主动发现','lag reach post_req post_seek post_both post_brake pre_seek pre_both rest_seek rest_lag','等待 窗内解锁% 请求% 实际改变% 两步均主动% 抑制% 改变前试探% 改变前均主动% 恢复试探% 恢复等待'),
              ('个体发育','growth replace fold after12 peak credited edits parent bytes final reads sense fractional','新生 换出 定型 额外位置 峰值条数 结算数 更新数 上游响应% 峰值B 末态B 扫描 使用感觉位 非零余量')]
    for topic,fields,labels in sections:
        keys=fields.split()
        assert len(keys)==len(labels.split())
        rows+=['## '+topic,'','| 组 | '+' | '.join(labels.split())+' |','|---|'+'---:|'*len(keys)]
        for i,name in enumerate(names):
            rows+=['| '+name+' | '+' | '.join(f'{means[key][i]:.4f}' for key in keys)+' |']
        rows+=['']
    rows+=['计数均为每个身体合计后取平均。上游响应比例只统计所选动作至少有一个非零上游输入。峰值字节只计下游私有池。定型和替换可多次发生于同一位置。']
    write(root,'TABLES.md',rows)
    labels=['净收益','受伤百分点','解锁百分点','等待','窗内成功百分点','突变收益','恢复收益','突变前收益','末段收益']
    lines=['# 补充对照，统一按 v1 减该组','','全部为逐项描述，等待和受伤以负值表示完整程序占优。主要判据的正式方向请看 [GATES.md](GATES.md)。区间使用相同的 16 个配对初始化和 100,000 次重抽，没有多重校正。','',
           '| 对照 | '+' | '.join(labels)+' |','|---|'+'---:|'*len(labels)]
    for name,q in pairs.items():
        lines.append('| '+name+' | '+' | '.join(f'{m:+.4f} [{l:+.4f}, {h:+.4f}]' for m,l,h in q.values())+' |')
    write(root,'PAIRS.md',lines)
def main(root):
    names,_,w=inputs(root)
    cross=json.loads((root/'cross.json').read_text())
    assert cross['blocks']==128 and cross['arrays']==128
    assert cross['ordered_tape_fields']==16*33*512*2048*16 and cross['design']==file_id(root/'design.json')
    with np.load(root/'scored.npz') as q:
        z=q['records'];e=q['extra'];eq(q['columns'],AUX);turns=q['turns']
    assert z.shape==(REPS,ARMS,WORLDS,64)
    outcomes,weights=primary(names,z.sum(2,dtype=np.int64))
    decisions=[x['passed'] for x in outcomes]
    hard=[all(decisions[:3]),decisions[3],all(decisions[4:]),True]
    measures=metrics(z,e)
    means={key:val.mean(0).tolist() for key,val in measures.items()}
    pairs=pairwise(names,measures,weights)
    test_table(root,outcomes)
    tables(root,names,means,pairs)
    profiles={'whole':measures['net'],'pre':measures['pre'],'post':measures['post'],'restored':measures['rest']}
    write_axes(root,names,profiles);verify_axes(root,names,profiles)
    with (root/'per_seed.csv').open('x') as f:
        writer=csv.writer(f);writer.writerow(['seed','arm',*measures])
        for s,i in np.ndindex(REPS,ARMS):
            writer.writerow([s,names[i],*[v[s,i] for v in measures.values()]])
    counts=np.bincount(w[:,:,2].ravel(),minlength=5)
    extra=z[:,0,:,36]>0
    index=names.index('limit12')
    eff=z[:,0,:,0].astype(np.int64)-z[:,index,:,0]
    assert not eff[~extra].any()
    detail=dict(kinds=counts.tolist(),turn=[turns.min((0,1)).tolist(),turns.max((0,1)).tolist()],
        world_use=int(extra.sum()),sum_above=int(eff[extra].sum()),
        request=int(e[:,0,:,AUX.index('post_requested')].sum()),changed=int(z[:,0,:,27].sum()),
        active=int(e[:,0,:,AUX.index('post_changed_active')].sum()),post_decisions=int(z[:,0,:,28].sum()),
        paired_no_success=[int((z[:,j,:,30]==128).sum()) for j in (0,-1)])
    save(root,'statistics.json',dict(arms=names,criteria=outcomes,hard=hard,means=means,pairs=pairs,detail=detail))
    print('primary',decisions,'hard gates',hard,'details',detail)
if __name__=='__main__':main(Path(sys.argv[1]).resolve())
