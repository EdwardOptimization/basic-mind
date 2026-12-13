"""Descriptive 2x2 contrasts on the four already evaluated curricula. Never select programs."""
from pathlib import Path
import numpy as np
import csv
AXES={
    '六族内增加世界': (1,-1,0,0),
    '稳定族内增加世界': (0,0,1,-1),
    '新世界多机制效应': (1,0,-1,0),
    '重复组多机制效应': (0,1,0,-1),
    '两因素交互': (1,-1,-1,1)}
def write_axes(directory,arms,profiles):
    pos=[arms.index(k) for k in ('v1','repeat24','narrow','loop24')]
    rng=np.random.default_rng(1152331)
    redraw=rng.integers(0,16,size=(50000,16))
    md=['# 世界数和机制构成的描述性分解','',
        '四组外层训练调用次数相等。每个数为每次尝试净收益的配对差。每个初始化在本组所有世界取均值，再对 16 个初始化整组重抽 50,000 次。括号内为逐项 95% 描述区间。不得用本表替代正式检验或改选程序。','',
        '第一、二列对比相同家族范围下，73,728 个新世界与重复 24 个世界。第三、四列比较六族混合与只训练稳定族。交互项取第一列减第二列。家族占比、任务难度、各家族的暴露量及偶然抽中的独特世界都会一起变动，无法归因到某一个具体机制。','',
        '| 评价组 | '+' | '.join(AXES)+' |','|---|'+'---:|'*len(AXES)]
    with (directory/'axes.csv').open('x') as f:
        out=csv.writer(f);out.writerow(['task','axis','mean','low','high',*[str(i) for i in range(16)]])
        for name,means in profiles.items():
            assert means.shape==(16,len(arms)) and np.isfinite(means).all()
            four=means[:,pos]
            effects=four@np.asarray(list(AXES.values())).T
            np.testing.assert_allclose(effects[:,4],effects[:,2]-effects[:,3],atol=1e-12,rtol=0)
            lo,hi=np.quantile(effects[redraw].mean(1),[.025,.975],axis=0)
            row=[]
            for i,k in enumerate(AXES):
                vals=effects[:,i]
                out.writerow([name,k,vals.mean(),lo[i],hi[i],*vals])
                row.append(f'{vals.mean():+.3f} [{lo[i]:+.3f}, {hi[i]:+.3f}]')
            md.append('| '+name+' | '+' | '.join(row)+' |')
    with (directory/'AXES.md').open('x') as f:f.write('\n'.join(md)+'\n')
def verify_axes(directory,arms,profiles):
    sample=np.random.default_rng(1152331).choice(16,(50000,16))
    with (directory/'axes.csv').open() as src:
        rows=list(csv.DictReader(src))
    assert len(rows)==5*len(profiles)
    a,b,c,d=map(arms.index,['v1','repeat24','narrow','loop24'])
    for group,arr in profiles.items():
        va,vb,vc,vd=arr[:,a],arr[:,b],arr[:,c],arr[:,d]
        for k,x in zip(AXES,(va-vb,vc-vd,va-vc,vb-vd,(va-vc)-(vb-vd))):
            r,=[u for u in rows if u['task']==group and u['axis']==k]
            np.testing.assert_allclose([float(r[str(j)]) for j in range(16)],x,rtol=0,atol=1e-12)
            sums=np.bincount(sample.ravel(),minlength=16)
            assert sums.sum()==50000*16
            draw=np.zeros(len(sample))
            for j in range(16):draw+=x[j]*(sample==j).sum(1)/16
            np.testing.assert_allclose([float(r[w]) for w in ('mean','low','high')],
                                       [x.mean(),*np.percentile(draw,[2.5,97.5])],rtol=0,atol=1e-12)
    print('verified',len(rows),'secondary contrasts')
if __name__=='__main__':
    import sys,json
    root=Path(sys.argv[1]).resolve()
    meta=json.loads((root/'design.json').read_text())
    assert meta['stage']==115
    names=['all','stable','shift','drift','gaps','damage','roam']
    panels={key:[] for key in names}
    for s in range(16):
        with np.load(root/'fields'/f'dev_{s}.npz') as data:
            labels=data['worlds'][:,1]
            z=data['raw'][:,:,0].astype(float)/512
            panels[names[0]].append(z.mean(1))
            for j in range(6):panels[names[j+1]].append(z[:,labels==j].mean(1))
    profiles={k:np.stack(v) for k,v in panels.items()}
    write_axes(root,meta['arms'],profiles)
    crosscheck={k:np.full((16,len(meta['arms'])),np.nan) for k in panels}
    with (root/'develop.csv').open() as f:
        for row in csv.DictReader(f):
            crosscheck[row['group']][int(row['rep']),meta['arms'].index(row['arm'])]=float(row['net'])
    for k in profiles:np.testing.assert_array_equal(crosscheck[k],profiles[k])
    verify_axes(root,meta['arms'],crosscheck)
