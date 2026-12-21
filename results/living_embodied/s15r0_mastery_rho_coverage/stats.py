from common import *
from blind import DIRECTIONS
import pandas as pd
from functools import lru_cache
PAIRS=[(2,0),(2,1),(1,0),(2,3)]
COVER=[stage+'_'+metric for stage in ['healthy','adapt','repair'] for metric in ['rho','V','K','centers']]+['upright','quiet_ratio','wake_ratio','drop_1s','drop','rho_recovery','K_recovery']
def frames():
    return [pd.read_csv(R/('blind_'+n+'.csv'),float_precision='round_trip') for n in ['coverage','ondemand','zeroshot_waypoint']]
def matrix(cov,ond,way):
    keys=['arm','field','seed']
    idx=pd.MultiIndex.from_product([A,F,range(8101,8133)],names=keys)
    def align(df):
        assert len(df)==len(idx) and df.set_index(keys).index.is_unique
        return df.set_index(keys).loc[idx]
    data=align(cov)[COVER].copy()
    for k in ['read_mm_s','success','captures']:
        data['way_'+k]=align(way)[k]
    for direction in DIRECTIONS+['six']:
        if direction=='six':
            p=ond[ond.command!='Hop'].groupby(keys,as_index=False)[['cosine','error','hit_rate']].mean()
        else:
            p=ond[ond.command==direction]
        for k in ['cosine','error','hit_rate']:data[direction+'_'+k]=align(p)[k]
    assert data.shape==(640,46) and np.isfinite(data.values).all()
    return {k:data[k].to_numpy().reshape(4,5,32) for k in data}
@lru_cache(None)
def pmf(ranks):
    counts=np.zeros(sum(ranks)+1,dtype=np.int64);counts[0]=1
    for r in ranks:counts[r:]+=counts[:-r].copy()
    return counts.cumsum()
def exact(delta):
    x=delta[delta!=0]
    if not x.size:return 0,0.,1.
    a=np.sort(np.abs(x))
    ranks=np.searchsorted(a,abs(x),'left')+np.searchsorted(a,abs(x),'right')+1
    wp=int(ranks[x>0].sum());lo=min(wp,int(ranks.sum())-wp)
    cum=pmf(tuple(sorted(map(int,ranks))))
    return len(x),wp*.5,min(1.,int(cum[lo])*2/(1<<len(x)))
def holm(values):
    i=np.argsort(values,kind='stable')
    adj=np.empty(len(i))
    adj[i]=np.minimum(1,np.maximum.accumulate(values[i]*np.arange(len(i),0,-1)))
    return adj
def paired(metrics):
    rows=[]
    for k,x in metrics.items():
        for f,field in enumerate(F+['All']):
            val=x[:,f] if f<5 else x.mean(axis=1)
            for a,b in PAIRS:
                delta=val[a]-val[b]
                n,w,p=exact(delta)
                rows.append(dict(field=field,metric=k,arm_a=A[a],arm_b=A[b],n=32,
                    nonzero=n,mean_a=val[a].mean(),mean_b=val[b].mean(),
                    mean_diff=delta.mean(),median_diff=np.median(delta),wins=int((delta>0).sum()),
                    ties=int((delta==0).sum()),W_plus=w,p_exact=p))
    df=pd.DataFrame(rows)
    df['p_holm']=holm(df.p_exact.to_numpy())
    df['reject']=df.p_holm<=.05
    return df
def summarize(c,o,w,p):
    def by(df):
        return df.mean(numeric_only=True).drop(labels=['seed'],errors='ignore').to_dict()
    sm={}
    for arm in A:
        sm[arm]={}
        for name in ['All',*F]:
            def sub(x):return x[(x.arm==arm) & ((x.field==name)|(name=='All'))]
            cv,od,wp=map(sub,(c,o,w))
            six=od[od.command!='Hop']
            sm[arm][name]=dict(n=len(cv),coverage=by(cv),
                six=by(six),hits=int(six.hits.sum()),six_windows=int(six.windows.sum()),
                commands={d:by(od[od.command==d]) for d in DIRECTIONS},
                waypoint=by(wp),passes=int(wp.success.sum()),stones=int(cv.strict_stone.sum()),
                volume_zero=int((cv.adapt_V==0).sum()),
                quiet_fraction=float((cv.quiet_ratio>1).mean()),wake_fraction=float((cv.wake_ratio>1).mean()),
                chain_fraction=float(((cv.quiet_ratio>1)&(cv.wake_ratio>1)&(cv['drop']>0)&(cv.rho_recovery>0)).mean()))
    def better(k,b):
        x=p[(p.arm_a==A[2])&(p.arm_b==A[b])&(p.field=='All')&(p.metric==k)].iloc[0]
        return bool(x.reject and x.mean_diff>0)
    d=sm[A[2]]['All']['coverage']
    gates=dict(rho_majority_stone=sm[A[0]]['All']['stones']>80,
        V_over_rho=better('adapt_V',0),hits_over_vol=better('six_hit_rate',1),
        quiet_over_vol=better('quiet_ratio',1),dual_dynamics=bool(d['drop']>0 and d['wake_ratio']>1 and d['rho_recovery']>0 and d['quiet_ratio']>1))
    return dict(experiment='S1.5-R0',seeds=[8101,8132],paired_unit='seed',fitness='LOCK.initial.md',
        generations=160,repeats=2,training_lives_per_arm=40960,selection_lives_per_arm=256,
        training_duration_s=np.load('raw/training.npz')['duration'].tolist(),
        comparisons=len(p),holm_rejections=int(p.reject.sum()),necessary_conditions=gates,
        full_pattern_observed=all(gates.values()),arms=sm)
def analyze():
    c,o,w=frames()
    df=paired(matrix(c,o,w))
    df.to_csv(R/'paired_holm.csv',index=False)
    save(R/'summary.json',summarize(c,o,w,df))
