import runtime
import numpy as np
from itertools import combinations
arms='ABCD'
caps=(4,8,16,32,64)
ladder={a:(caps if a in 'AB' else (0,*caps)) for a in arms}
variants={a+str(m):(i,m,0) for i,a in enumerate(arms) for m in ladder[a]}
variants.update({a+'-Injury':(i,16,1) for i,a in enumerate(arms)})
variants.update({'C-NoPlastic':(2,16,2),'D-NoPlastic':(3,16,2),'D-WrongTarget':(3,16,3),'D-DoubleScale':(3,16,4)})
metrics=['K_fast','cos_read','K_read_signed','pass_read']
scopes=['all','novel','transfer','new_physics']
def signed_rank(x):
    x=np.asarray(x)
    assert np.isfinite(x).all()
    x=x[x!=0]
    _,ix,n=np.unique(abs(x),return_inverse=True,return_counts=True)
    r=(2*np.cumsum(n)-n+1)[ix]
    pos=int(r[x>0].sum())
    small=min(pos,int(r.sum())-pos)
    counts=np.zeros(int(r.sum())+1,dtype=np.int64)
    counts[0]=1
    for w in r:counts[w:]+=counts[:-w].copy()
    return len(x),pos/2,min(1.,float(counts[:small+1].sum())*2/(1<<len(x)))

def contrasts(by):
    for scope in scopes:
        for metric in metrics:
            def v(name):return by[scope,name][metric]
            for a in arms:
                for lo,hi in combinations(ladder[a],2):
                    yield scope,metric,f'{a}{hi}-{a}{lo}',v(a+str(hi))-v(a+str(lo))
            for m in caps:
                a,b,c,d=[v(name+str(m)) for name in arms]
                yield scope,metric,f'TrunkRes_{m}',((c-a)+(d-b))/2
                yield scope,metric,f'LocalGate_{m}',((b-a)+(d-c))/2
                yield scope,metric,f'Interaction_{m}',(d-c)-(b-a)
            for name,(_,m,mode) in variants.items():
                if mode:yield scope,metric,name+'_vs_intact',v(name)-v(name[0]+str(m))
        for a in arms:
            yield scope,'K_damage',a+'-Injury_vs_intact',by[scope,a+'-Injury']['K_damage']-by[scope,a+'16']['K_damage']

def family(by,test=signed_rank):
    rows=[]
    for scope,metric,label,x in contrasts(by):
        assert x.shape==(32,)
        n,rank,p=test(x)
        rows.append(dict(scope=scope,metric=metric,contrast=label,delta=x.mean(),median=np.median(x),
                         positive=int((x>0).sum()),negative=int((x<0).sum()),nonzero=n,Wplus=rank,p=p))
    peak=0
    for i,row in enumerate(sorted(rows,key=lambda r:r['p'])):
        peak=max(peak,min(1.,(len(rows)-i)*row['p']))
        row.update(holm=peak,reject=int(peak<=.05))
    return rows
