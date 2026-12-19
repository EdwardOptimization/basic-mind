import numpy as np,pandas as pd,json
from scipy.stats import rankdata,t
from pathlib import Path
cfg=json.load(open('frozen.json'))
names=cfg['models']+['Pure-Reflex-PD']
seeds=cfg['seeds']
trees=['Y5','Tree7','Spider9']
sizes=['C'+str(n) for n in range(2,11)]+trees
small=['C3','C4']
big=['C6','C8','C10']
suites=dict(InDist=['C2']+small,Scale=big,**{x:[x] for x in trees})
oracle='Oracle-ZeroPrior'
end='Causal-EndRoot-ZeroPrior'
def auc(y,p):
    n=y.sum()
    return (rankdata(p)[y.ravel()].sum()-n*(n+1)/2)/(n*(y.size-n))
def interval(x):
    x=np.asarray(x,dtype=float)
    assert x.shape==(5,) and np.isfinite(x).all()
    m=x.mean()
    e=x.std(ddof=1)/np.sqrt(5)
    h=t.ppf(.975,4)*e
    return [m,m-h,m+h,2*t.sf(abs(m)/e,4) if e else float(m==0)]
def load(key):
    return np.load('raw/'+key+'.npz')
def compute():
    rows=[];curves=[];sub=[]
    def add(task,arm,size,seed,k,group,count,**kw):
        for metric,v in kw.items():rows.append([task,arm,size,seed,names[k],group,count,metric,v])
    def curve(task,arm,size,seed,k,metric,x):
        for i,v in enumerate(x):curves.append([task,arm,size,seed,names[k],metric,i+1,v])
    for seed in seeds:
        for k in range(1,4):
            curve('fit','Adam','train',seed,k,'loss',json.load(open(f'raw/fit{seed}_{k}.json'))['loss'])
        for label in sizes:
            y=load(label)['s'][1:]
            red=(abs(y[...,7])>=np.float32(.72))|(abs(y[...,0])>=1.5)|(y[...,6]>=np.float32(1.1))
            for k in range(4):
                for rev in range(1+int(label in big)):
                    arm='transpose' if rev else 'normal'
                    with load(f'{label}_{seed}_{k}_{rev}') as f:
                        sq=(f['p'].astype(float)-y)**2
                        ten=(f['o'].astype(float)-y[9::10])**2
                        add('open',arm,label,seed,k,'all',64,one=np.sqrt(sq.mean()),ten=np.sqrt(ten.mean()),auc=auc(red,f['r']))
                        curve('open',arm,label,seed,k,'one',np.sqrt(sq.mean((1,2,3))))
            if label in trees+big:
                with load(f'track_{seed}_{label}') as f:
                    mse=(f['data'].astype(float)-f['target'][:,None])**2
                    r=f['red'].astype(float)
                    for k in range(5):
                        add('track','PostureTrack',label,seed,k,'all',24,mse=mse[:,k].mean(),red=r[:,k].mean())
                        curve('track','PostureTrack',label,seed,k,'mse',mse[:,k].mean((1,2)))
            if label in small+big+trees:
                with load(f'walk_{seed}_{label}') as f:
                    g=f['g']
                    reverse=(g[0].transpose(0,2,1)==g[1]).all((1,2))
                    same=(g[0]==g[1]).all((1,2))
                    v=f['data'].astype(float)
                    red=f['red'].astype(float)
                    for i in range(8):
                        k=i//2;arm=[oracle,end][i%2]
                        speed=v[300:,i].mean(0)
                        add('walk',arm,label,seed,k,'all',24,speed=speed.mean(),mm=v[:,i].sum(0).mean()*.02,red=red[:,i].mean(),forward=(v[:,i].sum(0)>0).mean())
                        curve('walk',arm,label,seed,k,'speed',v[:,i].mean(1))
                        if label not in trees:
                            for group,mask in [('reverse',reverse),('same',same),('wrong',~(same|reverse))]:
                                if mask.any():add('walk',arm,label,seed,k,group,int(mask.sum()),speed=speed[mask].mean())
    by=pd.DataFrame(rows,columns='task arm size seed model group bodies metric value'.split())
    curves=pd.DataFrame(curves,columns='task arm size seed model metric step value'.split())
    keys='task arm seed model group metric'.split()
    data=[]
    for suite,ls in {**suites,'Pooled':small+big}.items():
        f=by[by['size'].isin(ls)]
        if suite=='Pooled':f=f[f.task=='walk']
        for tup,part in f.groupby(keys):
            task,arm,seed,model,group,metric=tup
            v=np.average(part.value,weights=part.bodies)
            data.append([task,arm,'Reversed-Scale' if arm=='transpose' else suite,seed,model,group,metric,part.bodies.sum(),v])
    per=pd.DataFrame(data,columns='task arm suite seed model group metric bodies value'.split())
    fields='task arm suite model group metric'.split()
    summary=[];X={}
    for tup,p in per.groupby(fields):
        if len(p)!=5:continue
        x=p.sort_values('seed').value.to_numpy()
        summary.append([*tup,p.bodies.sum(),*interval(x)[:3]])
        X[tup]=x
    summary=pd.DataFrame(summary,columns=fields+['bodies','mean','lo','hi'])
    tests=[]
    for key,x in X.items():
        task,arm,suite,model,group,metric=key
        if model==names[0]:continue
        if task=='walk' and (arm!=end or suite not in ['Scale','Pooled'] or metric!='speed' or group not in ['all','reverse']):continue
        y=X[task,arm,suite,names[0],group,metric]
        tests.append([*key,names[0],*interval(x-y)])
    for metric in ['one','ten','auc']:
        key=('open','transpose','Reversed-Scale',names[0],'all',metric)
        tests.append([*key,'B1-normal',*interval(X[key]-X['open','normal','Scale',names[0],'all',metric])])
    contrasts=pd.DataFrame(tests,columns=fields+['reference','delta','lo','hi','p'])
    assert len(tests)==101,len(tests)
    order=np.argsort(contrasts.p.to_numpy())
    contrasts.loc[order,'holm']=np.minimum(1,np.maximum.accumulate(contrasts.p.to_numpy()[order]*np.arange(len(order),0,-1)))
    return dict(by_size=by,per_seed=per,summary=summary,contrasts=contrasts,curves=curves)
if __name__=='__main__':
    for k,d in compute().items():d.to_csv('results/'+k+'.csv',index=False)
