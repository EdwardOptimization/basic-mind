import csv,json
from pathlib import Path
import numpy as np
from scipy import stats as st
D=Path('results')
def read(path):
    return np.genfromtxt(D/path,names=True,delimiter=',',dtype=None,encoding='utf8')
def save(path,obj):
    (D/path).write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda x:x.item())+'\n')
def table(path,rows):
    with open(D/path,'w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
branches='pre P N L R Z K A_anneal'.split()
contrasts=['N-P','L-N','R-L','P-Z','K-P','A_anneal-P']
modes=['CPULong','WarpLong','CPUShort','WarpShort']
anchors=['E1c','E3']
def paired(a,b):
    d=a-b
    t=st.ttest_rel(a,b);ci=t.confidence_interval()
    w=st.wilcoxon(d) if np.any(d) else (0.,1.)
    return dict(n=len(d),mean=d.mean(),median=np.median(d),lo=ci.low,hi=ci.high,t=t.statistic,pt=t.pvalue,W=w[0],pw=w[1],positive=(d>0).sum())
def safe(a,n):
    bad=sum(a[k] for k in 'healthy_awake healthy_diff storm_awake all_silent_diff nonfinite fall torque'.split())>0
    if n==8:bad|=a['return_ms']>200
    return ~bad
def scores(a):
    alive=a['fall']==0
    v=alive*a['pure_v']
    mu=v.mean(1)
    s=.4*mu+.4*np.median(v,1)+.2*np.quantile(v,.25,axis=1)+2*(alive*a['pure_caps']).mean(1)+.25*(alive*a['captures']).mean(1)
    return dict(pure_mean=mu,S=s)
def order(a):
    return (-a).argsort(kind='stable')
def compare(x,y):
    u,v=order(x),order(y)
    common=lambda k:len(set(u[:k])&set(v[:k]))
    rho=st.spearmanr(x,y).statistic
    return dict(rho=rho,tau=st.kendalltau(x,y).statistic,r=st.pearsonr(x,y).statistic,hit8=common(8),hit3=common(3),recall8=common(8)/8,recall3=common(3)/3,passed=rho>=.6 and common(8)>=5)
def safety(a,b,n):
    x=safe(a,n);y=safe(b,n);false=x&~y;flip=x&(b['fall']==1)
    return dict(N=x.size,safe=x.sum(),gold_safe=y.sum(),false_safe=false.sum(),conditional=false.sum()/x.sum(),unconditional=false.mean(),missed_fall=flip.sum(),missed_violation_only=(false&~flip).sum(),false_unsafe=(~x&y).sum(),falls=a['fall'].sum(),gold_falls=b['fall'].sum(),candidate_safe=x.all(1).sum(),candidate_false=(x.all(1)&~y.all(1)).sum())
def get(data,name,group):
    sel=data[(data['dna']==name)&(data['group']==group)]
    return {k:sel[sel['branch']==k] for k in branches if k in sel['branch']}
def pit(a):
    return (a['P']['life_min_up']>0)&(a['pre']['v']>=30)&(a['P']['v']<10)
def main():
    f=read('forks.csv');c=read('clone.csv');b=read('build.csv')
    out={'build':{},'fork':{},'rank':{},'passes':{}}
    for k in np.unique(b['variant']):
        t=b[b['variant']==k]
        out['build'][k]=dict(healthy=t['healthy'].mean(),storm=t['storm'].mean(),equal_E1c=not t['bitdiff_E1c'].any(),equal_E3=not t['bitdiff_E3'].any(),first=t['first_action_diff_tick_vs_E3'].tolist())
    pairs=[];cases=[]
    for d in anchors:
        out['fork'][d]=z={}
        for group in ['main','history','left']:
            a=get(f,d,group);low=pit(a)
            z[group]=dict(n=len(low),pits=a['P']['seed'][low].tolist())
            z[group]['means']={k:dict(v=r['v'].mean(),median=np.median(r['v']),caps=r['caps'].mean(),falls=(r['life_min_up']<=0).sum(),vxy=r['vxy'].mean(),dw=r['dw'].mean()) for k,r in a.items()}
            hits={k:int(((r['v']>=40)&(r['caps']>=1)&low).sum()) for k,r in a.items() if k in ['N','L','R','K','A_anneal']}
            z[group].update(rescues=hits,confirmed=bool(low.sum()>=4 and hits['N']*3>=low.sum()*2) if group=='main' else None)
            for i in np.flatnonzero(low):
                for k,r in a.items():
                    cases.append({name:r[name][i] for name in f.dtype.names})
            if group=='main':
                z['pairs']={}
                for key in contrasts:
                    i,j=key.split('-');p=paired(a[i]['v'],a[j]['v'])
                    z['pairs'][key]=p;pairs.append(dict(dna=d,contrast=key,**p))
    table('pairs.csv',pairs);table('valleys.csv',cases)
    ranks=[];comp=[];safeties=[];torques=[]
    for n in [8,6]:
        obj=out['rank'][str(n)]={}
        for mode in modes:
            a=read(mode+str(n)+'.csv').reshape(32,8)
            torques.append(abs(a['torque']).max())
            s=scores(a)
            if mode==modes[0]:ref=s;gold=a
            safety_result=safety(a,gold,n)
            obj[mode]=dict(safety=safety_result)
            safeties.append(dict(body=n,mode=mode,**safety_result))
            for k,v in s.items():
                res=compare(v,ref[k]);obj[mode][k]=res
                comp.append(dict(body=n,mode=mode,metric=k,**res))
            for i in range(32):
                ranks.append(dict(body=n,mode=mode,id=i,**{k:v[i] for k,v in s.items()},**{'rank_'+k:order(v).argsort()[i]+1 for k,v in s.items()},safe_lives=sum(safe(a[i],n)),falls=sum(a[i]['fall'])))
    for m in ['WarpLong','WarpShort']:
        out['passes'][m]=all(out['rank'][n][m][k]['passed'] for n in ['8','6'] for k in ['pure_mean','S'])
    table('ranks.csv',ranks);table('correlations.csv',comp);table('safety.csv',safeties)
    log=Path('warp.log').read_text()
    audit=dict(lives=len(c),fork_windows=len(f),R_ticks=1500*len(c),maxima={k:c[k].max() for k in c.dtype.names[3:]},rank_lives=2048,rank_torque=max(torques),solver=log.count('solver iterations limit reached'),linesearch=log.count('linesearch iterations limit reached'),gpu_saved=log.count('saved'),warp_pass=out['passes'])
    save('summary.json',out);save('audit.json',audit)
if __name__=='__main__':main()
