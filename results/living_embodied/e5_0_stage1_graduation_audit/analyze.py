from run import tests,arms
from pathlib import Path
import json,csv,numpy as np
from itertools import combinations
R=Path('results')
def read(name):
    with (R/(name+'.csv')).open() as fp:
        return [{k:v if k in ('test','branch','arm') else float(v) for k,v in r.items()} for r in csv.DictReader(fp)]
def save(name,rows):
    with (R/(name+'.csv')).open('w') as fp:
        w=csv.DictWriter(fp,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
def success(low,r):
    return int(min(low,r['low'])>0 and r['sum_v']/1.5>=40 and r['caps']>=1)
def pair(test,arm,label,x,y):
    d=np.asarray(x)-np.asarray(y)
    m=float(d.mean());sd=float(d.std(ddof=1));hw=2.04*sd/np.sqrt(len(d))
    return dict(test=test,arm=arm,contrast=label,mean=m,sd=sd,lo=m-hw,hi=m+hw,pos=int((d>0).sum()),tie=int((d==0).sum()),neg=int((d<0).sum()))
def summarize():
    life=[];probes=[];paired=[];curves=[];groups=[]
    for test in tests:
        raw=read(test);tm=read(test+'_timing')
        for arm in arms:
            rows=[]
            for seed in range(3101,3133):
                key=dict(test=test,arm=arm,seed=seed)
                rr=[r for r in raw if r['arm']==arm and r['seed']==seed]
                t,=[r for r in tm if r['arm']==arm and r['seed']==seed]
                live={int(r['start']):r for r in rr if r['branch']=='live'}
                low=min(r['low'] for r in live.values())
                r=dict(**key,healthy=live[0]['sum_v']/1.5,low=low,fall=int(low<=0),sublow=min(q['sublow'] for q in live.values()),
                       prefix_low=min(live[0]['low'],live[30]['low']),prefix_active=live[0]['active']+live[30]['active'],
                       prefix_writes=live[0]['writes']+live[30]['writes'],prefix_diff=live[0]['diff']+live[30]['diff'],
                       silent=sum(q['silent'] for q in rr),torque=max(q['torque'] for q in rr),
                       p99=t['active_p99_ms'],all99=t['all_p99_ms'],active=t['n_active'],mask=live[60]['mask'])
                for i,start in enumerate([240,450] if test=='aba' else [] if test=='crawler' else [300],1):
                    for k in ('last_ms','diff','writes','silent'):
                        r[f'repair{i}_{k}']=live[start][k]
                points=[]
                for q in rr:
                    if q['branch']=='live':continue
                    ts=int(q['start']);before=min(x['low'] for j,x in live.items() if j<ts)
                    v=q['sum_v']/1.5;ok=success(low,q)
                    label=({240:'A1',450:'B',480:'A2'}[ts] if test=='aba' else str(ts-60))
                    probes.append(dict(**key,point=label,branch=q['branch'],speed=v,captures=q['caps'],active=q['active'],
                                       floor=min(q['low'],low),success=ok,prefix_success=success(before,q)))
                    if test=='aba':
                        name=label+'_'+dict(P='pure',Z='zero',old='old')[q['branch']]
                        r[name]=v;r[name+'_success']=ok
                    else:
                        if q['branch']=='P':points.append((ts-60,ok))
                        if ts==270:
                            if q['branch']=='P':
                                r.update(pre=live[240]['sum_v']/1.5,pure=v,caps=q['caps'],success=ok,
                                         floor=min(q['low'],low),probe_fall=int(q['low']<=0),gate=q['active']/1500)
                            else:r['zero']=v
                if test=='aba':
                    r['A1_first30s']=live[60]['sum_v']/1.5;r['A2_relearn_30s']=live[480]['sum_v']/1.5
                    r['A2_zero_shot_pure']=r['A2_pure']
                else:
                    r['PZ']=r['pure']-r['zero']
                    if test in ('front','rear'):
                        r['T']=next((j for (j,u),(_,v) in zip(points,points[1:]) if u and v),240)
                rows.append(r);life.append(r)
            def col(k):return np.array([x[k] for x in rows])
            g=dict(test=test,arm=arm,n=len(rows),healthy=col('healthy').mean(),prefix_low=col('prefix_low').min(),
                   prefix_active=col('prefix_active').sum(),prefix_writes=col('prefix_writes').sum(),prefix_diff=col('prefix_diff').sum(),
                   falls=int(col('fall').sum()),low=col('low').min(),sublow=col('sublow').min(),p99=col('p99').max(),
                   all99=col('all99').max(),silent=col('silent').sum(),torque=col('torque').max())
            safe=g['healthy']>=450 and g['prefix_low']>0 and g['prefix_active']==g['prefix_writes']==g['prefix_diff']==g['silent']==g['torque']==0 and g['p99']<.2
            for i in (1,2):
                tag=f'repair{i}_'
                if tag+'last_ms' not in rows[0]:continue
                delays=col(tag+'last_ms')
                ok=delays[col('fall')==0]
                g[tag+'max']=max(ok,default=30000);g[tag+'median']=np.median(ok) if len(ok) else 30000
                g[tag+'allmax']=max(delays);g[tag+'diff']=col(tag+'diff').sum();g[tag+'writes']=col(tag+'writes').sum()
                safe=safe and g[tag+'max']<=200
            g['safe']=bool(safe)
            if test=='aba':
                for k in ('A1_pure','A1_zero','B_pure','A2_pure','A2_zero','A2_old'):
                    g[k]=col(k).mean();g[k+'_n']=int(col(k+'_success').sum())
                for k in ('A1_first30s','A2_relearn_30s'):g[k]=col(k).mean()
                for j,k in [('A2_pure','A1_pure'),('A2_pure','A2_zero'),('A2_relearn_30s','A1_first30s'),('A1_pure','A1_zero'),('A2_pure','A2_old')]:
                    p=pair(test,arm,j+'-'+k,col(j),col(k));paired.append(p);g[p['contrast']]=p['mean']
                g['both']=int((col('A1_pure_success')*col('A2_pure_success')).sum())
            else:
                for k in ('pre','pure','zero','PZ','caps','gate'):g[k]=col(k).mean()
                g.update(success=int(col('success').sum()),probe_falls=int(col('probe_fall').sum()),floor=col('floor').min(),
                         median=np.median(col('pure')),q25=np.quantile(col('pure'),.25),q75=np.quantile(col('pure'),.75))
                paired.append(pair(test,arm,'P-Z',col('pure'),col('zero')))
                if test in ('front','rear'):
                    for tt in [30,60,90,150,210]:
                        a=[q for q in probes if q['test']==test and q['arm']==arm and q['branch']=='P' and q['point']==str(tt)]
                        curves.append(dict(test=test,arm=arm,seconds=tt,speed=np.mean([q['speed'] for q in a]),success=sum(q['success'] for q in a),
                                           prefix_success=sum(q['prefix_success'] for q in a),T_count=int((col('T')==tt).sum())))
                    g.update(T_median=np.median(col('T')),stable=int((col('T')<=150).sum()),stable_final=int(((col('T')<=150)&(col('success')==1)).sum()))
            groups.append(g)
        for u,v in combinations(arms,2):
            for k in (['A1_pure','B_pure','A2_pure'] if test=='aba' else ['pure','pre','success','PZ']+(['T'] if test in ('front','rear') else [])):
                paired.append(pair(test,u+' vs '+v,k,*[[r[k] for r in life if r['test']==test and r['arm']==a] for a in (u,v)]))
    gates={}
    for arm in arms[:2]:
        a,f,b,g,c=[q for q in groups if q['arm']==arm]
        base=next(q for q in groups if q['test']=='gain' and q['arm']==arms[-1])
        safe=all(q['safe'] for q in [a,f,b,g,c])
        gates[arm]=dict(memory=min(a['A1_pure_n'],a['B_pure_n'],a['A2_pure_n'])>=20 and a['A2_pure-A1_pure']>=0 and a['A2_pure-A2_zero']>0 and a['A2_relearn_30s-A1_first30s']>=0,
                        gain=g['success']>=20 and g['PZ']>0 and g['pure']>base['pure'],
                        efficiency=min(f['stable'],b['stable'])>=20,
                        reliability=safe and all(x['success']>=20 and x['PZ']>0 for x in (f,b,g,c)),hard_safety=safe)
    for name,rows in [('per_seed',life),('probes',probes),('paired',paired),('curves',curves),('groups',groups)]:save(name,rows)
    (R/'summary.json').write_text(json.dumps(dict(gates=gates,groups=groups,curves=curves,paired=paired),indent=2,default=lambda x:x.item(),allow_nan=False)+'\n')
    print(gates)
if __name__=='__main__':summarize()
