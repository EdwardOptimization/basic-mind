import csv, json, math, statistics
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
from run import names,tests
R=Path('results')
points=[30,60,90,150,210]
def read(file):
    with (R/(file+'.csv')).open() as f:return list(csv.DictReader(f))
def dump(file,rows):
    with (R/(file+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader();w.writerows(rows)
def numbers(r):
    return {k:(v if k in ['arm','test','branch'] else float(v)) for k,v in r.items()}
def record(files):
    groups=defaultdict(list);times={}
    for f in files:
        for tag in [f,f+'_timing']:
            for v in read(tag):
                r=numbers(v);key=(r['arm'],r['test'],int(r['seed']))
                if tag==f:groups[key].append(r)
                else:times[key]=r
    assert groups.keys()==times.keys()
    lives=[];probes=[]
    for key,rows in groups.items():
        arm,test,seed=key
        live={int(r['start']):r for r in rows if r['branch']=='live'}
        low=min(r['low'] for r in live.values())
        base=dict(arm=arm,test=test,seed=seed)
        tm=times[key]
        def first(k):
            return next((t*1000+q[k] for t,q in sorted(live.items()) if q[k]>=0),-1)
        d=dict(**base,mask=live[60]['mask'],healthy=live[0]['sum_v']/1.5,
               prefix_low=min(live[0]['low'],live[30]['low']),first_fall_ms=first('fall_ms'),first_gate_ms=first('first_ms'),
               awake=live[0]['active'],storm=live[30]['active'],prefix_diff=live[0]['diff']+live[30]['diff'],
               prefix_writes=live[0]['writes']+live[30]['writes'],silent=sum(r['silent'] for r in rows),
               fall=int(low<=0),low=low,sublow=min(r['sublow'] for r in live.values()),
               pre=live[240]['sum_v']/1.5,torque=max(r['torque'] for r in rows),checks=sum(r['checks'] for r in rows),
               clock=max(r['clock'] for r in rows),active=tm['n_active'],p99=tm['active_p99_ms'],all99=tm['all_p99_ms'])
        if test!='crawler':
            q=live[300]
            d.update(repair=q['last_ms'],repair_diff=q['diff'],repair_writes=q['writes'],repair_active=q['active'])
        for r in rows:
            if r['branch']=='live':continue
            t=int(r['start'])-60;speed=r['sum_v']/1.5
            point=r['branch']+(str(t) if t!=210 else '')
            ok=int(speed>=40 and r['caps']>=1 and r['low']>0 and low>0)
            d[point]=speed;d[point+'_ok']=ok
            if point=='P':d.update(caps=r['caps'],w_l1=r['w_l1'],P_active=r['active'])
            probes.append(dict(**base,point=t,branch=r['branch'],speed=speed,caps=r['caps'],success=ok,low=r['low'],active=r['active']))
        d['PZ']=d['P']-d['Z']
        if test in tests[:2]:
            hits=[d[k+'_ok'] for k in ('P30','P60','P90','P150','P')]
            d['T']=next((a for a,b,c in zip(points,hits,hits[1:]) if b*c),240)
            d['stable']=int(d['T']<=150)
        lives.append(d)
    return lives,probes
def aggregate(lives):
    groups=[];curves=[];gates={};pairs=[];by=defaultdict(list)
    for r in lives:by[r['arm'],r['test']].append(r)
    for (arm,test),a in by.items():
        a.sort(key=lambda x:x['seed'])
        assert [r['seed'] for r in a]==list(range(3201,3225))
        def col(k):return np.array([r[k] for r in a])
        g=dict(arm=arm,test=test,n=len(a))
        for k in ['healthy','P','Z','pre','caps','PZ','w_l1','P_active']:g[k]=col(k).mean()
        for k in ['awake','storm','prefix_writes','prefix_diff','silent','checks']:g[k]=col(k).sum()
        for k in ['torque','clock','p99','all99']:g[k]=col(k).max()
        g.update(success=col('P_ok').sum(),falls=col('fall').sum(),subfalls=(col('sublow')<=0).sum(),prefix_low=col('prefix_low').min(),
                 prefix_falls=sum(col('prefix_low')<=0),storm_lives=sum(col('storm')>0),awake_lives=sum(col('awake')>0),
                 inactive=sum(col('active')==0),PZ_lo=g['PZ']-2.06866*col('PZ').std(ddof=1)/math.sqrt(24),
                 PZ_hi=g['PZ']+2.06866*col('PZ').std(ddof=1)/math.sqrt(24))
        if test!='crawler':
            delay=col('repair');upr=delay[col('fall')==0]
            g.update(delay_max=delay.max(),delay_late=sum(delay>200),upr_n=len(upr),upr_max=max(upr,default=None),upr_late=sum(upr>200),
                     repair_active=col('repair_active').sum(),repair_diff=col('repair_diff').sum(),repair_writes=col('repair_writes').sum())
        common=(g['healthy']>=450 and g['prefix_low']>0 and g['awake']==g['storm']==g['prefix_diff']==g['prefix_writes']==g['silent']==g['torque']==0 and g['p99']<.2 and g['clock']<1e-6)
        g['safe']=bool(common and not g.get('delay_late'))
        g['safe_upright']=bool(common and not g.get('upr_late'))
        if test in tests[:2]:
            g.update(stable=col('stable').sum(),censored=sum(col('T')==240),median_T=np.median(col('T')))
            for t in points:
                k='P'+(str(t) if t!=210 else '')
                curves.append(dict(arm=arm,test=test,t=t,speed=col(k).mean(),hits=col(k+'_ok').sum(),first=sum(col('T')==t),cum=sum(col('T')<=t)))
        groups.append(g)
    for arm in dict.fromkeys(r['arm'] for r in groups):
        h=[r for r in groups if r['arm']==arm]
        assert len(h)==4
        gates[arm]=dict(safety=all(g['safe'] for g in h),safety_upright=all(g['safe_upright'] for g in h),
            four=all(g['success']>=15 and g['PZ']>0 for g in h),efficiency=all(g.get('stable',24)>=15 for g in h),
            successes=sum(g['success'] for g in h),p99=max(g['p99'] for g in h))
    def diff(a,b,test,k):
        return np.array([r[k]-s[k] for r,s in zip(by[a,test],by[b,test])])
    for a,b in [(names[1],names[2]),(names[1],names[3]),(names[0],names[3]),(names[1],names[0])]:
        for test in tests:
            for k in ['P_ok','P','PZ']+(['stable'] if test in tests[:2] else []):
                d=diff(a,b,test,k)
                pairs.append(dict(a=a,b=b,test=test,metric=k,**paired(d)))
    return groups,curves,gates,pairs
def paired(d):
    se=d.std(ddof=1)/math.sqrt(len(d))
    counts=Counter({0:1})
    for value in abs(d).astype(int) if d.dtype.kind=='i' else []:
        tmp=Counter()
        for k,v in counts.items():tmp[k+value]+=v;tmp[k-value]+=v
        counts=tmp
    tail=sum(v for k,v in counts.items() if k>=d.sum())/2**len(d) if d.dtype.kind=='i' else None
    return dict(mean=d.mean(),lo=d.mean()-2.06866*se,hi=d.mean()+2.06866*se,wins=sum(d>0),ties=sum(d==0),losses=sum(d<0),p=tail)
def decide(lives,gates,pairs):
    def scores(arm):
        return np.array([sum(r['P_ok'] for r in lives if r['arm']==arm and r['seed']==s) for s in range(3201,3225)])
    delta=scores(names[1])-scores(names[2])
    primary=dict(**paired(delta),net=delta.sum(),seed_deltas=delta.tolist())
    targets=[r for r in pairs if r['a']==names[1] and r['b']=='E3' and (r['test'],r['metric']) in [('rear','P_ok'),('rear','stable'),('crawler','P_ok')]]
    assert len(targets)==3
    last=0
    for i,r in enumerate(sorted(targets,key=lambda x:x['p'])):
        last=r['holm']=max(last,min(1,(3-i)*r['p']))
    win=primary['p']<.05
    superior=any(r['holm']<.05 for r in targets)
    repeat=bool(win and primary['net']>=10 and any(r['mean']>0 for r in targets))
    return dict(primary=primary,targets=targets,beats_random=win,beats_E3=superior,repeat=repeat,
                breakthrough=bool(win and superior and gates[names[1]]['safety']))
def main():
    files=['zero','validation']
    if (R/'repeats.csv').exists():files+=['repeats']
    lives,probes=record(files)
    groups,curves,gates,pairs=aggregate(lives)
    decision=decide(lives,gates,pairs)
    for tag,rows in [('per_seed',lives),('groups',groups),('probes',probes),('curves',curves),('paired',pairs)]:dump(tag,rows)
    summary=dict(payload_bytes=2648,training_steps=1200,world=[{k:float(v) for k,v in r.items()} for r in read('world_quality')],
                 gates=gates,decision=decision,groups=groups,curves=curves,paired=pairs,
                 unit={**json.loads((R/'unit.json').read_text()),**json.loads((R/'cal_unit.json').read_text())})
    summary['training_trends']=[{k:float(v) for k,v in row.items()} for row in read('bptt_trends')]
    summary['calibration']={a:dict(lives=8192,coordinates=np.load('raw/'+a+'.npz')['dna'][-12:].tolist()) for a in names[1:3]}
    if (R/'sequence.csv').exists():summary['sequence_peak']=max(float(row[k]) for row in read('sequence') for k in ('action','head_stats','synapse','ou','elig'))
    (R/'summary.json').write_text(json.dumps(summary,default=lambda x:x.item(),indent=2,allow_nan=False)+'\n')
    print(gates,decision)
if __name__=='__main__':main()
