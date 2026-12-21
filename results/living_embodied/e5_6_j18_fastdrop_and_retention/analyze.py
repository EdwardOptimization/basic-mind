"""Analyse paired endpoints from 30 s blocks. No controller imports."""
from collections import defaultdict
from statistics import mean, median, stdev
from math import comb,sqrt
from calibrate import R,read,save,dom
from evaluate import arms,tests,orig,fast
import json
seeds=range(5101,5133)
knees=('front','rear')
def metric(r):
 return r['sum_v']/1.5
def hit(r):
 return r['low']>0 and metric(r)>=40 and r['caps']>=1
def pair(d):
 m=mean(d);h=2.04*stdev(d)/sqrt(len(d))
 return dict(mean=m,lo=m-h,hi=m+h,wins=sum(v>0 for v in d),losses=sum(v<0 for v in d),ties=d.count(0))
def analyze():
 data=defaultdict(list);times={};key=lambda x:(x['arm'],x['test'],int(x['seed']))
 for r in read('exam'):data[key(r)].append(r)
 for r in read('exam_timing'):times[key(r)]=r
 objs=list(arms());assert set(data)==set(times)=={(a,t,s) for a in objs for t in tests for s in seeds}
 lives=[];probes=[];routes=[];repairs=[];forks=[];curves=[];groups=[];masks=[];safety=[];primary=[];pairs=[];allpass=[];fork_groups=[]
 for (a,t,s),rows in sorted(data.items()):
  tm=times[a,t,s];base=dict(arm=a,test=t,seed=s)
  live={int(r['start']):r for r in rows if r['branch']=='live'}
  clones={(int(r['start']),r['branch']):r for r in rows if r['branch'] not in ('hold','live')}
  low=lambda end:min(r['low'] for i,r in live.items() if i<end)
  up=low(511)>0
  d=dict(**base,mask=int(live[60]['mask']),up=int(up),low=low(511),sublow=min(x['sublow'] for x in live.values()),
     healthy=metric(live[0]),prefix_low=low(60),active=int(tm['n_active']),p99=tm['active_p99_ms'],all99=tm['all_p99_ms'],
     torque=max(r['torque'] for r in rows),checks=int(sum(r['checks'] for r in rows)),silent=max(r['silent_max'] for r in rows),
     unchanged=int(sum(r['unchanged'] for r in rows)),clock=max(r['clock'] for r in rows),slots=max(r['used'] for r in rows))
  for x,i in [('healthy',0),('storm',30)]:
   for k in ('active','writes','diff'):d[x+'_'+k]=int(live[i][k])
  for i,start in enumerate([240,450] if t=='aba' else [300],1):
   q=live[start];ms=int(q['last_ms'])
   repairs.append(dict(**base,event=i,start=start,ms=ms,late=int(ms>200),life=int(up),prefix=int(low(start+30)>0),end=int(q['end_up']>0),window=int(q['low']>0),end_up=q['end_up'],active=int(q['active']),onset=int(q['onset']),writes=int(q['writes'])))
  for (time,b),r in clones.items():
   if b not in ('P','Z','S','old'):continue
   k={240:'A1',450:'B',480:'A2'}[time]+'_'+b if t=='aba' else b if time==270 else 'P'+str(time-60)
   d[k]=metric(r);d[k+'_ok']=int(up and hit(r))
   probes.append(dict(**base,start=time,probe=k,speed=metric(r),caps=int(r['caps']),active=int(r['active']),success=d[k+'_ok'],prefix_success=int(low(time)>0 and hit(r))))
  if t=='aba':
   x,y=[dom([live[i] for i in range(j,j+180,30)]) for j in (60,270)]
   q=clones[480,'P'];z=int(q['first'])
   rt=dict(A=x,B=y,first=z,dominant=dom([q]),onset=int(q['onset']),separate=int(x>=0 and y>=0 and x!=y),recall=int(x>=0 and y>=0 and x!=y and x==z))
   d.update(rt);routes.append(dict(**base,up=int(up),**rt))
   d['both']=d['A1_P_ok']*d['A2_P_ok']
   d['P']=d['A2_P'];d['Z']=d['A2_Z'];d['P_ok']=d['A2_P_ok']
  d['PZ']=d['P']-d['Z']
  if t in knees:
   flags=[d[k+'_ok'] for k in ['P30','P60','P90','P150','P']]
   d['T']=next((i for i,u,v in zip([30,60,90,150],flags,flags[1:]) if u and v),240)
   d['stable']=int(d['T']<=150)
   if a in (fast,'E3'):
    h=[r for r in rows if r['branch']=='hold']
    assert [int(r['start']) for r in h]==[210,240]
    f=dict(**base,P150=d['P150'],at150=int(low(210)>0 and hit(clones[210,'P'])),full150=d['P150_ok'],full210=d['P_ok'],
           cont_up=int(low(270)>0),hold_up=int(low(210)>0 and min(r['low'] for r in h)>0),
           slots150=int(h[0]['used']),slots210=int(live[240]['used']),late_writes=int(live[210]['writes']+live[240]['writes']))
    for k,b,branch in [('cont','P','cont'),('hold','P_hold','hold'),('cw150','Cont_w150','cont'),('hw210','Hold_w210','hold')]:
     q=clones[270,b];f[k]=metric(q);f[k+'_ok']=int(f[branch+'_up'] and hit(q))
     f[k+'_first']=int(q['first']);f[k+'_caps']=int(q['caps']);f[k+'_up_probe']=int(q['low']>0)
    f.update(delta=f['hold']-f['cont'],lost=int(f['at150'] and not f['cont_ok']),full_lost=int(f['full150'] and not f['full210']))
    forks.append(f)
  lives.append(d)
 idx={(d['arm'],d['test'],d['seed']):d for d in lives}
 for a in objs:
  for s in seeds:
   bits={t:idx[a,t,s]['P_ok'] for t in tests[1:]}
   allpass.append(dict(arm=a,seed=s,**bits,total4=sum(list(bits.values())[:4]),all4=int(all(list(bits.values())[:4])),all5=int(all(bits.values()))))
  for t in tests:
   ls=[idx[a,t,s] for s in seeds];base=dict(arm=a,test=t)
   def col(k):return [l[k] for l in ls]
   def desc(rows):
    return dict(n=len(rows),success=sum(x['P_ok'] for x in rows),speed=mean(x['P'] for x in rows),median=median(x['P'] for x in rows),Z=mean(x['Z'] for x in rows),PZ=mean(x['PZ'] for x in rows))
   g=dict(**base,**desc(ls),upright=sum(col('up')),healthy=mean(col('healthy')),prefix_low=min(col('prefix_low')),active=sum(col('active')),inactive=col('active').count(0))
   for k in ['p99','all99','torque','silent','clock','slots']:g[k]=max(col(k))
   for k in ['checks','unchanged']+[x+'_'+y for x in ['healthy','storm'] for y in ['active','writes','diff']]:g[k]=sum(col(k))
   pairs.append(dict(**base,contrast='P-Z',**pair(col('PZ'))))
   if t=='aba':
    for k in ['A1_P','A1_Z','B_P','A2_P','A2_Z','A2_old' if a=='E3' else 'A2_S']:
     g[k]=mean(col(k));g[k+'_n']=sum(col(k+'_ok'))
    g.update(both=sum(col('both')),recall=sum(col('recall')),recall_up=sum(l['recall']*l['up'] for l in ls),separate=sum(col('separate')))
    for k in ['A1_P','A2_old' if a=='E3' else 'A2_S']:
     pairs.append(dict(**base,contrast='A2_P-'+k,**pair([x['P']-x[k] for x in ls])))
   if t in knees:
    g.update(stable=sum(col('stable')),T_mean=mean(col('T')),T_median=median(col('T')),censored=col('T').count(240),at150=sum(col('P150_ok')),retained=sum(x['P150_ok']*x['P_ok'] for x in ls))
    for i in (30,60,90,150,210):
     k='P'+str(i) if i!=210 else 'P'
     curves.append(dict(**base,time=i,passed=sum(col(k+'_ok')),speed=mean(col(k)),median=median(col(k))))
   if t=='crawler':
    for m in sorted(set(col('mask'))):masks.append(dict(**base,mask=m,**desc([x for x in ls if x['mask']==m])))
   groups.append(g)
  for t in ['all',*tests,'aba1','aba2']:
   rr=[r for r in repairs if r['arm']==a and (t in ['all',r['test']] or (r['test']=='aba' and t=='aba'+str(r['event'])))]
   for scope in ['life','prefix','end','window','all']:
    ms=[r['ms'] for r in rr if scope=='all' or r[scope]]
    safety.append(dict(arm=a,test=t,scope=scope,n=len(ms),late=sum(m>200 for m in ms),maximum=max(ms,default=None),median=median(ms) if ms else None))
 for t,k in [(t,'P_ok') for t in tests]+[(t,'stable') for t in knees]:
  for b in objs[1:]:
   x=[idx[fast,t,s] for s in seeds];y=[idx[b,t,s] for s in seeds]
   diff=[u[k]-v[k] for u,v in zip(x,y)]
   w=diff.count(1);l=diff.count(-1);n=w+l
   p=min(1.,2*sum(comb(n,i) for i in range(min(w,l)+1))/2**n)
   primary.append(dict(test=t,metric=k,control=b,candidate=sum(u[k] for u in x),reference=sum(u[k] for u in y),wins=w,losses=l,p=p))
   h='P' if k=='P_ok' else 'T'
   pairs.append(dict(arm=fast,test=t,contrast=h+' vs '+b,**pair([u[h]-v[h] for u,v in zip(x,y)])))
 adj=0
 for i,r in enumerate(sorted(primary,key=lambda x:x['p'])):
  adj=max(adj,min(1.,(len(primary)-i)*r['p']));r.update(holm=adj,significant=adj<=.05)
 totals={}
 for a in objs:
  total={k:sum(x[k] for x in allpass if x['arm']==a) for k in ['total4','all4','all5']}
  gg=[r for r in groups if r['arm']==a]
  for k in ['healthy_active','storm_active','healthy_writes','storm_writes','checks','unchanged','inactive']:total[k]=sum(r[k] for r in gg)
  for k in ['p99','all99','torque','silent','clock']:total[k]=max(r[k] for r in gg)
  total['prefix_low']=min(r['prefix_low'] for r in gg)
  total['min_healthy']=min(r['healthy'] for r in gg)
  total['late']=sum(r['late'] for r in safety if r['test']=='all' and r['arm']==a and r['scope']=='end')
  total['hard_pass']=all(r['healthy']>=450 and r['prefix_low']>0 and r['p99']<.2 and r['clock']<1e-6 and not any(r[x] for x in ['healthy_active','storm_active','healthy_writes','storm_writes','healthy_diff','storm_diff','torque','silent']) for r in gg) and not any(r['late'] for r in safety if r['test']=='all' and r['arm']==a and r['scope'] in ('life','end','prefix'))
  totals[a]=total
 for a in [fast,'E3']:
  for t in knees:
   rr=[f for f in forks if f['arm']==a and f['test']==t]
   for sub in ['all','at150','lost','full150','full_lost']:
    ss=[f for f in rr if sub=='all' or f[sub]]
    g=dict(arm=a,test=t,subset=sub,n=len(ss))
    if ss:
     for k in ['cont','hold','cw150','hw210']:
      g[k]=mean(f[k] for f in ss);g[k+'_ok']=sum(f[k+'_ok'] for f in ss)
     g.update(delta=mean(f['delta'] for f in ss),median_delta=median(f['delta'] for f in ss),
              hold_only=sum(f['hold_ok'] and not f['cont_ok'] for f in ss),cont_only=sum(f['cont_ok'] and not f['hold_ok'] for f in ss),
              both=sum(f['cont_ok'] and f['hold_ok'] for f in ss),hold_better=sum(f['delta']>0 for f in ss),
              cont_fell=sum(not f['cont_up'] for f in ss),changed_slots=sum(f['slots150']!=f['slots210'] for f in ss))
    fork_groups.append(g)
 brief=dict(groups=groups,curves=curves,masks=masks,safety=safety,primary=primary,pairs=pairs,fork_groups=fork_groups)
 tables=dict(**brief,per_seed=lives,slots=routes,repairs=repairs,probes=probes,allpass=allpass,forks=forks)
 summary=dict(**brief,totals=totals,arms=objs,dev=json.loads((R/'decision.json').read_text()),diagnostic_k=3,dev_pass=False,formal_seeds=[5101,5132])
 return tables,summary
if __name__=='__main__':
 tables,summary=analyze()
 for k,v in tables.items():save(k,v)
 (R/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
