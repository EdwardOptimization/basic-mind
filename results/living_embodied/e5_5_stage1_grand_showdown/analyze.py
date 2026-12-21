from pathlib import Path
from collections import defaultdict
import numpy as np
import csv,json
R=Path('results')
def read(name):
 with open(R/(name+'.csv')) as f:
  return [{k:v if k in ('test','arm','branch') else float(v) for k,v in row.items()} for row in csv.DictReader(f)]
def save(name,rows):
 with open(R/(name+'.csv'),'w') as f:
  wr=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
  wr.writeheader();wr.writerows(rows)
def interval(x):
 a=np.array(x);m=a.mean();sd=a.std(ddof=1)
 h=sd*(2.04 if len(a)==32 else 2.07)/np.sqrt(len(a))
 return dict(mean=m,lo=m-h,hi=m+h,sd=sd,n=len(a),pos=sum(a>0),tie=sum(a==0),neg=sum(a<0))
def route(rows):
 v=np.sum([[r['m'+str(i)] for i in range(4)] for r in rows],axis=0)
 return int(v.argmax()) if v.sum() else -1, v
def summarize():
 records=defaultdict(list);times={}
 life=[];probes=[];groups=[];pairs=[];curves=[];repairs=[];routes=[]
 for file in ['exam']:
  for r in read(file):records[r['arm'],r['test'],int(r['seed'])].append(r)
  for r in read(file+'_timing'):times[r['arm'],r['test'],int(r['seed'])]=r
 for (arm,test,seed),rows in records.items():
  tm=times[arm,test,seed]
  key=dict(arm=arm,test=test,seed=seed)
  live={int(r['start']):r for r in rows if r['branch']=='live'}
  low=min(r['low'] for r in live.values())
  d=dict(**key,low=low,sublow=min(r['sublow'] for r in live.values()),fall=int(low<=0),healthy=live[0]['sum_v']/1.5,
         prefix_low=min(live[t]['low'] for t in [0,30]),awake=live[0]['active'],storm=live[30]['active'],
         prefix_diff=live[0]['diff']+live[30]['diff'],prefix_writes=live[0]['writes']+live[30]['writes'],
         torque=max(r['torque'] for r in rows),silent=sum(r['silent'] for r in rows),
         clock=max(r['clock'] for r in rows),p99=tm['active_p99_ms'],all99=tm['all_p99_ms'],n_active=tm['n_active'],
         slots=max(r['used'] for r in rows),mask=live[60]['mask'])
  for i,t in enumerate([240,450] if test=='aba' else [300],1):
   q=live[t];ms=q['last_ms'];d[f'repair{i}']=ms
   repairs.append(dict(**key,event=i,start=t,delay_ms=ms,fall=d['fall'],late=int(ms>200),late_upright=int(low>0 and ms>200),
                       window_up=int(q["low"]>0),prefix_up=int(min(x["low"] for h,x in live.items() if h<=t)>0),active=q['active'],diff=q['diff'],writes=q['writes'],first_ms=q['onset']))
  for r in rows:
   b=r['branch']
   if b=='live':continue
   t=int(r['start']);v=r['sum_v']/1.5
   probe_ok=r['low']>0 and v>=40 and r['caps']>=1
   ok=int(low>0 and probe_ok)
   prefix=int(probe_ok and min(q['low'] for i,q in live.items() if i<t)>0)
   label={240:'A1',450:'B',480:'A2'}[t] if test=='aba' else str(t-60)
   probes.append(dict(**key,point=label,branch=b,speed=v,caps=r['caps'],active=r['active'],floor=min(low,r['low']),
                      success=ok,prefix_success=prefix))
   k=label+'_'+b if test=='aba' else b if t==270 else 'P'+label
   d[k]=v;d[k+'_ok']=ok
   if t==270 and b=='P':
    d.update(pre=live[240]['sum_v']/1.5,caps=r['caps'],activity=r['active']/1500)
  if test=='aba':
   d['A2_zero_shot_pure']=d['A2_P'];d['PZ']=d['A2_P']-d['A2_Z']
   d['both']=d['A1_P_ok']*d['A2_P_ok']
   d['A1_online']=live[60]['sum_v']/1.5;d['A2_online']=live[480]['sum_v']/1.5
   a,av=route([live[t] for t in range(60,240,30)]);b,bv=route([live[t] for t in range(270,450,30)])
   q,=[r for r in rows if r['start']==480 and r['branch']=='P']
   c,cv=route([q]);separate=a>=0 and b>=0 and a!=b
   rt=dict(A=a,B=b,A2=c,first=q['first'],onset=q['onset'],separate=int(separate),recall=int(c==a>=0),
           joint=int(separate and a==c),first_joint=int(separate and a==q['first']),
           Acorrect=av.max(),Bcorrect=bv.max(),A2correct=cv[a] if a>=0 else 0,Aactive=av.sum(),Bactive=bv.sum(),A2active=cv.sum(),
           wrong_B_to_A=bv[a] if a>=0 else 0,clean=int(separate and bv[a]==0))
   routes.append(dict(**key,**rt));d.update(rt)
  else:
   d['PZ']=d['P']-d['Z']
   if test in ('front','rear'):
    hits=[d[k+'_ok'] for k in ['P30','P60','P90','P150','P']]
    d['T']=next((t for t,h,k in zip([30,60,90,150],hits,hits[1:]) if h*k),240)
    d['stable']=int(d['T']<=150)
  life.append(d)
 by=defaultdict(list)
 for x in life:by[x['arm'],x['test']].append(x)
 masks=[];upright=[];allpass=[];latency=[]
 for (arm,test),ls in by.items():
  assert len(ls)==32
  common=dict(arm=arm,test=test)
  def col(k):return np.array([d[k] for d in ls])
  def pair(k,x,y):pairs.append(dict(**common,contrast=k,**interval(col(x)-col(y))))
  g=dict(**common,healthy=col('healthy').mean(),prefix_low=col('prefix_low').min(),falls=col('fall').sum(),
         awake=col('awake').sum(),storm=col('storm').sum(),prefix_diff=col('prefix_diff').sum(),prefix_writes=col('prefix_writes').sum(),
         torque=col('torque').max(),silent=col('silent').sum(),p99=col('p99').max(),all99=col('all99').max(),
         inactive=sum(col('n_active')==0),max_slots=col('slots').max(),clock=col('clock').max())
  for k in ['repair1','repair2']:
   if k not in ls[0]:continue
   x=col(k);y=x[col('fall')==0]
   g.update({k+'_max':max(y,default=None),k+'_all':max(x),k+'_late':sum(y>200),k+'_late_all':sum(x>200),k+'_n':len(y),k+'_median':np.median(y) if len(y) else None})
  g['safe']=bool(g['healthy']>=450 and g['prefix_low']>0 and g['awake']==g['storm']==g['torque']==g['prefix_diff']==g['prefix_writes']==g['silent']==0 and g['p99']<.2 and g['clock']<1e-6 and all(g.get(k+'_late',0)==0 for k in ['repair1','repair2']))
  if test=='aba':
   for x,y in [('A1_P','A1_Z'),('A2_P','A2_Z'),('A2_P','A1_P'),('A2_online','A1_online'),('A2_P','A2_S' if arm!='E3' else 'A2_old')]:pair(x+'-'+y,x,y)
  else:pair('P-Z','P','Z')
  def describe(ss):
   def v(k):return np.array([x[k] for x in ss])
   p='A2_P' if test=='aba' else 'P'
   d=dict(**common,n=len(ss))
   if not ss:return d
   d.update(success=sum(v(p+'_ok')),speed=v(p).mean(),median=np.median(v(p)),PZ=v('PZ').mean(),Z=v('A2_Z' if test=='aba' else 'Z').mean())
   if test=='aba':
    for k in ['A1_P','A1_Z','B_P','A2_P','A2_Z','A2_S','A2_old']:
     if k in ss[0]:d[k]=v(k).mean();d[k+'_n']=v(k+'_ok').sum()
    for k in ['both','separate','recall','joint','first_joint','clean','wrong_B_to_A']:d[k]=v(k).sum()
    for k in ['A1_online','A2_online']:d[k]=v(k).mean()
    onset=v('onset')
    d.update(first_ms=np.median(onset[onset>=0]) if (onset>=0).any() else None,no_onset=sum(onset<0))
   if test in ('front','rear'):
    d.update(stable=sum(v('stable')),T_mean=v('T').mean(),T_median=np.median(v('T')),T_censored=sum(v('T')==240),
             retained=sum(v('P150_ok')*v('P_ok')),at150=sum(v('P150_ok')))
    for t in [30,60,90,150,210]:
     k='P' if t==210 else 'P'+str(t)
     curves.append(dict(**common,subset='all' if ss is ls else 'upright',t=t,n=len(ss),passed=sum(v(k+'_ok')),mean=v(k).mean(),median=np.median(v(k))))
   return d
  g.update(describe(ls));groups.append(g)
  upright.append(describe([l for l in ls if not l['fall']]))
  if test=='crawler':
   for i in sorted(set(col('mask'))):
    masks.append(dict(mask=int(i),**describe([l for l in ls if l['mask']==i])))
 arms=list(dict.fromkeys(x['arm'] for x in life))
 tasks=['front','rear','gain','crawler','transfer']
 for a in arms:
  for i in range(32):
   ok=[by[a,t][i]['P_ok'] for t in tasks]
   allpass.append(dict(arm=a,seed=4101+i,all4=int(all(ok[:4])),all5=int(all(ok)),**dict(zip(tasks,ok))))
 import math
 primary=[]
 for t in ['aba']+tasks+['front','rear']:
  k='A2_P_ok' if t=='aba' else 'stable' if len(primary)>=12 else 'P_ok'
  for b in ['E3','Explore-Frozen']:
   def values(a):return np.array([x[k] for x in by[a,t]])
   h=values('S1')-values(b)
   wins=int(sum(h>0));losses=int(sum(h<0));n=wins+losses
   p=min(1.,sum(math.comb(n,x) for x in range(min(wins,losses)+1))*2/2**n)
   primary.append(dict(test=t,metric=k,control=b,S1=sum(values('S1')),baseline=sum(values(b)),wins=wins,losses=losses,p=p))
   speed='T' if k=='stable' else 'A2_P' if t=='aba' else 'P'
   pairs.append(dict(arm='S1',test=t,contrast=speed+' vs '+b,**interval(np.array([x[speed]-y[speed] for x,y in zip(by['S1',t],by[b,t])]))))
 adj=0
 for i,h in enumerate(sorted(primary,key=lambda z:z['p'])):
  adj=max(adj,min(1.,(len(primary)-i)*h['p']))
  h.update(holm=adj,significant=adj<=.05)
 for name,rows in dict(per_seed=life,probes=probes,repairs=repairs,slots=routes,allpass=allpass).items():save(name,rows)
 files=dict(groups=groups,upright=upright,masks=masks,pairs=pairs,curves=curves,primary=primary)
 for name,rows in files.items():save(name,rows)
 agg={a:{k:sum(x[k] for x in allpass if x['arm']==a) for k in ('all4','all5')} for a in arms}
 from invariants import unit
 q={g['test']:g for g in groups if g['arm']=='S1'}
 base={g['test']:g for g in groups if g['arm']=='Frozen-Base'}
 aba=q['aba'];up=upright[0]
 assert up['arm']=='S1' and up['test']=='aba'
 def valid(t):return q[t]['success']>=20 and q[t]['PZ']>0
 def alt(t):return valid(t) and q[t]['speed']>base[t]['speed'] and not q[t]['repair1_late']
 gates=[min(aba['A1_P_n'],aba['B_P_n'],aba['success'])>=20 and aba['speed']>=max(55,aba['A1_P']) and next(x['lo'] for x in pairs if x['arm']=='S1' and x['contrast']=='A2_P-A2_Z')>0 and aba['speed']>aba['A2_S'] and up['n']>0 and 8*up['first_joint']>=7*up['n'] and not aba['repair1_late']+aba['repair2_late'],
        alt('gain'),min(q[t]['stable'] for t in tasks[:2])>=20,all(valid(t) for t in tasks[:4]),alt('transfer'),all(x['safe'] for x in q.values())]
 events=[]
 for a in arms:
  for t in ['all','aba']+tasks:
   rr=[x for x in repairs if x['arm']==a and t in ('all',x['test'])]
   for subset,condition in [('all',lambda x:True),('life',lambda x:not x['fall']),('prefix',lambda x:x['prefix_up']),('window',lambda x:x['window_up'])]:
    vals=[x['delay_ms'] for x in rr if condition(x)]
    events.append(dict(arm=a,test=t,subset=subset,n=len(vals),late=sum(x>200 for x in vals),max_ms=max(vals,default=None)))
 save('repair_sensitivity',events)
 result=dict(**files,repair_sensitivity=events,arms=arms,totals=agg,selection=json.loads((R/'selection.json').read_text()),unit=unit(),gates=list(map(bool,gates)),graduated=all(gates))
 (R/'summary.json').write_text(json.dumps(result,indent=2,default=lambda x:x.item(),allow_nan=False))
if __name__=='__main__':summarize()
