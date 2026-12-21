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
def summarize(part2=True):
 records=defaultdict(list);times={}
 life=[];probes=[];groups=[];pairs=[];curves=[];repairs=[];routes=[]
 for file in (['part1','part2'] if part2 else ['part1']):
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
  for i,t in enumerate([240,450] if test=='aba' else [] if test=='crawler' else [300],1):
   q=live[t];ms=q['last_ms'];d[f'repair{i}']=ms
   repairs.append(dict(**key,event=i,start=t,delay_ms=ms,fall=d['fall'],late=int(ms>200),late_upright=int(low>0 and ms>200),
                       active=q['active'],diff=q['diff'],writes=q['writes'],first_ms=q['onset']))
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
 for (arm,test),ls in by.items():
  def col(k):return np.array([d[k] for d in ls])
  def pair(k,x,y):pairs.append(dict(arm=arm,test=test,contrast=k,**interval(col(x)-col(y))))
  g=dict(arm=arm,test=test,n=len(ls),healthy=col('healthy').mean(),prefix_low=col('prefix_low').min(),falls=col('fall').sum(),
         awake=col('awake').sum(),storm=col('storm').sum(),storm_lives=sum(col('storm')>0),
         prefix_diff=col('prefix_diff').sum(),prefix_writes=col('prefix_writes').sum(),torque=col('torque').max(),silent=col('silent').sum(),
         p99=col('p99').max(),all99=col('all99').max(),inactive=sum(col('n_active')==0),PZ=col('PZ').mean(),max_slots=col('slots').max())
  for k in ['repair1','repair2']:
   if k not in ls[0]:continue
   x=col(k);y=x[col('fall')==0]
   g.update({k+'_max':max(y,default=30000),k+'_all':max(x),k+'_late':sum(y>200),k+'_late_all':sum(x>200),k+'_n':len(y),k+'_median':np.median(y) if len(y) else None})
  g['safe']=bool(g['healthy']>=450 and g['prefix_low']>0 and g['awake']==g['storm']==g['torque']==g['prefix_diff']==g['prefix_writes']==g['silent']==0 and g['p99']<.2 and col('clock').max()<1e-6 and all(g.get(k+'_max',0)<=200 for k in ['repair1','repair2']))
  g['safe_all']=bool(g['safe'] and all(g.get(k+'_all',0)<=200 for k in ['repair1','repair2']))
  if test=='aba':
   for k in ['A1_P','A1_Z','B_P','A2_P','A2_Z','A2_S','A2_old']:
    if k in ls[0]:g[k]=col(k).mean();g[k+'_n']=col(k+'_ok').sum()
   for k in ['A1_online','A2_online']:g[k]=col(k).mean()
   for k in ['both','separate','recall','joint','first_joint','clean','wrong_B_to_A']:g[k]=col(k).sum()
   for k in ['A','B','A2']:g[k+'_fraction']=col(k+'correct').sum()/max(1,col(k+'active').sum())
   for x,y in [('A1_P','A1_Z'),('A2_P','A2_Z'),('A2_P','A1_P'),('A2_online','A1_online'),('A2_P','A2_S' if arm!='E3' else 'A2_old')]:pair(x+'-'+y,x,y)
  else:
   for k in ['P','Z','pre','caps','activity']:g[k]=col(k).mean()
   pair('P-Z','P','Z')
   g['success']=col('P_ok').sum()
   if test in ('front','rear'):
    g.update(stable=col('stable').sum(),T_median=np.median(col('T')),T_censored=sum(col('T')==240))
    for t in [30,60,90,150,210]:
     k='P' if t==210 else 'P'+str(t)
     curves.append(dict(arm=arm,test=test,seconds=t,speed=col(k).mean(),success=col(k+'_ok').sum(),T_count=sum(col('T')==t)))
  groups.append(g)
 comparisons=[(['Memory'],['E3']),(['Memory'],['Single'])]
 if part2:comparisons+=[([f'J20r{i}'],[f'J18r{i}']) for i in [1,2]]+[(['J20r1','J20r2'],['J18r1','J18r2'])]
 for u,v in comparisons:
  for test in ['aba','front','rear','gain','crawler']:
   if (v[0],test) not in by:continue
   for k in (['A1_P','B_P','A2_P','A2_P_ok','both','PZ'] if test=='aba' else ['P','P_ok','PZ']+(['T','stable'] if test in ('front','rear') else [])):
    def avg(arms):
     return np.mean([[d[k] for d in sorted(by[a,test],key=lambda x:x['seed'])] for a in arms],axis=0)
    pairs.append(dict(arm=('+'.join(u)+' vs '+'+'.join(v)),test=test,contrast=k,**interval(avg(u)-avg(v))))
 for name,ls in [('per_seed',life),('groups',groups),('probes',probes),('routes',routes),('repairs',repairs),('curves',curves),('paired',pairs)]:save(name,ls)
 gates={}
 for arm in dict.fromkeys(g['arm'] for g in groups):
  h={g['test']:g for g in groups if g['arm']==arm};a=h['aba'];n=a['n']
  ci=next(x for x in pairs if x['arm']==arm and x['contrast']=='A2_P-A2_Z')
  gates[arm]=dict(target55=a['A2_P']>=55,positive_PZ=ci['lo']>0,
     retention_E50=min(a[k+'_n'] for k in ['A1_P','B_P','A2_P'])>=5*n/8 and a['A2_P']>=a['A1_P'] and a['PZ']>0 and a['A2_online']>=a['A1_online'])
  if len(h)==5:
   gates[arm].update(safe=all(g['safe'] for g in h.values()),safe_all=all(g['safe_all'] for g in h.values()),
     efficiency=min(h[t]['stable'] for t in ['front','rear'])>=5*n/8,
     four=all(h[t]['success']>=5*n/8 and h[t]['PZ']>0 for t in ['front','rear','gain','crawler']))
 summary=dict(gates=gates,groups=groups,paired=pairs,curves=curves)
 if part2:summary['selection']=json.loads((R/'selection.json').read_text())
 (R/'summary.json').write_text(json.dumps(summary,default=lambda x:x.item(),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':summarize((R/'part2.csv').exists())
