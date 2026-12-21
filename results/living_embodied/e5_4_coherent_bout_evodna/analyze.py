from run import *
import json,itertools
from collections import defaultdict
from pathlib import Path
def read(name):return list(csv.DictReader(open('results/'+name+'.csv')))
def save(name,rows):
 with open('results/'+name+'.csv','w') as f:
  wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
def aggregate(data):
 tt={(r['arm'],r['test'],r['seed']):r for r in read('validation_timing')}
 db=defaultdict(dict)
 for r in data:
  a,t,s=r['arm'],r['test'],r['seed']
  db[a,t,s][r['branch'],int(r['start'])]={k:float(v) for k,v in r.items() if k not in ('arm','test','branch')}
 out=[];probes=[]
 for (a,t,s),x in db.items():
  life=[x['live',j] for j in range(0,330,30)]
  injured=life[2:11 if t=='crawler' else 10]
  up=int(min(y['low'] for y in life)>0)
  act=sum(y['active'] for y in injured)
  base=dict(arm=a,test=t,seed=int(s),mask=int(injured[0]['mask']))
  points=[30,60,90,150,210] if t in tests[:2] else [210]
  wins={}
  for j in points:
   y=x['P',60+j];v=y['sum_v']/1.5
   wins[j]=int(up and y['low']>0 and y['caps']>=1 and v>=40)
   probes.append(dict(**base,elapsed=j,speed=v,caps=int(y['caps']),mother_up=up,probe_up=int(y['low']>0),success=wins[j]))
  z=x['Z',270]['sum_v']/1.5
  tm=tt[a,t,s]
  assert int(tm['n_active'])==act
  T=next((p for p,q in zip(points,points[1:]) if wins[p]*wins[q]),240) if len(points)>1 else -1
  delay=int(life[-1]['last_ms']) if t!='crawler' else -1
  out.append(dict(**base,**{k:int(injured[-1][k]) for k in ['pairs','captures','returns','stops']},success=wins[210],P=v,Z=z,PZ=v-z,T=T,learn=int(0<T<=150),at150=wins.get(150,-1),both=wins.get(150,0)*wins[210],up=up,prefix_up=int(min(y['low'] for y in life[:2])>0),health=life[0]['sum_v']/1.5,awake=int(life[0]['active']),storm=int(life[1]['active']),writes=int(sum(y['writes'] for y in life[:2])),diff=int(sum(y['diff'] for y in life[:2])),delay=delay,timeout=int(delay>200),active=int(act),sat=sum(y['sat_sum'] for y in injured)/max(act,1),sigma=sum(y['sigma_sum'] for y in injured)/max(act,1),p99=float(tm['active_p99_ms']),all99=float(tm['all_p99_ms']),torque=max(y['torque'] for y in x.values()),checks=int(sum(y['checks'] for y in x.values())),silent=int(sum(y['silent'] for y in x.values())),clock=max(y['clock'] for y in x.values())))
 save('individual',out);save('probes',probes)
 return out,probes
def interval(x):
 x=np.array(x,dtype=float);m=x.mean();w=2.069*x.std(ddof=1)/np.sqrt(len(x))
 return dict(mean=m,lo=m-w,hi=m+w)
def testpair(ticks,two):
 # Integer convolution of all sign permutations, including zeros.
 a=np.rint(ticks).astype(int);p=np.ones(1,dtype=np.int64)
 for j in abs(a):
  p=np.pad(p,(0,2*j))+np.pad(p,(2*j,0))
 grid=np.arange(len(p))-len(p)//2
 return float(p[(abs(grid)>=abs(a.sum())) if two else (grid>=a.sum())].sum()/p.sum())
def mean(x,k):return np.mean([r[k] for r in x])
def total(x,k):return sum(r[k] for r in x)
def as_group(t):return t[:-3] if t in tags else t
def describe(rows,probes):
 scopes=tags+groups+controls+matched
 tables=[];masks=[];curves=[];safety=[]
 for a in scopes:
  x=[r for r in rows if a in (r['arm'],as_group(r['arm']))]
  rep=[r for r in x if r['delay']>=0]
  live=[r for r in rep if r['up']]
  safe=dict(arm=a,n=len(x),prefix_fall=len(x)-total(x,'prefix_up'),awake=total(x,'awake'),storm=total(x,'storm'),writes=total(x,'writes'),diff=total(x,'diff'),repairs=len(rep),up_repairs=len(live),timeouts=total(rep,'timeout'),up_timeouts=total(live,'timeout'),max_ms=max(r['delay'] for r in rep),up_ms=max(r['delay'] for r in live),no_active=sum(r['active']==0 for r in x),max99=max(r['p99'] for r in x),all99=max(r['all99'] for r in x),silent=total(x,'silent'),torque=max(r['torque'] for r in x),clock=max(r['clock'] for r in x))
  for t in tests:
   y=[r for r in x if r['test']==t]
   safe[t+'_health']=mean(y,'health');safe[t+'_ms']=max(r['delay'] for r in y)
   pz=[mean([r for r in y if r['seed']==s],'PZ') for s in range(3201,3225)]
   ci=interval(pz)
   tables.append(dict(arm=a,test=t,n=len(y),success=total(y,'success'),rate=mean(y,'success'),P=mean(y,'P'),Z=mean(y,'Z'),PZ=ci['mean'],lo=ci['lo'],hi=ci['hi'],falls=len(y)-total(y,'up'),sat=mean(y,'sat'),sigma=mean(y,'sigma'),active=mean(y,'active')))
   if t=='crawler':
    for j in [2,8,10,32,40]:
     z=[r for r in y if r['mask']==j]
     masks.append(dict(arm=a,mask=j,n=len(z),success=total(z,'success'),P=mean(z,'P'),PZ=mean(z,'PZ'),falls=len(z)-total(z,'up')))
   if t in tests[:2]:
    den=total(y,'at150');num=total(y,'both')
    for j in [30,60,90,150,210]:
     z=[r for r in probes if a in (r['arm'],as_group(r['arm'])) and r['test']==t and r['elapsed']==j]
     curves.append(dict(arm=a,test=t,elapsed=j,n=len(z),success=total(z,'success'),speed=mean(z,'speed'),cumulative=sum(r['T']<=j for r in y),T150=total(y,'learn'),at150=den,held=num,lost=den-num,new=total(y,'success')-num,retention=num/den if den else None))
  safe['pass']=bool(min(safe[t+'_health'] for t in tests)>=450 and not any(safe[k] for k in ['prefix_fall','awake','storm','writes','diff','timeouts','silent','torque']) and safe['clock']<1e-6 and max(r['p99'] if r['active'] else r['all99'] for r in x)<.2)
  safety.append(safe)
 for name,d in [('groups',tables),('masks',masks),('curves',curves),('safety',safety)]:save(name,d)
 return dict(groups=tables,masks=masks,curves=curves,safety=safety)
def paired(rows):
 sel=json.load(open('results/selection.json'))
 a,b=[sel['by_arm'][g] for g in groups]
 def score(tag,t,metric,mask):
  return {r['seed']:r[metric] for r in rows if r['test']==t and tag==r['arm'] and (mask==0 or mask==r['mask'])}
 comparisons=[]
 for t,metric,mask in [('rear','success',0),('rear','learn',0),('crawler','success',0),('crawler','success',40)]:
  x=score(a,t,metric,mask)
  for tag in ['E3','WP_r2',b]:
   y=score(tag,t,metric,mask);assert x.keys()==y.keys()
   d=np.array([x[k]-y[k] for k in x])
   comparisons.append(dict(arm=a,control=tag,test=t,metric=metric,mask=mask,n=len(d),wins=int(sum(d>0)),ties=int(sum(d==0)),losses=int(sum(d<0)),effect=d.mean(),p=testpair(d,True),holm=None))
 h=0
 for j,r in enumerate(sorted(comparisons,key=lambda z:z['p'])):
  h=max(h,min(1,(len(comparisons)-j)*r['p']));r['holm']=h
 save('paired',comparisons)
 ablations=[]
 for r in (1,2):
  for t,metric,mask in [(t,'success',0) for t in tests]+[(t,'learn',0) for t in tests[:2]]+[('crawler','success',40),('crawler','success',32)]:
   x=score('Bout-Full_r'+str(r),t,metric,mask)
   y=score('FullOff_r'+str(r),t,metric,mask)
   d=np.array([x[k]-y[k] for k in x])
   ablations.append(dict(repeat=r,test=t,metric=metric,mask=mask,n=len(x),on=sum(x.values()),off=sum(y.values()),wins=int(sum(d>0)),losses=int(sum(d<0)),effect=d.mean(),p_desc=testpair(d,True)))
 save('matched',ablations)
 return dict(selection=sel,paired=comparisons,matched=ablations)
def mechanism(rows):
 out=[]
 for a in tags+matched:
  mode,g=encode(a)
  for t in tests:
   x=[r for r in rows if r['arm']==a and r['test']==t]
   out.append(dict(arm=a,test=t,duration=int(np.floor(g[12]+.5))*20,sigma0=float(g[13]),sigma=total([dict(v=r['sigma']*r['active']) for r in x],'v')/max(1,total(x,'active')),min_active=min(r['active'] for r in x),**{k:mean(x,k) for k in ['active','pairs','captures','returns','stops']}))
 save('mechanism',out)
 return out
if __name__=='__main__':
 check();check('frozen')
 rows,probes=aggregate(read('validation'))
 result=dict(**describe(rows,probes),**paired(rows),mechanism=mechanism(rows))
 for a in tags:
  gate=next(x for x in result['safety'] if x['arm']==a)
  gate['graduate']=gate['pass'] and all(r['success']>=15 and r['PZ']>0 for r in result['groups'] if r['arm']==a) and all(r['T150']>=15 for r in result['curves'] if r['arm']==a)
 Path('results/summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
 print(result['selection'])
