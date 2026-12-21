import csv,json,numpy as np
from itertools import product
from collections import defaultdict
from pathlib import Path
from run import tests,arms,check
R=Path('results')
def read(name):
 with open(R/(name+'.csv')) as f:return list(csv.DictReader(f))
def save(name,rows):
 with open(R/(name+'.csv'),'w') as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def dump(name,d):
 (R/(name+'.json')).write_text(json.dumps(d,indent=2,allow_nan=False,default=lambda x:x.item())+'\n')
def group(rows,*fields):
 d=defaultdict(list)
 for r in rows:d[tuple(r[f] for f in fields)].append(r)
 return d
def spec(p,h):return dict(profile=int(p),H=int(h),ctx=4 if int(p)&1 else 1,a=.64 if int(p)&2 else .32,gate=int(p)//4)
def arr(rows,keys):return np.array([[float(r[k]) for k in keys] for r in rows])
def avg(rows,key):return np.mean([float(r[key]) for r in rows])
def flip(x):return np.mean(np.array(list(product([-1,1],repeat=8)))@x>=sum(x)-1e-12)
def cos(x,y):
 n=np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1)
 return np.divide((x*y).sum(1),n,out=np.zeros(len(x)),where=n>0)
def direction(files):
 states=[];detail=[];seed=[];summary=[]
 for name in files:
  if not (R/(name+'_state.csv')).exists():continue
  keys=['test','profile','H','seed','time']
  b,q=(group(read(name+s),*keys) for s in ['_branches','_null'])
  for r in read(name+'_state'):
   key=tuple(r[k] for k in keys);test,p,h,s,t=key
   n=6 if test=='crawler' else 8
   meta=dict(test=test,**spec(p,h),seed=int(s),time=int(t))
   amp=meta['a'];rows=b[key]
   v=arr(rows,['v'+str(i) for i in range(n)])
   y=(arr(rows,['px','py','pa'])-arr(rows,['mx','my','ma']))/(2*amp)
   w=arr([r],['w'+str(i) for i in range(24)]).reshape(3,8)[:,:n]
   perm=arr([r],['perm'+str(i) for i in range(n)])[0].astype(int)
   cov=np.cov(arr(q[key],['x','y','yaw']).T)+1e-12*np.eye(3)
   def bits(j):return (np.linalg.slogdet(cov+amp**2/n*j@j.T)[1]-np.linalg.slogdet(cov)[1])/(2*np.log(2))
   sec=np.linalg.lstsq(v,y,rcond=None)[0].T
   proj=v@np.linalg.pinv(v)
   loo=y-(y-v@sec.T)/(1-proj.diagonal()[:,None])
   a=cos(y,v@w.T);z=cos(y,v@w[:,perm].T);l=cos(y,loo)
   states.append(dict(**meta,opened=int(r['gate']),D=bits(sec),online_D=bits(w),cos=a.mean(),shuffle=z.mean(),loo=l.mean()))
   for i in range(16):detail.append(dict(**meta,index=i,cos=a[i],shuffle=z[i],loo=l[i]))
 for (test,p,h,s),rr in group(states,'test','profile','H','seed').items():
  seed.append(dict(test=test,**spec(p,h),seed=s,**{k:avg(rr,k) for k in ['cos','shuffle','loo','D','online_D']},**{'t'+str(x['time']):x['cos'] for x in rr}))
 for (test,p,h),rr in group(seed,'test','profile','H').items():
  a,z=arr(rr,['cos','shuffle']).T
  p0=flip(a);ps=flip(a-z)
  summary.append(dict(test=test,**spec(p,h),**{k:avg(rr,k) for k in ['cos','shuffle','loo','D','online_D','t30','t90','t150']},p0=p0,ps=ps,direction=bool(a.mean()>.2 and a.mean()>z.mean() and max(p0,ps)<=.05)))
 return states,detail,seed,summary
def lives(files,exam=False):
 out=[]
 for f in files:
  keys=['test','arm','profile','H','seed']
  tm=group(read(f+'_timing'),*keys)
  for k,rr in group(read(f),*keys).items():
   t,arm,p,h,s=k;live=[r for r in rr if r['branch']=='live'];r=live[-1]
   assert [int(x['start']) for x in live]==list(range(0,330,30))
   total=lambda key,a:sum(int(v[key]) for v in a)
   u=int(min(float(v['low']) for v in live)>0)
   assert total('active',live)==int(tm[k][0]['n_active'])
   row=dict(test=t,arm=arms[int(arm)],**spec(p,h),seed=int(s),full=u,through=u,end=int(float(r['end_up'])>0),all=1,
    last_ms=int(r['last_ms']),last_open=int(r['last_open']),reopen=int(r['reopen']),restart=int(r['restart']),
    health=int(live[0]['opened']),storm=int(live[1]['opened']),health_active=int(live[0]['active']),storm_active=int(live[1]['active']),
    health_write=int(live[0]['writes']),storm_write=int(live[1]['writes']),injured=total('active',live[2:10])/120,
    p99=float(tm[k][0]['p99_ms']),torque=max(float(v['torque']) for v in rr),silent=max(float(v['silent_max']) for v in rr),
    **{key:sum(float(v[key]) for v in live[2:10]) for key in ['residual','signal','raw','corrected','fits','pulses','changes']})
   if exam:
    probes=[x for x in rr if x['branch']=='P']
    values={v['branch']:float(v['sum_v'])/1.5 for v in rr if v['start']=='270'}
    success=[int(u and float(v['low'])>0 and float(v['sum_v'])>=60 and int(v['caps'])>=1) for v in probes]
    row.update(P=values['P'],Z=values['Z'],PZ=values['P']-values['Z'],W=values.get('W',''),BaseRead=values.get('BaseRead',''),success=success[-1])
    times=[30,60,90,150,210]
    for i,time in enumerate(times):row['p'+str(time)]=success[i] if t=='rear' else ''
    row['T']=next((time for time,x,y in zip(times,success,success[1:]) if x and y),240) if t=='rear' else ''
   out.append(row)
 return out
def risk(ls):
 rows=[]
 for (t,arm,p,h),rr in group(ls,'test','arm','profile','H').items():
  for scope in ['full','through','end','all']:
   a=[r for r in rr if r[scope]]
   rows.append(dict(test=t,arm=arm,**spec(p,h),scope=scope,n=len(a),
    **{key:sum(r[key] for r in a) for key in ['reopen','restart']},
    **{k:val for key in ('last_ms','last_open') for k,val in [(key,max((r[key] for r in a),default=None)),('late_'+key,sum(r[key]>200 for r in a))]}))
 return rows
def screen(ls,dirs):
 rows=[];valid=[]
 for (p,h),rr in group(ls,'profile','H').items():
  assert len(rr)==32
  dd=[r for r in dirs if (r['profile'],r['H'])==(p,h)]
  assert len(dd)==2
  for d in dd:
   summed=lambda key:sum(r[key] for r in rr if r['test']==d['test'])
   d.update(ratio=np.sqrt(summed('residual')/summed('signal')),baseline=np.sqrt(summed('corrected')/summed('raw')),fits=int(summed('fits')))
  a=[r for r in rr if r['full'] or r['end']]
  fail={key:sum(r[key] for r in rr) for key in ['reopen','restart','health','storm','health_active','storm_active','health_write','storm_write','torque','silent']}
  delay=max(max(r['last_ms'],r['last_open']) for r in a)
  gain=min(r['injured'] for r in rr if r['test']=='gain');p99=max(r['p99'] for r in rr)
  safety=not any(fail.values()) and delay<=200 and gain>=50 and p99<.2
  direction=all(r['direction'] for r in dd)
  row=dict(**spec(p,h),**{r['test']:r['cos'] for r in dd},**fail,worst_ms=delay,gain_min=gain,p99=p99,safety=safety,direction=direction,passed=direction and safety)
  rows.append(row)
  if row['passed']:valid.append(row)
 best=max(valid,key=lambda r:(min(r['rear'],r['crawler']),-r['H'],-r['ctx'],-r['a'],-r['gate']),default=None)
 return rows,{'pass':bool(valid),'selected':best,'eligible':len(valid),'total':len(rows)}
def developer():
 for n in ['initial','inputs','aligned','raw']:check(n)
 files=[s+str(t) for s in ('dev','cal') for t in range(4)]
 ls=lives(files);st,de,se,di=direction(files)
 rows,decision=screen(ls,di)
 for name,data in [('dev_lives',ls),('states',st),('directions',de),('seed_cosine',se),('direction_gate',di),('screen',rows),('dev_repair',risk(ls))]:save(name,data)
 dump('decision',decision)
 print(decision)
if __name__=='__main__':developer()
