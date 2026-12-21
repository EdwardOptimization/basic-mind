from screen import read
from run import check
from itertools import product
from collections import defaultdict
from pathlib import Path
import numpy as np, math,csv,json
from scipy.stats import t
def save(name,rows):
 with open('results/'+name+'.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def dump(name,data):
 Path('results/'+name+'.json').write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.item())+'\n')
def group(rows,*keys):
 d=defaultdict(list)
 for r in rows:d[tuple(r[k] for k in keys)].append(r)
 return d
def flip(d):
 v=np.array(list(product([-1,1],repeat=len(d))))@d
 return float(np.mean(v>=sum(d)-1e-12))
def arr(rows,keys):return np.array([[float(r[k]) for k in keys] for r in rows])
def metric():
 keys=('test','H','seed','time')
 b,q=(group(read('dev_'+s),*keys) for s in ['branches','null'])
 detail=[];states=[]
 for r in read('dev_state'):
  meta={k:r[k] for k in keys};key=tuple(meta.values())
  n=6 if key[0]=='crawler' else 8
  rows=b[key]
  v=arr(rows,['v'+str(i) for i in range(n)])
  y=(arr(rows,['px','py','pa'])-arr(rows,['mx','my','ma']))/.64
  w=arr([r],['w'+str(i) for i in range(32)]).reshape(4,8)[:,:n]
  perm=arr([r],['perm'+str(i) for i in range(n)])[0].astype(int)
  c=np.array([float(r['cos']),float(r['sin']),.12*float(r['sin'])])
  ang=arr(rows,['theta']).ravel()
  ct=np.column_stack([np.cos(ang),np.sin(ang),.12*np.sin(ang)])
  cov=np.cov(arr(q[key],['x','y','yaw']).T)+1e-12*np.eye(3)
  def bits(j):
   return (np.linalg.slogdet(cov+.32**2/n*j@j.T)[1]-np.linalg.slogdet(cov)[1])/(2*np.log(2))
  sec=np.linalg.lstsq(v,y,rcond=None)[0].T
  states.append(dict(**meta,gate=int(r['gate']),D_online=bits(w[:3]),D_external=bits(sec),**{'cov'+str(i):a for i,a in enumerate(cov.ravel())},
    linear_fraction=1-np.sum((v@sec.T-y)**2)/np.sum(y*y)))
  for name,z in [('VectorJ',v@w[:3].T),('ShuffledJ',v@w[:3,perm].T),('Scalar',np.outer(v@w[3],c)/(c@c)),('Zero',np.zeros_like(y))]:
   length=np.linalg.norm(y,axis=1)*np.linalg.norm(z,axis=1)
   cos=np.divide((z*y).sum(1),length,out=np.zeros(16),where=length>0)
   target=(ct*y).sum(1);pred=v@w[3] if name=='Scalar' else (ct*z).sum(1)
   for i in range(16):
    detail.append(dict(**meta,index=i,method=name,cosine=cos[i],sqerr=sum((y[i]-z[i])**2),x=y[i,0],y=y[i,1],yaw=y[i,2],hatx=z[i,0],haty=z[i,1],hatyaw=z[i,2],target=target[i],prediction=pred[i],hit=int(pred[i]*target[i]>0),abstain=int(pred[i]==0)))
 save('predictions',detail);save('volumes',states)
 aggregates=[];means=[];gates=[]
 for (test,h),rows in group(detail,'test','H').items():
  by={}
  st=group(states,'test','H')[test,h]
  for (method,),a in group(rows,'method').items():
   z=arr(a,['x','y','yaw']);err=arr(a,['sqerr']);g=arr(a,['target','prediction'])
   by[method]=np.array([arr(s,['cosine']).mean() for s in group(a,'seed').values()])
   aggregates.append(dict(test=test,H=h,method=method,cosine=by[method].mean(),R2=1-err.sum()/np.sum((z-z.mean(0))**2),RMSE=np.sqrt(err.mean()/3),projected_RMSE=np.sqrt(np.mean((g[:,0]-g[:,1])**2)),sign_hit=arr(a,['hit']).mean(),abstain=int(arr(a,['abstain']).sum())))
   for (seed,),u in group(a,'seed').items():
    means.append(dict(test=test,H=h,method=method,seed=seed,cosine=arr(u,['cosine']).mean(),**{'t'+t:arr(s,['cosine']).mean() for (t,),s in group(u,'time').items()}))
  v=by['VectorJ'];diff=v-by['ShuffledJ'];p=flip(v);ps=flip(diff)
  gates.append(dict(test=test,H=h,cosine=v.mean(),advantage=diff.mean(),p_zero=p,p_shuffle=ps,passed=bool(v.mean()>.15 and diff.mean()>0 and max(p,ps)<=.05),online=arr(st,['D_online']).mean(),external=arr(st,['D_external']).mean(),gate_count=int(arr(st,['gate']).sum())))
 save('accuracy',aggregates);save('seed_cosine',means);save('direction_gate',gates)
 return gates,aggregates
def ci(x):
 q=t.ppf(.975,len(x)-1)*np.std(x,ddof=1)/np.sqrt(len(x))
 return np.mean(x)-q,np.mean(x)+q
def life_table(f):
 rows=read(f);tm=group(read(f+'_timing'),'test','H','seed','profile')
 out=[]
 for (test,h,seed,p),rr in group(rows,'test','H','seed','profile').items():
  live=[r for r in rr if r['branch']=='live'];assert len(live)==11
  full=int(min(float(r['low']) for r in live)>0)
  def total(field,a):return sum(int(r[field]) for r in a)
  row=dict(test=test,H=h,seed=seed,profile=p,full=full,through=full,end=int(float(live[-1]['end_up'])>0),last_ms=int(live[-1]['last_ms']),injured_pct=total('active',live[2:10])/120,p99_ms=float(tm[test,h,seed,p][0]['p99_ms']),health=int(live[0]['opened']),storm=int(live[1]['opened']),false_active=total('active',live[:2]),false_write=total('writes',live[:2]),silent=max(float(r['silent_max']) for r in rr),torque=max(float(r['torque']) for r in rr),checks=total('checks',rr))
  if f=='dev':
   probes=[r for r in rr if r['branch']=='P']; z=next(r for r in rr if r['branch']=='Z')
   times=[int(r['start'])-60 for r in probes]
   passed=[int(full and float(r['low'])>0 and float(r['sum_v'])>=60 and int(r['caps'])>=1) for r in probes]
   row.update(P=float(probes[-1]['sum_v'])/1.5,Z=float(z['sum_v'])/1.5,PZ=(float(probes[-1]['sum_v'])-float(z['sum_v']))/1.5,success=passed[-1])
   if test=='rear':
    row.update({'p'+str(t):v for t,v in zip(times,passed)})
    row['T']=next((t for t,a,b in zip(times,passed,passed[1:]) if a and b),240)
   else:row.update({k:'' for k in ['p30','p60','p90','p150','p210','T']})
  out.append(row)
 return out
def main():
 for f in ('initial','inputs','dev','raw'):check(f)
 gates,acc=metric();ls=life_table('dev');save('lives',ls)
 cal=sum([life_table(f) for f in ['cal','cal2','cal3']],[])
 save('cal_lives',cal)
 def safe(rows):
  return dict(health=sum(r['health'] for r in rows),storm=sum(r['storm'] for r in rows),false_active=sum(r['false_active'] for r in rows),false_write=sum(r['false_write'] for r in rows),late_end=sum(r['end'] and r['last_ms']>200 for r in rows),max_end=max(r['last_ms'] for r in rows if r['end']),min_gain=min(r['injured_pct'] for r in rows if r['test']=='gain'),p99_ms=max(r['p99_ms'] for r in rows),silent=max(r['silent'] for r in rows),torque=max(r['torque'] for r in rows))
 save('calibration',[dict(profile=p,**safe(a)) for (p,),a in group(cal,'profile').items()])
 results=[];eligible=[];behavior=[];risk=[]
 for (h,),rows in group(ls,'H').items():
  s=safe(rows);d=[r for r in gates if r['H']==h]
  ok=all(r['passed'] for r in d)
  valid=not any(s[k] for k in ['late_end','health','storm','false_active','false_write','silent','torque']) and s['p99_ms']<.2 and s['min_gain']>=50
  if ok and valid:eligible.append((min(r['cosine'] for r in d),-int(h)))
  results.append(dict(H=h,direction=ok,safety_activity=valid,**s))
  for (test,),a in group(rows,'test').items():
   x=arr(a,['PZ']).ravel();lo,hi=ci(x)
   behavior.append(dict(test=test,H=h,success=sum(r['success'] for r in a),upright=sum(r['full'] for r in a),P=arr(a,['P']).mean(),Z=arr(a,['Z']).mean(),PZ=x.mean(),lo=lo,hi=hi,active_mean=arr(a,['injured_pct']).mean(),active_min=arr(a,['injured_pct']).min(),p99_ms=max(r['p99_ms'] for r in a)))
   for k in ['full','through','end','all']:
    delay=[r['last_ms'] for r in a if k=='all' or r[k]]
    risk.append(dict(test=test,H=h,scope=k,n=len(delay),late=sum(x>200 for x in delay),worst=max(delay,default=None)))
 save('behavior',behavior); save('repair',risk)
 decision={'pass':bool(eligible),'selected':-max(eligible)[1] if eligible else None,'windows':results}
 dump('decision',decision)
 dump('summary',dict(dev=decision,direction=gates,accuracy=acc,behavior=behavior,repair=risk,blind={'opened':False,'n':0,'mcnemar':None,'holm':None}))
if __name__=='__main__':main()
