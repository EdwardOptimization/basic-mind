from run import filename,params,tests,check
import csv,json,itertools,sys
from pathlib import Path
import numpy as np
R=Path('results')
def save(name,data):
 with (R/name).open('x') as f:
  if name.endswith('.csv'):
   w=csv.DictWriter(f,fieldnames=list(data[0]))
   w.writeheader();w.writerows(data)
  else:json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)
def corr(a,b):
 if np.ptp(a)==0 or np.ptp(b)==0:return 0.
 return float(np.corrcoef(a,b)[0,1])
def cos(a,b,n):
 a,b=a[:,:n],b[:,:n]
 u=(a*b).sum(1)
 d=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
 return float(np.divide(u,d,out=np.zeros_like(u),where=d!=0).mean())
def flip(a):
 signs=np.array(list(itertools.product([-1,1],repeat=8)))
 return float(((signs@a)>=sum(a)-1e-12).mean())
def read(phase,test,t,columns):
 return np.loadtxt(filename(phase,test,t),skiprows=1,delimiter=',',usecols=columns)
def compute(phase,test):
 n=8 if test==1 else 6
 S=4+2*n;I=S+2
 cnt=32 if phase else 16
 L=25 if phase else 2
 steps=read(phase,test,'$',[6,7]).reshape(-1,8,12000 if phase else 4500,2)
 branches=read(phase,test,'+',range(10,10+n+S+L)).reshape(-1,2*cnt,n+S+L)
 states=read(phase,test,'!',range(1,8+n+I+S+n*S))
 times=[];detail=[];seeds=[]
 for m,(line,br) in enumerate(zip(states,branches,strict=True)):
  seed,_,k,_,sec,slot,gate=map(int,line[:7]);p=params(k)
  perm=line[7:7+n].astype(int);x,grad,j=np.split(line[7+n:],[I,I+S]);j=j.reshape(S,n)
  a=br[::2,:n]
  ds=(br[::2,n:]-br[1::2,n:])/(2*p['amp'])
  truth=ds[:,:S];pred=a@j.T;shuf=a@j[:,perm].T
  row=dict(test=tests[test],profile=k,seed=seed,time=sec,gate=gate,slot=slot)
  for name,d in [('vel',3),('all',S)]:
   row[name]=cos(pred,truth,d);row[name+'_shuf']=cos(shuf,truth,d)
  v,r=steps[k if not phase else 0,seed-3001].T
  g=np.correlate(r,p['gamma']**np.arange(50))
  sl=slice((sec-30)*50,sec*50) if phase else slice(500,4000)
  row['V']=corr(v[sl],g[sl])
  if phase:
   true=ds[:,S:]@(p['gamma']**np.arange(L))
   near=pred[:,:3]@np.array([x[-2],x[-1],.48*x[-1]])
   scores={'grad':pred@grad,'shuf':shuf@grad,'near':near,'mix':pred@grad+p['wr']*near}
   for tag,b in scores.items():
    row[tag+'_r']=corr(b,true)
    row[tag+'_hit']=float(.5+.5*np.sign(b*true).mean())
   for i,t in enumerate(true):
    detail.append(dict(test=tests[test],seed=seed,time=sec,index=i,true=t,**{tag:b[i] for tag,b in scores.items()}))
  times.append(row)
 for (k,seed),lst in itertools.groupby(times,key=lambda r:(r['profile'],r['seed'])):
  rows=list(lst)
  a=dict(test=tests[test],profile=k,seed=seed)
  for key in list(rows[0])[6:]:
   a[key]=float(np.mean([r[key] for r in rows if key in ('vel','all','vel_shuf','all_shuf','V') or r['time']>=90]))
  seeds.append(a)
 return times,detail,seeds
def cal():
 check('code')
 rows=[];seeds=[]
 for test in [1,3]:seeds.extend(compute(0,test)[2])
 save('cal_seed.csv',seeds)
 for k in range(8):
  score=1.
  a=dict(profile=k,**params(k))
  for field in ('rear','crawler'):
   for metric,limit in [('vel',.35),('all',.50),('V',.20)]:
    mean=float(np.mean([s[metric] for s in seeds if s['test']==field and s['profile']==k]))
    a[field+'_'+metric]=mean
    score=min(score,mean-limit)
  a['margin']=score;rows.append(a)
 save('calibration.csv',rows)
 best=max(rows,key=lambda a:a['margin'])
 print(best);save('selected.json',best)
def gate():
 check('selected')
 tm=[];detail=[];seeds=[]
 for test in [1,3]:
  t,d,s=compute(1,test);tm+=t;detail+=d;seeds+=s
 save('checkpoint.csv',tm);save('direction.csv',detail);save('seed.csv',seeds)
 result={'selection':json.loads((R/'selected.json').read_text()),'pass':True,'fields':{},'stage2':'unopened','holm':[]}
 for field in ('rear','crawler'):
  sub=[r for r in seeds if r['test']==field]
  def vec(key):return np.array([r[key] for r in sub])
  measures={}
  for key,thr,control in [('vel',.35,'vel_shuf'),('all',.50,'all_shuf'),('V',.2,None),('grad_r',0,'shuf_r'),('grad_hit',.5,'shuf_hit'),('near_r',0,None),('near_hit',.5,None),('mix_r',0,None),('mix_hit',.5,None)]:
   x=vec(key);null=.5 if key.endswith('hit') else 0
   m=dict(mean=float(x.mean()),p_null=flip(x-null))
   ok=m['mean']>thr and m['p_null']<=.05
   if control:
    y=vec(control)
    m.update(shuffled=float(y.mean()),p_shuf=flip(x-y))
    ok=ok and x.mean()>y.mean() and m['p_shuf']<=.05
   if key.startswith('grad'):
    y=vec(key.replace('grad','near'))
    m.update(p_vs_near=flip(x-y))
   if not key.startswith(('near','mix')):
    m.update(passed=bool(ok));result['pass'] &= bool(ok)
   measures[key]=m
  result['fields'][field]=measures
 print(json.dumps(result,indent=2));save('summary.json',result)
if __name__=='__main__':
 {'cal':cal,'gate':gate}[sys.argv[1]]()
