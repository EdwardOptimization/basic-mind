"""Descriptive decomposition using only the archived forks. No gate decisions."""
from audit import rows,seq,pear,eq
import numpy as np,csv
from statistics import mean
def breakdown():
 out=[]
 for field,n in [('rear',8),('crawler',6)]:
  tag='gate_'+field
  data=iter(rows(tag+'_branches'))
  for r in rows(tag+'_state'):
   e=[];true=[];y=[]
   for i in range(32):
    p,m=next(data),next(data)
    e.append(seq(p,'eps',n))
    true.append((seq(p,'ds',4+2*n)-seq(m,'ds',4+2*n))/1.76)
    y.append((seq(p,'v',25)-seq(m,'v',25))@(.95**np.arange(25))/1.76)
   t=int(r['time'])
   if t==30:continue
   y=np.array(y)
   grad=seq(r,'grad',4+2*n)
   a=np.stack(e)@seq(r,'J',n*(4+2*n)).reshape(-1,n).T@grad
   b=np.array(true)@grad
   out.append(dict(test=field,seed=r['seed'],time=t,model_return=pear(a,y),measured_return=pear(b,y),model_measured=pear(a,b)))
 return out
if __name__=='__main__':
 out=breakdown()
 with open('results/descriptive.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
 for field in ('rear','crawler'):
  for t in [30,90,150]:
   group=[r for r in rows('checkpoint') if r['test']==field and int(r['time'])==t]
   print(field,t,*(round(mean(float(r[k]) for r in group),4) for k in ['vel','all','V','grad_r','grad_hit','shuf_r','near_r']))
  print({k:mean(r[k] for r in out if r['test']==field) for k in list(out[0])[3:]})
