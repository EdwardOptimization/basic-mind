from collections import defaultdict
from statistics import median,mean,stdev
from math import sqrt
from pathlib import Path
import csv
from evaluate import arms,fast,orig
def compute():
 def load(p):
  with open(p,newline='') as fp:return list(csv.DictReader(fp))
 raw=load('first_pass/exam.csv')
 first=defaultdict(list)
 for r in raw:first[r['arm'],r['test'],int(r['seed'])].append(r)
 life=load('results/per_seed.csv');rep=load('results/repairs.csv')
 outcomes=load('results/allpass.csv')
 def vals(rr,a,task=None):
  return [x for x in rr if x['arm']==a and (not task or x['test']==task)]
 sensitivity=[];matched=[];contrasts=[]
 for a in arms():
  p=[]
  for t in ['front','rear','gain','crawler']:
   n=0
   for seed in range(5101,5133):
    rr=first[a,t,seed]
    q,=[r for r in rr if r['branch']=='P' and r['start']=='270']
    n+=int(min(float(r['low']) for r in rr if r['branch']=='live')>0 and float(q['low'])>0 and int(q['caps'])>=1 and float(q['sum_v'])>=60)
   p.append(n)
  sensitivity.append(dict(arm=a,first_crawler=p[-1],first_total=sum(p),final_crawler=sum(int(r['P_ok']) for r in vals(life,a,'crawler')),final_total=sum(int(r['total4']) for r in vals(outcomes,a))))
  if a==fast:continue
  delta=[int(x['total4'])-int(y['total4']) for x,y in zip(vals(outcomes,fast),vals(outcomes,a))]
  h=2.04*stdev(delta)/sqrt(32)
  contrasts.append(dict(control=a,mean_delta=mean(delta),lo=mean(delta)-h,hi=mean(delta)+h,win=sum(v>0 for v in delta),tie=delta.count(0),loss=sum(v<0 for v in delta)))
 for sub in ('life','prefix','end'):
  q=[]
  for x,y in zip(vals(rep,fast),vals(rep,orig)):
   assert all(x[k]==y[k] for k in ('seed','test','event'))
   if x[sub]==y[sub]=='1':q.append((int(x['late']),int(y['late'])))
  matched.append(dict(scope=sub,n=len(q),only_fast=q.count((1,0)),only_orig=q.count((0,1)),both=q.count((1,1)),neither=q.count((0,0))))
 gain=[]
 for x,y in zip(vals(life,fast,'gain'),vals(life,orig,'gain')):
  assert x['seed']==y['seed']
  gain.append(dict(seed=x['seed'],both_up=int(x['up']==y['up']=='1'),fast=int(x['active']),orig=int(y['active']),fast_ok=int(x['P_ok']),fast_zero_ok=int(x['Z_ok'])))
 return dict(mask_sensitivity=sensitivity,common_repairs=matched,paired_totals=contrasts,gain_activity=gain)
if __name__=='__main__':
 from calibrate import save
 for name,r in compute().items():save(name,r)
