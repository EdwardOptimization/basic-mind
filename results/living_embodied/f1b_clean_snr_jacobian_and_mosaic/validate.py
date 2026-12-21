import csv,json,math,statistics
from pathlib import Path
from collections import defaultdict
from itertools import product
import numpy as np
def rows(name):
 with open('results/'+name+'.csv') as f:return list(csv.DictReader(f))
def index(rows,fields):
 d=defaultdict(list)
 for r in rows:d[tuple(r[k] for k in fields.split())].append(r)
 return d
def near(x,y):assert math.isclose(float(x),float(y),abs_tol=5e-9,rel_tol=1e-8),(x,y)
def permute(d):
 return sum(sum(a*b for a,b in zip(signs,d))>=sum(d)-1e-12 for signs in product((1,-1),repeat=8))/256
def preflight():
 decision=json.loads(Path('results/decision.json').read_text())
 passed=[]
 for g in rows('screen'):
  p,h=int(g['profile']),int(g['H'])
  tag='cal' if p>=4 else 'dev'
  safe=True;gains=[];worst=0;timing=[];means=[]
  for t in range(4):
   f=tag+str(t)
   def filterrows(name):return [v for v in cache(name) if int(v['profile'])==p and int(v['H'])==h]
   timing.extend(float(r['p99_ms']) for r in filterrows(f+'_timing'))
   by=index(filterrows(f),'seed')
   assert set(by)=={(str(i),) for i in range(3001,3009)}
   for seed,rr in by.items():
    assert len(rr)==11
    safe &= all(float(r[k])==0 for r in rr[:2] for k in ('active','opened','writes','changes'))
    if t==2:gains.append(sum(int(v['active']) for v in rr[2:10])/120)
    safe &= all(float(r[k])==0 for r in rr for k in ('torque','silent_max'))
    safe &= int(rr[-1]['reopen'])==int(rr[-1]['restart'])==0
    if float(rr[-1]['end_up'])>0:worst=max(worst,int(rr[-1]['last_ms']),int(rr[-1]['last_open']))
   if t in (1,3):
    a=[r for r in cache('seed_cosine') if r['test']==('rear' if t==1 else 'crawler') and int(r['H'])==h and int(r['profile'])==p]
    assert len(a)==8
    v=[float(r['cos']) for r in a];d=[x-float(r['shuffle']) for x,r in zip(v,a)]
    means.append(statistics.mean(v));near(means[-1],g[a[0]['test']])
    safe &= means[-1]>.20 and sum(d)>0 and permute(v)<=.05 and permute(d)<=.05
  assert len(timing)==32 and len(gains)==8
  near(max(timing),g['p99']);near(worst,g['worst_ms']);near(min(gains),g['gain_min'])
  safe &= max(timing)<.2 and worst<=200 and min(gains)>=50
  assert safe==(g['passed']=='True')
  if safe:passed.append((min(means),-h,-(p%2),-(p%4//2),-p))
 assert decision['eligible']==len(passed) and decision['total']==len(rows('screen'))==44
 if passed:
  best=max(passed)
  assert decision['pass'] and decision['selected']['profile']==-best[-1] and decision['selected']['H']==-best[1]
 else:assert not decision['pass'] and decision['selected'] is None
 return decision
from functools import lru_cache
cache=lru_cache(None)(rows)
if __name__=='__main__':print(preflight())
