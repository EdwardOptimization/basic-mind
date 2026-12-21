import subprocess,sys,os
from pathlib import Path
from run import evaluate,check,headers
def replay(jobs,tag):
 suffix={'':'','@':'_timing','!':'_state','+':'_branches','~':'_null'}
 streams={}
 n=0;worst=0
 try:
  for job in jobs:
   for line in evaluate(*job):
    kind=(line[0] if line[1]==',' else '')
    if kind not in streams:
     f=open('results/'+tag+suffix[kind]+'.csv')
     assert next(f).strip()==headers[kind];streams[kind]=f
    expected=next(streams[kind]).strip()
    actual=line[2:] if kind else line
    if kind=='@':
     n+=1
     worst=max(worst,float(actual.split(',')[-1]))
     assert actual.rsplit(',',1)[0]==expected.rsplit(',',1)[0]
    else:assert actual==expected,(tag,job,actual,expected)
  for f in streams.values():assert not f.read()
 finally:
  for f in streams.values():f.close()
 return n,worst
def run():
 # Cache only shared exogenous inputs during external validation.
 import run as runner
 from functools import lru_cache
 runner.weather=lru_cache(maxsize=2)(runner.weather)
 runner.extra=lru_cache(maxsize=2)(runner.extra)
 for name in ['initial','inputs','aligned','raw']:check(name)
 import json
 ok=json.loads(Path('results/decision.json').read_text())['pass']
 res=[replay([(t,2,p,0,1)],s+str(t)) for s,p in [('dev',0),('cal',4)] for t in range(4)]
 print("Development replay matched",sum(n for n,x in res),flush=True)
 if ok:
  from exam import jobs
  res.append(replay(jobs(),'exam'))
 return sum(n for n,x in res),max(x for n,x in res)
if __name__=='__main__':print(run())
