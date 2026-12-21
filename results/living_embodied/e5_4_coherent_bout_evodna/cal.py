from run import *
from params import center
import json
def calibrate(on,off,hold):
 g=center.copy();g[3:6]=[on,off,hold]
 name=f'cal_{on}_{off}_{hold}'
 suite(name,[(t,m,g) for m,t in enumerate(groups,5)],3001,8)
 data=list(csv.DictReader(open('results/'+name+'.csv')))
 lives={}
 for r in data:
  if r['branch']=='live': lives.setdefault((r['arm'],r['test'],int(r['seed'])),[]).append(r)
 stats=[]
 for (a,t,k),x in lives.items():
  assert len(x)==11 and not any(float(r['torque']) or int(r['silent']) for r in x)
  stats.append(dict(arm=a,test=t,seed=k,prefix=min(float(r['low']) for r in x[:2])>0,opens=sum(int(r['active']) for r in x[:2]),active=sum(int(r['active']) for r in x[2:10]),up=min(float(r['low']) for r in x)>0,delay=int(x[-1]['last_ms']) if t!='crawler' else -1))
 Path('results/'+name+'.json').write_text(json.dumps(stats,indent=2))
 print(name,'falls',[(r['arm'],r['test'],r['seed']) for r in stats if not r['prefix']],'opens',sum(r['opens'] for r in stats),'inactive',sum(r['prefix'] and not r['active'] for r in stats),'gain',[r['active'] for r in stats if r['test']=='gain'],'max',max(r['delay'] for r in stats if r['up']),'late',[(r['arm'],r['test'],r['seed'],r['delay']) for r in stats if r['up'] and r['delay']>200],flush=True)
if __name__=='__main__':calibrate(float(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]))
