import csv,json
from pathlib import Path
from collections import defaultdict
from run import orig,dev,tests
R=Path('results')
def save(name,rows):
 with (R/(name+'.csv')).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
  w.writeheader();w.writerows(rows)
def read(name):
 with (R/(name+'.csv')).open() as f:
  return [{k:v if k in ['branch','arm','test'] else float(v) for k,v in r.items()} for r in csv.DictReader(f)]
def dom(rows):
 v=[sum(r[f'm{j}'] for r in rows) for j in range(4)]
 return v.index(max(v)) if max(v)>0 else -1
def calculate():
 data=defaultdict(list)
 for r in read('dev'):data[r['arm'],r['test'],int(r['seed'])].append(r)
 stats=[];detail=[];events=[]
 for a,(_,k) in dev.items():
  awake=storm=writes=0;counts=[];hits=0
  for s in range(3001,3009):
   d=dict(arm=a,seed=s)
   for t in tests[:-1]:
    rows=data[a,t,s];live={int(r['start']):r for r in rows if r['branch']=='live'}
    assert len(live)==(17 if t=='aba' else 11)
    awake+=int(live[0]['active']); storm+=int(live[30]['active'])
    writes+=int(live[0]['writes']+live[30]['writes'])
    full=min(r['low'] for r in live.values())>0
    for time in ([240,450] if t=='aba' else [300]):
     q=live[time]
     events.append(dict(arm=a,test=t,seed=s,start=time,delay=int(q['last_ms']),life=full,prefix=min(r['low'] for i,r in live.items() if i<=time)>0,end=q['end_up']>0,all=True))
    if t=='gain':
     counts.append(int(sum(live[i]['active'] for i in range(60,300,30))))
     d.update(gain_active=counts[-1],gain_up=full)
    if t=='aba':
     x,y=[dom([live[i] for i in range(j,j+180,30)]) for j in (60,270)]
     q,=[r for r in rows if r['branch']=='P' and r['start']==480]
     z=int(q['first']);hit=x==z and x>=0 and y>=0 and x!=y
     hits+=hit
     d.update(A=x,B=y,first=z,hit=hit,aba_up=full,onset=int(q['onset']))
   detail.append(d)
  if not k:ref=sum(counts)
  g=dict(arm=a,k=k,healthy=awake,storm=storm,writes=writes,gain=sum(counts),ratio=sum(counts)/ref,recall=hits)
  for sub in ['life','prefix','end','all']:
   vals=[r['delay'] for r in events if r['arm']==a and r[sub]]
   g[sub+'_n']=len(vals);g[sub+'_late']=sum(v>200 for v in vals);g[sub+'_max']=max(vals,default=None)
  g['eligible']=bool(k and hits==8 and .9<=g['ratio']<=1.1 and not (g['end_late'] or g['prefix_late'] or awake or storm or writes))
  stats.append(g)
 choose=min(((abs(g['gain']-ref),g['k']) for g in stats if g['eligible']),default=(None,None))[1]
 return dict(selected=choose,stats=stats),detail,events
if __name__=='__main__':
 r,d,e=calculate()
 save('dev_detail',d);save('dev_repairs',e);save('dev_groups',r['stats'])
 (R/'decision.json').write_text(json.dumps(r,indent=2))
