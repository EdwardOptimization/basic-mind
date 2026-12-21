"""Cross-check validation summaries directly against the original per-block rows."""
from collections import defaultdict
from pathlib import Path
from statistics import mean
import csv, json, math
def check_raw():
 def rows(name):
  with open('results/'+name+'.csv') as f:return list(csv.DictReader(f))
 def same(a,b):assert math.isclose(float(a),float(b),abs_tol=1e-9,rel_tol=1e-10),(a,b)
 def key(r):return r['arm'],r['test'],int(r['seed'])
 raw=defaultdict(dict)
 for x in rows('validation'):raw[key(x)][x['branch'],int(x['start'])]=x
 tm={key(x):x for x in rows('validation_timing')}
 probes={(key(x),int(x['elapsed'])):x for x in rows('probes')}
 assert len(probes)==2880 and len(tm)==960
 cases={key(x):x for x in rows('individual')}
 assert len(cases)==960
 pre={key(x):x for x in rows('exposure210')}
 assert len(pre)==576
 summary=json.load(open('results/summary.json'))
 for k,z in raw.items():
  c=cases[k];dam=[z['live',j] for j in range(60,330 if k[1]=='crawler' else 300,30)]
  assert sum(int(y['active']) for y in dam)==int(tm[k]['n_active'])==int(c['active'])
  assert int(tm[k]['n'])==1500*len(dam)
  assert 0<=float(c['p99'])==float(tm[k]['active_p99_ms'])
  assert 0<=float(c['all99'])==float(tm[k]['all_p99_ms'])
  same(c['P'],float(z['P',270]['sum_v'])/1.5)
  same(c['Z'],float(z['Z',270]['sum_v'])/1.5)
  for (branch,t),y in z.items():
   if branch=='P':
    f=probes[k,t-60];same(f['speed'],float(y['sum_v'])/1.5)
    assert int(f['success'])==int(int(c['up'])==1 and float(y['low'])>0 and float(y['sum_v'])>=60 and int(y['caps'])>0)
  if k in pre:
   f=pre[k]
   assert int(f['ticks'])==sum(int(y['active']) for y in dam[:7])
   for field in ('pairs','captures','returns','stops'):
    assert int(f[field])==int(dam[6][field]) and int(c[field])==int(dam[-1][field])
    counts=[int(y[field]) for y in dam]
    assert sorted(counts)==counts
   if not k[0].startswith('Bout-Full'):
    assert int(c['returns'])==int(c['captures'])==0
    for y in dam:same(float(y['sigma_sum']),float(f['sigma0'])*int(y['active']))
   for field,b in [('early',dam[:2]),('late',dam[5:7])]:
    a=sum(int(y['active']) for y in b)
    if a:same(f[field],sum(float(y['sigma_sum']) for y in b)/a)
    else:assert not f[field]
 for r in summary['safety']:
  ks=[k for k in raw if k[0]==r['arm'] or k[0].startswith(r['arm']+'_r')]
  assert r['n']==len(ks)
  prefix=[raw[k]['live',j] for k in ks for j in [0,30]]
  health=min(mean(float(raw[k]['live',0]['sum_v'])/1.5 for k in ks if k[1]==t) for t in ('front','rear','gain','crawler'))
  ok=health>=450 and all(float(y['low'])>0 and not any(int(y[q]) for q in ['active','writes','diff']) for y in prefix) and all(int(cases[k]['delay'])<=200 and float(cases[k]['p99' if int(cases[k]['active']) else 'all99'])<.2 for k in ks)
  assert ok==r['pass']
  if 'graduate' in r:
   assert r['graduate']==(ok and all(y['PZ']>0 and y['success']>=15 for y in summary['groups'] if y['arm']==r['arm']) and all(y['T150']>=15 for y in summary['curves'] if y['arm']==r['arm']))
 return dict(time_rows=len(tm),probe_P=len(probes),pre210=len(pre),safety_rows=len(summary['safety']))
if __name__=='__main__':print(check_raw())
