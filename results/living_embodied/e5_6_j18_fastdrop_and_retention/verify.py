"""Run with the project venv and -B from here. No writes except --record."""
import os,sys,json,csv,math,hashlib
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
os.environ.update(TMPDIR=os.getcwd(),OMP_NUM_THREADS='28',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLCONFIGDIR=os.getcwd()+'/.mpl',XDG_CACHE_HOME=os.getcwd()+'/.cache')
sys.dont_write_bytecode=True
if not __debug__:raise RuntimeError('Assertions must be enabled')
from collections import defaultdict
from statistics import mean
def manifest(p):
 for l in Path(p).read_text().splitlines():
  h,f=l.split('  ',1)
  assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f
record=sys.argv[1:]==['--record']
if not record:manifest('checksums.sha256')
for h in ('inputs','references','runtime','dev_sources','frozen','first_pass/raw','correction','formal_raw'):manifest(h+'.sha256')
import numpy as np
from scipy.stats import binomtest
import evaluate as e, analyze, calibrate, supplements
R=Path('results')
def rows(f):
 with open(f) as fp:return list(csv.DictReader(fp))
def independent():
 # Re-derive the primary endpoints, masks, repair risk sets and fork counts from the raw CSV.
 summary=json.loads((R/'summary.json').read_text())
 assert summary['dev_pass']==False and summary['diagnostic_k']==3
 dev,detail,events=calibrate.calculate()
 assert dev==summary['dev'] and dev['selected'] is None and not any(x['eligible'] for x in dev['stats'])
 assert [x.replace(',k6,',',k8,') for x in (R/'dev.csv').read_text().splitlines() if ',k6,' in x]==[x for x in (R/'dev.csv').read_text().splitlines() if ',k8,' in x]
 assert np.load(e.ref)['dna'].nbytes==208
 cfg=list(e.arms());assert cfg==['J18r1-FastDrop','J18r1-Orig','E3','Explore-Frozen','Frozen-Base']
 tnames=['aba','front','rear','gain','crawler','transfer']
 prior=rows('first_pass/exam.csv');raw=rows(R/'exam.csv')
 assert len(prior)==len(raw)==16000
 for p in Path('native').glob('*'):
  s=p.read_text()
  assert (Path('corrected')/p.name).read_text()==s.replace('mix[(first+s-1) % 8]','mix[(first+s-(first>=5101 ? 5101 : 3001)) % 8]')
 diff=set();data=defaultdict(dict);checks=unchanged=0
 def key(r):return r['arm'],r['test'],int(r['seed'])
 for r,o in zip(raw,prior):
  a,t,s=key(r);u=int(r['start']);b=r['branch']
  assert key(o)==key(r) and (r['branch'],r['start'])==(o['branch'],o['start'])
  if r!=o:diff.add(key(r))
  assert (b,u) not in data[key(r)]
  data[key(r)][b,u]=r
  mask={'front':10,'rear':160,'gain':0,'crawler':(10,2,40,32,10,8,40,32)[(s-5101)%8],'transfer':170,'aba':10 if u<=240 or u>=480 else 160}[t]
  if b=='live' and (u<60 or (u in (240,450) if t=='aba' else u==300)):mask=0
  assert int(r['mask'])==mask and int(r['gain'])==2*(t=='gain')
  assert int(r['checks'])==6000*mask.bit_count()
  assert float(r['torque'])==float(r['silent_max'])==int(r['silent'])==0
  assert float(r['clock'])<1e-6 and math.isfinite(float(r['sum_v']))
  n=int(r['active'])
  assert n==sum(int(r[f'm{i}']) for i in range(4)) and 0<=n<=1500
  assert int(r['unchanged'])==6000-(0 if b!='live' else 1500 if a=='E3' else n)
  assert int(r['writes'])==(n if b=='live' and a in cfg[:3] else 0)
  if b=='Z' or a in cfg[3:]:assert float(r['w_l1'])==0
  checks+=int(r['checks']);unchanged+=int(r['unchanged'])
 assert diff=={(a,'crawler',s) for a in cfg for s in range(5102,5133,4)}
 assert len(data)==960
 timing={key(x):x for x in rows(R/'exam_timing.csv')}
 assert len(timing)==960
 def valid(q):return float(q['sum_v'])>=60 and int(q['caps'])>=1 and float(q['low'])>0
 bits={};safety=defaultdict(list);ff={};speeds={};recall={}
 for k,v in data.items():
  a,t,s=k;aba=t=='aba';knee=t in ('front','rear')
  live=[v['live',i] for i in range(0,510 if aba else 330,30)]
  dmg=[r for r in live[2:] if int(r['mask']) or (t=='gain' and int(r['start'])<300)]
  tm=timing[k];assert int(tm['n'])==1500*len(dmg) and int(tm['n_active'])==sum(int(r['active']) for r in dmg)
  assert (float(tm['active_p99_ms'])>0)==(int(tm['n_active'])>0)
  up=lambda rr:all(float(x['low'])>0 for x in rr)
  mother=up(live)
  probe=v['P',480 if aba else 270];z=v['Z',480 if aba else 270]
  bits[k,'P_ok']=int(mother and valid(probe))
  speeds[k]=(float(probe['sum_v'])/1.5,(float(probe['sum_v'])-float(z['sum_v']))/1.5)
  if a in cfg[3:]:assert probe['sum_v']==z['sum_v']
  if aba:
   def slot(rr):
    votes=[sum(int(r['m'+str(i)]) for r in rr) for i in range(4)]
    return np.argmax(votes) if any(votes) else -1
   x,y=slot(live[2:8]),slot(live[9:15])
   recall[k]=int(mother and x==int(probe['first']) and x>=0 and y>=0 and x!=y)
  for i in ([8,15] if aba else [10]):
   q=live[i]
   for scope,inside in [('all',True),('life',mother),('prefix',up(live[:i+1])),('end',float(q['end_up'])>0)]:
    if inside:safety[a,t,scope].append(int(q['last_ms']))
  if knee:
   hit=[valid(v['P',i]) for i in [90,120,150,210,270]]
   bits[k,'stable']=int(mother and any(hit[i-1] and hit[i] for i in range(1,5)))
   if a in (e.fast,'E3'):
    assert v['P',210]['sum_v']==v['hold',210]['sum_v']
    assert v['P',210]['w_l1']==v['hold',240]['w_l1']==v['P_hold',270]['w_l1']
    cont=up(live[:9]);hold=up(live[:7]+[v['hold',210],v['hold',240]])
    ff[k]=[int(up(live[:7]) and hit[3]),int(cont and hit[4]),int(hold and valid(v['P_hold',270])),int(cont and valid(v['Cont_w150',270])),int(hold and valid(v['Hold_w210',270]))]
 for row in rows(R/'forks.csv'):
  assert ff[key(row)]==[int(row[i]) for i in ('at150','cont_ok','hold_ok','cw150_ok','hw210_ok')]
 assert len(ff)==len(rows(R/'forks.csv'))==128
 for g in summary['groups']:
  a,t=g['arm'],g['test'];ks=[(a,t,s) for s in range(5101,5133)]
  assert sum(bits[k,'P_ok'] for k in ks)==g['success']
  assert max(float(timing[k]['active_p99_ms']) for k in ks)==g['p99']
  if t=='aba':assert sum(recall[k] for k in ks)==g['recall_up']
  for i,n in enumerate(('speed','PZ')):assert abs(mean(speeds[k][i] for k in ks)-g[n])<1e-9
 for g in summary['safety']:
  a,t,h=g['arm'],g['test'],g['scope']
  if t in ('aba1','aba2') or h=='window':continue
  vals=safety[a,t,h] if t!='all' else sum([safety[a,x,h] for x in tnames],[])
  assert (len(vals),sum(i>200 for i in vals),max(vals,default=None))==(g['n'],g['late'],g['maximum'])
 for a in cfg:
  scores=[sum(bits[(a,t,s),'P_ok'] for t in tnames[1:5]) for s in range(5101,5133)]
  assert (sum(scores),scores.count(4))==(summary['totals'][a]['total4'],summary['totals'][a]['all4'])
 probs=[]
 for r in summary['primary']:
  t,m,c=r['test'],r['metric'],r['control']
  vals=[bits[(e.fast,t,s),m]-bits[(c,t,s),m] for s in range(5101,5133)]
  w,l=vals.count(1),vals.count(-1);assert (w,l)==(r['wins'],r['losses'])
  p=binomtest(w,w+l).pvalue if w+l else 1.
  assert abs(p-r['p'])<1e-12
  probs.append(p)
 assert len(probs)==32
 order=np.argsort(probs)
 adj=np.minimum(1,np.maximum.accumulate(np.sort(probs)*np.arange(32,0,-1)))
 for i,p in zip(order,adj):
  r=summary['primary'][i];assert abs(r['holm']-p)<1e-12 and r['significant']==(p<=.05)
 return dict(lives=len(data),blocks=len(raw),swapped_mask_lives=len(diff),identical_other_lives=len(data)-len(diff),fork_pairs=len(ff),torque_checks=checks,torque_max=0.,unchanged_bank_comparisons=unchanged,silent_max=0.,holm=len(probs),holm_rejections=int(sum(adj<=.05)))
def replay():
 lines=(R/'exam.csv').read_text().splitlines()[1:]
 cases=[(e.fast,'aba',5126),(e.fast,'front',5101),(e.fast,'rear',5102),(e.fast,'gain',5117),(e.fast,'crawler',5102),(e.fast,'transfer',5101),(e.orig,'aba',5101),('E3','rear',5121),('Explore-Frozen','gain',5125),('Frozen-Base','transfer',5101)]
 total=0
 for a,t,s in cases:
  actual,_=e.evaluate(s,1,t,a)
  assert actual==[r for r in lines if r.startswith(f'{t},{s},{a},')]
  total+=len(actual)
 return dict(cases=[list(c) for c in cases],native_blocks_exact=total)
def main():
 result=independent()
 tables,summary=analyze.analyze()
 tables.update(supplements.compute())
 dev,details,events=calibrate.calculate()
 tables.update(dev_groups=dev['stats'],dev_detail=details,dev_repairs=events)
 assert summary==json.loads((R/'summary.json').read_text())
 for name,table in tables.items():
  out=rows(R/(name+'.csv'));assert len(out)==len(table)
  for actual,expected in zip(out,table):
   assert all(actual[k]==('' if v is None else str(v)) for k,v in expected.items())
 result.update(replay())
 total=summary['totals'][e.fast]
 aba=next(g for g in summary['groups'] if g['arm']==e.fast and g['test']=='aba')
 target=dict(reached_historical_count=total['total4']>=78,retained_historical_fraction=aba['both']*14>=13*aba['A1_P_n']>0,zero_timeouts=all(g['late']==0 for g in summary['safety'] if g['arm']==e.fast and g['test']=='all' and g['scope'] in ('life','prefix','end')),hard_safety=total['hard_pass'])
 assert all(r['full150']==r['at150'] and r['full_lost']==r['lost'] for r in tables['forks'])
 assert sum(r['hold_ok'] for r in tables['forks'] if r['arm']==e.fast and r['at150'])==12
 assert sum(r['cont_ok'] for r in tables['forks'] if r['arm']==e.fast and r['at150'])==25
 assert sum(x.stat().st_size for x in Path('.').rglob('*') if x.is_file())<80000000
 import struct,re
 img=Path('figures/e5_6_j18_fastdrop_and_retention.png').read_bytes()
 assert struct.unpack('>II',img[16:24])==(3780,2940)
 for link in re.findall(r'\]\(([^)]+)\)',Path('REPORT.md').read_text()):
  if not record or link!='checksums.sha256':assert Path(link).is_file(),link
 result.update(status='PASS',control_threads=28,targets=target,scientific_pass=all(target.values()),development_pass=bool(dev['selected']),source_crosscheck=json.loads((R/'crosscheck.json').read_text()))
 f=R/'audit.json'
 if record:f.write_text(json.dumps(result,indent=2,allow_nan=False))
 else:assert json.loads(f.read_text())==result
 print(json.dumps(result))
if __name__=='__main__':main()
