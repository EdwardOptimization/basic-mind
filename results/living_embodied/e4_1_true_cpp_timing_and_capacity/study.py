from evolve import *
from compact import compact
import shutil
def read(p):
 with open(p) as f:return list(csv.DictReader(f))
def record(a):return json.loads(Path(f'results/{a}_seal.json').read_text())
def repof(a):return record(a)['representative']
def specimen(a,i):
 if a in dims:
  rec=record(a);f=f'raw/{a}_{i}.npz'
  assert digest(f)==rec['sha256'][i]
  return np.load(f)['dna'],rec['delay'],0
 return np.load('raw/'+('E1c' if a=='E1c' else 'E3')+'.npz')['dna'].reshape(52),False,{'Explore-Frozen':1,'Frozen-Base':2}.get(a,0)
def assess(a,reps,start,n):
 sc=dev(start,n)
 tag='main' if start==2101 else 'confirm'
 f=Path(f'results/{tag}_{a}.csv')
 if not f.exists():
  ds,delay,mode=zip(*(specimen(a,i) for i in reps))
  rows=[];d=np.stack(ds)
  for offset in range(0,len(sc),24):
   part=sc[offset:offset+24]
   v=run(a,d,part,delay[0],mode[0])
   for i,arr in zip(reps,v):
    for (s,k,m),r in zip(part,arr):
     rows.append(dict(arm=a,rep=i,group=groups[k],seed=s,mask=m,**dict(zip(fields[:24],r[:24])),pure_writes=r[27]))
  write(f,rows)
 data=read(f)
 assert len(data)==len(reps)*3*n
 if a in dims and tag=='main':
  i=repof(a);fp=Path(f'results/fork_{a}.csv')
  if not fp.exists():
   r=run(a,ds[reps.index(i)] if 'ds' in locals() else specimen(a,i)[0],sc[:n],specimen(a,i)[1],fork=True)[0]
   p=[x for x in data if int(x['rep'])==i and x['group']=='front']
   z=[]
   for x,y in zip(p,r):
    assert all(float(x[k])==y[j] for j,k in enumerate(fields[:24]) if j!=15)
    z.append(dict(arm=a,rep=i,seed=x['seed'],pre=y[22],P=y[6],Z=y[24],diff=y[6]-y[24],
     P_caps=y[7],Z_caps=y[25],fall=y[10],Z_fall_ticks=y[26],torque=y[11]))
   write(fp,z)
 return data
def datafor(data,a,k,i=None):
 rows=sorted((x for x in data if x['arm']==a and x['group']==groups[k] and (i is None or int(x['rep'])==i)),key=lambda x:(int(x['rep']),int(x['seed'])))
 assert rows
 f=lambda name:np.array([float(x[name]) for x in rows])
 p=f('pure');up=f('fall')==0;ok=up&(p>=40)&(f('pure_caps')>=1)
 low=up&(p<10)&(f('pre')>=30)
 hard=(sum(f(key) for key in ['healthy_awake','healthy_diff','storm_awake','all_silent_diff','healthy_writes','pure_writes','torque','nonfinite'])>0)|((k<2)&up&(f('return_ms')>200))|(f('p99_ms')>=.2)
 return p,ok,low,hard,np.where(up,p,np.minimum(p,0)),~up
def safe(data,a):return all(not datafor(data,a,k)[3].any() for k in range(3))
def compare(data,a,b):
 delta=[];count=[]
 for i in range(3):
  x=datafor(data,a,0,i);y=datafor(data,b,0,i)
  count.append(int(x[1].sum()-y[1].sum()));delta.append(float((x[0]-y[0]).mean()))
 others=[float(datafor(data,a,k)[1].mean()-datafor(data,b,k)[1].mean()) for k in (1,2)]
 low=int(datafor(data,a,0)[2].sum()-datafor(data,b,0)[2].sum())
 passed=safe(data,a) and sum(q>=3 for q in count)>=2 and np.median(delta)>=10 and min(others)>=-.1 and low<=0
 return dict(X=a,Y=b,safe=safe(data,a),**{f'dn{i}':count[i] for i in range(3)},**{f'dv{i}':delta[i] for i in range(3)},median=float(np.median(delta)),mixed=others[0],crawler=others[1],low=low,win=bool(passed))
def timing(data):
 q={}
 for a in ['A','Atau']:
  x=datafor(data,a,0)
  q[a]=dict(success=int(x[1].sum()),median=float(np.median(x[0])),safe=safe(data,a))
 x,y=q['Atau'],q['A']
 q['T']='Atau' if x['safe'] and x['success']>=y['success'] and x['median']>=y['median'] else 'A'
 return q
def pin(path,decision):
 if Path(path).exists():assert json.loads(Path(path).read_text())==decision
 else:dump(path,decision)
 print(time.strftime('%T'),decision,flush=True)
def compact_archive(p,**x):
 archive(p,**x)
 if 'order' in x:compact(p)
def phase2():
 import evolve
 evolve.archive=compact_archive
 locked()
 data=[]
 for a in ['A','Atau']:
  assert Path(f'results/{a}_seal.json').exists()
 for a in ['A','Atau']:
  data+=assess(a,[0,1,2],2101,24)
 q=timing(data);pin('results/timing.json',q);t=q['T']
 arms=['A','Atau','B','C']
 for a in ['B','C','C_iso']:
  if a=='C_iso':
   comp=compare(data,'C','B');pin('results/iso_trigger.json',comp)
   if not comp['win']:break
   arms.append(a)
  if not Path(f'results/{a}_seal.json').exists():train_arm(a,t=='Atau')
  data+=assess(a,[0,1,2],2101,24)
 champion='A';path=[]
 for a in arms[1:]:
  b={'Atau':'A','B':t,'C':'B','C_iso':'B'}[a]
  passed=compare(data,a,b)['win'] and compare(data,a,champion)['win']
  path.append([a,b,champion,passed])
  if passed:champion=a
 i=repof(champion)
 shutil.copyfile(f'raw/{champion}_{i}.npz','raw/champion.npz')
 pin('results/decision.json',dict(arms=arms,champion=champion,rep=i,sha256=digest('raw/champion.npz'),steps=path))
 for a in ['E1c','E3','Explore-Frozen','Frozen-Base']:
  data+=assess(a,[-1],2101,24)
 write('results/main.csv',data)
 confirm=[]
 for a in dict.fromkeys([champion,'A','E1c','E3','Explore-Frozen']):
  confirm+=assess(a,[repof(a) if a in dims else -1],2201,16)
 write('results/confirm.csv',confirm)
 write('results/verdicts.csv',[compare(data,a,b) for a in arms for b in arms if a!=b])
 for key in ['curve','final','fork']:
  write(f'results/{key}.csv',[r for a in arms for p in sorted(Path('results').glob(f'{key}_{a}'+('_[012]' if key!='fork' else '')+'.csv')) for r in read(p)])
 locked()
 print('complete',flush=True)
if __name__=='__main__':phase2()
