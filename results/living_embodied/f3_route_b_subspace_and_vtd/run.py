from pathlib import Path
import ctypes as ct,csv,subprocess,tempfile,sys,time,json
from functools import lru_cache
import numpy as np
tests=['rear','crawler','front','gain']
arms='F3-00 F3-10 F3-01 F3-11 F3-ShuffledJ E3 Explore-Frozen Frozen-Base'.split()
key='test,seed,arm,profile,'
headers=[key+'start,branch,mask,gain,sum_v,caps,low,sublow,end_up,active,writes,changes,last_ms,diff,silent,torque,checks,energy_error,dead,nd,live,nl,fits,joint_sq,raw_sq,scaled_sq,eff_sq,min_m,max_m,slots,action_hash,'+','.join('m'+str(i) for i in range(8)),key+'n,p99,n_full,p99_full']
folder='../e3_scale500k_multimorph/raw/'
ref='../e5_1_2a_multislot_and_readout/raw/J18r1.npz'
def check(name):subprocess.run(['sha256sum','--quiet','-c',name+'.sha256'],check=True)
def weather(first,count,n,T):
    D=n*3+14
    wx=np.empty((count,T,D+3))
    goals=np.empty((count,2048,2))
    z=np.empty((count,T,n,18),'f')
    for i,s in enumerate(range(first,first+count)):
        gen=np.random.default_rng(20000+s)
        for j,k in ((0,16500),(16500,T)):
            wx[i,j:k,:D]=gen.normal(size=(k-j,D))*.0005
            wx[i,j:k,D:]=gen.normal(size=(k-j,3))*.2
        wx[i,1500:3000]*=10
        a,l=np.random.default_rng(s).uniform([-np.pi,.6],[np.pi,1],(2048,2)).T
        goals[i]=np.column_stack((l*np.cos(a),l*np.sin(a)))
        z[i]=np.random.default_rng(50000+s).standard_normal((T,n,18),dtype=np.float32)
    return wx,goals,z
@lru_cache(None)
def lib(n):
 m=ct.CDLL('./stage.so')
 paths=[folder+x for x in (['quad.xml','net.bin'] if n==8 else ['crawler.xml','crawler.bin'])]
 assert getattr(m,'init'+str(n))(*(p.encode() for p in paths))==0
 m.batch=getattr(m,'batch'+str(n))
 m.batch.argtypes=[ct.c_char_p]+[ct.c_int]*4+[ct.c_void_p]*5
 return m
def evaluate(test,dev=False,first=7101,count=32):
 assert __debug__
 for name in ['inputs','initial','code']:check(name)
 if dev:
  assert test<2
  profile,first,count=-1,3001,8
 else:
  check('frozen')
  profile=json.loads(Path('results/choice.json').read_text())['profile']
  assert 0<=profile<4 and 'profile = '+str(profile)+'\n' in Path('LOCK.md').read_text()
 n=6 if test==1 else 8
 g=np.stack([np.load(path)['dna'] for path in [ref,folder+'evo_dna_500k.npz']])
 assert g.dtype==np.float32 and g.shape==(2,52) and np.isfinite(g).all()
 perms=[]
 for s in range(first,first+count):
  rng=np.random.default_rng(90000+s)
  while np.any((q:=rng.permutation(n))==np.arange(n)):pass
  perms.append(q)
 wx,goals,z=weather(first,count,n,16501)
 args=(g.astype("d"),wx,goals,np.ascontiguousarray(z[:,:16500]),np.array(perms,"i"))
 with tempfile.TemporaryDirectory(dir='tmp') as d:
  tmp=Path(d)/'batch'
  assert lib(n).batch(bytes(tmp),first,count,test,profile,*(x.ctypes.data for x in args))==28
  data=[[],[]]
  for line in tmp.read_text().splitlines():
   i=int(line.startswith('@,'));row=line[2*i:]
   assert row.count(',')==headers[i].count(',')
   data[i].append(row)
  return data
def choose():
 rows=list(csv.DictReader(open('results/dev.csv')))
 scores=[]
 for k in range(4):
  ok=0;ds=[]
  for t in tests[:2]:
   for s in range(3001,3009):
    r=[v for v in rows if (v['profile'],v['test'],v['seed'])==(str(k),t,str(s))]
    assert len(r)==7
    b={v['branch']:v for v in r}
    p,z=[float(b[h]['sum_v'])/1.5 for h in 'PZ']
    ok+=int(p>=40 and int(b['P']['caps'])>=1 and all(float(v['low'])>0 for v in r if v['branch']!='Z'))
    ds.append(p-z)
  scores.append(dict(profile=k,p=(.5,1.5)[k//2],alpha=(.5,1.)[k%2],success=ok,pz=sum(ds)/16))
 winner=max(scores,key=lambda v:(v['success'],v['pz'],-v['profile']))
 return dict(**winner,grid=scores)
if __name__=='__main__':
 stage=sys.argv[1];assert stage in ['dev','exam']
 dev=stage=='dev'
 with open('results/'+stage+'.csv','x') as a,open('results/'+stage+'_timing.csv','x') as b:
  for h,f in zip(headers,[a,b]):print(h,file=f)
  for t in range(2 if dev else 4):
   print(time.ctime(),stage,tests[t],flush=True)
   for rows,f in zip(evaluate(t,dev),[a,b]):print(*rows,sep='\n',file=f,flush=True)
 if dev:
  choice=choose();print(choice)
  Path('results/choice.json').write_text(json.dumps(choice,indent=2))
 print(time.ctime(),'done')
