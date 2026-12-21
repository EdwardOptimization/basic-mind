import ctypes as ct,csv,sys,os,tempfile,subprocess,json
from pathlib import Path
from functools import lru_cache
import numpy as np
tests=['front','rear','gain','crawler']
arms=['E3','J18r1','VectorJ','VectorJ+Inv','ScalarMatched','ShuffledJ','Explore-Frozen','Frozen-Base']
keys='test,seed,arm,profile,H,'
headers={'':keys+'start,branch,mask,sum_v,caps,low,sublow,end_up,active,writes,changes,diff,silent_max,last_ms,torque,checks,used,opened,evidence,fast,residual,signal,raw,corrected,fits,pulses,shortest,normerr,last_open,reopen,restart,candidates,stream',
 '@':keys+'n_active,p99_ms'}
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
def extra(first,count,n):
 d=3*n+14
 perms=[];aux=[]
 for seed in range(first,first+count):
  rng=np.random.default_rng(90000+seed)
  while np.any((q:=rng.permutation(n))==np.arange(n)):pass
  perms.append(q);data=[]
  for _ in range(3):
   v=rng.normal(size=(16,n));v/=np.linalg.norm(v,axis=1,keepdims=True)
   data.extend(np.c_[v,rng.uniform(-np.pi,np.pi,16)].ravel())
   w=rng.normal(size=(24,14,d+3));w[:,:,:d]*=.0005;w[:,:,d:]*=.2
   data.extend(w.ravel())
  aux.append(data)
 return np.array(perms,'i'),np.array(aux,'d')
@lru_cache(None)
def lib(n):
 m=ct.CDLL('./stage.so')
 paths=[folder+x for x in (['quad.xml','net.bin'] if n==8 else ['crawler.xml','crawler.bin'])]
 assert getattr(m,'init'+str(n))(*(p.encode() for p in paths))==0
 m.batch=getattr(m,'batch'+str(n))
 m.batch.argtypes=[ct.c_char_p]+[ct.c_int]*7+[ct.c_void_p]*6
 return m
def evaluate(test,arm,profile,width,phase,first=3001,count=8):
 assert __debug__
 if phase==2:
  check('frozen')
  sel=json.loads(Path("results/decision.json").read_text())["selected"]
  assert (profile,width)==(sel["profile"],sel["H"])
  assert 6101<=first and first+count<=6133 and json.loads(Path('results/decision.json').read_text())['pass']
 else:assert 3001<=first and first+count<=3009 and phase in (0,1)
 n=6 if test==3 else 8
 g=np.load(ref if arm else folder+'evo_dna_500k.npz')['dna'].astype('d')
 assert g.shape==(52,) and np.isfinite(g).all()
 args=(g,*weather(first,count,n,16500),*extra(first,count,n))
 with tempfile.TemporaryDirectory(dir='tmp') as d:
  tmp=Path(d)/'data'
  assert lib(n).batch(bytes(tmp),count,test,arm,profile,width,phase,first,*(x.ctypes.data for x in args))==28
  return tmp.read_text().splitlines()
def group(name,jobs):
 check('initial');check('inputs')
 files={}
 try:
  for job in jobs:
   print(name,job,flush=True)
   for line in evaluate(*job):
    typ=line[0] if line[1]==',' else ''
    if typ not in files:
     files[typ]=open('results/'+name+{'':'','@':'_timing','!':'_state','+':'_branches','~':'_null'}[typ]+'.csv','x')
     print(headers[typ],file=files[typ])
    r=line[2:] if typ else line
    assert len(r.split(','))==len(headers[typ].split(',')),(r,headers[typ])
    print(r,file=files[typ])
 finally:
  for f in files.values():f.close()
def cols(tag,n):return ','.join(tag+str(i) for i in range(n))
headers.update({'!':keys+'time,slot,ctx,gate,cos,sin,'+cols('w',24)+','+cols('perm',8),
 '+':keys+'time,index,theta,'+cols('v',8)+',px,py,pa,mx,my,ma,torque,checks',
 '~':keys+'time,index,x,y,yaw,torque,checks'})
if __name__=='__main__':
 check('aligned')
 for tag,p in [('dev',0),('cal',4)]:
  for t in [2,1,3,0]:
   group(tag+str(t),[(t,2,p,0,1)])
