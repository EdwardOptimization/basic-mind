import ctypes as ct,csv,sys,os,tempfile,subprocess,json
from pathlib import Path
from functools import lru_cache
import numpy as np
tests=['front','rear','gain','crawler']
arms=["E3","J18r1","F2-CerebBG","F2-MyopicJ","F2-ScalarTD","F2-ShuffledJ","Explore-Frozen","Frozen-Base"]
keys='test,seed,arm,profile,H,'
headers={'':keys+'start,branch,mask,sum_v,caps,low,sublow,end_up,active,writes,changes,diff,silent_max,last_ms,torque,checks,used,opened,evidence,fast,fits,pulses,shortest,normerr,last_open,reopen,restart,candidates,stream',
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
import gzip
def params(k):
 return dict(zip(('amp','gamma','lam','lr','wr','eta'),[ab[(k&i).bit_count()%2] for i,ab in zip([1,2,4,3,5,6],[(.64,.88),(.95,.98),(.75,.95),(.002,.008),(0,.25),(.00012,.00048)])]))
def extra(first,count,n,phase):
 perms=[];aux=[]
 for seed in range(first,first+count):
  rng=np.random.default_rng(90000+seed)
  while np.any((q:=rng.permutation(n))==np.arange(n)):pass
  perms.append(q)
  v=np.random.default_rng(180000+10000*phase+seed).normal(size=(3,32,n))
  aux.append(v/np.linalg.norm(v,axis=-1,keepdims=True))
 return np.array(perms,'i'),np.array(aux,'d')
@lru_cache(None)
def lib(n):
 m=ct.CDLL('./stage.so')
 paths=[folder+x for x in (['quad.xml','net.bin'] if n==8 else ['crawler.xml','crawler.bin'])]
 assert getattr(m,'init'+str(n))(*(p.encode() for p in paths))==0
 m.batch=getattr(m,'batch'+str(n))
 m.batch.argtypes=[ct.c_char_p]+[ct.c_int]*7+[ct.c_void_p]*6
 return m
types={'':'blocks','@':'timing','!':'state','+':'branches','$':'steps'}
def head(n,phase):
 s=4+2*n
 def fields(**spec):return ','.join(k+str(i) for k,num in spec.items() for i in range(num))
 return {**headers,'$':keys+'tick,pred,v,gate,updated','!':keys+'time,slot,gate,'+fields(perm=n,x=s+2,grad=s,J=s*n,W=24*(s+2),b=24,o=24,bias=1),
 '+':keys+'time,index,sign,torque,checks,'+fields(eps=n,ds=s,v=2 if phase==0 else 25)}
def evaluate(test,phase,arm=2,first=3001,count=8):
 assert __debug__
 check('code');check('inputs')
 if phase==2:
  check('frozen')
  assert json.loads(Path("results/summary.json").read_text())['pass'] and 7101<=first and first+count<=7133
 else:assert 3001<=first and first+count<=3009 and phase in (0,1) and test in (1,3) and arm==2
 if phase:check('selected')
 profile=json.loads(Path("results/selected.json").read_text())["profile"] if phase else 0
 n=6 if test==3 else 8
 g=np.load(ref if arm else folder+'evo_dna_500k.npz')['dna'].astype('d')
 assert g.shape==(52,) and np.isfinite(g).all()
 args=(g,*weather(first,count,n,16500),*extra(first,count,n,phase))
 with tempfile.TemporaryDirectory(dir='tmp') as d:
  tmp=Path(d)/'data'
  assert lib(n).batch(bytes(tmp),count,test,arm,profile,1,phase,first,*(x.ctypes.data for x in args))==28
  with tmp.open() as stream:
   for line in stream:
    yield (line[0],line[2:]) if line[1]==',' else ('',line)
def filename(phase,test,t):
 return 'results/'+['cal','gate','exam'][phase]+'_'+tests[test]+'_'+types[t]+'.csv'+('.gz' if t=='$' and not phase else '')
def group(phase,test):
 files={};hs=head(6 if test==3 else 8,phase)
 try:
  for arm in (range(8) if phase==2 else [2]):
   print(phase,tests[test],arms[arm],flush=True)
   for t,line in evaluate(test,phase,arm,*((7101,32) if phase==2 else (3001,8))):
    if t not in files:
     name=filename(phase,test,t)
     files[t]=gzip.open(name,'xt',compresslevel=2) if name.endswith('gz') else open(name,'x')
     print(hs[t],file=files[t])
    assert line.count(',')==hs[t].count(','),(line,hs[t])
    files[t].write(line)
 finally:
  for f in files.values():f.close()
if __name__=='__main__':
 phase=['cal','gate','exam'].index(sys.argv[1])
 for t in (range(4) if phase==2 else (1,3)):group(phase,t)
