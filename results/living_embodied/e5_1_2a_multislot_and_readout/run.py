import ctypes as ct, csv, sys, time, hashlib, subprocess
from pathlib import Path
import numpy as np
from functools import lru_cache

tests=['aba','front','rear','gain','crawler']
arms=['E3','E1c','Explore-Frozen','Frozen-Base']
header='test,seed,arm,gain,mask,start,branch,sum_v,caps,low,sublow,active,writes,diff,silent,last_ms,torque,checks,w_l1,clock'
times='test,seed,arm,gain,n,n_active,all_p99_ms,active_p99_ms'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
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
header+=',first,onset,used,m0,m1,m2,m3'
anchor='../e3_scale500k_multimorph/raw/evo_dna_500k.npz'
@lru_cache(None)
def lib(n,j):
 m=ct.CDLL(f'./stage{n}_{j}.so')
 assert m.init()==0
 m.batch.argtypes=[ct.c_char_p]+[ct.c_int]*5+[ct.c_void_p]*4
 return m
def data(s,count,n,T,j):
 wx,a,z=weather(s,count,n,T)
 if j==20:
  y=np.empty((count,T,n,20),'f')
  y[:,:,:,:18]=z
  for i in range(count):y[i,:,:,18:]=np.random.default_rng(80000+s+i).standard_normal((T,n,2),dtype='f')
  z=y
 return wx,a,z
def check(name='locked'):
 subprocess.run(['sha256sum','--quiet','-c',name+'.sha256'],check=True)
def evaluate(first,count,test,arm,dna=anchor,nofork=False):
 assert (first,count) in [(3001,8),(3101,32),(3201,24),(3101,1),(3201,1)]
 if first!=3001:check()
 if first==3201:check('frozen')
 g=np.load(dna)['dna'].astype('d')
 n=6 if test=='crawler' else 8
 j=len(g)-34
 tmp=Path('.batch')
 args=(g,*data(first,count,n,25500 if test=='aba' else 16500,j))
 assert lib(n,j).batch(bytes(tmp),first,count,tests.index(test),arm,nofork,*(x.ctypes.data for x in args))==28
 lines=tmp.read_text().splitlines()
 tmp.unlink()
 return [r for r in lines if not r.startswith('@')],[r[2:] for r in lines if r.startswith('@')]
def suite(first,count,arms,name):
 rows=[];tm=[]
 for arm,mode,dna in arms:
  for test in tests if mode!=2 else ['aba']:
   print(time.ctime(),name,arm,test,flush=True)
   a,b=evaluate(first,count,test,mode,dna)
   for ls,out in [(a,rows),(b,tm)]:
    for s in ls:
     r=s.split(',');r[2]=arm;out.append(','.join(r))
 for key,h,rr in [(name,header,rows),(name+'_timing',times,tm)]:
  with open('results/'+key+'.csv','x') as f:f.write(h+'\n'+'\n'.join(rr)+'\n')
if __name__=='__main__':
 if sys.argv[1]=='cal':suite(3001,8,[('Memory',1,anchor)],sys.argv[2])
 if sys.argv[1]=='part1':suite(3101,32,[('E3',0,anchor),('Memory',1,anchor),('Single',2,anchor)],'part1')
 if sys.argv[1]=='part2':suite(3201,24,[(f'J{j}r{r}',1,f'raw/J{j}r{r}.npz') for j in [18,20] for r in [1,2]],'part2')
