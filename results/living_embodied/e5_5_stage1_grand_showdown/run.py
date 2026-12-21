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
tests+=['transfer']
folder='../e3_scale500k_multimorph/raw/'
ref='../e5_1_2a_multislot_and_readout/raw/J18r1.npz'
def check(name='locked'):
 subprocess.run(['sha256sum','--quiet','-c',name+'.sha256'],check=True)
@lru_cache(None)
def lib(n,j=18):
 assert j==18
 if n==12:
  check('frozen')
  paths=transfer()[:2]
 else:paths=[folder+x for x in (['quad.xml','net.bin'] if n==8 else ['crawler.xml','crawler.bin'])]
 m=ct.CDLL('./stage.so')
 assert getattr(m,'init'+str(n))(*(str(p).encode() for p in paths))==0
 m.batch=getattr(m,'batch'+str(n))
 m.train=getattr(m,'train'+str(n))
 m.batch.argtypes=[ct.c_char_p]+[ct.c_int]*6+[ct.c_void_p]*4
 return m
def transfer():
 check('frozen')
 import json
 a=json.loads(Path('results/transfer.json').read_text())
 return a['xml'],a['bin'],a['mask']
def evaluate(first,count,test,arm,dna=anchor):
 assert (first,count) in ((3001,8),(4101,32),(4101,1))
 if first!=3001:check('frozen')
 else:assert test!='transfer'
 g=np.load(dna)['dna'].astype('d')
 n={'crawler':6,'transfer':12}.get(test,8)
 tmp=Path('.batch')
 args=(g,*weather(first,count,n,25500 if test=='aba' else 16500))
 assert lib(n).batch(bytes(tmp),first,count,tests.index(test),arm,0,transfer()[2] if n==12 else 0,*(x.ctypes.data for x in args))==28
 lines=tmp.read_text().splitlines()
 tmp.unlink()
 return [r for r in lines if not r.startswith('@')],[r[2:] for r in lines if r.startswith('@')]
def suite(first,count,arms,name):
 rows=[];tm=[]
 for arm,mode,dna in arms:
  for test in (tests if first!=3001 else tests[:-1]):
   print(time.ctime(),name,arm,test,flush=True)
   a,b=evaluate(first,count,test,mode,dna)
   for ls,out in [(a,rows),(b,tm)]:
    for s in ls:
     r=s.split(',');r[2]=arm;out.append(','.join(r))
 for key,h,rr in [(name,header,rows),(name+'_timing',times,tm)]:
  with open('results/'+key+'.csv','x') as f:f.write(h+'\n'+'\n'.join(rr)+'\n')
