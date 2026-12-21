import ctypes as ct, csv, sys, time, hashlib, subprocess
from pathlib import Path
import numpy as np
from functools import lru_cache

tests=['aba','front','rear','gain','crawler']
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
import json,tempfile,os
header+=',end_up,unchanged,silent_max'
orig='J18r1-Orig'
fast='J18r1-FastDrop'
dev={orig:(1,0),**{f'k{k}':(2,k) for k in (3,4,6,8)}}
hexbase='../e2_formal_three_arenas/raw/'
def arms():
 check('frozen');check('correction')
 assert json.loads(Path('results/decision.json').read_text())['selected'] is None
 k=3
 assert k in (3,4,6,8) and f'k_down = {k}\n' in Path('LOCK.md').read_text()
 return {fast:(2,k),orig:(1,0),'E3':(0,0),'Explore-Frozen':(3,k),'Frozen-Base':(4,0)}
@lru_cache(None)
def lib(n):
 if n==12: paths=[hexbase+'hex12.'+s for s in ('xml','bin')]
 else:paths=[folder+x for x in (['quad.xml','net.bin'] if n==8 else ['crawler.xml','crawler.bin'])]
 m=ct.CDLL('./corrected.so')
 assert getattr(m,'init'+str(n))(*(str(p).encode() for p in paths))==0
 m.batch=getattr(m,'batch'+str(n))
 m.batch.argtypes=[ct.c_char_p]+[ct.c_int]*6+[ct.c_void_p]*4
 return m
def evaluate(first,count,test,name):
 if 3001<=first and first+count<=3009:
  assert test in tests[:-1]
  mode,k=dev[name]
 else:
  assert 5101<=first and first+count<=5133
  mode,k=arms()[name]
 n={'crawler':6,'transfer':12}.get(test,8)
 mask=0
 if n==12:
  mask=sum(1<<j for j in json.loads(Path(hexbase+'masks.json').read_text())['hex12'])
  assert mask==170
 g=np.load(anchor if mode==0 else ref)['dna'].astype('d')
 assert g.shape==(52,) and np.isfinite(g).all()
 args=(g,*weather(first,count,n,25500 if test=='aba' else 16500))
 with tempfile.TemporaryDirectory(dir='.') as d:
  tmp=Path(d)/'batch'
  assert lib(n).batch(bytes(tmp),first,count,tests.index(test),mode,k,mask,*(x.ctypes.data for x in args))==28
  lines=tmp.read_text().splitlines()
 rows=[];tm=[]
 for line in lines:
  r=line.removeprefix('@,').split(',')
  assert int(r[2])==mode
  r[2]=name
  (tm if line.startswith('@') else rows).append(','.join(r))
 return rows,tm
def suite(formal=False):
 for f in ['dev_sources','inputs']:check(f)
 name,first,count,objs=('exam',5101,32,arms()) if formal else ('dev',3001,8,dev)
 with open('results/'+name+'.csv','x') as out,open('results/'+name+'_timing.csv','x') as tm:
  print(header,file=out);print(times,file=tm)
  for arm in objs:
   for test in (tests if formal else tests[:-1]):
    print(time.ctime(),arm,test,flush=True)
    for data,f in zip(evaluate(first,count,test,arm),(out,tm)):
     print(*data,sep='\n',file=f,flush=True)
if __name__=='__main__':
 assert __debug__ and sys.argv[1]=='exam'
 suite(sys.argv[1]=='exam')
