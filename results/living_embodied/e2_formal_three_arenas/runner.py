import isolation
import os,sys,ctypes as c,hashlib,json,subprocess
from pathlib import Path
import numpy as np
from prepare import frozen
from prior import decode
from concurrent.futures import ThreadPoolExecutor
T=16500
DEV=range(101,105)
FORMAL=range(601,617)
E,X,F,R,H='EvoDNA','Explore-Frozen','Frozen-Base','RandomDNA','L1e-HandRef'
arms={'front':[E,X,F,R,H],'rear':[E,X,F],'hex12':[E,X,F]}
def checkseal():
 subprocess.run(['sha256sum','--quiet','-c','raw/preformal.sha256'],check=True)
def bits(js):return sum(1<<j for j in js)
def ptr(a):return c.c_void_p(a.ctypes.data)
libs={}
def init():
 frozen()
 for n,name in [(8,'quad'),(12,'hex12')]:
  lib=libs[n]=c.CDLL('./'+name+'.so')
  lib.init(('raw/'+name+'.xml').encode(),('raw/'+name+'.bin').encode())
def weather(s,n):
 assert s in DEV or (s in FORMAL and Path('raw/preformal.sha256').exists() and Path('LOCK.md').exists())
 d=3*n+14
 r=np.random.default_rng(20000+s)
 wx=np.empty((T,d+3))
 wx[:,:d]=r.normal(size=(T,d))*.0005
 wx[:,d:]=r.normal(size=(T,3))*.2
 wx[1500:3000]*=10
 a,l=np.random.default_rng(s).uniform([-np.pi,.6],[np.pi,1],(2048,2)).T
 g=np.column_stack((l*np.cos(a),l*np.sin(a)))
 z=np.random.default_rng(50000+s).standard_normal((T,n,18),dtype='f')
 return wx,g,z
def life(n,mask,s,arm,poison=0,stim=None):
 wx,g,z=weather(s,n)
 dna=frozen() if arm!=R else decode(np.random.default_rng(80000+s).normal(0,.36,52))
 a=np.empty((T,21+3*n))
 gene=dna.astype('d')
 libs[n].life({E:0,X:1,F:2,R:0}[arm],mask,ptr(gene),ptr(wx),ptr(g),ptr(z),ptr(a),poison,None if stim is None else ptr(stim))
 assert np.isfinite(a).all()
 return a
def compact(a,n):
 assert np.isfinite(a).all()
 state=a[:,8+n:].astype('<d').tobytes()
 return dict(v=a[:,0],up=a[:,1].astype('f'),gate=a[:,2].astype('f'),update=a[:,3].astype('u1'),diff=a[:,4].astype('u1'),hit=a[:,5].astype('u1'),ms=a[:,6].astype('f'),pen=a[:,7].max(),u=a[:,8:8+n].copy(),state=np.array(hashlib.sha256(state).hexdigest()))
def save(path,a,n):
 q=compact(a,n)
 if np.array_equal(q['u'],q['u'].astype('f')):q['u']=q['u'].astype('f')
 with open(path,'xb') as f:np.savez_compressed(f,**q)
def devrow(job):
 js,s,arm=job
 a=life(12,bits(js),s,arm)
 h=a[:1500];hurt=a[3000:15000];rec=a[15000:]
 return dict(knees=js,seed=s,arm=arm,healthy=h[:,0].mean()*1000,healthy_up=h[:,1].min(),healthy_pen=h[:,7].max(),max_pen=a[:,7].max(),injured=hurt[:,0].mean()*1000,first_s=hurt[:50,0].mean()*1000,min_up=a[:,1].min(),update=h[:,3].sum(),diff=h[:,4].sum(),storm=a[1500:3000,2].astype(bool).sum().item(),back_ms=int(max(np.flatnonzero(rec[:,2])+1,default=0)*20),silent_diff=a[a[:,2]==0,4].sum())
def cal():
 assert not Path('LOCK.md').exists()
 options=[[1,3,5,7],[5,7,9,11],[1,3,9,11],[1,3,5,7,9,11]]
 jobs=[(js,s,F) for js in options for s in DEV]
 with ThreadPoolExecutor(16) as p:rows=list(p.map(devrow,jobs))
 Path('raw/cal.json').write_text(json.dumps(rows,indent=2))
 for js in options:
  sub=[r for r in rows if r['knees']==js]
  print(js,{k:round(np.mean([r[k] for r in sub]),3) for k in sub[0] if k not in ('arm','knees')},'max',max(r['max_pen'] for r in sub),flush=True)
def dev(js):
 assert not Path('LOCK.md').exists()
 with ThreadPoolExecutor(4) as p:rows=list(p.map(devrow,[(js,s,E) for s in DEV]))
 Path('raw/dev.json').write_text(json.dumps(rows,indent=2));print(rows)
def jobs():
 cfg=json.loads(Path('raw/masks.json').read_text())
 return [(a,b,s,12 if a=='hex12' else 8,bits(cfg[a])) for a in arms for b in arms[a] for s in FORMAL]
def file(a,b,s):return f'raw/lives/{a}_{b}_{s}.npz'
def run(job):
 a,b,s,n,mask=job
 save(file(a,b,s),life(n,mask,s,b),n)
 return job
if __name__=='__main__':
 init()
 if sys.argv[1]=='cal':cal()
 if sys.argv[1]=='dev':dev(list(map(int,sys.argv[2:])))
 if sys.argv[1]=='formal':
  checkseal();Path('raw/lives').mkdir()
  with ThreadPoolExecutor(16) as p:
   for i,j in enumerate(p.map(run,[j for j in jobs() if j[1]!=H])):
    if i%16==15:print(i+1,j,flush=True)
  subprocess.run([sys.executable,'-B','hand.py','formal'],check=True)
