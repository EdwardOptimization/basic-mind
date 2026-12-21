import os
from pathlib import Path
import numpy as np,ctypes as ct,json,csv,hashlib,time,sys,subprocess
lib=ct.CDLL('./engine.so')
assert lib.setup()==0
exec(Path('decode.inc').read_text())
fields='healthy_v healthy_awake healthy_diff storm_awake return_ms silent_diff pure pure_caps late early fall torque min_up captures active p99_ms pure_active damage_v nonfinite clock_error all_silent_diff prefix_falls pre healthy_writes Z Z_caps Z_fall_ticks pure_writes'.split()
dims={'A':52,'Atau':52,'B':80,'C':144,'C_iso':144}
kinds={'B':1,'C':2,'C_iso':3}
groups=['front','mixed','crawler']
masks=[[10],[2,8,32,128,130,40],[10,2,40,32,10,8,40,32]]
slots=[1,5,10,14,19,23,28,32]
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(path,rows):
 path=Path(path)
 with open('tmp/file','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 os.replace('tmp/file',path)
def dump(path,x):
 Path('tmp/j').write_text(json.dumps(x,indent=2,allow_nan=False,default=lambda y:y.item())+'\n')
 os.replace('tmp/j',path)
def archive(p,**kwargs):
 np.savez('tmp/step.npz',**kwargs);os.replace('tmp/step.npz',p)
def scenario(seed,k,i):return (seed,k,masks[k][i%len(masks[k])])
def train(rep,g):
 i=g-1
 # Shuffle each consecutive block of 16, use four distinct draws per generation
 start=31001+128*rep+16*(i//4)
 s=np.random.default_rng(440000+rep*100+i//4).permutation(16).reshape(4,4)[i%4]+start
 return [scenario(int(seed),k,i+rep) for seed,k in zip(s,[0,0,1,2])]
def finals():
 return [scenario(32001+i,k,i//4) for i,k in enumerate([0,0,1,2]*4)]
def dev(start,n):
 return [scenario(start+i,k,i) for k in range(3) for i in range(n)]
def weather(sc):
 S=len(sc)
 wx=np.zeros((S,16500*41));goals=np.empty((S,2048,2));noise=np.zeros((S,16500*144),'f')
 cfg=np.zeros((S,2),'i')
 for i,(s,k,m) in enumerate(sc):
  assert (31001<=s<=31384 or 32001<=s<=32016 or 2101<=s<=2124 or 2201<=s<=2216 or s==30001) and m in masks[k]
  n=6 if k==2 else 8
  cfg[i]=[n,m];D=3*n+14
  rng=np.random.default_rng(20000+s)
  w=wx[i,:16500*(D+3)].reshape(16500,D+3)
  w[:,:D]=rng.normal(size=(16500,D))*.0005
  w[:,D:]=rng.normal(size=(16500,3))*.2;w[1500:3000]*=10
  a,l=np.random.default_rng(s).uniform([-np.pi,.6],[np.pi,1],(2048,2)).T
  goals[i]=np.column_stack([l*np.cos(a),l*np.sin(a)])
  noise[i,:16500*n*18]=np.random.default_rng(50000+s).standard_normal(16500*n*18,dtype='f')
 return cfg,wx,goals,noise
def ptr(a):assert a.flags.c_contiguous;return ct.c_void_p(a.ctypes.data)
def run(arm,dna,sc,delay=False,mode=0,fork=False,trace=False,data=None):
 dna=np.atleast_2d(dna);B=len(dna);S=len(sc)
 assert dna.shape==(B,dims.get(arm,52)) and dna.dtype==np.float32
 assert not trace or B*S==1
 assert not fork or all(k==0 for s,k,m in sc)
 pad=np.zeros((B,144),'d');pad[:,:dna.shape[1]]=dna
 cfg,w,g,z=data or weather(sc)
 out=np.empty((B,S,len(fields)));tr=np.zeros((16500,2*int(cfg[0,0])+16)) if trace else None
 lib.batch(B,S,ptr(cfg),ptr(pad),kinds.get(arm,0),int(delay),mode,ptr(w),ptr(g),ptr(z),ptr(out),ptr(tr) if trace else None,int(fork))
 assert np.isfinite(out).all() and out[:,:,19].max()<1e-6 and not out[:,:,[11,18,20,27]].any()
 return (out,tr) if trace else out
def center(z):
 d=decode(z[...,:52])
 if z.shape[-1]==52:return d
 h=z[...,52:].astype('f').copy()
 h[...,:16]+=np.where(np.arange(16)%2,-.001,.001).astype('f')
 return np.concatenate([d,h],-1)
def init(a):
 d=dims[a];s=np.full(d,.36,'f');s[52:68]=.36/np.sqrt(4);s[68:]=.36/np.sqrt(8)
 return np.zeros(d,'f'),np.zeros(d,'f'),s
def propose(rep,g,state):
 z,v,s=state
 def block(k,d):return np.random.default_rng(450000+rep*1000+g*10+k).standard_normal((64,d),dtype='f')
 e=np.column_stack([block(0,52),block(1,28),block(2,64)])[:,:len(z)].copy()
 e=np.vstack([e,-e])
 return e,center(z+e*s)
def advance(state,e,order):
 z,v,s=state
 w=np.log(12.5/np.arange(1,13,dtype='f'));w/=w.sum()
 top=e[order[:12]]
 grad=w@top;v=v.copy()
 for sl in [slice(0,52),slice(52,None)]:
  if not len(v[sl]):continue
  v[sl]=.82*v[sl]+.073*grad[sl]/max(1e-8,np.linalg.norm(grad[sl]))
  v[sl]*=.16/max(.16,np.linalg.norm(v[sl]))
 s=s*np.exp(.065*np.clip(w@(top*top-1),-1,1)-.002)
 return np.clip(z+v,-3,3),v,np.clip(s,.06,.6)
def unsafe(a,sc):
 bad=(a[:,:,[1,2,3,5,11,18,20,23,27]]!=0).any(-1)
 quad=np.array([k!=2 for _,k,_ in sc])
 return bad|((a[:,:,10]==0)&quad&(a[:,:,4]>200))|(a[:,:,15]>=.2)
def score(a):
 f=a[:,:,10]>0
 v=np.where(f,np.minimum(0,a[:,:,6]),a[:,:,6])
 return (.4*v.mean(1)+.4*np.median(v,axis=1)+.2*np.quantile(v,.25,axis=1)+
  2*np.where(f,0,a[:,:,7]).mean(1)+.25*np.where(f,0,a[:,:,13]).mean(1))
def rank(a,sc):
 bad=unsafe(a,sc).sum(1);fall=a[:,:,10].sum(1).astype(int)
 scores=np.column_stack([score(a[:,[j for j,s in enumerate(sc) if s[1]==k]]) for k in range(3)])
 fit=scores.mean(1)
 order=np.lexsort((np.arange(len(fit)),-fit,fall,bad))
 return order,bad,fall,fit,scores
def smoke():
 assert lib.invariants()==0
 results=[]
 for k in [0,2]:
  sc=[scenario(30001,k,0)];data=weather(sc)
  for a in ['A','B','C','C_iso','Atau']:
   d=center(init(a)[0])
   r,t=run(a,d,sc,a=='Atau',trace=True,data=data)
   x=np.delete(t,8,axis=1)
   if a=='A':ref=x
   if a!='Atau':assert x.tobytes()==ref.tobytes()
   assert r[0,0,15]<.2
   results.append(dict(arm=a,group=groups[k],pure=r[0,0,6],p99=r[0,0,15],trace=hashlib.sha256(x.tobytes()).hexdigest()))
 assert abs(results[0]['pure']-float(Path('results/benchmark.txt').read_text().splitlines()[0].split()[-1]))<1e-10
 return results
if __name__=='__main__':dump('results/smoke.json',smoke())
