"""S1.5-B1. Execute with the environment interpreter, -B, in this directory."""
import os, time, ctypes as ct, json, csv, subprocess
from pathlib import Path
import numpy as np
R=Path('results')
F=Path('raw/infant_streamdna.npz')
G=60
def check(name):
    subprocess.run(['sha256sum','--quiet','-c',name+'.sha256'],check=True)
def sign(name,files):
    with open(name+'.sha256','xb') as f:
        subprocess.run(['sha256sum',*files],stdout=f,check=True)
def library(path):
    subprocess.run(['bash','build.sh',path],check=True)
    lib=ct.CDLL(path)
    assert lib.init()==4002000
    lib.evaluate.restype=None
    return lib
def ptr(a):
    assert a.flags.c_contiguous
    return ct.c_void_p(a.ctypes.data)
def streams(start,count):
    assert (start,count) in ((8201,16),(8217,8),(8001,8))
    if start==8001:check('frozen')
    x=np.zeros((count*2,16500,49)); goals=np.empty((count*2,2048,2))
    for i in range(2*count):
        n=8 if i<count else 6
        s=start+i%count
        rng=np.random.default_rng(20000+s)
        d=n*3+14
        x[i,:,:d]=rng.normal(size=(16500,d))*.0005
        x[i,:,d:d+3]=rng.normal(size=(16500,3))*.2
        x[i,1500:3000,:41]*=10
        x[i,:,41:41+n]=np.random.default_rng(40000+s).normal(size=(16500,n))
        a,l=np.random.default_rng(s).uniform([-np.pi,.6],[np.pi,1],(2048,2)).T
        goals[i]=np.stack([l*np.cos(a),l*np.sin(a)],1)
    return x,goals
def run(lib,env,jobs,dna,seconds,detail=False):
    j=np.asarray(jobs,dtype='i',order='C')
    g=np.asarray(dna,dtype='<f4',order='C')
    assert j.shape==(len(j),4) and g.shape==(len(g),G)
    assert (j>=0).all() and (j[:,1]<len(env[0])).all() and (j[:,3]<len(g)).all()
    a=np.zeros((len(j),seconds,24))
    h=np.zeros((len(j),32),'u1'); t=np.zeros(len(j))
    lib.evaluate(len(j),ptr(j),ptr(env[0]),ptr(env[1]),ptr(g),seconds,ptr(a),ptr(h) if detail else None,ptr(t) if detail else None)
    assert np.isfinite(a).all() and not a[:,:,8].any()
    return a,h,t
def components(a):
    read=150 if a.shape[1]==180 else 270
    v=a[:,:,0]*20
    up=np.logical_and.accumulate(a[:,:,2]>0,axis=1)
    H,S,A,P=[v[:,i:j].mean(1) for i,j in ((10,30),(30,60),(60,read),(read,read+30))]
    rec=v[:,300:].mean(1) if read==270 else np.zeros(len(v))
    return np.stack([H,S,A,P,rec,up[:,59],up.mean(1),up[:,-1],up[:,-1]&(P>=40),a[:,:,4].sum(1)],axis=1)
def fitness(c):
    h,s,a,p,r,ok,survive,live,passed,checks=c.T
    return (52*ok+58*survive+80*live+55*passed+
            95*np.tanh(h/115)+48*np.tanh(s/100)+65*np.tanh(a/100)+
            110*np.tanh(p/85)+27*np.tanh(r/100))
def rand_gene():
    return np.random.default_rng(151010).standard_normal(G).astype('f')
class PGPE:
    def __init__(self):
        self.rng=np.random.default_rng(151011)
        self.m=np.zeros(G);self.sd=np.ones(G);self.v=np.zeros(G)
    def ask(self):
        self.z=self.rng.standard_normal((16,G))
        return (self.m+np.concatenate((self.z,-self.z))*self.sd).astype('f')
    def update(self,scores):
        order=np.argsort(scores,kind='stable')
        u=np.empty(32);u[order]=np.linspace(-.5,.5,32)
        grad=((u[:16]-u[16:])[:,None]*self.z/self.sd).mean(0)
        self.v=.82*self.v+.20*grad/(np.linalg.norm(grad)+1e-20)
        self.v*=min(1,.46/(np.linalg.norm(self.v)+1e-20))
        self.m+=self.v
        ds=(((u[:16]+u[16:])*.5)[:,None]*(self.z**2-1)).mean(0)
        self.sd=np.clip(self.sd*np.exp(np.clip(.32*ds-.007,-.065,.065)),.13,1.35)
def train_jobs(gen):
    return [[f,(gen+5*f)%16+16*(f==3),0,k] for k in range(32) for f in range(4)]
def selection(genes,centers,scores,seconds):
    long=np.flatnonzero(np.array(seconds)==330)
    picks=np.unique(np.rint(np.linspace(long[0],long[-1],min(len(long),8))).astype(int))
    cand=[centers[i] for i in picks];tag=[f'mean_{i}' for i in picks]
    for j in np.argsort(-np.array(scores)[long].ravel(),kind='stable'):
        i,k=long[j//32],j%32
        if not any(np.array_equal(genes[i][k],c) for c in cand):
            cand.append(genes[i][k]);tag.append(f'draw_{i}_{k}')
        if len(cand)==len(picks)+4:break
    return np.array(cand,'f'),tag
def final_jobs(num):
    return [[f,s+8*(f==3),0,k] for k in range(num) for f in range(4) for s in range(8)]
def dev_jobs():
    return [[f,s+8*(f==3),a,int(a==2)] for a in range(3) for f in range(4) for s in range(8)]
def dev(lib):
    check('frozen')
    with np.load(F) as z:g=z['g']
    jobs=dev_jobs()
    a,h,t=run(lib,streams(8001,8),jobs,[g,rand_gene()],330,True)
    with open(R/'dev.npz','xb') as f:np.savez_compressed(f,jobs=jobs,rows=a,digest=h,latency=t)
    sign('dev',[R/'dev.npz','frozen.sha256'])
    print('gate1',components(a)[:,8].reshape(3,4,8).sum(2),t.max())
def main():
    assert __debug__ and not F.exists()
    check('initial');check('protocol')
    lib=library('./tmp/first.so')
    env=streams(8201,16)
    pg=PGPE();genes=[];centers=[];scores=[];seconds=[];cs=[];sd=[]
    t0=time.monotonic()
    with open(R/'evolution.csv','x') as f:
        w=csv.writer(f);w.writerow('gen seconds wall_s mean best health storm adapt read repair up60 survival upright pass checks mean_sd'.split())
        for sec,limit in [(180,960),(330,2460)]:
            then=time.monotonic()
            for q in range(100):
                i=len(genes);g=pg.ask()
                c=components(run(lib,env,train_jobs(i),g,sec)[0])
                y=fitness(c).reshape(32,4).mean(1)
                pg.update(y)
                genes.append(g);centers.append(pg.m.astype('f'));scores.append(y);seconds.append(sec);cs.append(c);sd.append(pg.sd)
                now=time.monotonic()
                row=[i,sec,now-t0,y.mean(),y.max(),*c[:,:9].mean(0),int(c[:,9].sum()),pg.sd.mean()]
                w.writerow(row);f.flush()
                print(i,sec,round(now-t0,2),round(y.mean(),2),round(y.max(),2),c[:,8].sum(),flush=True)
                if now-t0+(now-then)/(q+1)>limit:break
    del env
    candidates,tags=selection(genes,centers,scores,seconds)
    with open(R/'training.npz','xb') as f:np.savez_compressed(f,genes=genes,centers=centers,scores=scores,secs=seconds,c=cs,sd=sd,candidates=candidates,tags=tags)
    sign('training',['protocol.sha256',R/'training.npz',R/'evolution.csv'])
    env=streams(8217,8)
    c=components(run(lib,env,final_jobs(len(candidates)),candidates,330)[0])
    values=fitness(c).reshape(-1,32).mean(1)
    best=int(values.argmax())
    with open(R/'selection.npz','xb') as f:np.savez(f,c=c,values=values,best=best,wall=time.monotonic()-t0)
    with open(F,'xb') as f:np.savez(f,g=candidates[best])
    assert F.stat().st_size<=512
    sign('frozen',['training.sha256',R/'selection.npz',F])
    print('frozen',tags[best],values,flush=True)
    dev(lib)
if __name__=='__main__':main()
