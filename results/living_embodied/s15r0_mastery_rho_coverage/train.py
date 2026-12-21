from common import *
class PG:
    def __init__(self,rep):
        self.rng=np.random.default_rng(150010+rep)
        self.m=np.zeros(60)
        self.sd=np.ones(60)
        self.v=np.zeros(60)
    def ask(self):
        self.z=self.rng.standard_normal((16,60))
        return (self.m+np.concatenate((self.z,-self.z))*self.sd).astype('f')
    def update(self,y):
        u=np.empty(32)
        u[np.argsort(y,kind='stable')]=np.linspace(-.5,.5,32)
        grad=((u[:16]-u[16:])[:,None]*self.z/self.sd).mean(0)
        self.v=.82*self.v+.20*grad/(np.linalg.norm(grad)+1e-20)
        self.v*=min(1,.46/(np.linalg.norm(self.v)+1e-20))
        self.m+=self.v
        ds=(((u[:16]+u[16:])*.5)[:,None]*(self.z**2-1)).mean(0)
        self.sd=np.clip(self.sd*np.exp(np.clip(.32*ds-.007,-.065,.065)),.13,1.35)
def streams(start,k):
    assert (start,k) in ((8201,16),(8217,8))
    x=np.zeros((2*k,16500,49))
    for i in range(2*k):
        n=8 if i<k else 6
        w,e=noise(n,start+i%k)
        x[i,:,:w.shape[1]]=w
        x[i,:,41:41+n]=e
    return x
def start(tag):
    lib=library('evolve',tag)
    assert lib.init()==32
    lib.run.restype=None
    return lib
def measure(lib,wx,g,jobs,L):
    j=np.asarray(jobs,'i')
    a=np.zeros((len(j),8))
    assert g.dtype=='f' and g.shape[1]==60 and j[:,2].max()<len(g) and j[:,3].max()<len(wx)
    lib.run(len(j),L,*map(ptr,[j,g,wx,a]))
    assert np.isfinite(a).all() and np.all(a[:,7]==0)
    assert np.array_equal(a[:,6],np.choose(j[:,1],[2,2,0,2])*200*(min(L,300)-60))
    return a
def score(c,a):
    u,v,r,b,k,e,_,_=np.moveaxis(c,-1,0)
    return 2*(u+v)+[4*r,k,2*r+.45*b+k+.3*e][a]
def evolve(lib):
    wx=streams(8201,16)
    pg=[PG(r) for a in range(3) for r in range(2)]
    hist=np.empty((160,6,32,4,8))
    dur=[];elapsed=[]
    path=R/'evolution.csv'
    with path.open('x') as out:
        w=csv.writer(out)
        w.writerow('generation arm rep seconds elapsed_s mean best survival upright rho V K E checks max_torque'.split())
        t=time.monotonic()
        L=90
        for gen in range(160):
            g=np.vstack([p.ask() for p in pg])
            jobs=[[i//64,f,i,(gen+5*f)%16+16*(f==3)] for f in range(4) for i in range(192)]
            c=measure(lib,wx,g,jobs,L).reshape(4,6,32,8).transpose(1,2,0,3)
            hist[gen]=c
            dur.append(L)
            elapsed.append(time.monotonic()-t)
            for i,p in enumerate(pg):
                y=score(c[i],i//2).mean(1)
                p.update(y)
                w.writerow([gen+1,A[i//2],i%2,L,elapsed[-1],y.mean(),y.max(),*c[i].mean((0,1))[:6],int(c[i,:,:,6].sum()),0])
            out.flush()
            print(gen+1,L,round(elapsed[-1],3),flush=True)
            if gen==1:
                L=max(70,min(330,2*int(90*1950/(79*elapsed[-1])/2)))
            if (gen+1)%10==0:
                np.savez('tmp/checkpoint.npz',history=hist[:gen+1],duration=dur,elapsed=elapsed)
    np.savez_compressed('raw/training.npz',history=hist,duration=dur,elapsed=elapsed)
    Path('tmp/checkpoint.npz').unlink()
def candidates(hist):
    cand=[]
    centers=np.empty((3,2,160,60),'f')
    for a in range(3):
        for r in range(2):
            p=PG(r);best=-np.inf
            for t in range(160):
                g=p.ask()
                y=score(hist[t,2*a+r],a).mean(1)
                p.update(y)
                centers[a,r,t]=p.m
                if t in [119,139,159]:
                    cand.append(centers[a,r,t])
                if t>=120 and y.max()>best:
                    pick=g[y.argmax()]
                    best=y.max()
            cand.append(pick)
    return np.stack(cand),centers
def selection(lib,g):
    j=[[i//8,f,i,s+8*(f==3)] for f in range(4) for i in range(24) for s in range(8)]
    c=measure(lib,streams(8217,8),g,j,330).reshape(4,3,8,8,8).transpose(1,2,0,3,4)
    y=np.stack([score(c[a],a).mean((1,2)) for a in range(3)])
    return c,y
def finish(lib):
    tr=np.load('raw/training.npz')
    g,m=candidates(tr['history'])
    c,y=selection(lib,g)
    np.savez_compressed('raw/selection.npz',genes=g,centers=m,metrics=c,scores=y)
    with (R/'selection.csv').open('x') as out:
        w=csv.writer(out)
        w.writerow('arm candidate rep origin fitness selected survival upright rho V K E checks max_torque'.split())
        for a in range(3):
            ix=int(y[a].argmax())
            for i in range(8):
                w.writerow([A[a],i,i//4,['mean120','mean140','mean160','best_draw'][i%4],y[a,i],int(i==ix),*c[a,i].mean((0,1))[:6],int(c[a,i,:,:,6].sum()),0])
            np.savez(files[a],g=g[8*a+ix])
    Path('LOCK.md').write_text('# S1.5-R0 终选冻结\n\n依 LOCK.initial.md 与 training.sha256。前两代90秒，实测 %.6f 秒，余158代每条 %d 秒。每臂40960条训练生命，256条330秒终选生命。以下三份冠军唯一，盲考禁止重选或调参。\n\n'%(tr['elapsed'][1],tr['duration'][-1])+''.join('- %s  候选 %d  得分 %.12g  文件 %s\n'%(A[a],y[a].argmax(),y[a].max(),files[a]) for a in range(3)))
    check('initial');check('training')
    sign('frozen',['initial.sha256','training.sha256','LOCK.md','raw/training.npz','raw/selection.npz','results/evolution.csv','results/selection.csv',*files])
    check('frozen')
if __name__=='__main__':
    check('initial');check('training')
    lib=start('train')
    evolve(lib)
    finish(lib)
