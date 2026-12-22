from streams import breakdown,schedule
from pgpe import *
from gpu_engine import *
from hands import objects
class Batch:
    def __init__(self,n,obj):
        self.obj=obj
        self.n=n
        self.stride=1 if obj=='Sphere' else 2
        self.first=0 if obj=='Sphere' else 2
        W=self.W=4096//self.stride
        c=optimized(n,obj)
        assert c.opt.iterations==24 and c.opt.solver==2
        c.opt.cone=0
        m=self.m=mw.put_model(c)
        m.opt.warn_overflow=0
        d=self.d=mw.make_data(c,nworld=W,njmax=160,naconmax=24*W)
        tick=self.tick=wp.zeros(4,dtype=int)
        err=self.err=wp.zeros((W,5),dtype=int)
        rec=self.rec=wp.zeros((W,1,12))
        b=self.b=Brain(W,n,'hand')
        b.flags.fill_(1)
        go=self.go=wp.array(train_go())
        score=self.score=wp.zeros((31,W))
        def cycle():
            wp.launch(sense,W,[d.qpos,d.qvel,d.qfrc_constraint,n,tick,b.x,b.out,b.eps,b.cmd,go,score])
            b.tick()
            wp.launch(drive_hand,W,[n,b.out,d.ctrl])
            for j in range(4):
                mw.step(m,d)
                wp.launch(monitor,W,[d.qpos,d.qvel,d.qacc,d.qfrc_actuator,d.overflow,d.nacon,d.nefc,d.solver_niter,err,n,rec,tick,j,0])
            wp.launch(advance,1,[tick])
        self.reset(np.zeros((4,2,1024,72),'f'),0)
        cycle()
        wp.synchronize()
        with wp.ScopedCapture() as capture:cycle()
        self.graph=capture.graph
        self.stream=wp.Stream()
    def reset(self,dna,g):
        p=(g+(self.n==20)+(self.obj=='CapsuleObj'))%self.stride
        self.idx=(int(self.n==20),slice(self.first,self.first+2),slice(None),slice(p,None,self.stride))
        sub=dna[self.idx[1:]].transpose(1,2,0,3).copy().reshape(self.W,72)
        mw.reset_data(self.m,self.d);mw.forward(self.m,self.d)
        self.b.birth(sub,self.first+np.arange(self.W)%2)
        self.err.zero_();self.score.zero_()
        self.tick.assign(np.array([0,94000+g,p,self.stride],dtype='i'))
        self.go.assign(train_go(88000+g))
    def collect(self,g,hist,segments,L):
        err=self.err.numpy().max(0)
        a=self.b.h.numpy()
        s=self.score.numpy().astype("d")
        ids=schedule(88000+g)
        seg=s[1:].T.copy()/np.array([380]*12+[140]*18)
        data=np.column_stack([s[0]/L,breakdown(seg[:,:12],ids[:12]),breakdown(seg[:,12:],ids[12:]),a[7]])
        meta=dict(n=self.n,obj=self.obj,W=self.W,peaks=err.tolist(),ticks=int(self.tick.numpy()[0]),flags=int(a[9].max()))
        print(meta,flush=True)
        assert meta['ticks']==L and not err[2:4].any() and err[4]<24 and err[0]<=24*self.W and err[1]<=160 and not a[9].any()
        assert np.isfinite(data).all() and (abs(data[:,:9])<=1.00001).all() and (data[:,0]>=0).all() and a[7].max()<=16
        hist[self.idx]=data.reshape(2,-1,2,10).transpose(2,0,1,3)
        segments[self.idx]=seg.reshape(2,-1,2,30).transpose(2,0,1,3)
        return meta
def batch_set():
    return [Batch(n,o) for o in objects for n in (16,20)]
def simulate(batches,dna,g,L=T):
    for b in batches:b.reset(dna,g)
    wp.synchronize()
    for i in range(0,L,50):
        for b in batches:
            for j in range(min(50,L-i)):wp.capture_launch(b.graph,stream=b.stream)
    wp.synchronize()
    hist=np.full((2,4,2,1024,10),np.nan)
    seg=np.full((*hist.shape[:-1],30),np.nan)
    meta=[b.collect(g,hist,seg,L) for b in batches]
    assert np.isfinite(hist).all() and np.isfinite(seg).all()
    return hist,seg,meta
if __name__=='__main__' and sys.argv[1:]==['bench']:
    init()
    with wp.ScopedStream(wp.Stream()):
        batches=batch_set()
        print(memory())
        dna=np.random.default_rng(95000).normal(size=(4,2,1024,72)).astype('f')*.35
        t=time.perf_counter()
        simulate(batches,expand(pack(dna)),0,500)
        print('500ticks',time.perf_counter()-t)
    sys.exit()
def main():
    subprocess.run(['sha256sum','-c','initial.sha256'],check=True)
    assert not Path('raw/evolution.npz').exists()
    init()
    stream=wp.Stream()
    with wp.ScopedStream(stream):
        batches=batch_set()
        clock=time.perf_counter
        start=clock()
        pg=PGPE()
        log=dict(start=utc(),gens=[])
        history=[];means=[]
        with open('results/evolution.csv','x') as f:
            wr=csv.writer(f)
            wr.writerow('gen arm rep U X1 Y1 Z1 K_p1 X2 Y2 Z2 K_p2 active K_weighted score best seconds'.split())
            for g in range(1,121):
                t=clock()
                dna=pg.draw(g)
                hist,segments,meta=simulate(batches,dna,g)
                scores=fitness(hist)
                pg.update(g,scores)
                history.append(hist)
                means.append(pg.mean.copy())
                dt=clock()-t
                for a,r in np.ndindex(4,2):
                    avg=hist[:,a,r].mean((0,1))
                    wr.writerow([g,"ABCD"[a],r,*avg,.3*avg[4]+.7*avg[8],scores[a,r].mean(),scores[a,r].max(),dt])
                f.flush()
                log['gens'].append(dict(g=g,batch=meta,seconds=dt))
                log.update(finish=utc(),evolution_s=clock()-start)
                Path('results/timing.json').write_text(json.dumps(log,indent=2))
                np.savez_compressed(f'raw/g{g:02}.npz',hist=hist,mean=pg.mean,segments=segments)
                print('generation',g,dt,log['evolution_s'],flush=True)
                if g<120 and log["evolution_s"]+1.05*dt>7980:raise RuntimeError("cumulative 140min cap")
        np.savez_compressed('raw/evolution.npz',means=means,candidates=pack(pg.panel),origin=pg.origin)
if __name__=='__main__':main()
