from pgpe import *
from gpu_engine import *
W=8192
class Batch:
    def __init__(self,n):
        c=optimized(n)
        c.opt.cone=0
        m=self.m=mw.put_model(c)
        m.opt.warn_overflow=0
        self.n=n
        d=self.d=mw.make_data(c,nworld=W,njmax=64,naconmax=16*W)
        tick=self.tick=wp.zeros(2,dtype=int)
        err=self.err=wp.zeros((W,4),dtype=int)
        rec=self.rec=wp.zeros((W,1,12))
        b=self.b=Brain(W,n,'hand')
        b.flags.fill_(1)
        go=self.go=wp.array(train_go())
        score=self.score=wp.zeros((4,W))
        def cycle():
            wp.launch(sense,W,[d.qpos,d.qvel,n,tick,b.x,b.out,b.eps,b.cmd,go,score])
            b.tick()
            wp.launch(drive_hand,W,[n,b.out,d.ctrl])
            for j in range(4):
                mw.step(m,d)
                wp.launch(monitor,W,[d.qpos,d.qvel,d.qacc,d.qfrc_actuator,d.overflow,d.nacon,d.nefc,err,n,rec,tick,j,0])
            wp.launch(advance,1,[tick])
        self.reset(np.zeros((W,72),'f'),0)
        cycle()
        wp.synchronize()
        with wp.ScopedCapture() as capture: cycle()
        self.graph=capture.graph
    def reset(self,dna,g):
        mw.reset_data(self.m,self.d)
        mw.forward(self.m,self.d)
        self.b.birth(dna,np.arange(W)%4)
        self.err.zero_()
        self.score.zero_()
        self.tick.assign(np.array([0,g],dtype='i'))
        rng=np.random.default_rng(32000+g)
        order=np.r_[rng.permutation(16),rng.permutation(16)[:8]]
        if order[0]==12:order[[0,1]]=order[[1,0]]
        self.go.assign(train_go().reshape(24,375,6)[order].reshape(T,6))
    def run(self,dna,g):
        self.reset(dna,g)
        start=time.perf_counter()
        for _ in range(T):wp.capture_launch(self.graph)
        wp.synchronize()
        dt=time.perf_counter()-start
        err=self.err.numpy().max(axis=0)
        b=self.b
        a=b.h.numpy()
        data=np.vstack([self.score.numpy()[:2]/T,a[7]]).T.copy()
        meta=dict(n=self.n,seconds=dt,peaks=err.tolist(),ticks=int(self.tick.numpy()[0]),flags=int(a[9].max()))
        print(meta,flush=True)
        assert meta['ticks']==9000 and not err[2:].any() and not a[9].any() and np.isfinite(data).all()
        assert ((data[:,:2]>=0)&(data[:,:2]<=1.00001)).all()
        return data.reshape(2,1024,4,3).transpose(2,0,1,3),meta
def main():
    subprocess.run(['sha256sum','-c','initial.sha256'],check=True)
    assert not Path('raw/evolution.npz').exists()
    init()
    stream=wp.Stream()
    with wp.ScopedStream(stream):
        batches=[Batch(n) for n in [16,20]]
        clock=time.perf_counter
        start=clock()
        pg=PGPE()
        log=dict(start=utc(),gens=[])
        history=[];means=[]
        with open('results/evolution.csv','x') as f:
            wr=csv.writer(f)
            wr.writerow('gen arm U K active score best seconds'.split())
            for g in range(1,76):
                t=clock()
                dna=np.ascontiguousarray(pg.draw(g).transpose(1,2,0,3).reshape(W,72))
                data,meta=zip(*(b.run(dna,g) for b in batches))
                hist=np.stack(data)
                scores=hist[...,:2].astype('d').prod(axis=-1).mean(axis=0)
                pg.update(g,scores)
                history.append(hist)
                means.append(pg.mean.copy())
                dt=clock()-t
                for a in range(4):
                    wr.writerow([g,'ABCD'[a],*hist[:,a].astype('d').mean((0,1,2)),scores[a].mean(),scores[a].max(),dt])
                f.flush()
                log['gens'].append(dict(g=g,batch=meta,seconds=dt))
                log.update(finish=utc(),evolution_s=clock()-start)
                Path('results/timing.json').write_text(json.dumps(log,indent=2))
                np.savez_compressed(f'raw/g{g:02}.npz',hist=hist,mean=pg.mean)
                print('generation',g,dt,log['evolution_s'],flush=True)
                if g>=3 and g<75 and log['evolution_s']*75/g>5700:raise RuntimeError('forecast >95min')
        np.savez_compressed('raw/evolution.npz',hist=history,means=means,candidates=pg.panel,origin=pg.origin)
if __name__=='__main__':main()
