from streams import breakdown,schedule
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
        d=self.d=mw.make_data(c,nworld=W,njmax=96,naconmax=16*W)
        tick=self.tick=wp.zeros(2,dtype=int)
        err=self.err=wp.zeros((W,4),dtype=int)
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
        self.go.assign(train_go(32000+g))
    def run(self,dna,g):
        self.reset(dna,g)
        start=time.perf_counter()
        for _ in range(T):wp.capture_launch(self.graph)
        wp.synchronize()
        dt=time.perf_counter()-start
        err=self.err.numpy().max(axis=0)
        b=self.b
        a=b.h.numpy()
        s=self.score.numpy().astype("d")
        ids=schedule(32000+g)
        seg=s[1:].T.copy()/np.array([380]*12+[140]*18)
        data=np.column_stack([s[0]/T,breakdown(seg[:,:12],ids[:12]),breakdown(seg[:,12:],ids[12:]),a[7]])
        self.seg=seg.reshape(2,1024,4,30).transpose(2,0,1,3)
        meta=dict(n=self.n,seconds=dt,peaks=err.tolist(),ticks=int(self.tick.numpy()[0]),flags=int(a[9].max()))
        print(meta,flush=True)
        error=self.err.numpy()[:,2]
        meta['iteration_worlds']=np.flatnonzero(error==512).tolist()
        assert np.isin(error,[0,512]).all()
        if error.any():
            print('overflow worlds',np.flatnonzero(error),error[error!=0],flush=True)
        assert meta['ticks']==7500 and err[2] in (0,512) and err[3]==0 and not a[9].any() and np.isfinite(data).all()
        assert (abs(data[:,:9])<=1.00001).all() and (data[:,0]>=0).all()
        return data.reshape(2,1024,4,10).transpose(2,0,1,3),meta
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
        log=json.loads(Path('attempt1/timing.json').read_text())
        history=[];means=[]
        for g in range(1,15):
            with np.load(f'raw/g{g:02}.npz') as f:
                pg.draw(g)
                pg.update(g,fitness(f['hist']))
                assert pg.mean.tobytes()==f['mean'].tobytes()
                means.append(pg.mean.copy())
        start-=log['evolution_s']
        assert Path('results/evolution.csv').read_bytes()==Path('attempt1/evolution.csv').read_bytes()
        with open('results/evolution.csv','a') as f:
            wr=csv.writer(f)
            for g in range(15,121):
                t=clock()
                dna=np.ascontiguousarray(pg.draw(g).transpose(1,2,0,3).reshape(W,72))
                data,meta=zip(*(b.run(dna,g) for b in batches))
                hist=np.stack(data)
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
                np.savez_compressed(f'raw/g{g:02}.npz',hist=hist,mean=pg.mean,segments=np.stack([b.seg for b in batches]))
                print('generation',g,dt,log['evolution_s'],flush=True)
                if g<120 and log["evolution_s"]+1.05*dt>7500:raise RuntimeError("125min cap")
        np.savez_compressed('raw/evolution.npz',means=means,candidates=pack(pg.panel),origin=pg.origin)
if __name__=='__main__':main()
