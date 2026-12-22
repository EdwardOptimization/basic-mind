from train import *
import warm,gpu_room
warm.ge=gpu_room
def main():
    from warm import construct, launch, batch, wp, ge
    subprocess.run(['sha256sum','-c','initial.sha256'],check=True)
    assert json.loads(Path('results/pre.json').read_text())['passed']
    assert all(x['passed'] for x in json.loads(Path('results/probe.json').read_text()).values())
    assert Path('results/force.log').read_text().count('force check')==2
    ge.init()
    assert 'RTX 5080' in wp.get_device().name
    pg=PGPE()
    eng=None
    completed=len(list(Path("raw").glob("gen??.npz")))
    assert len(Path("results/evolution.csv").read_text().splitlines())==1+8*completed
    for g in range(1,completed+1):
        pg.draw(g)
        z=np.load(f"raw/gen{g:02d}.npz")
        pg.update(g,fitness(z["hist"]))
        assert pg.mean.tobytes()==z["mean"].tobytes()
    print("matched through",completed,flush=True)
    with open("results/evolution.csv","a") as f:
        wr=csv.writer(f)
        for g in range(completed+1,76):
            args=batch(pg.draw(g),180,g)
            if eng is None:eng=construct(args)
            t=time.perf_counter()
            for e,arg in zip(eng,args):e.reset(*arg)
            wp.synchronize()
            launch(eng,g in [1,75],9000)
            values,audit=zip(*(e.collect(180,True) for e in eng))
            assert all(not e.brain.h.numpy()[9].any() for e in eng)
            hist=np.stack(values,axis=1).reshape(4,2,1024,2,4).astype('f')
            scores=fitness(hist)
            pg.update(g,scores)
            dt=time.perf_counter()-t
            np.savez_compressed(f'raw/gen{g:02d}.npz',hist=hist,mean=pg.mean,audit=audit,seconds=dt)
            for a,r in np.ndindex(4,2):
                y=scores[a,r]
                u,k1,k2,active=hist[a,r].astype('d').mean((0,1))
                wr.writerow([g,'ABCD'[a],r,y.mean(),y.max(),u,k1,k2,.3*k1+.7*k2,active,dt])
            f.flush()
            print(utc(),g,dt,scores.mean((1,2)),flush=True)
        np.savez_compressed('raw/panel.npz',dna=pg.panel,origin=pg.origin)
if __name__=='__main__':main()
