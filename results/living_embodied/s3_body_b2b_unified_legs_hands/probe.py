from evolve import *
from selection import validate
import engine
engine.gpu=ct.CDLL('./.cache/instrument.so')
def resume():
 validate('initial','resume')
 config=json.loads(Path('results/gate.json').read_text());p=config['pop']
 start=Path('raw/g01.npz').stat().st_mtime-float(unpack('raw/g01.npz')['seconds'])
 os=[opt(seed,p) for a,seed in lines]
 for g in range(1,76):
    f=Path(f'raw/g{g:02}.npz')
    if not f.exists():break
    q=[ask(o) for o in os]
    r=unpack(f);fit=synergy(r['s'])
    assert np.array_equal(r['dna'],digest(np.stack([a[0] for a in q])))
    for i,o in enumerate(os):o.tell(q[i][1],q[i][2],fit[i])
    assert states(os).tobytes()==r['state'].tobytes()
 print('resume',g,'elapsed',time.time()-start)
 batch=[engine.Batch(name,p*12,2) for name in train]
 arms=np.repeat([a for a,seed in lines],p*2).astype('i')
 for g in range(g,76):
    q=[ask(o) for o in os]
    d=np.stack([a[0] for a in q]);assert d.shape==(6,p,72)
    if g<=25:assert (d[:,:,:40]==phi).all()
    dna=np.repeat(d.reshape(-1,72),2,axis=0)
    seeds=[100000+2*g,100001+2*g]
    y=[];peaks=[]
    for b in batch[2:3]:
        x=b.evaluate(dna,arms,seeds)
        peaks.append(safe(x,b.n,12*p))
        y.append(x.reshape(6,p,2,32))
    print("done");return
    s=domains(y);fit=synergy(s)
    for i,o in enumerate(os):o.tell(q[i][1],q[i][2],fit[i])
    secs=time.time()-start
    np.savez_compressed(f'raw/g{g:02}.npz',s=s,state=states(os),dna=digest(d),fitness=digest(fit),seeds=seeds,
        peaks=peaks,checks=y[...,29].sum(),rawhash=digest(y),seconds=secs)
    print('gen',g,round(secs,2),'mean',fit.mean(1).round(5),'max',fit.max(1).round(5),'peaks',np.max(peaks,0),flush=True)
    assert secs<4800
if __name__=='__main__':resume()
