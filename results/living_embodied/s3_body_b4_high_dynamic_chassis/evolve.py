from gate import *
def states(os):
 return np.stack([np.concatenate([o.mu,o.sigma,o.vel]) for o in os])
def digest(a):
 return np.frombuffer(hashlib.sha256(a.tobytes()).digest(),'u1')
def evolve():
 from engine import Batch
 subprocess.run(['sha256sum','-c','--quiet','initial.sha256'],check=True)
 config=json.loads(Path('results/gate.json').read_text());p=config['pop']
 assert config==gate(p) and config['minutes']<=60
 start=time.monotonic()
 assert not list(Path('raw').glob('g*.npz'))
 os=[opt(seed,p) for a,seed in lines]
 batch=[Batch(name,p*24,4) for name in train]
 arms=np.repeat([a for a,seed in lines],p*4).astype('i')
 for g in range(1,101):
    q=[ask(o) for o in os]
    d=np.stack([a[0] for a in q]);assert d.shape==(6,p,80)
    if g<=25:assert (d[:,:,:40]==phi).all()
    dna=np.repeat(d.reshape(-1,80),4,axis=0)
    seeds=list(range(100000+4*g,100004+4*g))
    y=[];peaks=[]
    for b in batch:
        x=b.evaluate(dna,arms,seeds)
        peaks.append(safe(x,b.n,24*p))
        y.append(x.reshape(6,p,4,32))
    y=np.stack(y)
    s=domains(y);fit=synergy(s)
    for i,o in enumerate(os):o.tell(q[i][1],q[i][2],fit[i])
    secs=time.monotonic()-start
    np.savez_compressed(f'raw/g{g:02}.npz',s=s,state=states(os),dna=digest(d),fitness=digest(fit),seeds=seeds,
        peaks=peaks,checks=y[...,29].sum(),rawhash=digest(y),metrics=y[...,[0,1,2,6,7]].mean((0,2,3)),seconds=secs)
    print('gen',g,round(secs,2),'mean',fit.mean(1).round(5),'max',fit.max(1).round(5),'peaks',np.max(peaks,0),flush=True)
    assert secs<4500
if __name__=='__main__':evolve()
