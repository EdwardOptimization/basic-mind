from protocol import *
P=384
def state(o,d,e):
 return hashlib.sha256(b''.join(x.tobytes() for x in [d,e,o.mu,o.vel,o.sigma,o.best_genome,np.array([o.best_fitness,o.gen])])).digest()
def run(a,s,evaluate):
 o=opt(s,P);rec=[];dig=[];candidates=[];best=-np.inf
 for g in range(1,76):
    dna,p,e=ask(o)
    assert dna.shape==(P,72)
    if g<=25:assert (dna[:,:40]==phi).all()
    world=evaluate(g,dna)
    assert world.dtype==np.float32 and world.shape==(2,P,4) and np.isfinite(world).all()
    fit=world.astype('d').mean((0,2))
    info=o.tell(p,e,fit)
    rec.append(world)
    dig.append(np.frombuffer(state(o,dna,e),'u1'))
    if fit.max()>best:
        winner=dna[fit.argmax()].copy()
        best=fit.max()
    if g in (15,25,35,45,55,65,75):
        candidates.extend([winner,np.r_[phi,o.mu].astype('f') if g<=25 else o.mu.astype('f')])
        best=-np.inf
 return dict(scores=np.stack(rec),digests=np.stack(dig),pool=np.stack(candidates))
def main():
 from engine import Batch
 subprocess.run(['sha256sum','-c','initial.sha256'],check=True)
 assert not Path('raw/A101_train.npz').exists()
 batches=[Batch(b,4*P,4) for b in train]
 start=time.monotonic()
 for name,(a,s) in zip(names,lines):
    def evaluate(g,dna):
        seeds=np.arange(4)+100000+s*1000+4*g
        x=np.stack([b.evaluate(np.repeat(dna,4,0),np.full(4*P,a,'i'),seeds).reshape(P,4,32) for b in batches])
        f=fitness(x).astype('f')
        elapsed=time.monotonic()-start
        print(name,g,round(elapsed,2),f.mean(),f.mean((0,2)).max(),x[:,:,:,2].mean(),flush=True)
        assert elapsed<4800
        return f
    np.savez_compressed('raw/'+name+'_train.npz',**run(a,s,evaluate))
if __name__=='__main__':main()
