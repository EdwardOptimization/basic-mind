from protocol import *
from pgpe import PGPEClipUp,PGPEClipUpConfig
import time,subprocess
def init(name):
 e=PGPEClipUp(PGPEClipUpConfig(dim=154,pop_size=POP,seed=int(name[1:])))
 e.mu[20:60]=phi
 return e
def ask(e):
 pop,eps=e.ask()
 if e.gen<25:
    pop[:,20:60]=phi
    eps[:,20:60]=0
 return pop,eps
def tell(e,pop,eps,score):
 sigma=e.sigma.copy()
 e.tell(pop,eps,score)
 if e.gen<=25:
    e.sigma[20:60]=sigma[20:60]
    assert np.array_equal(e.mu[20:60],phi)
 return np.stack([e.mu,e.vel,e.sigma])
def main():
 from engine import Batch
 subprocess.run(['sha256sum','-c','initial.sha256'],check=True)
 assert not Path('LOCK.md').exists()
 start=time.monotonic()
 w=POP*WORLDS
 engines=[Batch(n,w,WORLDS) for n in bodies]
 for name in names:
    path=Path('raw/'+name+'.npz')
    assert not path.exists()
    e=init(name);states=[];scores=[];metrics=[];hashes=[]
    arms=np.full(w,'ABC'.index(name[0]),'i')
    for gen in range(60):
        pop,eps=ask(e)
        dna=np.repeat(pop,WORLDS,0)
        results=[]
        for i,engine in enumerate(engines):
            seed=1000000+int(name[1:])*1000+gen*10+i*WORLDS
            a=engine.evaluate(dna,arms,range(seed,seed+WORLDS))
            results.append(a[:,[0,1,20,3,4]].reshape(POP,WORLDS,5).mean(1))
        mean=np.mean(results,axis=0)
        fit=fitness(mean)
        assert np.isfinite(fit).all()
        hashes.append(hashlib.sha256(pop.tobytes()).hexdigest())
        states.append(tell(e,pop,eps,fit))
        metrics.append(mean);scores.append(fit)
        elapsed=time.monotonic()-start
        print(name,gen+1,round(elapsed,2),fit.mean(),fit.max(),mean[np.argmax(fit)],flush=True)
        assert elapsed<5400
    np.savez_compressed(path,states=states,metrics=metrics,scores=scores,hashes=hashes)
 Path('results/evolution_seconds.txt').write_text(str(time.monotonic()-start)+'\n')
if __name__=='__main__':main()
