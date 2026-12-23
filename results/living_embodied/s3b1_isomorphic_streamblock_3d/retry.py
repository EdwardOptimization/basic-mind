from train import *
from engine import Batch,mw
import json
assert int(mw.OverflowType.ITERATIONS)==512
for manifest in ['initial','plan','before_retry']:
 subprocess.run(['sha256sum','-c',manifest+'.sha256'],check=True)
assert not Path('LOCK.md').exists()
start=time.monotonic()
def elapsed_total():return 3075.0+time.monotonic()-start
w=POP*WORLDS
engines=[Batch(n,w,WORLDS) for n in bodies]
def evaluate(engine,dna,arms,draws,tag):
 try:return engine.evaluate(dna,arms,draws)
 except AssertionError:
    flag=engine.d.overflow.numpy().copy().reshape(-1)
    bad=flag!=0
    old=engine.out.numpy().astype('d')
    print('overflow',tag,np.where(bad),flag[bad],flush=True)
    assert bad.sum()>0 and (flag[bad]==512).all()
    assert np.isfinite(old).all() and not old[:,8].any() and not old[~bad,13].any()
    assert engine.m.opt.iterations==12
    engine.m.opt.iterations=64
    engine.load(dna,arms,draws)
    engine.capture()
    more=engine.evaluate(dna,arms,draws)
    delta=np.max(np.abs(more[~bad]-old[~bad]))
    print('unflagged delta',delta,flush=True)
    np.savez_compressed('results/'+tag+'.npz',flags=flag,original=old,retry=more)
    engine.m.opt.iterations=12
    engine.load(dna,arms,draws)
    engine.capture()
    old[bad]=more[bad]
    assert not old[:,13].any()
    return old
for name in names[7:]:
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
           a=evaluate(engine,dna,arms,range(seed,seed+WORLDS),f"retry_{name}_{gen+1}_{i}")
           results.append(a[:,[0,1,20,3,4]].reshape(POP,WORLDS,5).mean(1))
       mean=np.mean(results,axis=0)
       fit=fitness(mean)
       assert np.isfinite(fit).all()
       hashes.append(hashlib.sha256(pop.tobytes()).hexdigest())
       states.append(tell(e,pop,eps,fit))
       metrics.append(mean);scores.append(fit)
       elapsed=elapsed_total()
       print(name,gen+1,round(elapsed,2),fit.mean(),fit.max(),mean[np.argmax(fit)],flush=True)
       assert elapsed<5400
   np.savez_compressed(path,states=states,metrics=metrics,scores=scores,hashes=hashes)
Path('results/evolution_seconds.txt').write_text(str(elapsed_total())+'\n')
