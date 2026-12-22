import runtime
from train import PGPE,pack,np,json,Path,utc
from warm import ge,wp,batch,construct,launch
def run():
    ge.init()
    dna=PGPE().draw(1)
    args=batch(dna,195,1)
    eng=construct(args)
    for e,arg in zip(eng,args):e.reset(*arg)
    wp.synchronize()
    launch(eng,True,9750)
    hist,audit=zip(*(e.collect(195,True) for e in eng))
    hist=np.stack(hist,axis=1).reshape(4,2,1024,2,4).astype('f')
    assert all(not e.brain.h.numpy()[9].any() for e in eng)
    np.savez_compressed('raw/coverage.npz',hist=hist,audit=audit,dna=pack(dna))
    counts=np.array([np.bincount(a[...,3].astype(int).ravel(),minlength=25)[1:] for a in hist])
    result=dict(time=utc(),counts=counts.tolist(),audit=audit,g70_std=float(dna[0,...,70].std()),passed=bool((counts[:,[0,3,7,15,23]]>0).all()))
    print(result,flush=True)
    Path('results/coverage.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':run()
