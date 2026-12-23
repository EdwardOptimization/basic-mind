"""Diagnostic robustness check, no change to Gate 0 adjudication."""
from host import *
def run(replay=False):
 p=384
 dna=ask(opt(777,p))[0]
 assert np.array_equal(dna[:16],samples()[:16])
 for body,n in train.items():
    x,h=native(body,n,dna,[1]*p,[8101,8102],8,steps=1200)
    f=Path('raw/'+body+'_prefix.npz')
    with np.load('raw/'+body+'_native.npz') as a:
        assert np.array_equal(x[:16,:,16:18],a['m8'][:,:,16:18])
    if replay:
        with np.load(f) as d:
            assert d['x'].tobytes()==x.tobytes() and d['h'].tobytes()==h.tobytes()
    else:np.savez_compressed(f,x=x,h=h)
    print(body,'native full B',np.percentile(x[...,16],[25,50,75]),'both positive > .05',np.sum((x[...,16]>.05).all(1)),flush=True)
if __name__=='__main__':run()
