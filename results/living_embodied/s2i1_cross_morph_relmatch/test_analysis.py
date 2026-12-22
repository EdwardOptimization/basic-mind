"""Algebra and indexing checks only, no simulated lives or exam output."""
import runtime
import numpy as np
import analysis as an
import verify
import itertools

def main():
    for d in [np.array(a) for a in itertools.product([-2.,-1.,0.,1.,2.],repeat=4)]:
        assert an.exact(d)[-1]==verify.independent_dp(d)
    rng=np.random.default_rng(903)
    seed={k:rng.integers(0,an.units.get(k,8)+1,(12,32))/an.units.get(k,8) for k in an.metrics}
    assert len(an.holm(seed))==120
    for k in an.metrics:
        for d in an.differences(seed[k],k):
            assert an.exact(d)[-1]==verify.independent_dp(d)
    # Perfect tracking of a synthetic stream with a unique basis per clip.
    lib=rng.normal(size=(8,500,3))*.015+np.array([.18,.08,.21])
    P=np.zeros((12,32,5,418))
    d=P[...,98:].reshape(12,32,5,80,4)
    for i,s in enumerate(an.scales):
        z=an.teacher_seconds(lib*s).reshape(8,10,3)
        for k in range(32):
            d[i,k,:,:,:3]=np.roll(z,-k%8,axis=0).reshape(80,3)
    d[...,3]=1
    total,skill,phase,cross=an.track(P,lib)
    for r in [total,*skill,*phase]:
        for name in ['imit_pass','imit_rel_pass','imit_cos','imit_corr']:
            assert np.allclose(r[name],1)
        assert not r['imit_rel_err'].any()
    assert len(cross)==384 and all(r['imit_rel_pass']==1 for r in cross)
    print('PASS synthetic checks only. No trial or blind observations.')
if __name__=='__main__':main()
