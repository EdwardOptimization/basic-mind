"""Targeted tests of the two interventions using fixed synthetic sensory sequences."""
import runtime
import numpy as np
from preflight import ptr,Brain,wp,ge
def check_factors(lib,genes):
    ge.init()
    r=np.random.default_rng(403)
    arms=np.tile(np.arange(4),2)
    n,T=8,128
    x=r.normal(0,.18,(T,38)).astype('f')
    x[:,24]=1.
    y=x.copy();y[:,24]=-1.
    cmd=np.tile(np.array([.5,-.2,.1,-1.],'f'),(T,1))
    eps=r.normal(size=(T,n)).astype('f').astype('d')
    ref=np.empty((8,T,n))
    for j,k in enumerate(arms):
        lib.sequence(n,int(k),T,ptr(genes[k]),ptr(y if j>=4 else x),ptr(eps),ptr(cmd),ptr(ref[j]))
    b=Brain(8,8,'B')
    b.birth(np.tile(genes,(2,1)),arms)
    b.flags.fill_(1)
    b.cmd.assign(np.tile(np.array([.5,-.2,.1,-1.,1.],'f')[:,None],(1,8)))
    out=[]
    for t in range(T):
        b.x.assign(np.column_stack([x[t]]*4+[y[t]]*4))
        b.eps.assign(np.tile(eps[t].astype('f')[:,None],(1,8)))
        b.tick()
        out.append(b.out.numpy().copy().T)
        if t==1:
            # At t=1 the prior action observation and prior position are x[0].
            bb=2*np.tanh(genes.astype('d')/2)
            rate=.01+.17*(.5+.5*np.tanh(bb[:,44]-.45))
            prior=.0004*(1-rate)
            residual=np.array([.68,.68,1.,1.])[:,None]*x[0,16:24]-x[0,:8]
            predicted=prior[:,None]*(1-rate[:,None])+rate[:,None]*residual**2
            power=b.ch.numpy()[2,:,:4].T
            np.testing.assert_allclose(power,predicted,rtol=1e-5,atol=1e-8)
    gpu=np.stack(out,axis=1)
    stat={}
    for key,act in [('native',ref),('gpu',gpu)]:
        delta=np.abs(act[4:]-act[:4]).max((1,2))
        assert (delta[2:]==0).all() and (delta[:2]>0).all()
        stat[key+'_y0_flip_max_ABCD']=delta.tolist()
    stat['power_max_abs']=float(np.abs(power-predicted).max())
    stat['gpu_cpp_max_abs']=float(np.abs(gpu-ref).max())
    assert stat['gpu_cpp_max_abs']<1e-4
    return stat
