"""Post-freeze autonomous diagnostics. No fitness inputs, rollout or optimizer."""
import runtime
import numpy as np
from pipeline import directions, loadgenes


def sustained(W,U,alpha):
    tests={}
    for p in (1/32,1/16,1/8,1.):
        h=np.zeros(2)
        x=np.empty((4096,2))
        for t in range(4096):
            h=(1-alpha)*h+alpha*np.tanh(W@h+U[:,0]*p)
            x[t]=h
        last=x[-1024:]
        span=np.ptp(last,axis=0).max()
        lag=None
        label='stationary' if span<1e-7 else 'varying'
        if label=='varying':
            for j in range(2,257):
                if np.max(abs(last-x[-1024-j:-j]))<1e-5:
                    lag=j
                    label='periodic'
                    break
        local=np.eye(2)+alpha[:,None]*((1-np.tanh(W@h+U[:,0]*p)**2)[:,None]*W-np.eye(2))
        tests[str(p)]=dict(label=label,span=span,period_ticks=lag,
            final=h.tolist(),rms=np.sqrt(np.mean(np.var(last,axis=0))),
            final_jacobian_radius=max(abs(np.linalg.eigvals(local))),
            tail64=last[-64:].tolist())
    return tests


def describe(g):
    b=2*np.tanh(.5*g.astype('d'))
    W=b[56:60].reshape(2,2)
    Win=b[60:66].reshape(2,3)*.5
    alpha=.04+.94*(.5+.5*np.tanh(b[66:68]))
    J=np.eye(2)+alpha[:,None]*(W-np.eye(2))
    target=dict(alpha=alpha.tolist(),W_rec=W.tolist(),W_in=Win.tolist(),J0=J.tolist(),
                autonomous=sustained(W,Win,alpha))
    for key,M in [("W",W),("J",J)]:
        z=np.linalg.eigvals(M)
        target[key]=dict(values=[[v.real,v.imag,abs(v)] for v in z],
                         radius=max(abs(z)), real=int(sum(abs(z.imag)<1e-10)),
                         outside=int(sum(abs(z)>1)))
    return target


def spectrum():
    x=np.load("raw/gen0.npy")
    means=np.load("raw/evolution.npz")["means"][-1]
    out=dict(gen0={str(r):describe(x[2,r]) for r in range(2)},gen75={})
    for i,(name,g) in enumerate(zip("ABCD",loadgenes())):
        out["gen75"][name]={str(r):describe(means[i,r]) for r in range(2)}
        out[name]=describe(g)
        out[name]['theta']=.02+.98*(.5+.5*np.tanh(2*np.tanh(.5*float(g[70])))) if i>=2 else None
        out[name]['beta']=.18+3.9*(.5+.5*np.tanh(2*np.tanh(.5*float(g[46]))))
        c=int(np.load("raw/arm"+name+".npz")["index"])
        r,j=divmod(c,4)
        out[name]["rep"]=r
        out[name]["candidate"]=c
        out[name]["generation"]=55+10*j if j<3 else int(np.load('raw/evolution.npz')['origin'][i,r,0])
    return out
