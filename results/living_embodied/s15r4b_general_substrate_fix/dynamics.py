"""Post-freeze autonomous diagnostics. No fitness inputs, rollout or optimizer."""
import runtime
import numpy as np
from pipeline import directions, loadgenes


def sustained(W, Win, alpha):
    # Eight states for each of two small kicks and seven constant drives.
    cmds=np.vstack([np.zeros(3),np.repeat(np.eye(3),2,axis=0)*np.tile([1,-1],3)[:,None]])
    forcing = np.repeat(cmds @ Win[:,:3].T,2,axis=0)
    h = np.tile([np.eye(8)[0]*1.e-3,np.arange(-4.,4.)*1.e-3],(7,1))
    history=np.empty((4096,len(h),8))
    for t in range(len(history)):
        h = (1-alpha)*h + alpha*np.tanh(h @ W.T + forcing)
        history[t]=h
    out={}
    for i,x in enumerate(history.transpose(1,0,2)):
        # Uniform norm over every state and tick in last 1024, lags up to 512.
        last=x[-1024:]
        delta=float(np.max(abs(last-x[-1025:-1])))
        spread=float(np.sqrt(np.mean(np.var(last,axis=0))))
        lag=None
        if delta < 1e-10:
            label="stationary"
            derivative=(1-alpha)*np.eye(8)+(alpha*(1-np.tanh(W@x[-1]+forcing[i])**2))[:,None]*W
            local=float(abs(np.linalg.eigvals(derivative)).max())
        else:
            local=None
            # Testing the final frame first skips most of the expensive comparisons.
            lags=np.flatnonzero(np.max(abs(x[-2:-514:-1]-x[-1]),axis=1)<1e-7)+1
            for p in lags[lags>1]:
                if np.max(abs(last-x[-1024-p:-p]))<1e-7:
                    lag=int(p)
                    break
            label="repeating" if lag else "varying"
        out.setdefault((["zero"]+directions)[i//2],[]).append(dict(
            label=label, period_ticks=lag, step_max=delta, temporal_rms=spread,
            fixed_point_local_radius=local))
    return out


def describe(g):
    b = 2*np.tanh(0.5*g.astype("d"))
    W=b[48:112].reshape(8,8)
    Win=b[112:200].reshape(8,11)
    alpha=.04+.94*(.5+.5*np.tanh(b[-8:]))
    J=np.eye(8)+alpha[:,None]*(W-np.eye(8))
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
    for i,(name,g) in enumerate(zip("CD",loadgenes()[2:]),2):
        out["gen75"][name]={str(r):describe(means[i,r]) for r in range(2)}
        out[name]=describe(g)
        c=int(np.load("raw/arm"+name+".npz")["index"])
        r,j=divmod(c,4)
        out[name]["rep"]=r
        out[name]["candidate"]=c
        out[name]["generation"]=55+10*j if j<3 else int(np.load('raw/evolution.npz')['origin'][i,r,0])
    return out
