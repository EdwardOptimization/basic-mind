"""NumPy implementation of the registered equations, independent of body.hpp."""
import numpy as np

def replay(dna,mirror,packet,stim):
    n=(stim.shape[1]-3)//2
    p=dna.astype(float)
    p[40:]=np.tanh(p[40:])
    g=.5+.5*p
    def cell(x,y,h,w):
        v=np.stack(np.broadcast_arrays(x,y,h,w*.25),-1)@p[:32].reshape(8,4).T
        return .45*np.tanh((v/(1+np.exp(-v)))@p[32:40])
    state=np.zeros(2); power=np.zeros(3+2*n)
    fwd=np.zeros((n,4,3));inv=np.zeros((n,9));spin=np.zeros((n,11))
    e=np.zeros_like(spin);u=np.zeros(n);lag=u.copy()
    baseline=ema=0;record=[]
    limits=np.array([.35+2*g[60]]*9+[.8]*2)
    rates=np.array([2*g[52]]*3+[2*g[53]]*6+[.25*g[58],.25*g[59]])
    decay=np.array([.25+.74*g[56]]*9+[.3+.69*g[61]]*2)
    for t,(row,sens) in enumerate(zip(packet.astype(float),stim.astype(float)),1):
        z=row[:3];xi=row[3:3+n]
        power+=sens**2
        norm=sens/np.sqrt(np.where(power>0,power/t,1.))
        y,dq,load=np.split(norm,[3,3+n])
        advantage=-np.sqrt(np.mean((z-y)**2))-baseline
        baseline+=(.02+.3*g[57])*advantage
        lag+=(.15+.8*g[62])*(u-lag)
        prev=state.copy()
        state+=g[50:52]*(np.tanh(1.5*p[40:44].reshape(2,2)@state+2*p[44:50].reshape(2,3)@y)-state)
        des=np.kron(np.r_[1.,state],z)
        out=0
        if mirror:
            obs=np.kron(np.r_[1.,prev],y)
            prop=np.c_[lag,lag[:,None]*prev,lag*dq]
            pred=np.sort(np.einsum('nij,ni->nj',fwd,prop),axis=0).sum(0)/np.sqrt(.5+np.sum(prop**2))
            ema+=(.01+.28*g[67])*(np.linalg.norm(y-pred)/np.sqrt(y@y+1e-9)-ema)
            scale=np.sqrt(.5+np.sum(prop**2))
            fwd=np.clip(fwd+.65*g[63]/scale*cell(prop[:,:,None]/scale,y,pred,fwd),-3,3)
            eff=np.tanh(6*g[64]*np.linalg.norm(fwd,axis=(1,2)))
            scale=np.sqrt(.5+obs@obs)
            guess=inv@obs/scale
            inv=np.clip(inv+.4*g[65]*(1-g[71]*(1-eff[:,None]))/scale*
                        cell(obs/scale,lag[:,None],guess[:,None],inv),-3,3)
            out=2*g[66]*(inv@des)/np.sqrt(.5+des@des)
        sigma=.04+.44*g[54]+.10*g[68]*min(2,ema)
        eta=(.002+.15*g[55]**2)*(1+g[69]*min(2,ema))
        features=np.c_[np.broadcast_to(des,(n,9)),dq,load]
        u=np.tanh(out+np.sum(spin*features,axis=1)+sigma*xi)
        spin=np.clip((1-.001*g[70])*spin+eta*rates*advantage*e,-limits,limits)
        e=e*decay+xi[:,None]*features
        record.append(u)
    return np.array(record)
