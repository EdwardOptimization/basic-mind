"""Independent NumPy B3b reference, population variance recomputed from history."""
import numpy as np
def replay(dna,mirror,packet,stim):
    n=(stim.shape[1]-3)//3
    p=dna.astype(float)
    p[40:]=np.tanh(p[40:])
    g=.5+.5*p
    def cell(x,y,h,w):
        v=np.stack(np.broadcast_arrays(x,y,h,w*.25),-1)@p[:32].reshape(8,4).T
        return .45*np.tanh((v/(1+np.exp(-v)))@p[32:40])
    state=np.zeros(2); power=np.zeros(3+2*n)
    fwd=np.zeros((n,4,3));inv=np.zeros((n,15));spin=np.zeros((n,17))
    e=np.zeros_like(spin);u=np.zeros(n);lag=u.copy()
    load=u.copy();q=u.copy()
    baseline=ema=0; record=[];pred=np.zeros(3)
    limits=np.array([.35+2*g[60]]*15+[.8]*2)
    rates=np.array([2*g[52]]*3+[2*g[53]]*6+[2*g[72]]*3+[2*g[73]]*3+[.25*g[58],.25*g[59]])
    ig=np.array([1]*9+[2*g[74]]*3+[2*g[75]]*3)
    decay=np.array([.25+.74*g[56]]*15+[.3+.69*g[61]]*2)
    stim=stim.astype(float)
    for t,(row,sens) in enumerate(zip(packet.astype(float),stim),1):
        z=row[:3];xi=row[3:3+n]
        pl,pq=load,q
        raw=stim[:t,-n:]
        dev=raw[-1]-raw.mean(0)
        sd=raw.std(0)
        q=dev/np.where(sd>0,sd,1)
        power+=sens[:-n]**2
        norm=sens[:-n]/np.sqrt(np.where(power>0,power/t,1.))
        y,dq,load=np.split(norm,[3,3+n])
        advantage=-np.sqrt(np.mean((z-y)**2))-baseline
        baseline+=(.02+.3*g[57])*advantage
        lag+=(.15+.8*g[62])*(u-lag)
        prev=state.copy()
        state+=g[50:52]*(np.tanh(1.5*p[40:44].reshape(2,2)@state+2*p[44:50].reshape(2,3)@y)-state)
        des=np.kron(np.c_[np.tile(np.r_[1.,state],(n,1)),np.tanh(load),np.tanh(q)],z)
        out=0
        if mirror:
            obs=np.kron(np.c_[np.tile(np.r_[1.,prev],(n,1)),np.tanh(pl),np.tanh(pq)],y)
            prop=np.c_[lag,lag[:,None]*prev,lag*np.tanh(dq)]
            scale=np.sqrt(.5+np.sum(prop**2))
            pred=np.sort(np.einsum('nij,ni->nj',fwd,prop),axis=0).sum(0)/scale
            ema+=(.01+.28*g[67])*(np.linalg.norm(y-pred)/np.sqrt(y@y+1e-9)-ema)
            fwd=np.clip(fwd+.65*g[63]/scale*cell(prop[:,:,None]/scale,y,pred,fwd),-3,3)
            eff=np.tanh(6*g[64]*np.linalg.norm(fwd,axis=(1,2)))
            scale=np.sqrt(.5+(obs**2).sum(1,keepdims=True))
            guess=(inv*obs).sum(1,keepdims=True)/scale
            inv=np.clip(inv+.4*g[65]*(1-g[71]*(1-eff[:,None]))*ig/scale*
                        cell(obs/scale,lag[:,None],guess,inv),-3,3)
            out=2*g[66]*(inv*des).sum(1)/np.sqrt(.5+(des**2).sum(1))
        sigma=.04+.44*g[54]+.10*g[68]*min(2,ema)
        eta=(.002+.15*g[55]**2)*(1+g[69]*min(2,ema))
        features=np.c_[des,dq,load]
        u=np.tanh(out+np.sum(spin*features,axis=1)+sigma*xi)
        spin=np.clip((1-.001*g[70])*spin+eta*rates*advantage*e,-limits,limits)
        e=e*decay+xi[:,None]*features
        record.append(np.r_[u,pred,y])
    return np.array(record)
if __name__=='__main__':
 from host import *
 for body,n in train.items():
    data=np.load('raw/'+body+'_native.npz')
    x=data['obs8'].reshape(32,600,6)
    r=np.array([np.corrcoef(a[:,:3].ravel(),a[:,3:].ravel())[0,1] for a in x])
    print(body,'fwd',np.median(r),'error',abs(r-data['m8'][...,16].ravel()).max())
    for arm in [0,1]:
        y=np.zeros((500,3+3*n),'f')
        d=samples()[:1]
        native(body,n,d,[arm],[8101],steps=500,record=y)
        a=schedule(8101,n)[:500]
        u=fixture(d[0],arm,a,y)
        err=abs(u-replay(d[0],arm,a,y)[:,:n]).max()
        print('independent action error',arm,err)
        assert err<1e-8
