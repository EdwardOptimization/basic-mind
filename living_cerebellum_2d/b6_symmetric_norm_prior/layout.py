from deploy import *
from export import frozen
@t.no_grad()
def canonical():
    check_mode()
    result={names[k]:0.0 for k in (2,3)}
    for label in ['C6','C8','C10']:
        with np.load('raw/'+label+'.npz') as f:
            S,U,A=[t.tensor(f[k],device=D) for k in ['s','a','A']]
        assert A.is_contiguous() and not A.mT.is_contiguous()
        z=t.zeros_like(S[0])
        for seed in seeds:
            for k in [2,3]:
                net=frozen(seed,k)
                P=[];R=[];O=[]
                for i,u in enumerate(U):
                    p,r=net(S[i],u,z,A.mT)
                    P.append(p);R.append(r.sigmoid())
                    if i%10==0:
                        for v in U[i+1:i+10]:
                            p,_=net(p,v,z,A.mT)
                        O.append(p)
                with np.load(f'raw/{label}_{seed}_{k}_0.npz') as f:
                    for key,out in zip('pro',[P,R,O]):
                        y=t.stack(out).cpu().numpy()
                        assert np.isfinite(y).all()
                        result[names[k]]=max(result[names[k]],float(np.abs(f[key]-y).max()))
    check_mode()
    assert max(result.values())==0
    return result
