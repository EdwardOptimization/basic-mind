from rule import *
import ctypes as ct, json, sys
from pathlib import Path
@t.no_grad()
def check(file,total=100000):
    dvc='cuda'
    rng=np.random.default_rng(1003)
    data=np.load(file)['dna']
    dna=data.astype('d')
    assert data.dtype==np.float32 and data.nbytes==2648
    g,theta,c=t.tensor(data,device=dvc).split([21,629,12])
    p=split(theta)
    lib=ct.CDLL('./stage.so')
    res=dict(tests=total,odd=0.,zero=0.,action=0.,head_stats=0.,synapse=0.,ou=0.,elig=0.,active=0)
    b=2500
    for i in range(total//b):
        n=(8,6)[i%2];d=n*3+14;nj=n*18
        u=rng.uniform
        def gen(*shape):return rng.standard_normal((b,*shape),dtype=np.float32)
        inp=np.hstack([gen(d)*.45,gen(n),gen(3)*.7,u(0,.3,(b,n)),u([1,0,-.3,-.4,0,-.8],[12,4,.5,.6,.45,.8],(b,6)),
                       u(-.55,.55,(b,4*nj)),gen(nj),gen(nj)*.75,gen(nj)]).astype('f')
        out=np.empty((b,n+8+6*nj+8),'f')
        f=getattr(lib,'unit'+str(n));f.argtypes=[ct.c_int]+[ct.c_void_p]*3
        assert f(b,dna.ctypes.data,inp.ctypes.data,out.ctypes.data)==28
        gx,y,z,r,s,cell,ou,el,noise=t.tensor(inp,device=dvc).split([d,n,3,n,6,4*nj,nj,nj,nj],1)
        cell=cell.view(-1,n,18,4)
        ou,el,noise=[a.view(-1,n,18) for a in (ou,el,noise)]
        l,k,mu,fast,var,v=s.unbind(-1)
        count=t.where(l>=3.65,1+12*(t.arange(b,device=dvc)%7!=0),0)
        ctrl=head(p,g,c,l,k,mu,fast,var,cell,count)
        act,feat,ou=action(g,c,walsh(dvc),gx,y,z,cell,ou,noise,ctrl,False)
        cell,el,stats=learn(p,g,c,gx,soft(8*r),l,v,(mu,fast,var),cell,ou,el,feat,ctrl,scales(dvc))
        pred=t.cat([act,t.stack([*ctrl[:5],*stats],1),cell.flatten(1),ou.flatten(1),el.flatten(1)],1)
        err=abs(out[:,:-8]-pred.cpu().numpy())
        assert np.isfinite(out).all() and np.isfinite(err).all()
        res['active']+=int((out[:,n]>0).sum())
        for key,x in zip(['action','head_stats','synapse','ou','elig','odd','zero'],
                       [*np.split(err,np.cumsum([n,8,4*nj,nj]),1),out[:,-8:-4],out[:,-4:]]):
            res[key]=max(res[key],float(abs(x).max()))
    print(file,res,flush=True)
    assert res['odd']==res['zero']==0 and res['active']>.2*total
    assert max(res[k] for k in ['action','head_stats','synapse','ou','elig'])<1e-5
    return res
if __name__=='__main__':
    names=sys.argv[2:]
    met={s:check('raw/'+s+'.npz') for s in names}
    Path(sys.argv[1]).write_text(json.dumps(met,indent=2)+'\n')
