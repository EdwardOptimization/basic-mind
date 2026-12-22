from tables import *
from collections import defaultdict
def audit(done):
    out=[]
    store=defaultdict(list)
    arms=list(A)+([a+'-90g' for a in A] if done else [])
    for ar in arms:
        for n in (16,20,24):
            f=np.load(f'raw/blind_{n}_{ar}.npz')
            m=f['metrics'][:,28:42]
            q=np.take_along_axis(m,np.argsort(m[...,7],axis=1)[...,None],axis=1)
            assert np.array_equal(q[...,7],np.tile(np.arange(14),(32,1)))
            k=q[...,1];c=q[...,2]
            ok=(k>=.2)&(c>=.5)
            np.testing.assert_array_equal(ok,q[...,3])
            g=(k[:,:3]+k[:,3:6])*.5
            k3=np.exp(np.log(np.maximum(g,0)+.05).mean(1))-.05
            if done:np.testing.assert_allclose(k3.mean(),v(ar,'Hand'+str(n),'K3'),rtol=0,atol=2e-15)
            for group,ix in [('X',[0,3]),('Y',[1,4]),('Z',[2,5]),('Diagonal',list(range(6,14))),('All',list(range(14)))]:
                store[ar,group].append(np.array([k[:,ix].mean(),c[:,ix].mean(),ok[:,ix].mean()]))
            for seed in range(32):
                out.append(dict(arm=ar,n=n,seed=8101+seed,K3=k3[seed],strict_axes=int(ok[seed,:6].sum()),any_each_axis=int((ok[seed,:3]|ok[seed,3:6]).all()),all14=int(ok[seed].all()),all6=int(ok[seed,:6].all()),both_X=int(ok[seed,0]&ok[seed,3]),both_Y=int(ok[seed,1]&ok[seed,4])))
    for (ar,group),z in store.items():
        avg=np.mean(z,0)
        if done:np.testing.assert_allclose(avg,[v(ar,group,k) for k in ('K_read_signed','cos_read','pass_read')],atol=1e-14,rtol=0)
        print(ar,group,avg.round(5))
    for ar in arms:
        print(ar,{k:sum(r[k] for r in out if r['arm']==ar) for k in ('any_each_axis','all6','all14','both_X','both_Y')})
    if done:
        with open('results/joint_pass.csv','w') as f:
            w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
if __name__=='__main__':audit(True)
