"""Supplementary recurrent alignment: each implementation carries its own plastic state."""
import ctypes as ct, csv, sys
from rule import *
@t.no_grad()
def sequence(file,n,steps=96):
    B=128;device='cpu';m=n*18;d=n*3+14
    rng=np.random.default_rng(1010+n)
    data=np.load('raw/'+file+'.npz')['dna']
    gene=data.astype('d')
    g,theta,c=t.from_numpy(data).split([21,629,12])
    p=split(theta);wa=walsh(device);sc=scales(device)
    f=getattr(ct.CDLL('./stage.so'),'unit'+str(n))
    f.argtypes=[ct.c_int]+[ct.c_void_p]*3
    out=np.zeros((B,n+8+6*m+8),'f')
    cell=t.zeros(B,n,18,4);ou=t.zeros(B,n,18);el=t.zeros_like(ou)
    stats=(t.zeros(B),t.zeros(B),t.zeros(B))
    count=12*(t.arange(B)%7!=0)+1
    rows=[]
    for step in range(steps):
        # Keep upstream inputs paired. Every seventh row has a closed sensory permit.
        def gen(*shape):return rng.standard_normal((B,*shape),dtype='f')
        x=gen(d)*.35;y=gen(n)*.6;z=gen(3)*.65
        response=abs(gen(n))*.12
        levels=rng.uniform([4,0],[10,3],(B,2)).astype('f')
        v=gen(1)*.18+.08;noise=gen(m)
        inp=np.hstack((x,y,z,response,levels,out[:,n+5:n+8],v,out[:,n+8:-8],noise))
        assert f(B,gene.ctypes.data,inp.ctypes.data,out.ctypes.data)==28
        x,y,z,response,levels,v,noise=[t.from_numpy(w) for w in (x,y,z,response,levels,v,noise)]
        l,k=levels.unbind(-1)
        ctrl=head(p,g,c,l,k,*stats,cell,count)
        act,feat,ou=action(g,c,wa,x,y,z,cell,ou,noise.view(B,n,18),ctrl,False)
        cell,el,stats=learn(p,g,c,x,soft(8*response),l,v[:,0],stats,cell,ou,el,feat,ctrl,sc)
        pred=t.cat([act,t.stack([*ctrl[:5],*stats],1),cell.flatten(1),ou.flatten(1),el.flatten(1)],1)
        error=abs(out[:,:-8]-pred.numpy())
        assert np.isfinite(error).all()
        rows.append([file,n,step+1,int((out[:,n]>0).sum()),*[float(a.max()) for a in np.split(error,[n,n+8,n+8+4*m,n+8+5*m],1)]])
    print(file,n,'96 ticks peak',np.max([r[4:] for r in rows],0),flush=True)
    return rows
if __name__=='__main__':
    t.set_num_threads(1)
    with open(sys.argv[1],'w') as f:
        w=csv.writer(f);w.writerow('arm n step active action head_stats synapse ou elig'.split())
        for name in sys.argv[2:]:
            for n in (8,6):w.writerows(sequence(name,n))
