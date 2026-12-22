import runtime
from train import np,Path,json,csv,PGPE,pack
def replay(limit=100):
    p=PGPE()
    data=list(csv.DictReader(open('results/evolution.csv')))
    if limit==100:assert len(data)==800
    independent=np.zeros_like(p.mean)
    s=np.zeros_like(p.mean)
    m=p.mean.copy()
    winners=np.full((4,2),-np.inf)
    panel=np.zeros((4,2,4,64),'f')
    source=np.zeros((4,2,2),int)
    audits=[]
    for g in range(1,limit+1):
        batch=p.draw(g)
        raw=np.load(f'raw/gen{g:02d}.npz')
        h=raw['hist'].astype(float)
        assert h.shape==(4,2,1024,2,4) and np.isfinite(h).all()
        audit=raw['audit']
        assert (audit[:,0]==8192).all() and (audit[:,1]<=49152).all() and (audit[:,2]<=96).all() and not audit[:,3:6].any()
        audits.append(audit)
        assert (abs(h[...,:3])<=1.00001).all() and (h[...,0]>=0).all()
        assert ((h[...,3]>=1)&(h[...,3]<=24)&(h[...,3]%1==0)).all()
        if g==1:
            with np.load('raw/coverage.npz') as gate:
                assert np.array_equal(gate['dna'],pack(batch))
                counts=[np.bincount(x[...,3].astype(int).ravel(),minlength=25)[1:].tolist() for x in gate['hist']]
                assert counts==json.load(open('results/coverage.json'))['counts']
                assert np.min(np.array(counts)[:,[0,3,7,15]])>0
        u,k,l,c=np.moveaxis(h,-1,0)
        scores=(u**3*np.maximum(0,(k+3*l)/4)).mean(3)
        grad=np.zeros_like(m)
        for a,r in np.ndindex(4,2):
            y=scores[a,r]
            z=np.sort(y)
            rank=(z.searchsorted(y,'left')+z.searchsorted(y,'right')-1)/2/1023-.5
            noise=p.z[a,r].copy()
            noise[:,[33,48,49,50,51,53,55,71]]=0
            grad[a,r]=rank@noise/1024
            row=data[(g-1)*8+2*a+r]
            assert (row['generation'],row['arm'],row['rep'])==(str(g),'ABCD'[a],str(r))
            expected=[y.mean(),y.max(),*h[a,r].mean((0,1))[:3],(k[a,r].mean()+3*l[a,r].mean())/4,c[a,r].mean()]
            actual=[float(row[q]) for q in 'mean best U K_p1 K_p2 signed active'.split()]
            assert np.allclose(expected,actual,rtol=0,atol=1e-12),(g,a,r,expected,actual)
            assert float(row['theta'])==(.21+.19*np.tanh(2*np.tanh(.5*batch[a,r,:,70]))).mean()
            j=y.argmax()
            if g>=61 and y[j]>winners[a,r]:
                panel[a,r,3]=pack(batch[a,r,j])
                source[a,r]=g,j
                winners[a,r]=y[j]
        independent=.9*independent+.1*grad
        s=.999*s+.001*grad**2
        m+=.08*independent/(1-.9**g)/(np.sqrt(s/(1-.999**g))+1e-8)
        assert m.tobytes()==raw['mean'].tobytes(),g
        p.mean[:]=m
        if g in [70,85,100]:panel[:,:,(g-70)//15]=pack(m)
    if limit==100:
        ref=np.load('raw/panel.npz')
        assert panel.tobytes()==ref['dna'].tobytes() and np.array_equal(source,ref['origin'])
    return panel,np.array(audits)
if __name__=='__main__':
    n=len(list(Path('raw').glob('gen*.npz')))
    _,au=replay(n)
    print(n,au.max((0,1)))
    h=np.load(f'raw/gen{n:02}.npz')['hist']
    for x in h:print(x.astype(float).mean((0,1,2)),(x[...,3]==1).mean(),(x[...,3]==24).mean())
