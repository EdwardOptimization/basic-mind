"""Reconstruct PGPE without importing the training implementation."""
import numpy as np,hashlib
def optimizer(seed,store,phi):
 p=384
 gen=np.random.default_rng(seed)
 center=np.zeros(32)
 sigma=np.full(32,.28)
 velocity=np.zeros(32)
 peak=-1e18
 best=-np.inf
 selected=[]
 assert store['scores'].shape==(75,2,p,4)
 for t,record in enumerate(store['scores'],1):
    if t==26:
        center=np.concatenate([phi,center])
        sigma=np.concatenate([np.full(40,.28),sigma])
        velocity=np.concatenate([np.zeros(40),velocity])
    eps=gen.standard_normal((192,len(center)))
    delta=eps*sigma
    x=np.stack([center+delta,center-delta],axis=1).clip(-4.5,4.5).reshape(p,-1).astype('<f4')
    dna=np.column_stack([np.broadcast_to(phi,(p,40)),x]) if t<26 else x
    f=record.astype('d').mean(axis=(0,2))
    assert np.isfinite(f).all()
    j=np.argmax(f)
    if f[j]>peak:
        overall=x[j].copy()
        peak=f[j]
    if f[j]>best:
        winner=dna[j].copy()
        best=f[j]
    ranks=np.empty(p)
    ranks[np.argsort(f,kind='stable')]=np.linspace(-.5,.5,p)
    pair=ranks.reshape(-1,2)
    direction=(delta*(.5*(pair[:,0]-pair[:,1]))[:,None]).mean(axis=0)
    norm=np.linalg.norm(direction)
    if norm>1e-12:
        velocity=.85*velocity+.16*(direction/norm)
        speed=np.linalg.norm(velocity)
        if speed>.24:velocity*=.24/speed
        center=np.clip(center+velocity,-4.5,4.5)
    advantage=pair.mean(1)-ranks.mean()
    curvature=(((eps**2-1.)/sigma)*advantage[:,None]).mean(0)
    sigma=(sigma*np.exp(.08*np.tanh(curvature))).clip(.025,.65)
    check=hashlib.sha256()
    for part in (dna,eps,center,velocity,sigma,overall,np.asarray([peak,t])):check.update(part.tobytes())
    assert check.digest()==store['digests'][t-1].tobytes(),(seed,t)
    if t in [15,25,35,45,55,65,75]:
        selected.extend([winner,(np.concatenate([phi,center]) if t<26 else center).astype('f')])
        best=-np.inf
 assert np.stack(selected).tobytes()==store['pool'].tobytes()
def signed(values):
 # Doubled midranks, two-sided tail from the absolute signed sum.
 v=sorted([float(i) for i in values if i!=0],key=abs)
 dist={0:1};score=0
 for y in v:
    r=sum(1 if abs(z)==abs(y) else 2 if abs(z)<abs(y) else 0 for z in v)+1
    score+=r if y>0 else -r
    d={}
    for i,k in dist.items():
        for j in [i+r,i-r]:d[j]=d.get(j,0)+k
    dist=d
 return sum(k for i,k in dist.items() if abs(i)>=abs(score))/2**len(v)
