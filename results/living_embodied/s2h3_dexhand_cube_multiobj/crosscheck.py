import runtime
from report_tables import *
from collections import Counter
from hashlib import sha256
import itertools
# Reconstruct face transitions from the saved 50 Hz upper-face series only.
tr=[]
for arm in A:
    for n in hands[1:]:
        path=f'raw/blind_{arm}_{n}_RoundedCube_16_0_-1.npz'
        with np.load(path) as z:
            r=z['metrics'][:,28:]
            y=z['series'][:,9100:].reshape(32,14,200,7)
        for i,j in np.ndindex(32,14):
            u=y[i,j,:,3];t=y[i,j,:,6];t=t[(u>0)&(t!=0)]
            flips=int(np.count_nonzero(np.diff(t)))
            assert flips==r[i,j,11]
            tr.append(dict(arm=arm,hand=n,seed=i+8301,target=int(r[i,j,7]),strict=int(r[i,j,3]),up=int(u.min()),changes=flips,change_retained=int(u.min() and flips>0)))
save('cube_faces',tr)
q={}
for a in A:
    z=[r for r in tr if r['arm']==a]
    assert len(z)==1344
    q[a]=[sum(r['strict'] for r in z),sum(r['change_retained'] for r in z),sum(r['strict']*r['change_retained'] for r in z)]
    assert np.allclose(np.array(q[a])/1344,[float(s(a)[k]) for k in ['pass','face_change','pass_flip']])
print(q)
# Independent transition and dose checks on every injury branch
with np.load('raw/input2.npz') as z:
    ids=z['order'].ravel();masks=z['mask']
assert np.bincount(ids).tolist()==[6,6,5,5,5,5]
assert np.array_equal(np.array([[int(t).bit_count() for t in x] for x in masks]),np.tile([3,4,4],(32,1)))
for a,n in itertools.product(A,hands[1:]):
    with np.load(f'raw/cut_{a}_{n}_RoundedCube_16_0_-1.npz') as z:
        y=z['series']
        w=y[:,:,:3]
        dot=w[np.arange(32),:,ids%3]*np.where(ids<3,1,-1)[:,None]
        k=2*dot*y[:,:,3]/(1.00000001+(w*w).sum(-1))
        diff=[(k[:,i+1000:i+1500].mean(1)-k[:,i:i+500].mean(1)).mean() for i in [1000,3500]]
        assert abs(diff[0]-diff[1]-float(R[a,n]['did']))<1e-12
same={}
for a in A:
    for o in [C,B]:
        for n in [16,20,24]:
            v=s(a,n,o)
            same[a+str(n)+o]=dict(K=float(v['K']),strict=float(v['pass']))
Path('results/crosscheck.json').write_text(json.dumps(dict(face_counts_strict_change_both=q,recovery_did='recalculated',axis_counts=np.bincount(ids).tolist(),selected=same),indent=2))
